// src/engine/qsa_prompt_attn.cpp - the prompt's attention on Vulkan: kernels::qsa_prompt_attn_batch through
// shaders/qsa_prompt_attn.comp (one pass per query and KV head, an online softmax over the query's own cells; see there).
//
// It takes the compiled geometry's shape - head_dim 256, its query heads a KV head (12 on Flash-Next, 8 on q4_lite; the
// shader is compiled for that number) - with fp16 or int8 pools.  For anything else
// (q4_0 or K8V4 pools, E4M3 bytes, another geometry) and with STRATA_VK_PROMPT_ATTN=0 it answers false and launches
// nothing; the caller (prefill.cpp) then loops qsa_decode_attn_batch as before.  qsa_prompt_attn_batch_gated (the
// output gate in the epilogue) answers true only where qsa_prompt_attn_rf.comp takes the call; elsewhere the caller runs
// gate_attn after the attention.
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/coopmat.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/core/geometry.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

// the query heads a KV head qsa_prompt_attn.comp is compiled for (GEO_HPK, shaders/CMakeLists.txt)
constexpr int64_t kHeadsPerKv = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(kHeadsPerKv % 4 == 0, "qsa_prompt_attn.comp: 4 groups of heads");
static_assert(kHeadsPerKv <= 16, "qsa_prompt_attn_cm.comp: one 16-row tile of heads");

struct PcPrompt {   // qsa_prompt_attn.comp's push block (qsa_prompt_attn_rf.comp: pad0 = gated, pad1 = ld16, then qf)
    int32_t n_head_kv, page_size, cap, kv_mode, n_head;
    float scale;
    int32_t pad0, pad1;
    uint64_t q, kp, vp, ks, vs, table, ids, step, attn, qf;
};
static_assert(sizeof(PcPrompt) == 112, "qsa_prompt_attn.comp's push block and qsa_prompt_attn_rf.comp's qf");

Pipeline find(const char* name, const char* fallback) {
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) std::fprintf(stderr, "vulkan %s: %s; %s\n", name, err.c_str(), fallback);
        return p;
    }
    return nullptr;
}

Pipeline pipe() {
    static PerCard<bool> tried_;
    static PerCard<Pipeline> p_;
    bool& tried = tried_.here();
    Pipeline& p = p_.here();
    if (tried) return p;
    tried = true;
    p = find("qsa_prompt_attn", "the prompt keeps the decode attention");
    return p;
}

// qsa_prompt_attn_cm.comp: the same attention on the FLOAT16 matrix cores (both products; FLOAT32-level by high and low
// FLOAT16 parts, as HIP's default prompt_attn_wmma).  Where the device has FLOAT16 cooperative matrices, by default for
// 8 or fewer query heads a KV head (the packed tile: Qwen4-35B-A3B, 8; UD-Q4_K_XL, a 3,965-token prompt on an RX 7900 XTX:
// attention 126-127 -> 110-111 ms, the prompt 4,098-4,118 -> 4,214 tok/s); Flash-Next's 12 measured no faster (2,330-2,352 tok/s on and 2,332-2,334 off,
// same card and prompt), so there it stays off and the prompt keeps the bits of qsa_prompt_attn.comp.  STRATA_VK_PA_CM=0
// keeps qsa_prompt_attn.comp everywhere, =1 takes the matrix cores for any head count.  Read at each call (a test switches it).
Pipeline pipe_cm() {
    const char* e = std::getenv("STRATA_VK_PA_CM");
    if (e && e[0] == '0') return nullptr;
    if (!(e && e[0] == '1') && kHeadsPerKv > 8) return nullptr;
    static PerCard<bool> tried_;
    static PerCard<Pipeline> p_;
    bool& tried = tried_.here();
    Pipeline& p = p_.here();
    if (tried) return p;
    tried = true;
    if (!device_has_coopmat(false, true) || !coopmat_layout().ok || coopmat_layout().elems != 8) return nullptr;   // 8 a lane
    p = find("qsa_prompt_attn_cm", "the prompt attention stays on the vector units");
    return p;
}
// qsa_prompt_attn_r.comp: the matrix-core attention with its operands in registers (K's codes straight into the B
// operands, the probabilities into the A operand, V through a 9 KB transposed int8 tile: 15 KB of shared memory against
// qsa_prompt_attn_cm's 57 KB, so 8 subgroups a SIMD instead of 4), for int8 pools and 8 or fewer query heads a KV head,
// where the device's FLOAT16 A / B operand orders and accumulator order are one of the two it is built for
// (qsa_prompt_attn_r: RDNA4's; qsa_prompt_attn_r16: RDNA3's).  The same values scheme as qsa_prompt_attn_cm (the bits
// differ in the summation order).  Qwen4-35B-A3B UD-Q4_K_XL, vk-qsa's VK_QSA_BENCH (3,965 queries): RX 9070 XT 21.1 ->
// 9.8 ms a call, RX 7900 XTX 11.1 -> 6.9 ms; a 3,965-token prompt's attention 183 -> 74 ms on the 9070 XT.  By default
// where it applies; STRATA_VK_PA_R=0 keeps qsa_prompt_attn_cm (and STRATA_VK_PA_CM=0 the vector kernel, as before).
Pipeline pipe_r() {
    static const bool want = [] { const char* e = std::getenv("STRATA_VK_PA_R"); return !(e && e[0] == '0'); }();
    const char* cm = std::getenv("STRATA_VK_PA_CM");   // =0: the vector kernel everywhere (read at each call, as pipe_cm)
    if (!want || kHeadsPerKv > 8 || (cm && cm[0] == '0')) return nullptr;
    static PerCard<bool> tried_;
    static PerCard<Pipeline> p_;
    bool& tried = tried_.here();
    Pipeline& p = p_.here();
    if (tried) return p;
    tried = true;
    if (!device_has_coopmat(false, true) || !coopmat_layout().ok || coopmat_layout().elems != 8) return nullptr;
    const int bl = coopmat_b_layout();
    if ((bl != 8 && bl != 16) || coopmat_a_layout() != bl) return nullptr;
    const CoopmatLayout& L = coopmat_layout();   // the accumulator: rows 8 (l >> 4) + i with BL 8, 2 i + (l >> 4) with 16
    for (uint32_t l = 0; l < 32; ++l)
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t rc = L.rc[l * 8 + i];
            if ((rc & 15u) != (l & 15u) || (rc >> 4) != (bl == 8 ? 8u * (l >> 4) + i : 2u * i + (l >> 4))) return nullptr;
        }
    p = find(bl == 8 ? "qsa_prompt_attn_r" : "qsa_prompt_attn_r16", "the prompt attention keeps qsa_prompt_attn_cm");
    return p;
}

// qsa_prompt_attn_rf.comp: qsa_prompt_attn_r's design with one FLOAT16 image of the query rows and the probabilities
// (HIP's STRATA_PA_FAST form, on by default in its gfx11 and gfx12 tables), so the 16 rows of a tile hold 16 heads:
// int8 pools, up to 16 query heads a KV head (Flash-Next's 12, which qsa_prompt_attn_r cannot take), half the matrix
// work of the split form.  Rounding-level, not FLOAT32-level: vk-qsa bounds it against the decode pair.  The device's
// operand orders as pipe_r checks them (qsa_prompt_attn_rf: RDNA4's; qsa_prompt_attn_rf16: RDNA3's).
// STRATA_VK_PA_RF=0 keeps the old kernels; =1 takes it for any head count (also 8 or fewer, where qsa_prompt_attn_r
// is the default).  Read at each call (vk-qsa tests both).  Its default: rf_default().
bool cm_orders_ok(int* bl_out) {
    if (!device_has_coopmat(false, true) || !coopmat_layout().ok || coopmat_layout().elems != 8) return false;   // 8 a lane
    const int bl = coopmat_b_layout();
    if ((bl != 8 && bl != 16) || coopmat_a_layout() != bl) return false;
    const CoopmatLayout& L = coopmat_layout();   // the accumulator: rows 8 (l >> 4) + i with BL 8, 2 i + (l >> 4) with 16
    for (uint32_t l = 0; l < 32; ++l)
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t rc = L.rc[l * 8 + i];
            if ((rc & 15u) != (l & 15u) || (rc >> 4) != (bl == 8 ? 8u * (l >> 4) + i : 2u * i + (l >> 4))) return false;
        }
    *bl_out = bl;
    return true;
}
bool rf_default() { return kHeadsPerKv > 8; }
Pipeline pipe_rf() {
    const char* e = std::getenv("STRATA_VK_PA_RF");
    const char* cm = std::getenv("STRATA_VK_PA_CM");   // =0: the vector kernel everywhere
    if ((e && e[0] == '0') || (cm && cm[0] == '0')) return nullptr;
    if (!(e && e[0] == '1') && !rf_default()) return nullptr;
    static PerCard<bool> tried_;
    static PerCard<Pipeline> p_;
    bool& tried = tried_.here();
    Pipeline& p = p_.here();
    if (tried) return p;
    tried = true;
    int bl = 0;
    if (!cm_orders_ok(&bl)) return nullptr;
    p = find(bl == 8 ? "qsa_prompt_attn_rf" : "qsa_prompt_attn_rf16", "the prompt attention keeps the older kernels");
    return p;
}

// qsa_prompt_attn_f16.comp: the vector kernel for fp16 pools with each K row read once a chunk (the scores split by
// dimension group instead of by head).  By default for fp16 pools on a card without FLOAT16 cooperative matrices (RX 6000)
// where no matrix-core kernel takes the prompt.  vk-qsa's VK_QSA_BENCH at the 16K prompt's second chunk (8,192 queries
// of 2,051 cells, fp16), qsa_prompt_attn.comp -> this: RX 6900 XT 131.9 -> 85.0 ms a call, and strata_bench's 16K
// prompt of words there, the attention 2,880 -> 1,864 ms (HIP 0.1.83 1,926); RX 7900 XTX 45.9 -> 57.7 ms, so a card
// with the matrix cores keeps qsa_prompt_attn.comp.  Int8 pools keep it too (the 6900 XT's 16K prompt: 1,539 -> 1,648
// ms).  STRATA_VK_PA_F16=0 keeps qsa_prompt_attn.comp for fp16 pools everywhere, =1 takes this kernel on any card (read
// at each call: vk-qsa tests both).  Not its bits: another summation order of the scores, bounded by vk-qsa as
// qsa_prompt_attn.comp is.
Pipeline pipe_f16() {
    const char* e = std::getenv("STRATA_VK_PA_F16");
    if (e && e[0] == '0') return nullptr;
    static PerCard<bool> tried_;
    static PerCard<Pipeline> p_;
    bool& tried = tried_.here();
    Pipeline& p = p_.here();
    const bool rdna2 = !device_has_coopmat(false, true);   // no FLOAT16 cooperative matrices
    if (!tried) {
        tried = true;
        p = find("qsa_prompt_attn_f16", "fp16 pools keep qsa_prompt_attn");
    }
    if (!(e && e[0] == '1') && !rdna2) return nullptr;
    return p;
}

// qsa_prompt_attn_r's gated epilogue (qsa_prompt_attn_rf's, for 8 or fewer heads a KV head: Qwen4-35B-A3B): the attention writes
// the gated FP16 image itself, so the separate gate_attn pass and the FP32 attn round trip are gone (the same bits as the
// attention followed by gate_attn; vk-qsa compares the two).  HIP fuses the gate for any head count (qsa_fuse_gate).
// Qwen4-35B-A3B compact pack, 16,057-token prompt (the second run), STRATA_PREFILL_TIMING, 2026-12-22: RX 7900 XTX
// (qsa_prompt_attn_r16) "qsa proj" 170 -> 139 ms, "qsa attn" 328 -> 329; RX 9070 XT (qsa_prompt_attn_r) 160 -> 108 and
// 322 -> 325.  STRATA_VK_PA_R_GATE=0 keeps gate_attn after qsa_prompt_attn_r / r16.
bool r_gate_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_PA_R_GATE"); return !(e && e[0] == '0'); }();
    return on;
}

// The same epilogue in the two vector kernels (qsa_prompt_attn.comp, qsa_prompt_attn_f16.comp: the cards without FLOAT16 cooperative
// matrices, RX 6000): the FP32 attention is neither written nor read back, and gate_attn's pass is gone.  STRATA_VK_PA_V_GATE=0
// keeps gate_attn after them.  Read at each call (vk-qsa compares the two).
bool vec_gate_on() { const char* e = std::getenv("STRATA_VK_PA_V_GATE"); return !(e && e[0] == '0'); }

bool addr_of(const void* p, uint64_t* a) { return p != nullptr && device_address(p, a) && (*a % 4) == 0; }


// the launch of both entry points; qf != nullptr: the gated FP16 image to `out` (row stride ld16 halves), only where
// qsa_prompt_attn_rf takes the call (else false, nothing launched)
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, void* attn, int64_t n_q, void* stream, const float* qf, int64_t ld16) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_PROMPT_ATTN"); return !(e && e[0] == '0'); }();
    if (!on || s.head_dim != 256 || s.n_head_kv <= 0 || s.n_head != kHeadsPerKv * s.n_head_kv || cap <= 0 || cap > 0x7FFFFFFF ||
        n_q > 65535 || qsa_pools_fp8(pools) || pools.k_q4 != nullptr || pools.v_q4 != nullptr || pools.page_table == nullptr)
        return false;
    const bool i8 = pools.k_q != nullptr;
    if (i8 ? (pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr)
           : (pools.k_pool == nullptr || pools.v_pool == nullptr))
        return false;
    Pipeline p = nullptr;
    {   // STRATA_VK_PA_RF=1 takes qsa_prompt_attn_rf ahead of qsa_prompt_attn_r
        const char* e = std::getenv("STRATA_VK_PA_RF");
        if (i8 && e && e[0] == '1') p = pipe_rf();
    }
    if (p == nullptr && i8) p = pipe_r();
    if (p == nullptr && i8) p = pipe_rf();
    bool reg = p != nullptr;
    if (reg) {   // its K rows read 8 / 16 bytes at a time, its V rows 16
        uint64_t ka = 0, va = 0;
        if (!addr_of(pools.k_q, &ka) || !addr_of(pools.v_q, &va) || (ka % 16) != 0 || (va % 16) != 0) p = nullptr, reg = false;
    }
    if (p == nullptr) p = pipe_cm();
    if (p != nullptr && !reg) {   // its rows are read 16 bytes at a time, int8 and fp16 alike
        uint64_t ka = 0, va = 0;
        if (!addr_of(i8 ? (const void*) pools.k_q : pools.k_pool, &ka) || !addr_of(i8 ? (const void*) pools.v_q : pools.v_pool, &va) ||
            (ka % 16) != 0 || (va % 16) != 0)
            p = nullptr;
    }
    if (p == nullptr && !i8) p = pipe_f16();
    if (p == nullptr) p = pipe();
    if (p == nullptr) return false;
    if (qf != nullptr && ((p != pipe_rf() && !(p == pipe_r() && r_gate_on()) && !(vec_gate_on() && (p == pipe() || p == pipe_f16()))) || ld16 < s.n_head * 256 || (ld16 % 2) != 0)) return false;
    PcPrompt pc{int32_t(s.n_head_kv), int32_t(s.page_size), int32_t(cap), i8 ? 1 : 0, int32_t(s.n_head),
                1.0f / std::sqrt(256.0f), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (qf != nullptr) {
        pc.pad0 = 1;
        pc.pad1 = int32_t(ld16);
        if (!addr_of(qf, &pc.qf)) return false;
    }
    if (!addr_of(q, &pc.q) || !addr_of(i8 ? (const void*) pools.k_q : pools.k_pool, &pc.kp) ||
        !addr_of(i8 ? (const void*) pools.v_q : pools.v_pool, &pc.vp) || !addr_of(pools.page_table, &pc.table) ||
        !addr_of(ids, &pc.ids) || !addr_of(steps, &pc.step) || !addr_of(attn, &pc.attn))
        return false;
    if (i8 && (!addr_of(pools.k_scale, &pc.ks) || !addr_of(pools.v_scale, &pc.vs))) return false;
    if (!i8 && ((pc.kp % 16) != 0)) return false;   // the fp16 K rows are read 16 bytes at a time
    if (i8 && ((pc.kp % 8) != 0)) return false;     // the int8 K rows 8 bytes at a time
    Grid g;
    g.x = uint32_t(n_q);
    g.y = uint32_t(s.n_head_kv);
    const bool cm = p != pipe() && p != pipe_f16();
    const uint32_t nt = reg ? 128 : 256;
    const void* cmap[1] = {cm ? coopmat_layout().dev : nullptr};   // the accumulator's element map (binding 1)
    if (dispatch((Stream) stream, p, &pc, sizeof pc, cm ? cmap : nullptr, cm ? 1 : 0, g, Grid{nt, 1, 1}) != kSuccess) {
        std::fprintf(stderr, "vulkan qsa_prompt_attn: dispatch failed\n");
        std::exit(1);
    }
    return true;
}

}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;   // nothing to attend over counts as handled
    return launch(q, pools, ids, steps, cap, s, attn, n_q, stream, nullptr, 0);
}

// The output gate in the epilogue (the prefill's STRATA_QSA_FUSE_GATE, on by default): where qsa_prompt_attn_rf, or
// qsa_prompt_attn_r / r16 with r_gate_on(), takes the call, the gated FP16 image the prefill's gate_attn would write, the same bits (gate_attn's expression and rounding), and
// `attn` is neither written nor read back.  STRATA_VK_PA_GATE=0 keeps the separate gate_attn pass.  Anything else: false.
bool qsa_prompt_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, const float* qf, uint16_t* o16, int64_t ld16,
                                 int64_t n_q, void* stream, bool* out_bf16) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_PA_GATE"); return !(e && e[0] == '0'); }();
    if (!on || n_q <= 0 || qf == nullptr || o16 == nullptr) return false;
    if (out_bf16 != nullptr) *out_bf16 = false;
    return launch(q, pools, ids, steps, cap, s, o16, n_q, stream, qf, ld16);
}

}  // namespace strata::kernels
