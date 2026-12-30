// src/engine/prefill_gdn.cpp - the GDN layer's chunk kernels on Vulkan:
// prefill::gdn_gates, prefill::gdn_conv (the conv, the history and the q/k heads' L2 norm), the recurrence
// (prefill::gdn_recurrence with its output norm, and the state-only form) over shaders/pf_gdn.comp.
//
// kernels/prefill/kernels.cu's default path for a chunk larger than 64 tokens is the tiled conv, the history
// kernel and gdn_l2_kernel; this port runs the same tiles of 64 tokens (each starts from the three tokens before
// it), the same expression per element as the serial walk and so the same bits, then the same history and L2
// launches.
//
// The recurrence is `gdn_rec_cols_kernel` + `gdn_out_norm_kernel`, the pair every other CUDA variant in that
// dispatch documents itself bit-identical to (the pipelined loads, the key-head form): one block a (head, quarter
// of the columns), the state's 32 rows in registers, and the per-head norm in its own kernel.  The state-only form
// is the same first launch without the norm, exactly as the CUDA's `with_out` false path runs it.
//
// `y` holds the recurrence's UNNORMALIZED output after either entry point: the norm kernel writes only `y16` (its
// CUDA comment: "the FP32 normalized value is not stored: nothing reads it").
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/coopmat.hpp"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <string_view>

namespace strata::prefill {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

constexpr int C = (int) strata::core::kCompiledGeometry.ssm_conv_channels;   // 10240
constexpr int HK = (int) strata::core::kCompiledGeometry.ssm_k_heads;         // 16 k heads, so 32 q/k heads
constexpr int HV = (int) strata::core::kCompiledGeometry.ssm_v_heads;         // 48
constexpr int S = (int) strata::core::kCompiledGeometry.ssm_state_size;       // 128 (the head width)

Pipeline module_pipe(const char* name) {
    static thread_local std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan prefill gdn: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill gdn: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "%s: a pointer is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

struct PcGdn {
    int32_t mode, HV, C, pad0;
    int64_t T, HK, ld16;
    float eps;
    int32_t pad1;
    uint64_t a, b, c, d, e;
};
static_assert(sizeof(PcGdn) == 88, "pf_gdn.comp's push block");
static_assert(S == 128, "pf_gdn.comp's S: the head width and the recurrence's row count");

void run(PcGdn pc, Grid g, const char* what, void* stream) {
    const Error e = dispatch((Stream) stream, module_pipe("pf_gdn"), &pc, sizeof pc, nullptr, 0, g, Grid{128, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

// gdn_chunk.comp's push block
struct PcChunk {
    int32_t T, HV, HK, C, ld16;
    float eps;
    int32_t pad0, pad1;
    uint64_t state, h, gate, beta, z, gamma, tp, y16;
};
static_assert(sizeof(PcChunk) == 96, "gdn_chunk.comp's push block");

// STRATA_GDN_CHUNKED (HIP's switch): 1 runs the recurrence with its output norm in chunks of 16 tokens on the FLOAT16 matrix
// cores (gdn_chunk.comp, HIP's gfx12 chunked scan) for a prompt chunk of 64 tokens or more, 0 keeps the serial scan.
// Unset: on in the Qwen4-35B-A3B build (q4_lite) where the device has float16 matrices, measured there with the other
// prompt kernels of 2026-12-16, UD-Q4_K_XL, tok/s serial -> chunked: RX 7900 XTX 961 / 3,965 / 15,863 tokens 2,793-2,796 ->
// 2,893-2,945, 4,916-4,929 -> 5,199-5,250, 4,798 -> 5,100-5,118; RX 9070 XT 3,965 / 15,863 tokens 3,245-3,277 -> 3,372-3,385,
// 3,464-3,470 -> 3,647 (with STRATA_PREFILL_TIMING).  On in the Flash-Next build (flash_next, 48 v heads over 16 k heads) too,
// 2026-12-22, IQ3_S, a 16,057-token prompt read in one chunk, the recurrence stage summed over the prompt, serial -> chunked:
// RX 7900 XTX 560 -> 225 ms (HIP 0.2.37: 410), RX 9070 XT 631 -> 201 ms; the prompt 2,659 -> 2,974 and 2,633 -> 2,969 tok/s.
// Off in other builds (not measured); the bits differ from the serial scan's (state and output within 4.3e-4 relative,
// vk_prefill_gdn_test; Flash-Next's shapes 3.2e-4 state, 4.3e-4 output).
}  // namespace
int g_gdn_chunked_force = -1;   // vk_prefill_gdn_test: 0 / 1 in place of the variable
namespace {
bool chunked_on(int64_t T) {
    static const int env_v = [] { const char* e = std::getenv("STRATA_GDN_CHUNKED"); return e == nullptr || e[0] == '\0' ? -1 : std::atoi(e); }();
    static const bool measured = std::string_view(strata::core::kGeometryName) == "q4_lite" ||
                                 std::string_view(strata::core::kGeometryName) == "flash_next";
    const bool by_default = measured && device_has_coopmat(false, true);
    const int env = g_gdn_chunked_force >= 0 ? g_gdn_chunked_force : env_v;
    if ((env < 0 ? !by_default : env == 0) || T < 64) return false;
    static PerCardOnce<bool> per_card;
    return per_card.get([] {
        for (int i = 0; i < shader_count(); ++i)
            if (std::strcmp(shader_info(i).name, "gdn_chunk") == 0) {
                std::string err;
                if (pipeline_module(i, err) != nullptr) return true;
                std::fprintf(stderr, "vulkan prefill gdn: gdn_chunk: %s; the serial scan stays\n", err.c_str());
                return false;
            }
        return false;
    });
}

}  // namespace

// kernels.cu: the gates
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T <= 0) return;
    PcGdn pc{};
    pc.mode = 0;
    pc.HV = HV;
    pc.C = C;
    pc.T = T;
    pc.a = addr(ab, "gdn_gates");
    pc.b = addr(dt, "gdn_gates");
    pc.c = addr(ssm_a, "gdn_gates");
    pc.d = addr(gate, "gdn_gates");
    pc.e = addr(beta, "gdn_gates");
    Grid g;
    g.x = uint32_t((T * HV + 127) / 128);
    run(pc, g, "prefill/gdn_gates", stream);
}

// kernels.cu: the conv over the chunk, its history, then the q/k heads' L2 norm
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    if (T <= 0) return;
    PcGdn pc{};
    pc.HV = HV;
    pc.C = C;
    pc.T = T;
    pc.HK = HK;
    pc.eps = eps;

    // 1. the conv (the serial form: same expression per element as the tiled one)
    pc.mode = 1;
    pc.a = addr(history, "gdn_conv");
    pc.b = addr(qkv, "gdn_conv");
    pc.c = addr(conv_w, "gdn_conv");
    pc.d = addr(h, "gdn_conv");
    Grid g1;
    g1.x = uint32_t((C + 127) / 128);
    Grid gt = g1;
    gt.y = uint32_t((T + 63) / 64);   // 64-token tiles
    run(pc, gt, "prefill/gdn_conv", stream);

    // 2. the history after the chunk (the conv above read the old one)
    pc.mode = 2;
    pc.a = addr(history, "gdn_conv");
    pc.b = addr(qkv, "gdn_conv");
    run(pc, g1, "prefill/gdn_conv/hist", stream);

    // 3. the q/k heads' L2 norm, block (head, token)
    pc.mode = 3;
    pc.a = addr(h, "gdn_conv");
    Grid g3;
    g3.x = uint32_t(2 * HK);
    g3.y = uint32_t(T);
    run(pc, g3, "prefill/gdn_conv/l2", stream);
}

// kernels.cu: the recurrence over the chunk, then its output norm (or the state alone)
static void recurrence_impl(float* state, const float* h, const float* gate, const float* beta, const float* z,
                            const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                            int64_t ld16, bool with_out) {
    if (T <= 0) return;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    // the norm's 16-bit output is written as 32-bit words: the row stride must keep a row word-aligned
    if ((ld16 % 2) != 0) {
        std::fprintf(stderr, "gdn_recurrence: ld16 %lld is odd, so y16's rows are not word-aligned\n",
                     (long long) ld16);
        std::exit(1);
    }
    PcGdn pc{};
    pc.HV = HV;
    pc.C = C;
    pc.T = T;
    pc.HK = HK;   // 16 k heads, so 32 q/k heads: the q/k half of h is 2*HK*S wide
    pc.ld16 = ld16;
    pc.eps = eps;

    if (with_out && chunked_on(T)) {   // the chunked scan: T / P into y (free: the serial scan's FP32 output), then the scan
        PcChunk cc{};
        cc.T = int32_t(T);
        cc.HV = HV;
        cc.HK = HK;
        cc.C = C;
        cc.ld16 = int32_t(ld16);
        cc.eps = eps;
        cc.state = addr(state, "gdn_chunk");
        cc.h = addr(h, "gdn_chunk");
        cc.gate = addr(gate, "gdn_chunk");
        cc.beta = addr(beta, "gdn_chunk");
        cc.z = addr(z, "gdn_chunk");
        cc.gamma = addr(gamma, "gdn_chunk");
        cc.tp = addr(y, "gdn_chunk");
        cc.y16 = addr(y16, "gdn_chunk");
        Grid gp;
        gp.x = uint32_t(HK);
        gp.y = uint32_t((T + 15) / 16);
        Error e = dispatch((Stream) stream, module_pipe("gdn_chunk_prep"), &cc, sizeof cc, nullptr, 0, gp, Grid{128, 1, 1});
        if (e == kSuccess) {
            Grid gs;
            gs.x = uint32_t(HV);
            e = dispatch((Stream) stream, module_pipe("gdn_chunk"), &cc, sizeof cc, nullptr, 0, gs, Grid{256, 1, 1});
        }
        if (e != kSuccess) {
            std::fprintf(stderr, "prefill/gdn_chunk: dispatch failed (%d)\n", int(e));
            std::exit(1);
        }
        return;
    }
    // 1. the recurrence: block (head, quarter), 4 row groups x 32 columns
    pc.mode = 4;
    pc.a = addr(state, "gdn_recurrence");
    pc.b = addr(h, "gdn_recurrence");
    pc.c = addr(gate, "gdn_recurrence");
    pc.d = addr(beta, "gdn_recurrence");
    pc.e = addr(y, "gdn_recurrence");
    Grid g4;
    g4.x = uint32_t(HV * 4);   // HV heads, four column quarters each
    run(pc, g4, "prefill/gdn_recurrence", stream);

    // 2. the output norm: block (t, head) over the head's 128 columns
    if (!with_out) return;
    pc.mode = 5;
    pc.a = addr(y, "gdn_recurrence/norm");
    pc.b = addr(z, "gdn_recurrence/norm");
    pc.c = addr(gamma, "gdn_recurrence/norm");
    pc.d = addr(y16, "gdn_recurrence/norm");
    Grid g5;
    g5.x = uint32_t(T);
    g5.y = uint32_t(HV);
    run(pc, g5, "prefill/gdn_recurrence/norm", stream);
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    recurrence_impl(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true);
}

void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    recurrence_impl(state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T, stream, 0, /*with_out=*/false);
}

// STRATA_VK_GDN_FUSE: the conv and the chunked recurrence as HIP's gfx12 fused path (gdn_fused_impl, on by default in its gfx12
// table through STRATA_GDN_CHUNKED=1): gdn_conv16 (conv + SiLU + q/k L2 norm, written as FLOAT16 into the FP32 h buffer), the
// history (pf_gdn mode 2), gdn_chunk_prep16 (T and P from the FLOAT16 h), then gdn_w12 (the scan with its elementwise steps
// in registers, the norm and the z gate fused).  Four launches in place of seven, half the h traffic, and a scan with two
// barriers a chunk where gdn_chunk.comp takes shared memory round trips for every elementwise step.  It runs where the
// chunked scan runs (chunked_on: FLOAT16 matrices, a chunk of 64 tokens or more, STRATA_GDN_CHUNKED not 0) and the
// device's accumulator and B operand orders are one of the two gdn_w12.comp is written for (RDNA4's, RDNA3's).
// 1 on, 0 off (gdn_conv + gdn_recurrence as before); unset: see gdn_fuse_default.  The numerics are the chunked scan's
// (FLOAT16 operands); h itself is rounded to FLOAT16 here, as HIP's is (vk-pgdn bounds both against the serial scan).
int g_gdn_fuse_force = -1;   // vk_prefill_gdn_test: 0 / 1 in place of the variable
namespace {
// 8 (RDNA4) or 16 (RDNA3): the element orders gdn_w12.comp assumes, checked against cm_probe's maps; 0 otherwise
int w12_layout() {
    static PerCardOnce<int> per_card;
    return per_card.get([] {
        using strata::kernels::coopmat_layout;
        if (!device_has_coopmat(false, true) || !coopmat_layout().ok || coopmat_layout().elems != 8) return 0;
        const int b = strata::kernels::coopmat_b_layout();
        if (b != 8 && b != 16) return 0;
        const auto& L = coopmat_layout();
        for (uint32_t l = 0; l < 32; ++l)
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32_t rc = L.rc[l * 8 + i];
                if ((rc & 15u) != (l & 15u) || (rc >> 4) != (b == 8 ? 8u * (l >> 4) + i : 2u * i + (l >> 4))) return 0;
            }
        return b;
    });
}
// On by default for q4_lite, where it was measured faster (2026-12-22, Qwen4-35B-A3B Compact, gdn conv+gates plus
// gdn recurrence of the second 16K prompt): RX 9070 XT 243 -> 143 ms, RX 7900 XTX 234 -> 183 ms.  flash_next shares the
// shaders but was not measured: STRATA_VK_GDN_FUSE=1 there.  No coopmat (RX 6000): w12_layout() is 0, never used.
bool gdn_fuse_default() {
    static const bool on = std::string_view(strata::core::kGeometryName) == "q4_lite";
    return on;
}
bool aligned16(const void* p) {
    uint64_t a = 0;
    return device_address(p, &a) && (a % 16u) == 0;
}
}  // namespace

bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16, bool* out_bf16, int64_t qkv_ld,
                               int64_t z_ld, bool qkv_bf16, bool z_bf16) {
    static const int env_v = [] { const char* e = std::getenv("STRATA_VK_GDN_FUSE"); return e == nullptr || e[0] == '\0' ? -1 : std::atoi(e); }();
    const int env = g_gdn_fuse_force >= 0 ? g_gdn_fuse_force : env_v;
    if (env < 0 ? !gdn_fuse_default() : env == 0) return false;
    if (qkv_bf16 || z_bf16 || T > INT_MAX / C || !chunked_on(T)) return false;
    const int bl = w12_layout();
    if (bl == 0) return false;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    if (qkv_ld <= 0) qkv_ld = C;
    if (z_ld <= 0) z_ld = (int64_t) HV * S;
    if (qkv_ld != C) return false;   // pf_gdn mode 2 (the history) reads rows of C
    if ((ld16 % 8) != 0 || (z_ld % 4) != 0 || !aligned16(hbuf) || !aligned16(y16) || !aligned16(z)) return false;
    if (out_bf16 != nullptr) *out_bf16 = false;
    // 1. conv + SiLU + L2 as FLOAT16 into hbuf
    struct PcConv {
        int32_t T, C, HK, qkv_ld;
        float eps;
        int32_t pad0;
        uint64_t hist, qkv, w, h16;
    } pk{};
    static_assert(sizeof(PcConv) == 56, "gdn_conv16.comp's push block");
    pk.T = int32_t(T);
    pk.C = C;
    pk.HK = HK;
    pk.qkv_ld = int32_t(qkv_ld);
    pk.eps = l2eps;
    pk.hist = addr(history, "gdn_conv16");
    pk.qkv = addr(qkv, "gdn_conv16");
    pk.w = addr(conv_w, "gdn_conv16");
    pk.h16 = addr(hbuf, "gdn_conv16");
    Grid gc;
    gc.x = uint32_t(C / 128);
    gc.y = uint32_t((T + 63) / 64);
    Error e = dispatch((Stream) stream, module_pipe("gdn_conv16"), &pk, sizeof pk, nullptr, 0, gc, Grid{128, 1, 1});
    // 2. the history after the chunk (pf_gdn mode 2; the conv above read the old one)
    if (e == kSuccess) {
        PcGdn ph{};
        ph.mode = 2;
        ph.HV = HV;
        ph.C = C;
        ph.T = T;
        ph.HK = HK;
        ph.a = addr(history, "gdn_conv16/hist");
        ph.b = addr(qkv, "gdn_conv16/hist");
        Grid g1;
        g1.x = uint32_t((C + 127) / 128);
        e = dispatch((Stream) stream, module_pipe("pf_gdn"), &ph, sizeof ph, nullptr, 0, g1, Grid{128, 1, 1});
    }
    // 3. T and P, 4. the scan
    PcChunk cc{};
    cc.T = int32_t(T);
    cc.HV = HV;
    cc.HK = HK;
    cc.C = C;
    cc.ld16 = int32_t(ld16);
    cc.eps = eps;
    cc.pad0 = int32_t(z_ld);   // gdn_w12.comp's zld
    cc.state = addr(state, "gdn_w12");
    cc.h = addr(hbuf, "gdn_w12");
    cc.gate = addr(gate, "gdn_w12");
    cc.beta = addr(beta, "gdn_w12");
    cc.z = addr(z, "gdn_w12");
    cc.gamma = addr(gamma, "gdn_w12");
    cc.tp = addr(y, "gdn_w12");
    cc.y16 = addr(y16, "gdn_w12");
    if (e == kSuccess) {
        Grid gp;
        gp.x = uint32_t(HK);
        gp.y = uint32_t((T + 15) / 16);
        e = dispatch((Stream) stream, module_pipe("gdn_chunk_prep16"), &cc, sizeof cc, nullptr, 0, gp, Grid{128, 1, 1});
    }
    if (e == kSuccess) {
        Grid gs;
        gs.x = uint32_t(HV);
        e = dispatch((Stream) stream, module_pipe(bl == 8 ? "gdn_w12" : "gdn_w12_16"), &cc, sizeof cc, nullptr, 0, gs,
                     Grid{256, 1, 1});
    }
    if (e != kSuccess) {
        std::fprintf(stderr, "prefill/gdn_conv_recurrence_fused: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::prefill
