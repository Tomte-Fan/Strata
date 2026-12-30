// src/engine/experts.cpp - native_expert_grouped on Vulkan: the three launches of the canonical
// default path, transcribed from engine/src/kernels/cuda/iq_kernels.cu:
//
//   launch 1  iq_gu.comp          native_gu_kernel (1942)               gate/up rows, one warp a row
//   launch 2  swiglu_q8_1.comp    swiglu_q8_1_entries_kernel (2857)     SwiGLU + the q8_1 image
//   launch 3  iq_down.comp        native_down_kernel (2211)             down rows, one warp a row
//
// The research layouts of the CUDA file (STRATA_EXP_LAYOUTS' fused / LDS / AMD-layout kernels, the S26/S27/V2K
// streams, STRATA_GU_SWIGLU, STRATA_EXPDEC, the trellis and NVFP4 tails, the OWN-I8 route, the Hadamard-folded
// APR down weights and STRATA_EXPERT_NIBBLE) are not part of this port and are refused by name here, so a pack
// that needs one says so at the call, not with wrong numbers.  Every layout above computes "the same values"
// only within an f32 association choice the parity tests accept; the canonical path is the reference this port
// is gated against.
//
// Alignment with the CUDA host function (same argument checks, same abort messages, same scratch layout):
//   gate = scratch, up = +fa, h = +2fa, hq = +3fa with fa = align256(cap_entries * n_ff * sizeof(float)).
// The canonical path writes h never (only the v1 / APR routes do); hq is the q8_1 image the SwiGLU pass
// writes and the down rows read.  The offsets are kept identical so a scratch buffer sized by
// native_expert_scratch_bytes is used exactly as CUDA uses it.
//
// Two device values the launches used to need on the HOST (a *n_groups read-back and a translated copy of the
// blob table) are read LIVE now: the shaders take n_groups through a GNG binding and the blob table binding IS
// the engine's plan slot.  The plan copy node (copy_i32_from_mapped) refills that slot every window, and the
// Verifier publishes its entries already translated to VkDeviceAddresses (Verifier::fixup_plan_ptrs), so the
// captures carry no host read-back and no stale snapshot - an earlier second-window GPUVM fault was a shader
// looping to a baked ng and dereferencing the zeroed entries past the live count.
#include "strata/kernels/coopmat.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"   // kNativeTypeQ4s
#endif
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/i8_group.hpp"   // the launch record's layout

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

struct FmtC {
    int qk, ipb, step;
};

// Fmt<T> of iq_kernels.cu (804-816) for the types iq_dots_impl.glsl has a dot for.
bool fmt_of(int t, FmtC* f) {
    switch (t) {
        case 18: *f = {256, 8, 2}; return true;   // IQ3_XXS
        case 20: *f = {32, 2, 2}; return true;    // IQ4_NL
        case 21: *f = {256, 8, 2}; return true;   // IQ3_S
        case 22: *f = {256, 8, 2}; return true;   // IQ2_S
        case 23: *f = {256, 8, 4}; return true;   // IQ4_XS
        case 42: *f = {64, 2, 1}; return true;    // Q2_0 (iq_kernels.cu:816)
        // the K-quant and legacy formats of Unsloth's UD packs (iq_kernels.cu Fmt<12>, <13>, <8>, <7>: qk, QI/VDR, VDR)
        case 12: *f = {256, 16, 2}; return true;  // Q4_K
        case 13: *f = {256, 16, 2}; return true;  // Q5_K
        case 10: *f = {256, 8, 1}; return true;   // Q2_K (Fmt<10>; ISTA-DASLab's K-quant GGUFs)
        case 11: *f = {256, 8, 1}; return true;   // Q3_K (Fmt<11>)
        case 16: *f = {256, 8, 2}; return true;   // IQ2_XXS (Fmt<16>; ISTA-DASLab's GSQ-RCO IQ GGUFs)
        case 17: *f = {256, 8, 2}; return true;   // IQ2_XS (Fmt<17>)
        case 19: *f = {256, 8, 1}; return true;   // IQ1_S (Fmt<19>)
        case 29: *f = {256, 8, 1}; return true;   // IQ1_M (Fmt<29>)
        case 14: *f = {256, 32, 1}; return true;  // Q6_K (Fmt<14>: QI6_K / VDR_Q6_K, VDR_Q6_K; the down rows of Qwen4's UD-Q4_K_XL)
        case 8: *f = {32, 4, 2}; return true;     // Q8_0
        case 7: *f = {32, 2, 2}; return true;     // Q5_1
        default: return false;
    }
}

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
            std::fprintf(stderr, "vulkan experts: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan experts: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

void launched(const char* what, Error e) {
    if (e != kSuccess) {
        std::fprintf(stderr, "vulkan %s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

void need(bool ok, const char* what, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s: %s\n", what, why);
        std::exit(1);
    }
}

uint64_t addr_of(const void* p, const char* what) {
    uint64_t a = 0;
    need(device_address(p, &a), what, "the buffer is not a live device allocation with a device address");
    need(a % 4 == 0, what, "the buffer address is not 4-byte aligned (buffer_reference_align)");
    return a;
}

// The push blocks, word for word the shaders' `layout(push_constant)` structs.
struct PcGu {
    int32_t fmt, nb, ipb, step, xbir, n_ff, ng, gu_rows;
    uint32_t gu_row, up_off;
    uint64_t x_addr, gate_addr, up_addr;
};
static_assert(sizeof(PcGu) == 64, "iq_gu.comp's push block");
struct PcDown {
    int32_t fmt, nb, ipb, step, hbir, n_embd, ng, d_rows;
    uint32_t d_row, down_off;
    uint64_t h_addr, out_addr;
};
static_assert(sizeof(PcDown) == 56, "iq_down.comp's push block");
struct PcSwiglu {
    int32_t n_ff, ng, pad0, pad1;
    uint64_t gate_addr, up_addr, hq_addr;
};
static_assert(sizeof(PcSwiglu) == 40, "swiglu_q8_1.comp's push block");

struct PcMmq {
    int32_t fmt, nsb, rows, n_ff;
    uint32_t row_bytes, up_off;
    int32_t mode, xbir, n_embd, pad0;
    uint64_t x_addr, o1_addr, o2_addr;
};
static_assert(sizeof(PcMmq) == 64, "iq_mmq.comp's push block");

// iq_mmq.comp's formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q5_1) on both projections, whole 256-value blocks where the format has
// them, no Hadamard / nibble / NVFP4 layout.  STRATA_VK_MMQ=0: the prompt's groups stay on the grouped kernels.
bool mmq_fmt(int t, int64_t k) {
    if (t == 20) return k % 32 == 0;
    if (t == 42) return k % 64 == 0;
    if (t == 18 || t == 21 || t == 22 || t == 23 || t == 12 || t == 13 || t == 14 || t == 10 || t == 11 || t == 16 || t == 17 ||
        t == 19 || t == 29)
        return k % 256 == 0;
    if (t == 8 || t == 7) return k % 32 == 0;
    return false;
}
bool mmq_takes(const NativeExpertLayout& L) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_MMQ"); return !(e && e[0] == '0'); }();
    return on && mmq_fmt(L.gu_type, L.n_embd) && mmq_fmt(L.d_type, L.n_ff) && !L.gu_nib && L.tail_off == 0 &&
           L.had_block == 0;
}

// iq_mmq_big: on RDNA2 (gfx103x) where an expert has 16 entries or more.  Qwen4-35B-A3B UD-Q4_K_XL, RX 6900 XT, prompt ms by
// the smallest expert size that takes it (1 / 16 / 32 / 64, two runs): 64 tokens 312-318 / 309-312 / 309-310 / 311-313;
// 128 408-410 / 411-416 / 424-428 / 428; 256 497-498 / 498-499 / 512-515 / 541; 512 667-668 / 663-668 / 666-673 / 693-695.
// STRATA_VK_MMQ_BIG=0 never, =1 always (on a card without the int8 matrices).
static bool mmq_big_on(int64_t most) {
    static const int sw = [] { const char* e = std::getenv("STRATA_VK_MMQ_BIG"); return e && *e ? std::atoi(e) : -1; }();
    const bool rdna2 = std::string_view(strata::gpu::vulkan::gfx_here()).substr(0, 6) == "gfx103";
    if (sw == 0) return false;
    if (sw == 1) return true;
    return rdna2 && most >= 16;
}

// iq_mmq_cm.comp (iq_mmq's tiles on cooperative matrices, int8 x int8 -> int32): where the device has the int8
// 16x16x16 subgroup matrices and cm_probe measured the accumulator's element map (coopmat_layout().ok).  Everywhere
// else (RDNA2, STRATA_VK_COOPMAT=0) iq_mmq.  STRATA_VK_MMQ_CM=0 keeps iq_mmq where the matrices are; read at each call
// (a test switches it).  A pipeline the driver refuses is reported once and iq_mmq taken for the rest of the process.
Pipeline mmq_cm_pipe() {
    const char* e = std::getenv("STRATA_VK_MMQ_CM");
    if (e && e[0] == '0') return nullptr;
    static PerCard<bool> refused_;
    static PerCard<Pipeline> pipe_;
    bool& refused = refused_.here();
    Pipeline& pipe = pipe_.here();
    if (refused) return nullptr;
    if (pipe) return pipe;
    if (!device_has_coopmat(true, false) || !coopmat_layout().ok || coopmat_layout().elems != 8) return nullptr;   // the kernel's 8 a lane
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "iq_mmq_cm") != 0) continue;
        std::string err;
        pipe = pipeline_module(i, err);
        if (!pipe) std::fprintf(stderr, "vulkan experts: iq_mmq_cm: %s; the prompt's expert tiles stay on iq_mmq\n", err.c_str());
        break;
    }
    refused = pipe == nullptr;
    return pipe;
}

// iq_mmq_h11.comp: the IQ3_S gate/up products in FLOAT16 on the matrix cores with 128-entry tiles and the codebook as
// FLOAT16 in shared memory (HIP's native_h11p_kernel design): the int8 tiles are bound by their decode.  Measured on the
// 16,000-token prompt: +11% on an RX 7900 XTX, +12% on an RX 9070 XT; +1-2% at 4,000.  Gate/up in any h11_fmt but IQ4_NL, Q2_0
// and Q5_1, with n_ff a multiple of 128.  Where iq_mmq_cm runs and the device has float16 matrices; STRATA_VK_MMQ_H11=0 keeps
// the int8 tiles.  Read at each call.
// `down`: the down products in any h11_fmt, n_embd a multiple of 128 (H staged scaled per entry: the down products' input can
// exceed FLOAT16's range, see the shader); STRATA_VK_MMQ_H11_DOWN=0 keeps them on the int8 tiles.
bool grid_fmt(int t) {   // the formats whose dots read a codebook (iq_stage_grid stages it)
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 29;
}
bool h11_fmt(int t) {   // iq_mmq_h11.comp's weight decodes (the same set for gate/up and down)
    switch (t) {
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29:   // IQ1_S .. IQ4_XS
        case 42: case 10: case 11: case 12: case 13: case 14: case 7: case 8: return true; // Q2_0, Q2_K .. Q6_K, Q5_1, Q8_0
        default: return false;
    }
}
Pipeline mmq_h11_pipe(const NativeExpertLayout& L, bool down = false) {
    if (down) {
        if (!h11_fmt(L.d_type) || (L.n_embd % 128) != 0 || ((L.n_ff / 32) % 2) != 0) return nullptr;
        const char* d = std::getenv("STRATA_VK_MMQ_H11_DOWN");
        if (d && d[0] == '0') return nullptr;
    } else if (L.gu_type == 20 || L.gu_type == 42 || L.gu_type == 7 || !h11_fmt(L.gu_type) || (L.n_ff % 128) != 0 ||
               ((L.n_embd / 32) % 2) != 0) {
        return nullptr;   // IQ4_NL, Q2_0 and Q5_1 gate/up: no file has them (not measured)
    }
    const char* e = std::getenv("STRATA_VK_MMQ_H11");
    if (e && e[0] == '0') return nullptr;
    static PerCard<bool> refused_;
    static PerCard<Pipeline> pipe_;
    bool& refused = refused_.here();
    Pipeline& pipe = pipe_.here();
    if (refused) return nullptr;
    if (pipe) return pipe;
    if (!device_has_coopmat(false, true)) return nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "iq_mmq_h11") != 0) continue;
        std::string err;
        pipe = pipeline_module(i, err);
        if (!pipe) std::fprintf(stderr, "vulkan experts: iq_mmq_h11: %s; the gate/up products stay on the int8 tiles\n", err.c_str());
        break;
    }
    refused = pipe == nullptr;
    return pipe;
}

// The blob table binding is the engine's plan slot itself: Verifier::fixup_plan_ptrs translates the entries the
// router writes to VkDeviceAddresses before flag A rises, and the window's copy node refills the slot fresh each
// window.  A test harness that builds its own table writes addresses too (vk_grouped_test.cpp).

}  // namespace

// iq_kernels.cu:5501, answered for the formats this backend has a dot for.  A type with no kernel here is
// refused here (the load loop asks this before it builds an expert layout) instead of failing mid-run.
bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
#if defined(STRATA_HAVE_Q4S)
    // Qwen4 .strata (Q4S) experts: src/engine/q4s.cpp (iq_kernels.cu's answer, with n_ff a whole number of 256-weight down superblocks)
    if (gu_type == strata::core::kNativeTypeQ4s && d_type == strata::core::kNativeTypeQ4s)
        return n_embd > 0 && n_ff > 0 && n_embd % 256 == 0 && n_ff % 256 == 0;
#endif
    FmtC fg{}, fd{};
    if (!fmt_of(gu_type, &fg) || !fmt_of(d_type, &fd)) return false;
    const size_t gb = iq_row_bytes(gu_type, n_embd), db = iq_row_bytes(d_type, n_ff);
    // a type without row bytes would make every row (and the up/down offsets) 0: refused, not run wrong
    return gb > 0 && db > 0 && n_embd % fg.qk == 0 && n_ff % fd.qk == 0 && n_embd % 256 == 0 &&
           (n_ff * n_embd) % 256 == 0 && n_ff % 32 == 0;
}

// iq_rows_impl.glsl's lane shapes (the CUDA default's row_dot_80_sub16 / row_dot_40_sub8 / row_dot_20_sub16, bitwise the
// full-warp sum): a gate/up row of exactly 80 calls takes 16 lanes (16 rows a block), a down row of exactly 40 calls 8
// lanes (32 rows a block) and one of 20 calls (Q2_0 at n_ff 640) 16 lanes.  STRATA_VK_EXP_SUB=0 keeps one warp a row.
static bool exp_sub_on() { static const bool v = [] { const char* e = std::getenv("STRATA_VK_EXP_SUB"); return !(e && e[0] == '0'); }(); return v; }
// Qwen4-35B-A3B's rows (2048 x 512): gate/up 64 or 128 calls on 16 lanes, down 16 or 32 calls on 8 lanes and 64 on 16
// (iq_rows_impl.glsl's IQ_SUB_ROW: the 32-lane sums' bits); STRATA_VK_EXP_SUB_Q4=0 keeps them one warp a row.
static bool exp_sub_q4_on() { static const bool v = [] { const char* e = std::getenv("STRATA_VK_EXP_SUB_Q4"); return !(e && e[0] == '0'); }(); return v; }
static int sub_rows_gu(const NativeExpertLayout& L, const FmtC& gu) {
    const int64_t calls = (L.n_embd / gu.qk) * gu.ipb;
    if (!exp_sub_on()) return 8;
    if (calls == 80) return 16;
    return exp_sub_q4_on() && (calls == 64 || calls == 128) ? 16 : 8;
}
static int sub_rows_dn(const NativeExpertLayout& L, const FmtC& dn) {
    const int64_t calls = (L.n_ff / dn.qk) * dn.ipb;   // 40: 8 lanes a row (32 rows a block); 20: 16 lanes (16 rows)
    if (!exp_sub_on()) return 8;
    if (calls == 40) return 32;
    if (calls == 20) return 16;
    if (!exp_sub_q4_on()) return 8;
    return calls == 16 || calls == 32 ? 32 : calls == 64 ? 16 : 8;
}

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (L.n_ff % 32 != 0) {
        std::fprintf(stderr, "native_expert_grouped: n_ff %lld\n", (long long) L.n_ff);
        std::exit(1);
    }
    if (L.gu_nib) {
        std::fprintf(stderr, "native_expert_grouped: 4-bit gate/up slots are not built into this engine\n");
        std::exit(1);
    }
    if (L.tail_off) {
        std::fprintf(stderr, "native_expert_grouped: NVFP4 global scales (type 40) are not built into this engine\n");
        std::exit(1);
    }
    if (L.had_block > 0) {
        std::fprintf(stderr, "native_expert_grouped: Hadamard-folded (APR) down rows are not built into this engine\n");
        std::exit(1);
    }
    FmtC gu{}, dn{};
    if (!fmt_of(L.gu_type, &gu)) {
        std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type);
        std::exit(1);
    }
    if (!fmt_of(L.d_type, &dn)) {
        std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type);
        std::exit(1);
    }
    // every row address inside a blob is a 32-bit byte offset (iq_dots_impl.glsl), and the swiglu range is an
    // int; both are far larger than any expert blob or window, but say so instead of truncating.
    need(L.bytes <= 0xFFFFFFFFull, "native_expert_grouped", "the expert blob exceeds the 32-bit row addressing");
    const long long nh = (long long) cap_entries * L.n_ff;
    need(nh <= (long long) INT_MAX, "native_expert_grouped", "cap_entries * n_ff exceeds the int swiglu range");

    // the scratch split, byte for byte native_expert_grouped's
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    const uint64_t base = addr_of(scratch, "native_expert_grouped");
    const uint64_t gate_a = base, up_a = base + fa, h_a = base + 2 * fa, hq_a = base + 3 * fa;
    const uint64_t x_a = addr_of(x_q8_1, "native_expert_grouped");
    const uint64_t out_a = addr_of(out, "native_expert_grouped");

    // the CUDA rule for the y dimension of all three grids (a strided verify window passes grid_groups)
    const int gy = (grid_groups <= 0 || grid_groups > cap_groups) ? int(cap_groups) : int(grid_groups);
    // The gate/up and down grids take min(live groups, gy) rows by an indirect dispatch (exp_args.comp writes the
    // arguments from the live count): a row past the count only launched and exited, and on RADV those empty rows
    // cost more than the weights of a small call (6900 XT, one group of one entry: 51.4 us at 48 rows, 25.6 at one).
    // Every live group still has its row, so every output is the same.  STRATA_VK_EXP_INDIRECT=0 launches gy rows.
    static const bool indirect_on = [] { const char* e = std::getenv("STRATA_VK_EXP_INDIRECT"); return !(e && e[0] == '0'); }();
    const uint8_t* args = static_cast<const uint8_t*>(scratch) + 3 * fa +
                          (((size_t) cap_entries * (size_t) (L.n_ff / 32) * 36 + 255) & ~(size_t) 255);
    // EXPDEC's gate/up (iq_gu_ed: the codebook and each chunk's activations in shared memory, several 16-row passes a
    // workgroup) for IQ3_XXS / IQ3_S / IQ2_S rows of 80 calls; rows a workgroup by expdec_rows_per_block's rule (doubled
    // from 16 while the blocks of cap group rows stay >= 800).  Opt-in (STRATA_VK_EXPDEC=1): on the 7900 XTX it measured
    // no faster for groups of one entry and slower for more (vk-bench-experts, 24 x 1: 97.2 vs 98.9 us; 10 x 2: 65.7 vs
    // 58.1; 16 x 8: 572 vs 479), and a one-group call 26-29 us against 15-17 for the plain kernel.
    static const bool ed_on = [] { const char* e = std::getenv("STRATA_VK_EXPDEC"); return e && e[0] == '1'; }();
    const bool ed = ed_on && (L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22) && L.n_embd == 2560 &&
                    sub_rows_gu(L, gu) == 16;
    int ed_rb = 16;
    if (ed) {
        const int nrow = int(2 * L.n_ff);
        while (ed_rb * 2 <= nrow && (int64_t) ((nrow + 2 * ed_rb - 1) / (2 * ed_rb)) * (int64_t) gy >= 800) ed_rb *= 2;
    }
    // STRATA_VK_GU_RB (measurement): rows a workgroup for the plain 16-lane gate/up rows (a multiple of 16)
    static const int gu_rb = [] { const char* e = std::getenv("STRATA_VK_GU_RB"); return e ? std::atoi(e) : 0; }();
    int gu_plain = sub_rows_gu(L, gu);
    if (gu_plain == 16 && gu_rb >= 16 && gu_rb % 16 == 0) gu_plain = gu_rb;
    const int gu_rows_n = ed ? ed_rb : gu_plain, dn_rows_n = sub_rows_dn(L, dn);
    const uint32_t gx_gu = uint32_t((2 * L.n_ff + gu_rows_n - 1) / gu_rows_n), gx_dn = uint32_t((L.n_embd + dn_rows_n - 1) / dn_rows_n);
    if (indirect_on) {
        struct PcArgs { uint32_t gx_gu, gx_dn, rows, pad; uint64_t args; };
        static_assert(sizeof(PcArgs) == 24, "exp_args.comp's push block");
        const PcArgs pa{gx_gu, gx_dn, uint32_t(gy), 0u, addr_of(args, "native_expert_grouped")};
        const void* binds[1] = {n_groups};
        launched("native_expert_grouped/args",
                 dispatch((Stream) stream, module_pipe("exp_args"), &pa, sizeof pa, binds, 1, Grid{1, 1, 1}, Grid{1, 1, 1}));
    }

    // STRATA_VK_BENCH_PHASE (vk-bench-experts only, as the CUDA side's native_expert_set_mode phase): 3 gate/up only, 1
    // gate/up and SwiGLU, 2 down only.  A measurement switch: any other value runs all three.
    static const int phase = [] { const char* e = std::getenv("STRATA_VK_BENCH_PHASE"); return e ? std::atoi(e) : 0; }();
    // ---- 1. gate/up (native_gu_kernel; the lane shapes are sub_rows_gu's) -----------------------------------
    if (phase != 2) {
        const int rows = gu_rows_n;
        const PcGu pc{L.gu_type, int(L.n_embd / gu.qk), gu.ipb, gu.step, int(L.n_embd / 32 * 36), int(L.n_ff), 0,
                      rows, uint32_t(L.gu_row), uint32_t(L.up_off), x_a, gate_a, up_a};
        const void* binds[4] = {grp_ptr, grp_start, ent_tok, n_groups};
        Grid g;
        g.x = gx_gu;
        g.y = uint32_t(gy);
        // IQ3_S gate/up (iq_gu_gs): the codebook and the byte masks of every sign byte in shared memory, as HIP's
        // stage_iq_grid + Split<21>::load<true>: a sign is (g ^ m) + (m & 0x01010101) instead of a dozen ALU ops, and
        // the codebook word an LDS read instead of a vector load (the same integers, so the same bits).
        // vk-bench-experts, 16 groups x 1 entry / 16 x 64: RX 9070 XT 107 -> 82 / 1316 -> 1039 us (HIP 87 / 1001),
        // RX 7900 XTX 74 -> 62 / 1066 -> 848, RX 6900 XT 105 -> 97 / 1401 -> 1128 (2026-12-07).  STRATA_VK_GU_GS=0: the
        // plain kernel; =1 stages every codebook format.  Not the default for the others: IQ2_XXS at Qwen4's 2048 x 512,
        // 16 groups x 1 entry, is 58.9 -> 46.3 us on an RX 9070 XT (36.2 -> 37.1 on an RX 7900 XTX), but the decode's
        // launches (8 groups x 1 entry) are latency-bound and the Qwen4 IQ2_S file's decode did not move (76.7 / 76.8
        // tok/s); IQ3_XXS, IQ2_S, IQ2_XS, IQ1_S and IQ1_M measured no faster on either card (2026-12-16).
        static const int gs = [] { const char* e = std::getenv("STRATA_VK_GU_GS"); return e ? std::atoi(e) : -1; }();
        const bool gs_on = gs != 0 && (L.gu_type == 21 || (gs == 1 && grid_fmt(L.gu_type)));
        const char* gu_mod = ed ? "iq_gu_ed" : gs_on ? "iq_gu_gs" : "iq_gu";
        launched("native_expert_grouped/gu",
                 indirect_on ? dispatch_indirect((Stream) stream, module_pipe(gu_mod), &pc, sizeof pc, binds, 4, args, Grid{256, 1, 1})
                             : dispatch((Stream) stream, module_pipe(gu_mod), &pc, sizeof pc, binds, 4, g, Grid{256, 1, 1}));
    }

    // ---- 2. SwiGLU + q8_1 (swiglu_q8_1_entries_kernel: 256-thread blocks over the group range) -------------
    if (phase != 2 && phase != 3) {
        const PcSwiglu pc{int(L.n_ff), 0, 0, 0, gate_a, up_a, hq_a};
        const void* binds[2] = {grp_start, n_groups};
        Grid g;
        g.x = uint32_t(((unsigned long long) nh + 255) / 256);
        launched("native_expert_grouped/swiglu",
                 dispatch((Stream) stream, module_pipe("swiglu_q8_1"), &pc, sizeof pc, binds, 2, g, Grid{256, 1, 1}));
    }

    // ---- 3. down (native_down_kernel: 8 rows a block, one warp each) --------------------------------------
    if (phase != 1 && phase != 3) {
        const int rows = dn_rows_n;
        const PcDown pc{L.d_type, int(L.n_ff / dn.qk), dn.ipb, dn.step, int(L.n_ff / 32 * 36), int(L.n_embd), 0,
                        rows, uint32_t(L.d_row), uint32_t(L.down_off), hq_a, out_a};
        const void* binds[4] = {grp_ptr, grp_start, ent_dst, n_groups};
        Grid g;
        g.x = gx_dn;
        g.y = uint32_t(gy);
        static const bool spec = [] { const char* e = std::getenv("STRATA_VK_EXP_SPEC"); return e && e[0] == '1'; }();
        // iq_down_gs (STRATA_VK_DOWN_GS=1): the down format's codebook in shared memory, as iq_gu_gs.  Off by default:
        // 2048 x 512, 16 groups x 1 entry on an RX 9070 XT, IQ2_S 74.3 -> 55.3 us and IQ3_S 51.1 -> 46.8 (RX 7900 XTX 44.5
        // -> 46.4, 36.2 -> 36.4; the other codebook formats no faster), but in the Qwen4 IQ2_S file's decode the expert
        // kernels' GPU time moved 3% and the decode rate not at all (2026-12-16).
        static const bool dgs = [] { const char* e = std::getenv("STRATA_VK_DOWN_GS"); return e && e[0] == '1'; }();
        const bool dgs_on = dgs && grid_fmt(L.d_type);
        const char* dn_mod = spec && L.d_type == 42 ? "iq_down_f42" : dgs_on ? "iq_down_gs" : "iq_down";
        launched("native_expert_grouped/down",
                 indirect_on ? dispatch_indirect((Stream) stream, module_pipe(dn_mod), &pc, sizeof pc, binds, 4, args + 12, Grid{256, 1, 1})
                             : dispatch((Stream) stream, module_pipe(dn_mod), &pc, sizeof pc, binds, 4, g, Grid{256, 1, 1}));
    }
    (void) h_a;   // h stays in the scratch split (the CUDA path writes it only for the v1 / APR routes)
}

// ---- OWN-I8 on this backend: the prompt's expert groups on the grouped kernels -----------------------------
// The prompt path (prefill.cpp, OWN-I8) hands a layer's expert groups to native_expert_i8 when the policy says yes
// (iq_policy.cpp), and to native_expert_grouped on its few-rows route.  This backend has no int8 tile kernels, so
// both run on the grouped kernels above, with the q8_1 image quantize_q8_1_rows makes (FP16 scales, the grouped
// kernels' input) for the int8 kernels' activations too: the two routes then give the same numbers, the few-rows
// route's.  Without this the prompt's experts were dequantized to FP16 and multiplied by pf_gemm, an expert at a
// time (RX 6900 XT, 18 tokens: 4.2 s of a 5.4 s prefill).
void native_expert_i8_quantize(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    quantize_q8_1_rows(x, n_rows, n_cols, y, stream);
}

// put_record's note of the most entries an expert of the record has, by the record's device address
// and its entry tiles of 64 (iq_mmq_big's grid: the list of (expert, entry tile) pairs)
std::map<const void*, int32_t>& rec_tiles64() {
    static std::map<const void*, int32_t> m;
    return m;
}
std::map<const void*, int32_t>& rec_most_entries() {
    static std::map<const void*, int32_t> m;
    return m;
}

// The launch record (<= kI8PutRecordMax bytes, usually a stack buffer): a stream-ordered copy, which the runtime
// stages at once (the host bytes are read before this returns).  An i8_group.hpp record starts with its groups' blob
// pointers, which the grouped shaders dereference as device addresses: they are translated here, as the verify
// window's plan pointers are (Verifier::fixup_plan_ptrs).  A pointer that is no device allocation is refused.
bool native_expert_i8_put_record(void* dst, const void* src, size_t bytes, void* stream) {
    if (dst == nullptr || src == nullptr || bytes > kI8PutRecordMax || bytes % 4 != 0) return false;
    unsigned char rec[kI8PutRecordMax];
    std::memcpy(rec, src, bytes);
    if (bytes == prefill::i8grp::kRecBytes) {
        for (size_t o = 0; o < prefill::i8grp::kRecStart; o += 8) {
            uint64_t p = 0;
            std::memcpy(&p, rec + o, 8);
            if (p == 0) continue;
            uint64_t a = 0;
            if (!device_address(reinterpret_cast<const void*>(static_cast<uintptr_t>(p)), &a)) {
                std::fprintf(stderr, "native_expert_i8_put_record: blob pointer %p is not a device allocation\n",
                             reinterpret_cast<const void*>(static_cast<uintptr_t>(p)));
                return false;
            }
            std::memcpy(rec + o, &a, 8);
        }
    }
    if (bytes == prefill::i8grp::kRecBytes) {   // the most entries one expert has: iq_mmq's grid (native_expert_i8)
        int32_t ng = 0;
        std::memcpy(&ng, rec + prefill::i8grp::kRecN, 4);
        int32_t most = 0, tiles64 = 0;
        for (int32_t i = 0; i < ng && i < (int32_t) prefill::i8grp::kGroupMax; ++i) {
            int32_t a = 0, b = 0;
            std::memcpy(&a, rec + prefill::i8grp::kRecStart + 4 * (size_t) i, 4);
            std::memcpy(&b, rec + prefill::i8grp::kRecStart + 4 * (size_t) (i + 1), 4);
            most = std::max(most, b - a);
            tiles64 += (b - a + 63) / 64;
        }
        rec_most_entries()[dst] = most;
        rec_tiles64()[dst] = tiles64;
    }
    return gpu::memcpy_async(dst, rec, bytes, gpu::kHostToDevice, (Stream) stream) == kSuccess;
}

// native_expert_grouped with a scratch of its own: the caller's is native_expert_i8_scratch_bytes (H as q8_1 only),
// smaller than the grouped kernels' gate / up / H split.  One per stream, grown as needed (a free is deferred by the
// runtime until the queue is quiet, so a launch still in flight keeps the old one).
void native_expert_i8(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                      int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream) {
    (void) scratch;
    if (cap_groups <= 0 || cap_entries <= 0) return;
    struct Scr { void* p = nullptr; size_t bytes = 0; };
    static PerCard<std::map<void*, Scr>> per_stream_;
    auto& per_stream = per_stream_.here();
    Scr& sc = per_stream[stream];
    const size_t need = native_expert_scratch_bytes(cap_entries, L.n_ff);
    if (need > sc.bytes) {
        if (sc.p != nullptr) gpu::free_device(sc.p);
        sc.p = nullptr;
        sc.bytes = 0;
        if (gpu::malloc_device_raw(&sc.p, need) != kSuccess) {
            std::fprintf(stderr, "native_expert_i8: no device memory for %zu bytes of expert scratch\n", need);
            std::exit(1);
        }
        sc.bytes = need;
    }
    if (!mmq_takes(L)) {
        native_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, sc.p,
                              out, stream, 0);
        return;
    }
    // iq_mmq.comp (or iq_mmq_cm.comp): gate/up as int8 tiles, the grouped path's SwiGLU + q8_1, down as int8 tiles
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    const uint64_t base = addr_of(sc.p, "native_expert_i8");
    const uint64_t gate_a = base, up_a = base + fa, hq_a = base + 3 * fa;
    const uint64_t x_a = addr_of(x_q8_1, "native_expert_i8"), out_a = addr_of(out, "native_expert_i8");
    int64_t most = cap_entries;   // an expert's entries at most: the record's own count when put_record saw it
    {
        auto it = rec_most_entries().find((const void*) grp_ptr);
        if (it != rec_most_entries().end() && it->second > 0 && it->second < most) most = it->second;
    }
    // the module and its tile: iq_mmq_cm 128 rows x 64 entries (binding 5: the accumulator's element map), iq_mmq 64 x 32
    const Pipeline cm = mmq_cm_pipe();
    const bool big = !cm && cap_groups <= 256 && mmq_big_on(most);   // iq_mmq_big: 64 rows x 64 entries, 128 threads
    // iq_mmq_big's grid y: the (expert, entry tile) pairs - the record's count, else at most cap_entries / 64 + cap_groups
    int64_t tiles64 = cap_entries / 64 + cap_groups;
    {
        auto it = rec_tiles64().find((const void*) grp_ptr);
        if (it != rec_tiles64().end() && it->second > 0 && it->second < tiles64) tiles64 = it->second;
    }
    const Pipeline mp = cm ? cm : module_pipe(big ? "iq_mmq_big" : "iq_mmq");
    const uint32_t lsz = big ? 128u : 256u;
    const int64_t tr = cm ? 128 : 64, te = cm || big ? 64 : 32;
    const uint32_t nb = cm ? 5u : 4u;
    const void* cmap = cm ? coopmat_layout().dev : nullptr;
    const uint32_t ytiles = uint32_t((most + te - 1) / te);
    {
        const PcMmq pc{L.gu_type, int(L.n_embd / 32), int(2 * L.n_ff), int(L.n_ff), uint32_t(L.gu_row),
                       uint32_t(L.up_off), 0, int(L.n_embd / 32 * 36), int(L.n_embd), 0, x_a, gate_a, up_a};
        const void* binds[5] = {grp_ptr, grp_start, ent_tok, n_groups, cmap};
        Grid g;
        g.x = uint32_t((2 * L.n_ff + tr - 1) / tr);
        g.y = big ? uint32_t(tiles64) : ytiles;
        g.z = big ? 1u : uint32_t(cap_groups);
        if (Pipeline h = cm ? mmq_h11_pipe(L) : nullptr) {   // 128 rows x 128 entries in FLOAT16 (STRATA_VK_MMQ_CM=0 turns it off too)
            g.x = uint32_t(2 * L.n_ff / 128);
            g.y = uint32_t((most + 127) / 128);
            launched("native_expert_i8/gu", dispatch((Stream) stream, h, &pc, sizeof pc, binds, 4, g, Grid{256, 1, 1}));
        } else {
            launched("native_expert_i8/gu", dispatch((Stream) stream, mp, &pc, sizeof pc, binds, nb, g, Grid{lsz, 1, 1}));
        }
    }
    {
        const PcSwiglu pc{int(L.n_ff), 0, 0, 0, gate_a, up_a, hq_a};
        const void* binds[2] = {grp_start, n_groups};
        Grid g;
        g.x = uint32_t(((unsigned long long) cap_entries * (unsigned long long) L.n_ff + 255) / 256);
        launched("native_expert_i8/swiglu",
                 dispatch((Stream) stream, module_pipe("swiglu_q8_1"), &pc, sizeof pc, binds, 2, g, Grid{256, 1, 1}));
    }
    {
        const PcMmq pc{L.d_type, int(L.n_ff / 32), int(L.n_embd), 0, uint32_t(L.d_row), uint32_t(L.down_off), 1,
                       int(L.n_ff / 32 * 36), int(L.n_embd), 0, hq_a, out_a, 0};
        const void* binds[5] = {grp_ptr, grp_start, ent_dst, n_groups, cmap};
        Grid g;
        g.x = uint32_t((L.n_embd + tr - 1) / tr);
        g.y = big ? uint32_t(tiles64) : ytiles;
        g.z = big ? 1u : uint32_t(cap_groups);
        if (Pipeline h = cm ? mmq_h11_pipe(L, true) : nullptr) {   // 128 rows x 128 entries in FLOAT16
            g.x = uint32_t(L.n_embd / 128);
            g.y = uint32_t((most + 127) / 128);
            launched("native_expert_i8/down", dispatch((Stream) stream, h, &pc, sizeof pc, binds, 4, g, Grid{256, 1, 1}));
        } else {
            launched("native_expert_i8/down", dispatch((Stream) stream, mp, &pc, sizeof pc, binds, nb, g, Grid{lsz, 1, 1}));
        }
    }
}

}  // namespace strata::kernels
