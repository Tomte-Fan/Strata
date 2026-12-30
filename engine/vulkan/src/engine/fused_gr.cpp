// src/engine/fused_gr.cpp - the fused hyper-connection read on Vulkan (the native decode chain):
// kernels::fused_gr_read over shaders/fused_gr_read.comp - gr_down_kernel + gr_up_kernel, the "plain" variant
// `fused_gr_variant()` names when no split/staged form was chosen.
//
// The unfused chain ported and tested earlier (gr_read + gr_write) computes the same arithmetic with the native MMVF's
// summation order; this pair folds the previous half's write into the read and is the form the verify window
// reproduces, so `layer_verify_compatible()` requires it (`g_fused_gr`).
//
// fused_gr_read_multi runs the one-weight-read form (fused_gr.cu's gr_norm_multi / gr_down_multi / gr_up_multi: the shader's
// modes 2..4) for a window's evenly spaced tokens; the HIP persist form and the Q8_0 staging pair stay named aborts.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"   // gpu_stamp
#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;   // 2560
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;      // 4
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;   // 320
constexpr int DOWN_BLOCKS = LR / 8;                               // 40: 8 rows a block
constexpr int UP_BLOCKS = N / 32;                                 // 80: 32 columns a block

Pipeline named_pipe(const char* name) {
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan fused gr: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan fused gr: shader '%s' is not in the embedded set\n", name);
    std::exit(1);
}
Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "fused_gr_read") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan fused gr: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan fused gr: shader 'fused_gr_read' is not in the embedded set\n");
        std::exit(1);
    }
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) refuse(what, "a pointer is not a 4-byte aligned device allocation");
    return a;
}

struct PcFgr {
    int32_t mode;
    int32_t apply;
    float eps;
    uint32_t sR;   // token strides in floats (fused_gr_read_multi's one launch; 0 for a single read)
    uint64_t R, R_out, bo_prev, inj_prev, w_norm, w_down, w_up, w_inject;
    uint64_t lo, rs, inject_out, mixed;
    uint32_t sN, sHC, sLR, pad1;
};
static_assert(sizeof(PcFgr) == 128, "fused_gr_read.comp's push block");
static_assert(HC == 4 && N % 256 == 0 && LR % 8 == 0, "fused_gr_read.comp: 4 streams, whole 256-thread blocks over N, 8 rows a down block");

}  // namespace

// fused_gr.cu:3091 - the two kernels, the CUDA's voice.  n_tok tokens in one launch per mode when `st` gives
// their strides (fused_gr_read_multi); `last` is the last token's arguments, whose extents are checked too.
void read_launch(const FusedGrArgs& a, void* stream, int n_tok, const uint32_t* st, const FusedGrArgs* last,
                 unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0, float* xn = nullptr) {
    const char* what = "fused_gr_read";
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::string why = "invalid arguments:";
        if (!a.R) why += " R";
        if (!a.w_norm) why += " w_norm";
        if (!a.w_down) why += " w_down";
        if (!a.w_up) why += " w_up";
        if (!a.lo) why += " lo";
        if (!a.rs) why += " rs";
        if (!a.mixed) why += " mixed";
        if (a.w_inject && !a.inject_out) why += " inject_out";
        if (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) why += " apply's bo_prev/inj_prev/R_out";
        if (a.apply && a.inj_prev == a.inject_out) why += " inj_prev == inject_out";
        why += " missing";
        refuse(what, why);
    }
    if (a.s_down != nullptr || a.s_up != nullptr || a.q8_down != nullptr || a.q8_up != nullptr)
        refuse(what, "STRATA_HC_Q8 / STRATA_HC_REQ8 pass int8 codes with per-32 scales, which this pair does not "
                     "read (the Q8 staging is fused_gr_read_multi's); run with the bf16 weights");
    if (a.q8_mixed != nullptr || a.q8_cnt != nullptr)
        refuse(what, "STRATA_QFUSE's q8_1 image of `mixed` is fused_gr_read_multi's, not this pair's");

    PcFgr pc{};
    pc.mode = 0;
    pc.apply = a.apply ? 1 : 0;
    pc.eps = a.eps;
    pc.R = addr(a.R, what);
    pc.R_out = a.R_out != nullptr ? addr(a.R_out, what) : 0ull;
    pc.bo_prev = a.apply ? addr(a.bo_prev, what) : 0ull;
    pc.inj_prev = a.apply ? addr(a.inj_prev, what) : 0ull;
    pc.w_norm = addr(a.w_norm, what);
    pc.w_down = addr(a.w_down, what);
    pc.w_up = addr(a.w_up, what);
    pc.w_inject = a.w_inject != nullptr ? addr(a.w_inject, what) : 0ull;
    pc.lo = addr(a.lo, what);
    pc.rs = addr(a.rs, what);
    pc.inject_out = a.inject_out != nullptr ? addr(a.inject_out, what) : 0ull;
    pc.mixed = addr(a.mixed, what);
    if (st != nullptr) {
        pc.sR = st[0];
        pc.sN = st[1];
        pc.sHC = st[2];
        pc.sLR = st[3];
    }

    // STRATA_VK_DEBUG_GR=1: the call's twelve pointers with the allocation each falls in.  A VM fault names only
    // an address; this is what turns it into "the read ran past <this buffer>".
    static const bool dbg = std::getenv("STRATA_VK_DEBUG_GR") != nullptr;
    // `need_bytes` is what the two shaders actually read from that pointer: the check runs ALWAYS (it is
    // arithmetic on the geometry, not a diagnostic) and refuses by name, because a short buffer here is a VM
    // fault on the card with no message at all - which is what the window's first replay produced.
    auto show = [&](const char* name, const void* p, uint64_t need_bytes) {
        if (p == nullptr) {
            if (need_bytes != 0)
                refuse(what, std::string("a required buffer is null: ") + name);
            return;
        }
        // `allocation_range` answers the allocation's base and the ROOM REMAINING FROM p (off + room == size), so
        // the test is against `room` alone - adding an offset to it again refused correct pointers.
        uint64_t base = 0, room = 0;
        if (!allocation_range(p, &base, &room))
            refuse(what, std::string("a buffer is not a device allocation or host import: ") + name);
        const uint64_t bytes = room;
        if (need_bytes > room) {
            std::fprintf(stderr,
                         "%s: %s needs %llu bytes from %p but only %llu remain in its allocation (%lld over)\n", what,
                         name, (unsigned long long) need_bytes, p, (unsigned long long) room,
                         (long long) (need_bytes - room));
            std::exit(1);
        }
        if (dbg)
            std::fprintf(stderr, "vk gr arg %-10s %p need %llu base 0x%llx bytes %llu end 0x%llx\n", name, p,
                         (unsigned long long) need_bytes, (unsigned long long) base, (unsigned long long) bytes,
                         (unsigned long long) (base + bytes));
    };
    auto run = [&](int32_t mode, uint32_t blocks, uint32_t gy = 0) {
        pc.mode = mode;
        Grid g;
        g.x = blocks;
        g.y = gy != 0 ? gy : static_cast<uint32_t>(n_tok);
        const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
        if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
    };
    for (const FusedGrArgs* pa : {&a, last}) {
        if (pa == nullptr) continue;
        const FusedGrArgs& a = *pa;
        // the sizes the two shaders read, from the compiled geometry (fused_gr_read.comp's #defines)
        const uint64_t f = sizeof(float), b = sizeof(uint16_t);
        if (dbg) std::fprintf(stderr, "vk gr read apply=%d\n", a.apply ? 1 : 0);
        show("R", a.R, uint64_t(HC) * uint64_t(N) * f);                    // [hc][n_embd]
        show("R_out", a.R_out, uint64_t(HC) * uint64_t(N) * f);
        show("bo_prev", a.bo_prev, a.apply ? uint64_t(N) * f : 0);
        show("inj_prev", a.inj_prev, a.apply ? uint64_t(HC) * f : 0);
        show("w_norm", a.w_norm, uint64_t(HC) * uint64_t(N) * f);          // gamma over the whole row
        // the window's SECOND read (the FFN half) is where the fault is; print the exact extents it sees so the
        // geometry mismatch names itself
        if (dbg) {
            uint64_t r1 = 0, r2 = 0, r3 = 0, r4 = 0;
            (void) allocation_range(a.w_down, nullptr, &r1);
            (void) allocation_range(a.w_up, nullptr, &r2);
            (void) allocation_range(a.w_norm, nullptr, &r3);
            std::fprintf(stderr, "vk gr extents: w_down room %llu (need %llu) w_up room %llu (need %llu) w_norm %llu "
                                 "(need %llu) apply=%d w_inject=%p\n",
                         (unsigned long long) r1, (unsigned long long) (uint64_t(LR) * uint64_t(HC) * uint64_t(N) * b),
                         (unsigned long long) r2, (unsigned long long) (uint64_t(HC) * uint64_t(N) * uint64_t(LR) * b),
                         (unsigned long long) r3, (unsigned long long) (uint64_t(HC) * uint64_t(N) * 4u),
                         a.apply ? 1 : 0, (const void*) a.w_inject);
        }
        show("w_down", a.w_down, uint64_t(LR) * uint64_t(HC) * uint64_t(N) * b);   // [hc_lr][hc*n_embd]
        show("w_up", a.w_up, uint64_t(HC) * uint64_t(N) * uint64_t(LR) * b);       // [hc*n_embd][hc_lr]
        show("w_inject", a.w_inject, a.w_inject ? uint64_t(HC) * uint64_t(HC) * uint64_t(N) * b : 0);
        show("lo", a.lo, uint64_t(LR) * f);
        show("rs", a.rs, uint64_t(HC) * f);
        show("inject_out", a.inject_out, a.w_inject ? uint64_t(HC) * f : 0);
        show("mixed", a.mixed, uint64_t(N) * f);
    }
    if (xn != nullptr) {   // the multi-token read: the norm per token, then down and up with each weight row read once
        show("xn_scratch", xn, uint64_t(n_tok) * uint64_t(HC) * uint64_t(N) * sizeof(float));
        const uint64_t r_out = pc.R_out;
        pc.pad1 = static_cast<uint32_t>(n_tok);
        pc.R_out = addr(xn, what);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        run(2, 1u, static_cast<uint32_t>(n_tok));
        run(3, static_cast<uint32_t>(DOWN_BLOCKS + 1), 1u);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        pc.R_out = r_out;
        run(4, static_cast<uint32_t>(UP_BLOCKS), 1u);
        return;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);       // fused_gr.cu's two stamps: before the down pass
    run(0, static_cast<uint32_t>(DOWN_BLOCKS + 1));   // the 320 rows, then the 4 inject rows
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);   // and between it and the up pass
    run(1, static_cast<uint32_t>(UP_BLOCKS));         // 32 columns a block
}


namespace {
// rdna_gr.comp's push block: the fused read's pointers and strides (the scratch is binding 1)
struct PcRdna {
    int32_t mode, apply;
    float eps;
    uint32_t T, sR, sN, sHC, sLR;
    uint64_t R, R_out, bo_prev, inj_prev, w_norm, w_down, w_up, w_inject;
    uint64_t lo, rs, inject_out, mixed;
};
static_assert(sizeof(PcRdna) == 128, "rdna_gr.comp's push block");

// HIP's RDNA read (kernels/cuda/rdna_gr.cu, its gfx11 default for bf16 weights) for n_tok evenly spaced tokens: the
// split-K down over the 8 half streams, then the up with the partials folded.  `xn` is the caller's scratch (T x HC x N
// floats; the read needs T x (2 HC x PR + 2 HC)).
void rdna_launch(const FusedGrArgs& a, const FusedGrArgs& last, void* stream, int n_tok, const uint32_t* st, float* xn,
                 unsigned long long* stamp_buf, int stamp_i0) {
    const char* what = "fused_gr_read_multi (rdna)";
    PcRdna pc{};
    pc.apply = a.apply ? 1 : 0;
    pc.eps = a.eps;
    pc.T = static_cast<uint32_t>(n_tok);
    pc.sR = st[0];
    pc.sN = st[1];
    pc.sHC = st[2];
    pc.sLR = st[3];
    pc.R = addr(a.R, what);
    pc.R_out = a.R_out != nullptr ? addr(a.R_out, what) : 0ull;
    pc.bo_prev = a.apply ? addr(a.bo_prev, what) : 0ull;
    pc.inj_prev = a.apply ? addr(a.inj_prev, what) : 0ull;
    pc.w_norm = addr(a.w_norm, what);
    pc.w_down = addr(a.w_down, what);
    pc.w_up = addr(a.w_up, what);
    pc.w_inject = a.w_inject != nullptr ? addr(a.w_inject, what) : 0ull;
    pc.lo = addr(a.lo, what);
    pc.rs = addr(a.rs, what);
    pc.inject_out = a.inject_out != nullptr ? addr(a.inject_out, what) : 0ull;
    pc.mixed = addr(a.mixed, what);
    // the last token's buffers end inside their allocations (the shaders index base + k * stride)
    for (const FusedGrArgs* pa : {&a, &last}) {
        uint64_t base = 0, room = 0;
        auto need = [&](const void* p, uint64_t bytes, const char* name) {
            if (p == nullptr) return;
            if (!allocation_range(p, &base, &room) || room < bytes) refuse(what, std::string(name) + " is shorter than the read");
        };
        need(pa->R, uint64_t(HC) * N * 4, "R");
        need(pa->R_out, uint64_t(HC) * N * 4, "R_out");
        need(pa->lo, uint64_t(LR) * 4, "lo");
        need(pa->mixed, uint64_t(N) * 4, "mixed");
        need(pa->rs, uint64_t(HC) * 4, "rs");
    }
    constexpr int PR = LR + HC;
    const uint64_t scratch_need = uint64_t(n_tok) * (uint64_t(2 * HC) * PR + uint64_t(2 * HC)) * 4;
    uint64_t xb = 0, xroom = 0;
    if (!allocation_range(xn, &xb, &xroom) || xroom < scratch_need) refuse(what, "the scratch is shorter than the read needs");
    const void* binds[1] = {xn};
    static Pipeline down = named_pipe("rdna_gr"), up = named_pipe("rdna_gr_up");
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    Error e = dispatch((Stream) stream, down, &pc, sizeof pc, binds, 1, Grid{uint32_t((PR + 15) / 16), uint32_t(2 * HC), 1},
                       Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "the down dispatch failed");
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    e = dispatch((Stream) stream, up, &pc, sizeof pc, binds, 1, Grid{uint32_t(N / 16), 1, 1}, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "the up dispatch failed");
}

// gr_q8.comp's push block
struct PcQ8 {
    uint32_t T;
    int32_t apply;
    float eps;
    int32_t inj_q8;
    uint32_t sR, sN, sHC, sLR;
    uint64_t R, R_out, bo_prev, inj_prev, w_norm, q8_down, q8_up, w_inject;
    uint64_t lo, rs, inject_out, mixed;
};
static_assert(sizeof(PcQ8) == 128, "gr_q8.comp's push block");

constexpr int q8_chunk_cols(int n) { int best = 128; for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k; return best; }   // gr_q8.comp's KC
constexpr int Q8_NKC = HC * N / q8_chunk_cols(N), Q8_PR = LR + HC;   // 16 chunks on Flash-Next, 8 on q4_lite
// part [T][16][PR], ssg [T][16], then the mid pass's lo [T][LR] and rs [T][HC]
uint64_t q8_scratch_bytes(int n_tok) { return uint64_t(n_tok) * (uint64_t(Q8_NKC) * Q8_PR + Q8_NKC + LR + HC) * 4; }

// the read's own scratch when the caller gives none (fused_gr_read, a call without xn): one a stream, for 8 tokens
float* q8_own_scratch(void* stream) {
    static std::mutex mu;
    static PerCard<std::map<void*, float*>> slots_;
    auto& slots = slots_.here();
    std::lock_guard<std::mutex> lock(mu);
    auto it = slots.find(stream);
    if (it != slots.end()) return it->second;
    void* p = nullptr;
    if (strata::gpu::malloc_device_raw(&p, q8_scratch_bytes(kFusedGrMaxT)) != kSuccess)
        refuse("fused_gr_read (q8)", "the read's scratch could not be allocated");
    slots.emplace(stream, (float*) p);
    return (float*) p;
}

// HIP's gfx11 read from the Q8_0 copies (gr_q8.comp; fused_gr.cu launch_q8_t with STRATA_TSUM and STRATA_GR_Q8_PFS):
// n_tok (1..8) evenly spaced tokens (`st`: their strides; zeros for one).  The scratch is the caller's xn (or the
// stream's own).
void q8_launch(const FusedGrArgs& a, const FusedGrArgs& last, void* stream, int n_tok, const uint32_t* st, float* scratch,
               unsigned long long* stamp_buf, int stamp_i0) {
    const char* what = "fused_gr_read_multi (q8)";
    if (a.q8_mixed != nullptr || a.q8_cnt != nullptr)
        refuse(what, "STRATA_QFUSE's q8_1 image of `mixed` is not written by the Vulkan read (QFUSE is off on Vulkan)");
    if (a.s_down != nullptr || a.s_up != nullptr) refuse(what, "STRATA_HC_REQ8's per-row scales are not this read's");
    PcQ8 pc{};
    pc.T = uint32_t(n_tok);
    pc.apply = a.apply ? 1 : 0;
    pc.eps = a.eps;
    pc.inj_q8 = a.q8_inject != nullptr ? 1 : 0;
    pc.sR = st[0];
    pc.sN = st[1];
    pc.sHC = st[2];
    pc.sLR = st[3];
    pc.R = addr(a.R, what);
    pc.R_out = a.R_out != nullptr ? addr(a.R_out, what) : 0ull;
    pc.bo_prev = a.apply ? addr(a.bo_prev, what) : 0ull;
    pc.inj_prev = a.apply ? addr(a.inj_prev, what) : 0ull;
    pc.w_norm = addr(a.w_norm, what);
    pc.q8_down = addr(a.q8_down, what);
    pc.q8_up = addr(a.q8_up, what);
    pc.w_inject = a.q8_inject != nullptr ? addr(a.q8_inject, what) : a.w_inject != nullptr ? addr(a.w_inject, what) : 0ull;
    pc.lo = addr(a.lo, what);
    pc.rs = addr(a.rs, what);
    pc.inject_out = a.inject_out != nullptr ? addr(a.inject_out, what) : 0ull;
    pc.mixed = addr(a.mixed, what);
    if (pc.w_inject != 0 && a.inject_out == nullptr) refuse(what, "inject rows without inject_out");
    if (a.apply && a.R_out == nullptr) refuse(what, "the pending write needs R_out");
    for (const FusedGrArgs* pa : {&a, &last}) {
        uint64_t base = 0, room = 0;
        auto need = [&](const void* p, uint64_t bytes, const char* name) {
            if (p == nullptr) return;
            if (!allocation_range(p, &base, &room) || room < bytes) refuse(what, std::string(name) + " is shorter than the read");
        };
        need(pa->R, uint64_t(HC) * N * 4, "R");
        need(pa->R_out, uint64_t(HC) * N * 4, "R_out");
        need(pa->lo, uint64_t(LR) * 4, "lo");
        need(pa->mixed, uint64_t(N) * 4, "mixed");
        need(pa->rs, uint64_t(HC) * 4, "rs");
    }
    uint64_t xb = 0, xroom = 0;
    if (!allocation_range(scratch, &xb, &xroom) || xroom < q8_scratch_bytes(n_tok)) refuse(what, "the scratch is shorter than the read needs");
    const int p2 = n_tok <= 1 ? 1 : n_tok <= 2 ? 2 : n_tok <= 4 ? 4 : 8;
    static Pipeline down[9] = {}, up[9] = {};
    if (down[p2] == nullptr) {
        down[p2] = named_pipe(p2 == 8 ? "gr_q8" : p2 == 4 ? "gr_q8_down_p4" : p2 == 2 ? "gr_q8_down_p2" : "gr_q8_down_p1");
        up[p2] = named_pipe(p2 == 8 ? "gr_q8_up_p8" : p2 == 4 ? "gr_q8_up_p4" : p2 == 2 ? "gr_q8_up_p2" : "gr_q8_up_p1");
    }
    const int rpw = p2 == 1 ? 1 : 4;
    const void* binds[1] = {scratch};
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    Error e = dispatch((Stream) stream, down[p2], &pc, sizeof pc, binds, 1, Grid{uint32_t(LR / (8 * rpw) + 1), uint32_t(Q8_NKC), 1},
                       Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "the down dispatch failed");
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    static Pipeline mid = named_pipe("gr_q8_mid");
    e = dispatch((Stream) stream, mid, &pc, sizeof pc, binds, 1, Grid{uint32_t(n_tok), 1, 1}, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "the mid dispatch failed");
    e = dispatch((Stream) stream, up[p2], &pc, sizeof pc, binds, 1, Grid{uint32_t(N / 16), 1, 1}, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "the up dispatch failed");
}
}  // namespace

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (a.q8_down != nullptr && a.q8_up != nullptr) {   // the Q8_0 copies: gr_q8.comp for one token
        const uint32_t st0[4] = {0, 0, 0, 0};
        q8_launch(a, a, stream, 1, st0, q8_own_scratch(stream), nullptr, 0);
        return;
    }
    read_launch(a, stream, 1, nullptr, nullptr);
}

// fused_gr.cu's multi form is "one weight read for T tokens", and its contract is exact: "Every token's outputs
// are bitwise fused_gr_read(a[t])" (fused_gr.hpp:71).  This backend runs the T single reads, which is that
// contract to the letter; the one-weight-read staging is a bandwidth choice, not another arithmetic.
bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                         unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok <= 0) return false;
    if (a == nullptr) refuse("fused_gr_read_multi", "no arguments");
    // STRATA_VERIFY_PROFILE's stamps (stamp_buf): before the down pass and between the passes, as fused_gr.cu's
    // One launch per mode for all the tokens when their buffers are evenly spaced (the verify window's are) and they
    // share the weights: the 41 + 80 blocks of a single read leave half of an 80-CU card idle, and the tokens'
    // blocks read the same weight rows.  Otherwise the single reads in turn.  STRATA_VK_GR_MULTI=0 keeps the loop.
    static const bool multi = [] { const char* e = std::getenv("STRATA_VK_GR_MULTI"); return !(e && e[0] == '0'); }();
    uint32_t st[4] = {0, 0, 0, 0};
    bool even = multi && n_tok >= 2;
    auto stride = [&](const float* p0, const float* p1, uint32_t* out) {
        if (p0 == nullptr && p1 == nullptr) return true;
        if (p0 == nullptr || p1 == nullptr || p1 < p0) return false;
        const ptrdiff_t d = p1 - p0;
        if (d > 0x7fffffff) return false;
        if (*out == 0) *out = uint32_t(d);
        return uint32_t(d) == *out;
    };
    if (even) {
        const FusedGrArgs& a0 = a[0];
        even = stride(a0.R, a[1].R, &st[0]) && (a0.R_out == nullptr || stride(a0.R_out, a[1].R_out, &st[0])) &&
               stride(a0.mixed, a[1].mixed, &st[1]) && (!a0.apply || stride(a0.bo_prev, a[1].bo_prev, &st[1])) &&
               stride(a0.rs, a[1].rs, &st[2]) && (!a0.apply || stride(a0.inj_prev, a[1].inj_prev, &st[2])) &&
               (a0.inject_out == nullptr || stride(a0.inject_out, a[1].inject_out, &st[2])) &&
               stride(a0.lo, a[1].lo, &st[3]);
        for (int t = 1; even && t < n_tok; ++t) {
            const FusedGrArgs& b = a[t];
            auto at = [&](const float* p0, const float* p, uint32_t s) { return p0 == nullptr ? p == nullptr : p == p0 + (ptrdiff_t) t * s; };
            even = b.apply == a0.apply && b.eps == a0.eps && b.w_norm == a0.w_norm && b.w_down == a0.w_down &&
                   b.w_up == a0.w_up && b.w_inject == a0.w_inject && at(a0.R, b.R, st[0]) &&
                   at(a0.R_out, b.R_out, st[0]) && at(a0.mixed, b.mixed, st[1]) &&
                   (!a0.apply || at(a0.bo_prev, b.bo_prev, st[1])) && at(a0.rs, b.rs, st[2]) &&
                   (!a0.apply || at(a0.inj_prev, b.inj_prev, st[2])) && at(a0.inject_out, b.inject_out, st[2]) &&
                   at(a0.lo, b.lo, st[3]) && b.s_down == nullptr && b.s_up == nullptr && b.q8_down == a0.q8_down &&
                   b.q8_up == a0.q8_up && b.q8_inject == a0.q8_inject && b.q8_mixed == nullptr && b.q8_cnt == nullptr;
        }
        // a token's outputs must not be another's inputs (in place, each token's R_out is its own R)
        if (even && st[0] == 0) even = false;
    }
    // the Q8_0 copies (STRATA_HC_Q8, HIP's gfx11 default): gr_q8.comp, as fused_gr.cu sends them to launch_q8 before any
    // other read.  Evenly spaced windows of up to kFusedGrMaxT tokens in one launch, others token by token.
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr) {
        float* scr = xn_scratch != nullptr ? xn_scratch : q8_own_scratch(stream);
        if (n_tok == 1 || (even && n_tok <= kFusedGrMaxT)) {
            uint32_t st1[4] = {st[0], st[1], st[2], st[3]};
            if (n_tok == 1) st1[0] = st1[1] = st1[2] = st1[3] = 0;
            q8_launch(a[0], a[n_tok - 1], stream, n_tok, st1, scr, stamp_buf, stamp_i0);
            return false;
        }
        const uint32_t st0[4] = {0, 0, 0, 0};
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        for (int t = 0; t < n_tok; ++t) q8_launch(a[t], a[t], stream, 1, st0, scr, nullptr, 0);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        return false;
    }
    // HIP's RDNA read (rdna_gr.comp, rdna_gr.cu's gfx11 default for bf16 weights): split-K, so the 41-block down's one
    // warp a row and 40 dependent steps a row become 168 blocks with every weight chunk loaded first.  Not bitwise the
    // plain read (vk-gr bounds the difference, as HIP's own check does).  STRATA_VK_GR_RDNA=0 keeps the plain read.
    static const bool rdna = [] { const char* e = std::getenv("STRATA_VK_GR_RDNA"); return !(e && e[0] == '0'); }();
    if (rdna && xn_scratch != nullptr && n_tok <= kFusedGrMaxT && a[0].s_down == nullptr && a[0].s_up == nullptr &&
        a[0].q8_down == nullptr && a[0].q8_up == nullptr && a[0].q8_mixed == nullptr && (even || n_tok == 1)) {
        uint32_t st1[4] = {st[0], st[1], st[2], st[3]};
        if (n_tok == 1) st1[0] = st1[1] = st1[2] = st1[3] = 0;
        rdna_launch(a[0], a[n_tok - 1], stream, n_tok, st1, xn_scratch, stamp_buf, stamp_i0);
        return false;
    }
    // the one-weight-read form (fused_gr_read.comp modes 2..4, fused_gr.cu's gr_*_multi_kernel): up to kFusedGrMaxT tokens
    // with the caller's xn scratch; STRATA_VK_GR_ONEREAD=0 keeps the per-token workgroups (every token reads the weights)
    static const bool oneread = [] { const char* e = std::getenv("STRATA_VK_GR_ONEREAD"); return !(e && e[0] == '0'); }();
    if (even && oneread && xn_scratch != nullptr && n_tok <= kFusedGrMaxT) {
        read_launch(a[0], stream, n_tok, st, &a[n_tok - 1], stamp_buf, stamp_i0, xn_scratch);
        return false;
    }
    if (even) {
        read_launch(a[0], stream, n_tok, st, &a[n_tok - 1], stamp_buf, stamp_i0);
        return false;
    }
    if (n_tok == 1) {
        read_launch(a[0], stream, 1, nullptr, nullptr, stamp_buf, stamp_i0);
        return false;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);       // the per-token reads: all of them in "down"
    for (int t = 0; t < n_tok; ++t) fused_gr_read(a[t], stream);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    return false;   // no q8_1 image was written (STRATA_QFUSE is the multi kernel's own)
}

// fused_gr.cu:4526 - Q8_0 blocks to bf16 for the prompt path's dense GEMMs (shaders/gr_dequant_q8_0.comp)
void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
    if (n_blocks <= 0) return;
    static Pipeline p = nullptr;
    if (p == nullptr) {
        for (int i = 0; i < shader_count() && p == nullptr; ++i) {
            if (std::strcmp(shader_info(i).name, "gr_dequant_q8_0") != 0) continue;
            std::string err;
            p = pipeline_module(i, err);
            if (!p) refuse("fused_gr_dequant_q8_0", err);
        }
        if (!p) refuse("fused_gr_dequant_q8_0", "shader 'gr_dequant_q8_0' is not in the embedded set");
    }
    uint64_t sa = 0, da = 0;
    if (!device_address(q8, &sa) || !device_address(bf16, &da) || da % 4 != 0)
        refuse("fused_gr_dequant_q8_0", "the blocks or the output are not a live, 4-byte aligned device allocation");
    struct { uint64_t n_words, src, dst; } pc{(uint64_t) n_blocks * 16, sa, da};
    const uint64_t groups = (pc.n_words + 255) / 256;
    Grid g;
    g.x = (uint32_t) std::min<uint64_t>(groups, 65535);
    g.y = (uint32_t) ((groups + 65534) / 65535);
    const Error e = dispatch((Stream) stream, p, &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) refuse("fused_gr_dequant_q8_0", "dispatch failed");
}

// fused_gr.cu: the opt-in STRATA_HC_PERSIST=1 HIP form (one persistent kernel, another summation order): false,
// nothing launched, which is its own answer when it does not apply - the caller then runs the multi read.
bool fused_gr_read_persist(const FusedGrArgs*, int, void*) { return false; }

}  // namespace strata::kernels
