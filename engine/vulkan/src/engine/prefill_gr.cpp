// src/engine/prefill_gr.cpp - the hyper-connection's batched kernels on Vulkan:
// kernels/prefill/kernels.cu's gr_broadcast, gr_norm, gr_silu, gr_mix and gr_write, one row a token.
//
// These are the per-token versions of gr.cpp, laid out over a chunk: the embedding broadcast into the
// stream stack, the per-stream RMSNorm with its BF16 image and the low half of the 16-bit split, the bottleneck's
// SiLU, the gated mean over the streams and the write-back.  The rest of the GR batch (gr_norm_rs, gr_mix_r,
// gr_write_norm_rs, gr_write_cvec_norm_rs and the opt-in gr_upmix) are the fused F-1 / F-2 / S23 forms of the same
// arithmetic and stay named aborts for the next batch.
//
// `act16` IS BF16 HERE.  Its FP16 branch is gfx103x's prompt path (`set_act_f16`, called from Prefill::init only
// where prompt_f16() holds), and `f16img` (the same path's image) is refused rather than silently ignored.
//
// gr_norm's reduction is the CUDA's 256-thread form (warp tree, eight leaders, warp 0), which is NOT the per-token
// norm's 1024-lane form: the two differ in the last bits by design, so vk-gr bounds each against a double
// reference instead of comparing them with each other.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/prefill/vulkan_forms.hpp"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace strata::prefill {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;   // 2560
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;      // 4
constexpr int D = N * HC;                                        // 10240
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;   // 320

Pipeline module_pipe(const char* name) {
    static std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan prefill gr: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill gr: shader '%s' is not in the embedded set\n", name);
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

struct PcGr {
    int32_t mode, T, hc, pad0;
    float eps;
    int32_t pad1, pad2, pad3;
    int64_t n_row, inj_ld, ldx;
    uint64_t a, b, c, d, e, f, g, h;
};
static_assert(sizeof(PcGr) == 120, "pf_gr.comp's push block");

void run(PcGr pc, uint32_t gx, uint32_t gy, const char* what, void* stream) {
    pc.hc = HC;
    Grid g;
    g.x = gx == 0 ? 1 : gx;
    g.y = gy == 0 ? 1 : gy;
    const Error e = dispatch((Stream) stream, module_pipe("pf_gr"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

uint32_t groups_for(int64_t count, int64_t per_group) {
    const int64_t b = (count + per_group - 1) / per_group;
    return uint32_t(b <= 0 ? 1 : (b < 65535 ? b : 65535));
}

}  // namespace

// kernels.cu:2992
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    if (T <= 0) return;
    PcGr pc{};
    pc.mode = 0;
    pc.T = int32_t(T);
    pc.n_row = N;   // the shader derives D = N * hc; passing D here wrote out of the buffer
    pc.a = addr(e, "gr_broadcast");
    pc.b = addr(R, "gr_broadcast");
    run(pc, groups_for(T * D, 256), 1, "prefill/gr_broadcast", stream);
}

// kernels.cu:2915
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool f16img) {
    if (T <= 0) return;
    if (f16img) {
        std::fprintf(stderr, "prefill/gr_norm: the FP16 activation image (f16img) is gfx103x's prompt path and is "
                             "not ported\n");
        std::exit(1);
    }
    PcGr pc{};
    pc.mode = 1;
    pc.T = int32_t(T);
    pc.eps = eps;
    pc.n_row = N;
    pc.a = addr(R, "gr_norm");
    pc.b = addr(w_norm, "gr_norm");
    pc.c = addr(xn, "gr_norm");
    pc.d = addr(xn16, "gr_norm");
    pc.e = xn16_lo != nullptr ? addr(xn16_lo, "gr_norm") : 0ull;
    run(pc, uint32_t(T * HC), 1, "prefill/gr_norm", stream);
}

// kernels.cu:2979: `T` rows of LR, so T * 320 elements
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (T <= 0) return;
    const int64_t n = T * LR;
    PcGr pc{};
    pc.mode = 2;
    pc.T = int32_t(n);   // the element count in this mode
    pc.a = addr(lo, "gr_silu");
    pc.b = addr(lo16, "gr_silu");
    pc.c = lo16_lo != nullptr ? addr(lo16_lo, "gr_silu") : 0ull;
    run(pc, groups_for(n / 2, 256), 1, "prefill/gr_silu", stream);
}

// kernels.cu:2983
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (T <= 0) return;
    PcGr pc{};
    pc.mode = 3;
    pc.T = int32_t(T);
    pc.n_row = N;
    pc.a = addr(xn, "gr_mix");
    pc.b = addr(gated, "gr_mix");
    pc.c = mixed != nullptr ? addr(mixed, "gr_mix") : 0ull;   // null: only the 16-bit images (prefill.cpp's need_mixed_f32)
    pc.d = mixed16 != nullptr ? addr(mixed16, "gr_mix") : 0ull;
    pc.e = mixed_h != nullptr ? addr(mixed_h, "gr_mix") : 0ull;
    pc.f = mixed16_lo != nullptr ? addr(mixed16_lo, "gr_mix") : 0ull;
    run(pc, groups_for(T * N / 2, 256), 1, "prefill/gr_mix", stream);
}

// kernels.cu:2920 (F-1's half: the row scale only, plus the image)
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    if (T <= 0) return;
    if (f16img) {
        std::fprintf(stderr, "prefill/gr_norm_rs: the FP16 activation image (f16img) is gfx103x's prompt path and is "
                             "not ported\n");
        std::exit(1);
    }
    PcGr pc{};
    pc.mode = 5;
    pc.T = int32_t(T);
    pc.eps = eps;
    pc.n_row = N;
    pc.ldx = ldx;
    pc.a = addr(R, "gr_norm_rs");
    pc.b = addr(w_norm, "gr_norm_rs");
    pc.c = addr(rs, "gr_norm_rs");
    pc.d = addr(xn16, "gr_norm_rs");
    pc.e = xn16_lo != nullptr ? addr(xn16_lo, "gr_norm_rs") : 0ull;
    run(pc, uint32_t(T * HC), 1, "prefill/gr_norm_rs", stream);
}

// kernels.cu:2926 (F-1's other half: gr_mix with xn recomputed from R, rs and w).  Mode 6 (column quads on a 2-D
// grid, no 64-bit division) where every buffer is aligned for its 16- and 8-byte accesses; the first, grid-stride form
// (mode 8, the same bits) otherwise.  `force_first` is vk-pgr's way to the first form.
namespace {
void mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
           int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo, bool force_first) {
    if (T <= 0) return;
    PcGr pc{};
    pc.T = int32_t(T);
    pc.n_row = N;
    pc.a = addr(R, "gr_mix_r");
    pc.b = addr(rs, "gr_mix_r");
    pc.c = addr(w_norm, "gr_mix_r");
    pc.d = addr(gated, "gr_mix_r");
    pc.e = mixed != nullptr ? addr(mixed, "gr_mix_r") : 0ull;   // null: only the 16-bit images (prefill.cpp's need_mixed_f32)
    pc.f = mixed16 != nullptr ? addr(mixed16, "gr_mix_r") : 0ull;
    pc.g = mixed_h != nullptr ? addr(mixed_h, "gr_mix_r") : 0ull;
    pc.h = mixed16_lo != nullptr ? addr(mixed16_lo, "gr_mix_r") : 0ull;
    const bool quads = !force_first && N % 4 == 0 && T * int64_t(D) < (int64_t(1) << 32) &&
                       (pc.a | pc.c | pc.d | pc.e) % 16u == 0 && (pc.f | pc.g | pc.h) % 8u == 0;
    if (quads) {
        pc.mode = 6;
        run(pc, uint32_t((N / 4 + 255) / 256), uint32_t(T < 65535 ? T : 65535), "prefill/gr_mix_r", stream);
    } else {
        pc.mode = 8;
        run(pc, groups_for(T * N / 2, 256), 1, "prefill/gr_mix_r", stream);
    }
}
}  // namespace

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo, false);
}

void gr_mix_r_first_form(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed,
                         uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo, true);
}

// kernels.cu:2935 (F-2: the write and the next half's norm over the rows just written)
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img, bool r16) {
    if (T <= 0) return;
    if (r16) {
        std::fprintf(stderr, "prefill/gr_write_norm_rs: the scaled FP16 residual (r16, STRATA_PF_R16) is CUDA's and is not ported\n");
        std::exit(1);
    }
    if (f16img) {
        std::fprintf(stderr, "prefill/gr_write_norm_rs: the FP16 activation image (f16img) is gfx103x's prompt path "
                             "and is not ported\n");
        std::exit(1);
    }
    PcGr pc{};
    pc.mode = 7;
    pc.T = int32_t(T);
    pc.eps = eps;
    pc.n_row = N;
    pc.inj_ld = inj_ld;
    pc.ldx = ldx;
    pc.a = addr(R, "gr_write_norm_rs");
    pc.b = addr(bo, "gr_write_norm_rs");
    pc.c = addr(inj, "gr_write_norm_rs");
    pc.d = addr(rs, "gr_write_norm_rs");
    pc.e = addr(xn16, "gr_write_norm_rs");
    pc.f = xn16_lo != nullptr ? addr(xn16_lo, "gr_write_norm_rs") : 0ull;
    // the norm weights are the SIXTH... slot: the image's low half took f, so pass w through `g`
    pc.g = addr(w_norm_next, "gr_write_norm_rs");
    run(pc, uint32_t(T * HC), 1, "prefill/gr_write_norm_rs", stream);
}

// S23's fused up+mix: the gfx11 matrix-core build's, and this backend has no matrix cores - false, nothing launched,
// which is the contract's own answer (`gr_upmix` returns false where it does not apply)
bool gr_upmix(const uint16_t*, const uint16_t*, const float*, const float*, const float*, float*, uint16_t*, uint16_t*,
              int64_t, void*) {
    return false;
}

// kernels.cu:2988
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    if (T <= 0) return;
    PcGr pc{};
    pc.mode = 4;
    pc.T = int32_t(T);
    pc.n_row = N;
    pc.inj_ld = inj_ld;
    pc.a = addr(R, "gr_write");
    pc.b = addr(inj, "gr_write");
    pc.c = addr(bo, "gr_write");
    run(pc, groups_for(T * D / 2, 256), 1, "prefill/gr_write", stream);
}

}  // namespace strata::prefill
