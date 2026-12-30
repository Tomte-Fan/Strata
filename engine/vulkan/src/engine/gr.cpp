// src/engine/gr.cpp - the hyper-connection read/write pair on Vulkan (the unfused native chain).
//
//   kernels/cuda/gr.cu                gr_read's native_mmvf branch   -> native_gr_rms_norm_weighted,
//                                     bf16_gemv_fp32_mmvf, native_gr_down_silu, bf16_gemv_fp32_mmvf,
//                                     native_gr_pre_gated, bf16_gemv_fp32_mmvf (the injection)
//   kernels/cuda/gr.cu                gr_write's native_mmvf branch  -> native_gr_post
//   kernels/cuda/fused_gr.cu          fused_gr_read                  -> REFUSED (fused_gr_supported = false)
//   kernels/cuda/native_gr_norm.cu    native_gr_rms_norm_weighted    shaders/norm_qsa.comp mode 1
//   kernels/cuda/native_gr_postops.cu native_gr_down_silu            shaders/gr_down_silu.comp
//   kernels/cuda/native_gr_postops.cu native_gr_pre_gated            shaders/gr_pre_gated.comp
//   kernels/cuda/native_gr_postops.cu native_gr_post                 shaders/gr_post.comp
//
// WHY THE UNFUSED PATH.  `--native` sets gr_native_mmvf, and the program then asks
// `fused_gr_supported(n_embd, hc, hc_lr)` before choosing the fused read.  This backend answers false:
// fused_gr_read is a 3,800-line geometry-specialised kernel and the unfused chain reaches the same arithmetic
// through five seams, one of which (bf16_gemv_fp32_mmvf) the shared expert, the PLE and the router need
// anyway.  The layer's `fused` flag and the PLE's `pending_ffn` contract both follow that answer, so this is a
// supported path, not a fallback that skips a write: layer.cpp runs gr_write at stage 2 and stage 6 instead of
// folding it into the next read.
//
// The two NON-native gr_read branches (BF16 activations, and the separate FP32-activation variant) and the
// non-native gr_write scatter are gr.cu's other kernels, are selected only without `--native`, and are not
// part of the ported decode chain: they abort by name here rather than run untested.
#include "strata/kernels/gr.hpp"
#include "strata/core/geometry.hpp"

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_qsa.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

// gr.cu:43-44
bool g_fp32_activations = false;
bool g_native_mmvf = false;

// gr.cu:466 - the A/B switch that forces the per-token loop (env read once, as CUDA does)
bool no_multi_gr() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_NO_MULTI_GR");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return off;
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
            std::fprintf(stderr, "vulkan GR: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan GR: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0)
        throw std::invalid_argument("native GR: a pointer is not a 4-byte aligned device allocation");
    return a;
}

void launched(Error e) {
    if (e != kSuccess) throw std::runtime_error("native GR launch: dispatch failed");
}

// native_gr_postops.cu's launchers enqueue and return; gr_read/gr_write themselves synchronise on a null
// stream (gr.cu's `if (stream == nullptr) cudaDeviceSynchronize()`), which is what this mirrors.
void maybe_sync(void* stream) {
    if (stream == nullptr) (void) strata::gpu::device_synchronize();
}

// gr_post.comp's push block.
struct PcPost {
    int32_t n_embd, hc, mode, pad0;
    float scale;
    int32_t pad1;
    int64_t r_stride, b_stride, i_stride;
    uint64_t residual, block_out, inject, dst;
};
static_assert(sizeof(PcPost) == 80, "gr_post.comp's push block");

// gr_pre_gated.comp's push block.
struct PcPre {
    int32_t n_embd, hc, fused, pad0;
    float scale;
    int32_t pad1;
    uint64_t xn, gate, mixed;
};
static_assert(sizeof(PcPre) == 48, "gr_pre_gated.comp's push block");

// gr_down_silu.comp's push block.
struct PcDownSilu {
    int32_t n;
    float scale;
    uint64_t lo;
};
static_assert(sizeof(PcDownSilu) == 16, "gr_down_silu.comp's push block");

// Vulkan guarantees grid-y >= 65535; the window's T never approaches it, but a launch must not be recorded blind.
void need_grid_y(const char* what, int n_tok) {
    if (n_tok > 65535) {
        std::fprintf(stderr, "%s: n_tok exceeds Vulkan's minimum grid-y bound (65535)\n", what);
        std::exit(1);
    }
}

void check_shape(const char* what, int n, int hc) {
    if (n <= 0 || hc <= 0 || int64_t(n) * hc > INT_MAX)
        throw std::invalid_argument(std::string(what) + ": require positive bounded dimensions");
}

uint32_t blocks(int64_t n) { return uint32_t((n + 255) / 256); }

}  // namespace

// gr.cu:349-351
void gr_set_fp32_activations(bool enabled) { g_fp32_activations = enabled; }
void gr_set_native_mmvf(bool enabled) { g_native_mmvf = enabled; }
bool gr_native_mmvf_enabled() { return g_native_mmvf; }

// fused_gr.cu:3087.  The GEOMETRY predicate, not a capability answer: `verify.cpp:987` uses it as "this model is
// the artifact this build was compiled for", and the capability question is `fused_gr_variant()`'s (which this
// backend answers with the plain fused pair, the only form it carries - src/engine/fused_gr.cpp).
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == (int64_t) strata::core::kCompiledGeometry.n_embd &&
           hc == (int64_t) strata::core::kCompiledGeometry.hc &&
           hc_lr == (int64_t) strata::core::kCompiledGeometry.hc_lr;
}

// gr.cu:353: the five regions, laid out in ONE table indexed by the same k that assigns the pointers below.
// gr.cu records why the shape of this function matters: an earlier version sized three locals in a different
// order from the pointer assignments, so for the real geometry xq was given 640 bytes where it needed 20,480
// and every region overlapped its neighbour - and the visible symptom was a ~20% wrong `inject`, which two
// different reductions reproduced byte-for-byte.  `bytes` is checked by gr_read (loud, at the first call).
size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    const size_t sz[5] = {
        hc_dim * sizeof(float),                // 0: xn
        hc_dim * sizeof(uint16_t),             // 1: xq
        (size_t) s.hc_lr * sizeof(uint16_t),   // 2: lq
        hc_dim * sizeof(float),                // 3: gated
        (size_t) s.hc_lr * sizeof(float),      // 4: lo (FP32 activation experiment)
    };
    size_t al[5], bytes = 0;
    for (int k = 0; k < 5; ++k) {
        al[k] = (sz[k] + 15) & ~(size_t) 15;
        bytes += al[k];
    }
    out.bytes = bytes;
    if (base != nullptr) {
        unsigned char* p = (unsigned char*) base;
        void* ptr[5];
        for (int k = 0; k < 5; ++k) {
            ptr[k] = p;
            p += al[k];
        }
        out.xn = (float*) ptr[0];
        out.xq = (uint16_t*) ptr[1];
        out.lq = (uint16_t*) ptr[2];
        out.gated = (float*) ptr[3];
        out.lo = (float*) ptr[4];
    }
    return bytes;
}

// native_gr_norm.cu's weighted_rms_norm is native_qsa.cu's norm<BlockSize> with one line changed: the gamma is
// advanced by blockIdx.x * n_cols, so every stream has its own gamma row.  The ported norm_qsa module's
// grouped mode is exactly that (row r reads gamma[(r % groups) * cols]); with groups == n_rows the modulo is
// the identity, so this is the same shader and the same block choice (256 below 1024 columns, 1024 at or above)
// rather than a second copy of a reduction whose order matters.
void native_gr_rms_norm_weighted(const float* input, const float* gamma, float* output, int n_cols, int n_rows,
                                 float epsilon, void* stream) {
    if (n_cols <= 0 || n_rows <= 0 || !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument(
            "native GR RMSNorm requires positive dimensions and finite nonnegative epsilon");
    if (input == nullptr || gamma == nullptr || output == nullptr ||
        (reinterpret_cast<uintptr_t>(input) & 3u) != 0 || (reinterpret_cast<uintptr_t>(gamma) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(output) & 3u) != 0)
        throw std::invalid_argument("native GR RMSNorm requires non-null four-byte aligned pointers");
    native_qsa_rms_norm_grouped(input, gamma, output, n_cols, n_rows, n_rows, epsilon, stream);
}

// native_gr_postops.cu: down_silu<<<blocks(hc_lr), 256>>>(lo, hc_lr, 1/hc)
void native_gr_down_silu(float* lo, int hc_lr, int hc, void* stream) {
    check_shape("native_gr_down_silu", hc_lr, hc);
    if (lo == nullptr) throw std::invalid_argument("native GR postops require non-null pointers");
    const PcDownSilu pc{hc_lr, 1.0f / float(hc), addr(lo)};
    Grid g;
    g.x = blocks(hc_lr);
    launched(dispatch((Stream) stream, module_pipe("gr_down_silu"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// native_gr_postops.cu: pre_gated<Fused><<<{blocks(n_embd), 1}, 256>>>
void native_gr_pre_gated(const float* xn, float* gate, float* mixed, int n_embd, int hc, bool fused_layer,
                         void* stream) {
    check_shape("native_gr_pre_gated", n_embd, hc);
    if (xn == nullptr || gate == nullptr || mixed == nullptr)
        throw std::invalid_argument("native GR postops require non-null pointers");
    const PcPre pc{n_embd, hc, fused_layer ? 1 : 0, 0, 1.0f / float(hc), 0, addr(xn), addr(gate), addr(mixed)};
    Grid g;
    g.x = blocks(n_embd);
    launched(dispatch((Stream) stream, module_pipe("gr_pre_gated"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// native_gr_postops.cu: post<<<blocks(n_embd * hc), 256>>> - the CUDA one-token entry, which that file itself
// defines as native_gr_post_multi(..., n_tok = 1, no strides).
void native_gr_post(const float* residual, const float* block_out, const float* inject, float* output,
                    int n_embd, int hc, void* stream) {
    native_gr_post_multi(residual, block_out, inject, output, n_embd, hc, 1, int64_t(n_embd) * hc, n_embd, hc,
                         stream);
}

// native_gr_postops.cu: post_multi<<<{blocks(n_embd * hc), n_tok}, 256>>> - token t's buffers at t times their
// own stride (floats); residual and dst share r_stride, as the CUDA kernel advances both by it.
void native_gr_post_multi(const float* residual, const float* block_out, const float* inject, float* output,
                          int n_embd, int hc, int n_tok, long long r_stride, long long b_stride, long long i_stride,
                          void* stream) {
    check_shape("native_gr_post_multi", n_embd, hc);
    if (n_tok < 1) return;
    if (residual == nullptr || block_out == nullptr || inject == nullptr || output == nullptr)
        throw std::invalid_argument("native GR postops require non-null pointers");
    if (r_stride < 0 || b_stride < 0 || i_stride < 0)
        throw std::invalid_argument("native_gr_post_multi requires non-negative token strides");
    need_grid_y("native_gr_post_multi", n_tok);
    const PcPost pc{n_embd,
                    hc,
                    1,
                    0,
                    1.0f / float(hc),
                    0,
                    r_stride,
                    b_stride,
                    i_stride,
                    addr(residual),
                    addr(block_out),
                    addr(inject),
                    addr(output)};
    Grid g;
    g.x = blocks(int64_t(n_embd) * hc);
    g.y = static_cast<uint32_t>(n_tok);
    launched(dispatch((Stream) stream, module_pipe("gr_post"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// native_gr_postops.cu's second multi entry: the same tokens at contiguous strides (post's layout per token).
void native_gr_post_multi(const float* residual, const float* block_out, const float* inject, float* output,
                          int n_embd, int hc, int n_tok, void* stream) {
    native_gr_post_multi(residual, block_out, inject, output, n_embd, hc, n_tok, int64_t(n_embd) * hc, n_embd, hc,
                         stream);
}

// gr.cu:393
void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
             const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws, float* mixed,
             float* inject, void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || ws.gated == nullptr || ws.lo == nullptr) {
        std::fprintf(stderr, "gr_read: GrWorkspace is not initialised (see gr_workspace_init)\n");
        std::exit(1);
    }
    if (ws.bytes < gr_workspace_bytes(s)) {
        std::fprintf(stderr, "gr_read: GrWorkspace is %zu bytes but this geometry needs %zu\n", ws.bytes,
                     gr_workspace_bytes(s));
        std::exit(1);
    }
    const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
    const int hc_dim = (int) (s.hc * s.n_embd);

    // One setting selects every projection in this call (gr.cu reads `native_mmvf` once, so a capture keeps
    // the selected kernels).  Without it gr.cu takes one of its two other branches - BF16 activations
    // through the workspace's xq/lq, or the FP32-activation variant - and neither is ported; `--native`,
    // which the rest of the ported decode chain already requires, is what selects this branch.
    if (!g_native_mmvf) {
        std::fprintf(stderr,
                     "gr_read: the %s activation path is not ported on Vulkan; run with --native\n",
                     g_fp32_activations ? "FP32" : "BF16");
        std::exit(1);
    }
    if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
        throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");

    native_gr_rms_norm_weighted(R, w_norm, ws.xn, n_embd, hc, eps, stream);
    bf16_gemv_fp32_mmvf(ws.xn, w_down, ws.lo, hc_dim, hc_lr, stream);
    native_gr_down_silu(ws.lo, hc_lr, hc, stream);
    bf16_gemv_fp32_mmvf(ws.lo, w_up, ws.gated, hc_lr, hc_dim, stream);
    // The existing null-injection contract identifies the final mixer.
    // Pinned qwen4exp uses fused HC pre for layers and the unfused graph for il=-1.
    native_gr_pre_gated(ws.xn, ws.gated, mixed, n_embd, hc, w_inject != nullptr, stream);
    // Absent for the final mixer, and then nothing is written - computing an injection nobody reads would be
    // a claim, not a convenience.
    if (w_inject != nullptr) bf16_gemv_fp32_mmvf(ws.xn, w_inject, inject, hc_dim, hc, stream);
    maybe_sync(stream);
}

// gr.cu:530
void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0) return;
    if (!g_native_mmvf) {
        std::fprintf(stderr,
                     "gr_write: the non-native scatter (gr_write_kernel) is not ported on Vulkan; run with --native\n");
        std::exit(1);
    }
    native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream);
    maybe_sync(stream);
}

// gr.cu:531 - the window's write: one launch over T tokens when the native MMVF path is on (the port's only
// path), else gr.cu's loop of the per-token call, which this backend refuses by name without --native.
void gr_write_multi(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
                    int n_tok, void* stream) {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0) return;
    if (!no_multi_gr() && g_native_mmvf && n_tok > 1) {
        native_gr_post_multi(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, n_tok, stream);
        maybe_sync(stream);
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_write(R + (size_t) t * hc_dim, block_out + (size_t) t * s.n_embd, inject + (size_t) t * s.hc, s,
                 R_out + (size_t) t * hc_dim, stream);
    }
}

}  // namespace strata::kernels
