// src/engine/elementwise.cpp - the scalar and RMS-norm passes on Vulkan.
//
// Ported (each a transcription of its CUDA kernel, see the shader headers):
//   elementwise.cu  scale_inplace (elementwise.comp mode 0), add_inplace (mode 1), silu_inplace (silu.comp,
//                   float64 as CUDA computes it)
//   elementwise.cu  rms_norm_weighted (rms_norm.comp: one warp per row, 32-lane tree pinned by the runtime)
//   native_qsa.cu   native_qsa_rms_norm_weighted (norm_qsa.comp mode 0), native_qsa_rms_norm_grouped (mode 1)
//   verify_kernels.cu add_streams_broadcast (elementwise.comp mode 2)
//
// Every one of these is a pure map: no cross-row dependency, no atomics, and the reductions are the CUDA trees
// lane for lane, so the device gate compares every element for bitwise equality rather than a tolerance.
//
// **A NULL STREAM SYNCS, as it does on CUDA.**  elementwise.cu's `sync_if_needed` turns a null stream into
// `cudaDeviceSynchronize()`, because these calls' callers read the result on the host straight away.  The Vulkan
// runtime's default stream is asynchronous, so the same call here calls device_synchronize() - otherwise the
// port would be faster and wrong, which is the worst pair.
#include "strata/kernels/elementwise.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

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
            std::fprintf(stderr, "vulkan elementwise: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan elementwise: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

void need(bool ok, const char* what, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s: %s\n", what, why);
        std::exit(1);
    }
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    need(device_address(p, &a), what, "the buffer is not a live device allocation with a device address");
    return a;
}

// The push block, word for word elementwise.comp's `layout(push_constant)`.
struct PcElementwise {
    int32_t mode;
    int32_t hc;
    float s;
    int32_t n_tok;
    uint64_t n;
    uint64_t a, b, o;
};
static_assert(sizeof(PcElementwise) == 48, "elementwise.comp's push block");

struct PcSilu {
    uint64_t n;
    uint64_t a;
};
static_assert(sizeof(PcSilu) == 16, "silu.comp's push block");

struct PcBf16 {
    int32_t n;
    int32_t pad0;
    uint64_t x, y;
};
static_assert(sizeof(PcBf16) == 24, "bf16_bulk.comp's push block");

struct PcRms {   // int32 then int64s: std430 and C++ put the same implicit padding after has_w and eps
    int32_t has_w;
    int64_t rows;
    int64_t cols;
    float eps;
    uint64_t x, w;
};
static_assert(sizeof(PcRms) == 48, "rms_norm.comp's push block");

struct PcQsa {
    int32_t mode, cols, groups, block;
    float eps;
    int32_t pad0;
    uint64_t in, gamma, out;
};
static_assert(sizeof(PcQsa) == 48, "norm_qsa.comp's push block");

// The CUDA callers' contract, checked the same way the other ports check theirs: wrong arguments are a loud
// error, never a launch over the wrong span.
void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

void maybe_sync(void* stream) {
    if (stream == nullptr) (void) strata::gpu::device_synchronize();   // elementwise.cu's sync_if_needed
}

}  // namespace

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    need(uint64_t(n) <= 0xFFFFFFFFull, "scale_inplace", "n exceeds the 32-bit grid bound");
    const PcElementwise pc{0, 0, s, 0, uint64_t(n), addr(x, "scale_inplace"), 0, 0};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(n) + 255) / 256);
    launched("scale_inplace", dispatch((Stream) stream, module_pipe("elementwise"), &pc, sizeof pc, nullptr, 0, g,
                                       Grid{256, 1, 1}));
    maybe_sync(stream);
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    need(uint64_t(n) <= 0xFFFFFFFFull, "add_inplace", "n exceeds the 32-bit grid bound");
    const PcElementwise pc{1, 0, 0.0f, 0, uint64_t(n), addr(dst, "add_inplace"), addr(src, "add_inplace"), 0};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(n) + 255) / 256);
    launched("add_inplace", dispatch((Stream) stream, module_pipe("elementwise"), &pc, sizeof pc, nullptr, 0, g,
                                     Grid{256, 1, 1}));
    maybe_sync(stream);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok,
                           void* stream) {
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) return;
    need(uint64_t(n_embd) * uint64_t(hc) <= 0xFFFFFFFFull, "add_streams_broadcast",
         "n_embd * hc exceeds the 32-bit grid bound");
    need(n_tok <= 65535, "add_streams_broadcast", "n_tok exceeds the grid's y limit (65535)");
    const PcElementwise pc{2, hc, 0.0f, n_tok, uint64_t(n_embd), addr(h, "add_streams_broadcast"),
                           addr(e, "add_streams_broadcast"), addr(R, "add_streams_broadcast")};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(n_embd) * uint64_t(hc) + 255) / 256);
    g.y = static_cast<uint32_t>(n_tok);
    launched("add_streams_broadcast", dispatch((Stream) stream, module_pipe("elementwise"), &pc, sizeof pc, nullptr, 0,
                                               g, Grid{256, 1, 1}));
    maybe_sync(stream);
}

// elementwise.cu:174: one thread a word of two bf16 (see bf16_bulk.comp), with CUDA's null-stream sync.
void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    need(uint64_t(n) <= 0xFFFFFFFFull, "f32_to_bf16_bulk", "n exceeds the 32-bit grid bound");
    const PcBf16 pc{int32_t(n), 0, addr(x, "f32_to_bf16_bulk"), addr(y, "f32_to_bf16_bulk")};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(n) + 1) / 2 + 255) / 256;
    launched("f32_to_bf16_bulk", dispatch((Stream) stream, module_pipe("bf16_bulk"), &pc, sizeof pc, nullptr, 0, g,
                                          Grid{256, 1, 1}));
    maybe_sync(stream);
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    need(uint64_t(n) <= 0xFFFFFFFFull, "silu_inplace", "n exceeds the 32-bit grid bound");
    const PcSilu pc{uint64_t(n), addr(x, "silu_inplace")};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(n) + 255) / 256);
    launched("silu_inplace", dispatch((Stream) stream, module_pipe("silu"), &pc, sizeof pc, nullptr, 0, g,
                                      Grid{256, 1, 1}));
    maybe_sync(stream);
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const PcRms pc{(w != nullptr) ? 1 : 0, rows, cols, eps, addr(x, "rms_norm_weighted"),
                   w != nullptr ? addr(w, "rms_norm_weighted") : 0ull};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(rows) + 7) / 8);   // 8 warps a block; the shader guards the row
    launched("rms_norm_weighted", dispatch((Stream) stream, module_pipe("rms_norm"), &pc, sizeof pc, nullptr, 0, g,
                                           Grid{256, 1, 1}));
    maybe_sync(stream);
}

namespace {
// native_qsa.cu's launcher picks 256 threads below 1024 columns and 1024 at or above it, and that choice is the
// accumulation stride - see norm_qsa.comp's header.  The module is always launched at 1024 and told which.
void qsa_norm(int32_t mode, const float* input, const float* gamma, float* output, int n_cols, int groups,
              int n_rows, float epsilon, void* stream, const char* what) {
    need(std::isfinite(epsilon) && epsilon >= 0.0f, what, "epsilon must be finite and nonnegative");
    need(n_cols > 0 && n_rows > 0, what, "rows and columns must be positive");
    need((n_cols < 1024) || (n_cols % 32 == 0), what, "columns of 1024 or more must be a multiple of 32");
    const PcQsa pc{mode, n_cols, groups, n_cols < 1024 ? 256 : 1024, epsilon, 0, addr(input, what),
                   addr(gamma, what), addr(output, what)};
    Grid g;
    g.x = static_cast<uint32_t>(n_rows);
    launched(what, dispatch((Stream) stream, module_pipe("norm_qsa"), &pc, sizeof pc, nullptr, 0, g,
                            Grid{1024, 1, 1}));
}
}  // namespace

void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output, int n_cols, int n_rows,
                                  float epsilon, void* stream) {
    qsa_norm(0, input, gamma, output, n_cols, 1, n_rows, epsilon, stream, "native_qsa_rms_norm_weighted");
    maybe_sync(stream);
}

void native_qsa_rms_norm_grouped(const float* input, const float* gamma, float* output, int n_cols, int groups,
                                 int n_rows, float epsilon, void* stream) {
    need(groups >= 1, "native_qsa_rms_norm_grouped", "groups must be at least 1");
    qsa_norm(1, input, gamma, output, n_cols, groups, n_rows, epsilon, stream, "native_qsa_rms_norm_grouped");
    maybe_sync(stream);
}

}  // namespace strata::kernels
