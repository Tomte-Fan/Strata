// src/engine/bf16_gemv.cpp - bf16_gemv_fp32_mmvf on Vulkan (the unfused GR read's projection).
//
//   kernels/cuda/native_bf16.cu  bf16_gemv_fp32_mmvf  shaders/bf16_gemv.comp
//
// The single-token, contiguous BF16-weight / FP32-activation MMVF.  It is the pinned llama.cpp CUDA path the
// hyper-connection's native chain uses for all three of its projections (down, up, inject), and the shared
// expert, the PLE and the router reach the same CUDA entry point - so this seam is what those later ports
// build on rather than repeat.
//
// `mmvf_block_size` is transcribed below because the block size IS the accumulation stride: the shader always
// launches 256 threads and is told which 32..256 the CUDA launch would have used, so the xor tree sees the same
// operands in the same order.  The device gate is tests/vk_gr_test.cpp (a float64 host reference).
//
// The other entry points in bf16_gemv.hpp (the legacy BF16-activation `bf16_gemv`, `_split`, `_pair`, the
// multi-token and column variants) are not on this backend's decoded path and stay named aborts.
#include "strata/kernels/bf16_gemv.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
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
            std::fprintf(stderr, "vulkan bf16 GEMV: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan bf16 GEMV: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: a pointer is not a 4-byte aligned device allocation");
    return a;
}

void launched(Error e) {
    if (e != kSuccess) throw std::runtime_error("bf16_gemv_fp32_mmvf launch: dispatch failed");
}

// The push block, word for word bf16_gemv.comp's `layout(push_constant)`.
struct PcGemv {
    int32_t n_in;
    int32_t bs;
    uint64_t x, w, y;
};
static_assert(sizeof(PcGemv) == 32, "bf16_gemv.comp's push block");
struct PcGemvMulti {
    int32_t n_in;
    int32_t bs;
    uint64_t x, w, y;
    int32_t n_tok, ldx, ldy, pad;
};
static_assert(sizeof(PcGemvMulti) == 48, "bf16_gemv.comp's push block (BF16_MULTI)");

// native_bf16.cu:372, transcribed: the smallest block that needs the fewest passes over the pairs, ties going to
// the smaller block because the scan ascends and only a strict improvement replaces the best.
int32_t mmvf_block_size(int64_t n_in) {
    int32_t best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int32_t candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

// native_bf16.cu:478
void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > INT_MAX || n_out <= 0 || n_out > INT_MAX)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 || (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");

    const PcGemv pc{int32_t(n_in), mmvf_block_size(n_in), addr(x), addr(w), addr(y)};
    Grid g;
    g.x = static_cast<uint32_t>(n_out);   // one workgroup per output row, as native_bf16.cu's grid
    launched(dispatch((Stream) stream, module_pipe("bf16_gemv"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
    // native_bf16.cu's single-token entry never synchronises, including on a null stream; its callers' graph
    // capture depends on that, so this one does not either.
}


// native_bf16.cu: `ncols` columns and the multi-row form, both documented as "each column / every output bitwise
// equal to a bf16_gemv_fp32_mmvf call on it".  The one-launch weight read is a bandwidth choice, not another
// arithmetic, so the loops are that contract to the letter.
void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    if (ncols <= 0) return;
    for (int t = 0; t < ncols; ++t)
        bf16_gemv_fp32_mmvf(x + size_t(t) * size_t(n_in), w, y + size_t(t) * size_t(n_out), n_in, n_out, stream);
}

// bf16_gemv_multi (bf16_gemv.comp -DBF16_MULTI=1): the rows in one dispatch, each weight pair read once for all of
// them, every row's outputs the single call's bit for bit.  One dispatch a row re-read the matrix a row: the verify
// window's router (512 x 2560, 2.6 MB) six times a layer for six tokens.  STRATA_VK_MMVF_MULTI=0 keeps the loop.
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                               int64_t n_out, int n_tok, void* stream) {
    if (n_tok <= 0) return;
    if (n_tok > 8) throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows");
    static const bool multi = [] { const char* e = std::getenv("STRATA_VK_MMVF_MULTI"); return !(e && e[0] == '0'); }();
    const bool fits = n_in > 0 && (n_in & 1) == 0 && n_in <= INT_MAX && n_out > 0 && n_out <= INT_MAX && ldx > 0 &&
                      ldx <= INT_MAX && ldy > 0 && ldy <= INT_MAX && (ldx & 1) == 0 && x != nullptr && w != nullptr &&
                      y != nullptr && (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && (reinterpret_cast<uintptr_t>(w) & 3u) == 0 &&
                      (reinterpret_cast<uintptr_t>(y) & 3u) == 0;
    if (!multi || n_tok == 1 || !fits) {
        for (int t = 0; t < n_tok; ++t)
            bf16_gemv_fp32_mmvf(x + size_t(t) * size_t(ldx), w, y + size_t(t) * size_t(ldy), n_in, n_out, stream);
        return;
    }
    const PcGemvMulti pc{int32_t(n_in), mmvf_block_size(n_in), addr(x), addr(w), addr(y), n_tok, int32_t(ldx), int32_t(ldy), 0};
    Grid g;
    g.x = static_cast<uint32_t>(n_out);
    launched(dispatch((Stream) stream, module_pipe("bf16_gemv_multi"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

}  // namespace strata::kernels
