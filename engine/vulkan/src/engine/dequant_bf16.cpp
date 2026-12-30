// src/engine/dequant_bf16.cpp - native GGUF blocks to BF16 on Vulkan (the prompt path): the prompt's
// quantized-weight images, kernels/cuda/dequant_bf16.cu's group32<> for the pack's six dense formats.
//
// Ported: `dequant_bf16_supported` and `dequant_bf16` (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) over
// shaders/pf_dequant.comp, one thread a 32-element group, bitwise against the CUDA's group32 transcription in
// tests/vk_dequant_test.cpp.
//
// Also `dequant_f16`, the same shader with FP16 outputs (round to nearest even, CUDA's put<H16>) and the IQ formats
// through iq_dequant_f16, as dequant_bf16.cu:491 routes them.  It is what Gemm::native multiplies: the prompt's
// activations reach a native projection as FP16 (m.mixed_h), on CUDA and HIP alike.
//
// NOT ported: `dequant_f16_ld` and `dequant_f32` (the gfx103x/S23 routes), the
// `dequant_set_wide` switch (a Pascal store-width variant with the same output), and the formats this backend's
// loader never serves (Q4_0, Q5_0, Q3_K, Q2_0): `dequant_bf16_supported` answers false for them, which is the
// same set `native_mmvq_supported` answers for the decode path.
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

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
            std::fprintf(stderr, "vulkan dequant_bf16: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan dequant_bf16: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a)) {
        std::fprintf(stderr, "%s: a pointer is not a live device allocation\n", what);
        std::exit(1);
    }
    return a;
}

// block elements / block bytes, dequant_bf16.cu:330's table for the six
bool geometry(int type, int& be, int& bb) {
    switch (type) {
        case 8: be = 32; bb = 34; return true;
        case 12: be = 256; bb = 144; return true;
        case 13: be = 256; bb = 176; return true;
        case 14: be = 256; bb = 210; return true;
        case 20: be = 32; bb = 18; return true;
        case 23: be = 256; bb = 136; return true;
        default: return false;
    }
}

struct PcDq {
    int32_t type, gpr, out_f16, pad1;
    int64_t rows, row0, cols, row_bytes;
    uint64_t blocks, dst;
};
static_assert(sizeof(PcDq) == 64, "pf_dequant.comp's push block");

}  // namespace

// dequant_bf16.cu: the same six formats (plus the ones this backend's loader does not serve)
bool dequant_bf16_supported(int ggml_type) noexcept {
    int be = 0, bb = 0;
    return geometry(ggml_type, be, bb);
}

namespace {
void run_dequant(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream, int out_f16, const char* what) {
    int be = 0, bb = 0;
    if (!geometry(ggml_type, be, bb) || cols % be != 0 || rows <= 0 || row0 < 0) {
        std::fprintf(stderr, "%s: unsupported type %d or shape %lld x %lld (row0 %lld)\n", what, ggml_type,
                     (long long) rows, (long long) cols, (long long) row0);
        std::exit(1);
    }
    if (blocks == nullptr || out == nullptr) {
        std::fprintf(stderr, "%s: a null pointer\n", what);
        std::exit(1);
    }
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32, total = rows * gpr;
    if (total > INT_MAX || cols > INT_MAX || row_bytes > INT_MAX) {
        std::fprintf(stderr, "%s: the shape exceeds the int32 push fields\n", what);
        std::exit(1);
    }
    const PcDq pc{ggml_type, int32_t(gpr), out_f16, 0, rows, row0, cols, row_bytes, addr(blocks, what), addr(out, what)};
    Grid g;
    g.x = uint32_t((cols / 2 + 255) / 256);   // a thread a word of the row (pf_dequant.comp)
    g.y = uint32_t(rows < 65535 ? rows : 65535);
    const Error e = dispatch((Stream) stream, module_pipe("pf_dequant"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}
// dequant_bf16.cu:483: the formats dequant_f16 hands to iq_dequant_f16
bool iq_only(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29; }
}  // namespace

// dequant_bf16.cu:429
void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    run_dequant(ggml_type, blocks, row0, rows, cols, out, stream, 0, "dequant_bf16");
}

// dequant_bf16.cu:491
void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (iq_only(ggml_type)) {
        const size_t rb = iq_row_bytes(ggml_type, cols);
        if (rb == 0) {
            std::fprintf(stderr, "dequant_f16: type %d has no FP16 dequantizer on this backend\n", ggml_type);
            std::exit(1);
        }
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * rb, rows * cols, out, stream);
        return;
    }
    run_dequant(ggml_type, blocks, row0, rows, cols, out, stream, 1, "dequant_f16");
}

}  // namespace strata::kernels
