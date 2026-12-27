// src/engine/quantize_act.cpp - the Q8_0 activation quantizers on Vulkan (the hit path's intermediate).
//
//   kernels/cuda/quantize_act.cu  quantize_q8_0        s2_expert.comp mode 3, scaled = 0
//   kernels/cuda/quantize_act.cu  quantize_q8_0_scaled s2_expert.comp mode 3, scaled = 1
//
// They are NOT variants of one rule and that is why both are here: `quantize_q8_0` matches ggml's Q8_0 bytes
// (f32 d32, a DOUBLE quotient, rint's half-to-even, a -128 clamp), while `quantize_q8_0_scaled` matches this
// engine's own CPU reference (the f32 reciprocal, round half AWAY from zero, a -127 clamp, plus the fp32 scale
// array the CPU pool multiplies by).  A cache hit and a cache miss for the same expert must agree, so the hit
// path gets the second one.
//
// Q8_K is not here: nothing on this backend's hit path asks for it, and its 292-byte blocks belong to the
// canonical S-form path that stays a named abort.
#include "strata/kernels/quantize_act.hpp"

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

constexpr int QK = 32;   // Q8_0's block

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
            std::fprintf(stderr, "vulkan quantize_act: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan quantize_act: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr_of(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "%s: a pointer is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

struct PcS2 {
    int32_t mode, n, tok_div, scaled, H, FF, pad0, pad1;
    uint64_t blob, slot, dst, x_q8, x_scale, gate_up, hq8, hscale, buf, count, blob_bytes;
};
static_assert(sizeof(PcS2) == 120, "s2_expert.comp's push block");

void run_quantize(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream, const char* what) {
    if (n % QK != 0) {
        std::fprintf(stderr, "%s: n %lld is not a multiple of %d\n", what, (long long) n, QK);
        std::exit(1);
    }
    // the shader writes whole words; a 34-byte block only allows that when 34*(n/32) is a multiple of 4
    if (n % 64 != 0) {
        std::fprintf(stderr, "%s: n %lld must be a multiple of 64 (the word writer's bound)\n", what, (long long) n);
        std::exit(1);
    }
    const int64_t nb = n / QK;
    PcS2 pc{};
    pc.mode = 3;
    pc.n = int32_t(nb);
    pc.scaled = scales != nullptr ? 1 : 0;
    pc.buf = addr_of(x, what);
    pc.hq8 = addr_of(blocks, what);
    pc.hscale = scales != nullptr ? addr_of(scales, what) : 0;
    Grid g;
    g.x = uint32_t((nb + 7) / 8);
    const Error e = dispatch((Stream) stream, module_pipe("s2_expert"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

}  // namespace

// quantize_act.cu:320
void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    run_quantize(x, blocks, nullptr, n, stream, "quantize_q8_0");
}

// quantize_act.cu:341 (the warp rule, whose result the shader reproduces block for block)
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) {
    if (n <= 0) return;
    if (scales == nullptr) {
        std::fprintf(stderr, "quantize_q8_0_scaled: scales is null\n");
        std::exit(1);
    }
    run_quantize(x, blocks, scales, n, stream, "quantize_q8_0_scaled");
    if (stream == nullptr) (void) strata::gpu::device_synchronize();
}

}  // namespace strata::kernels
