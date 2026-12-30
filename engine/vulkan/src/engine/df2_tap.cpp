// src/engine/df2_tap.cpp - the verify window's layer taps on Vulkan: kernels::df2_tap_rows and kernels::df2_tap_gr
// (kernels/cuda/dflash2.cu:1640) over shaders/df2_tap.comp.  Before this port both were named aborts, so
// STRATA_TAP_FILE stopped the engine at the first window.
#include "strata/kernels/dflash2.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "df2_tap") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan df2_tap: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan df2_tap: shader 'df2_tap' is not in the embedded set\n");
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "df2_tap: %s is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

struct PcTap {
    uint64_t R, bo, inject, dst;
    int64_t R_stride, bo_stride, inj_stride, out_stride, n;
    int32_t hc, mode;
};
static_assert(sizeof(PcTap) == 80, "df2_tap.comp's push block");

void run(const PcTap& pc, int rows, const char* what, void* stream) {
    if (rows <= 0 || pc.n <= 0) return;
    if (rows > 65535) {
        std::fprintf(stderr, "%s: %d rows exceed Vulkan's minimum grid-y bound\n", what, rows);
        std::exit(1);
    }
    Grid g;
    g.x = uint32_t((pc.n + 255) / 256);
    g.y = uint32_t(rows);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

}  // namespace

// dflash2.cu:1665
void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride,
                float* out, int64_t out_stride, int rows, int64_t n_embd, int hc, void* stream) {
    const PcTap pc{addr(R, "R"), addr(bo, "bo"), addr(inject, "inject"), addr(out, "out"),
                   R_stride, bo_stride, inj_stride, out_stride, n_embd, hc, 1};
    run(pc, rows, "df2_tap_gr", stream);
}

// dflash2.cu:1994
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    const PcTap pc{addr(R, "R"), addr(R, "R"), addr(R, "R"), addr(out, "out"), 0, 0, 0, out_stride, n_embd, hc, 0};
    run(pc, rows, "df2_tap_rows", stream);
}

}  // namespace strata::kernels
