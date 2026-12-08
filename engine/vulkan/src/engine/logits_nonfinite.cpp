// src/engine/logits_nonfinite.cpp - the verify window's non-finite logit guard on Vulkan.
//
//   kernels/cuda/verify_kernels.cu  logits_nonfinite_kernel  shaders/logits_nonfinite.comp
//
// #879: before the window's pick is used, each row of its head logits is scanned for a NaN or an infinity, and
// `flags[t * 16 + b]` is 1 when slice b of row t holds one.  The verify window allocates that array as PINNED
// MAPPED HOST memory and reads it from the CPU after the window (verify.cpp:5444), so the write goes through a
// descriptor binding rather than a buffer reference - the same route the sampler's destination and the doorbell
// publish take, because a host import here has no device address.
#include "strata/kernels/verify_kernels.hpp"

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
        if (std::strcmp(shader_info(i).name, "logits_nonfinite") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan logits_nonfinite: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan logits_nonfinite: shader 'logits_nonfinite' is not in the embedded set\n");
    std::exit(1);
}

void need(bool ok, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "logits_nonfinite_rows: %s\n", why);
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "logits_nonfinite_rows: %s is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

// logits_nonfinite.comp's push block
struct PcNonfinite {
    int32_t n, per_block;
    uint32_t flag_off;
    int32_t pad0;
    uint64_t logits;
};
static_assert(sizeof(PcNonfinite) == 24, "logits_nonfinite.comp's push block");
static_assert(kNonfiniteBlocks == 16, "logits_nonfinite.comp's NONFINITE_BLOCKS");

}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    if (logits == nullptr || flags == nullptr) {
        std::fprintf(stderr, "logits_nonfinite_rows: logits and flags are required pointers\n");
        std::exit(1);
    }
    need(n_rows <= 65535, "n_rows exceeds Vulkan's minimum grid-y bound (65535)");
    const void* flag_base = nullptr;
    uint64_t flag_off = 0;
    if (!buffer_base(flags, &flag_base, &flag_off) || (flag_off % 4u) != 0 || flag_off > 0xFFFFFFFFull) {
        std::fprintf(stderr,
                     "logits_nonfinite_rows: flags is not a 4-byte aligned device allocation or host import\n");
        std::exit(1);
    }
    const PcNonfinite pc{n, (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks, static_cast<uint32_t>(flag_off), 0,
                         addr(logits, "logits")};
    const void* binds[1] = {flag_base};
    Grid g;
    g.x = static_cast<uint32_t>(kNonfiniteBlocks);
    g.y = static_cast<uint32_t>(n_rows);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, binds, 1, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "logits_nonfinite_rows launch: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
