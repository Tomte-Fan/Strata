// src/engine/row_top_prob.cpp - the verify window's top-token probability on Vulkan.
//
//   kernels/cuda/verify_kernels.cu  row_top_prob_kernel        shaders/row_top_prob.comp
//   kernels/cuda/verify_kernels.cu  row_top_prob_split_kernel  this call (see below)
//   kernels/cuda/verify_kernels.cu  row_top_prob_scratch_bytes 0 (see below)
//
// `row_top_prob` answers, for each row of the window's head logits, the softmax probability of the token the
// draft picked: s = sum over the row of exp(logit - logit[id]), probs = 1 / s.  One workgroup a row, 1,024
// threads, the 32-lane XOR tree and the warp sums in ascending order - the CUDA kernel's own order, which the
// device gate transcribes and compares.
//
// THE SPLIT FORM IS THE NON-CUDA ANSWER, NOT A PORT.  `row_top_prob_split` is CUDA's multi-block variant of the
// same sum (34 seams above it); verify_kernels.cu's own `#else` branch - every backend without those kernels,
// HIP included - defines it as `row_top_prob(...)`, and its header says the split runs only where
// `multi_block_head_ops()` is true.  This backend answers false there (verify_policy.cpp), so the split call is
// never taken on the window's path; it is spelled out here as the same call rather than left to abort, so a
// caller that asks anyway gets the one-block result instead of a named abort for a kernel it does not need.
// `row_top_prob_scratch_bytes` is 0 for the same reason: with no split kernel there is no per-row scratch, and
// that is exactly what the CUDA file's `#else` branch returns.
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
        if (std::strcmp(shader_info(i).name, "row_top_prob") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan row_top_prob: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan row_top_prob: shader 'row_top_prob' is not in the embedded set\n");
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "row_top_prob: %s is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

// row_top_prob.comp's push block
struct PcTopProb {
    int32_t n_vocab, pad0;
    uint64_t logits, ids, probs;
};
static_assert(sizeof(PcTopProb) == 32, "row_top_prob.comp's push block");

void launched(Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "row_top_prob launch: dispatch failed (%d)\n", int(e));
    std::exit(1);
}

}  // namespace

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    if (n_rows <= 0) return;
    if (n_vocab <= 0) {
        std::fprintf(stderr, "row_top_prob: n_vocab must be positive\n");
        std::exit(1);
    }
    if (logits == nullptr || ids == nullptr || probs == nullptr) {
        std::fprintf(stderr, "row_top_prob: logits, ids and probs are required device pointers\n");
        std::exit(1);
    }
    if (n_rows > 65535) {
        std::fprintf(stderr, "row_top_prob: n_rows exceeds Vulkan's minimum grid-x bound (65535)\n");
        std::exit(1);
    }
    const PcTopProb pc{n_vocab, 0, addr(logits, "logits"), addr(ids, "ids"), addr(probs, "probs")};
    Grid g;
    g.x = static_cast<uint32_t>(n_rows);
    launched(dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{1024, 1, 1}));
}

uint64_t row_top_prob_scratch_bytes(int) {
    return 0;   // no split kernel: the one-block form needs no per-row scratch (verify_kernels.cu's #else)
}

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}

}  // namespace strata::kernels
