// src/engine/prefill_ple_batch.cpp - the PLE's batched postops on Vulkan:
// kernels::native_ple_postops_batch, the PLE block over a whole prompt chunk.
//
// kernels/cuda/native_ple_postops.cu's sequence: three `rms_rep` norms (the batch's gamma repeats every H rows - the
// ported norm_qsa module's grouped mode, the same 1024-lane reduction), the signed-sqrt gate (ple.cpp's ple_gate), the
// batched broadcast, the conv over the chunk with its residual, and the history's advance.
//
// `native_ple_postops_batch_snap` (the verify window's per-token history snapshots) is not ported: it is the
// window's, and stays a named abort.
#include "strata/kernels/native_ple_postops.hpp"

#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/ngram.hpp"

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

constexpr int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM, HIST = NG_HIST;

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
            std::fprintf(stderr, "vulkan PLE batch: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan PLE batch: shader '%s' is not in the embedded set\n", name);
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

struct PcPle {
    int32_t mode, T, pad0, pad1;
    int64_t n, d, h, hist;
    uint64_t a, b, c, dptr, e;
};
static_assert(sizeof(PcPle) == 88, "pf_ple.comp's push block");

void run(PcPle pc, uint32_t groups, const char* what, void* stream) {
    Grid g;
    g.x = groups == 0 ? 1 : groups;
    const Error e = dispatch((Stream) stream, module_pipe("pf_ple"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

uint32_t groups_for(int64_t count) {
    const int64_t b = (count + 255) / 256;
    return uint32_t(b <= 0 ? 1 : (b < 65535 ? b : 65535));
}

}  // namespace

// native_ple_postops.cu: the batch
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || key == nullptr || hidden == nullptr || value == nullptr || history == nullptr ||
        query_norm == nullptr || gated == nullptr || gate == nullptr)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");

    // the three rms_rep norms: gamma row = row % H (grouped), in place where the CUDA is in place
    native_qsa_rms_norm_grouped(key, w.norm_key, key, N, H, T * H, NG_RMS_EPS, stream);
    native_qsa_rms_norm_grouped(hidden, w.norm_query, query_norm, N, H, T * H, NG_RMS_EPS, stream);

    // the gate: ple.cpp's ple_gate, one workgroup a row (T * H rows now)
    {
        struct PcGateRow { float scale; int n_embd, pad0, pad1; uint64_t key, query, gate; } pc{
            1.0f / std::sqrt(float(N)), N, 0, 0, addr(key, "native_ple_postops_batch"),
            addr(query_norm, "native_ple_postops_batch"), addr(gate, "native_ple_postops_batch")};
        Grid g;
        g.x = uint32_t(T * H);
        const Error e = dispatch((Stream) stream, module_pipe("ple_gate"), &pc, sizeof pc, nullptr, 0, g, Grid{512, 1, 1});
        if (e != kSuccess) {
            std::fprintf(stderr, "native_ple_postops_batch/gate: dispatch failed (%d)\n", int(e));
            std::exit(1);
        }
    }

    PcPle pc{};
    pc.T = T;
    pc.n = N;
    pc.d = D;
    pc.h = H;
    pc.hist = HIST;

    pc.mode = 0;   // the broadcast
    pc.a = addr(value, "native_ple_postops_batch");
    pc.b = addr(gate, "native_ple_postops_batch");
    pc.c = addr(gated, "native_ple_postops_batch");
    run(pc, groups_for(int64_t(T) * D), "native_ple_postops_batch/broadcast", stream);

    native_qsa_rms_norm_grouped(gated, w.norm_conv, query_norm, N, H, T * H, NG_RMS_EPS, stream);

    pc.mode = 1;   // the conv + residual, in place into hidden
    pc.a = addr(history, "native_ple_postops_batch");
    pc.b = addr(query_norm, "native_ple_postops_batch");
    pc.c = addr(w.conv1d_f16, "native_ple_postops_batch");
    pc.dptr = addr(hidden, "native_ple_postops_batch");
    pc.e = addr(gated, "native_ple_postops_batch");
    run(pc, groups_for(int64_t(T) * D), "native_ple_postops_batch/conv", stream);

    pc.mode = 2;   // the history after the chunk
    pc.a = addr(history, "native_ple_postops_batch");
    pc.b = addr(query_norm, "native_ple_postops_batch");
    run(pc, groups_for(D), "native_ple_postops_batch/history", stream);
}

}  // namespace strata::kernels
