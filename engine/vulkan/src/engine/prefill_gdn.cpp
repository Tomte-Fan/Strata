// src/engine/prefill_gdn.cpp - the GDN layer's chunk kernels on Vulkan:
// prefill::gdn_gates, prefill::gdn_conv (the conv, the history and the q/k heads' L2 norm), the recurrence
// (prefill::gdn_recurrence with its output norm, and the state-only form) over shaders/pf_gdn.comp.
//
// kernels/prefill/kernels.cu's default path for a chunk larger than 64 tokens is the tiled conv, the history
// kernel and gdn_l2_kernel; this port runs the SERIAL conv (one thread a channel walking the chunk), which the
// CUDA's own comment records as the same expression per element - hence the same bits - and then the same history
// and L2 launches.
//
// The recurrence is `gdn_rec_cols_kernel` + `gdn_out_norm_kernel`, the pair every other CUDA variant in that
// dispatch documents itself bit-identical to (the pipelined loads, the key-head form): one block a (head, quarter
// of the columns), the state's 32 rows in registers, and the per-head norm in its own kernel.  The state-only form
// is the same first launch without the norm, exactly as the CUDA's `with_out` false path runs it.
//
// `y` holds the recurrence's UNNORMALIZED output after either entry point: the norm kernel writes only `y16` (its
// CUDA comment: "the FP32 normalized value is not stored: nothing reads it").
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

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

constexpr int C = (int) strata::core::kCompiledGeometry.ssm_conv_channels;   // 10240
constexpr int HK = (int) strata::core::kCompiledGeometry.ssm_k_heads;         // 16 k heads, so 32 q/k heads
constexpr int HV = (int) strata::core::kCompiledGeometry.ssm_v_heads;         // 48
constexpr int S = (int) strata::core::kCompiledGeometry.ssm_state_size;       // 128 (the head width)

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
            std::fprintf(stderr, "vulkan prefill gdn: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill gdn: shader '%s' is not in the embedded set\n", name);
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

struct PcGdn {
    int32_t mode, HV, C, pad0;
    int64_t T, HK, ld16;
    float eps;
    int32_t pad1;
    uint64_t a, b, c, d, e;
};
static_assert(sizeof(PcGdn) == 88, "pf_gdn.comp's push block");
static_assert(S == 128, "pf_gdn.comp's S: the head width and the recurrence's row count");

void run(PcGdn pc, Grid g, const char* what, void* stream) {
    const Error e = dispatch((Stream) stream, module_pipe("pf_gdn"), &pc, sizeof pc, nullptr, 0, g, Grid{128, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

}  // namespace

// kernels.cu: the gates
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T <= 0) return;
    PcGdn pc{};
    pc.mode = 0;
    pc.HV = HV;
    pc.C = C;
    pc.T = T;
    pc.a = addr(ab, "gdn_gates");
    pc.b = addr(dt, "gdn_gates");
    pc.c = addr(ssm_a, "gdn_gates");
    pc.d = addr(gate, "gdn_gates");
    pc.e = addr(beta, "gdn_gates");
    Grid g;
    g.x = uint32_t((T * HV + 127) / 128);
    run(pc, g, "prefill/gdn_gates", stream);
}

// kernels.cu: the conv over the chunk, its history, then the q/k heads' L2 norm
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    if (T <= 0) return;
    PcGdn pc{};
    pc.HV = HV;
    pc.C = C;
    pc.T = T;
    pc.HK = HK;
    pc.eps = eps;

    // 1. the conv (the serial form: same expression per element as the tiled one)
    pc.mode = 1;
    pc.a = addr(history, "gdn_conv");
    pc.b = addr(qkv, "gdn_conv");
    pc.c = addr(conv_w, "gdn_conv");
    pc.d = addr(h, "gdn_conv");
    Grid g1;
    g1.x = uint32_t((C + 127) / 128);
    run(pc, g1, "prefill/gdn_conv", stream);

    // 2. the history after the chunk (the conv above read the old one)
    pc.mode = 2;
    pc.a = addr(history, "gdn_conv");
    pc.b = addr(qkv, "gdn_conv");
    run(pc, g1, "prefill/gdn_conv/hist", stream);

    // 3. the q/k heads' L2 norm, block (head, token)
    pc.mode = 3;
    pc.a = addr(h, "gdn_conv");
    Grid g3;
    g3.x = uint32_t(2 * HK);
    g3.y = uint32_t(T);
    run(pc, g3, "prefill/gdn_conv/l2", stream);
}

// kernels.cu: the recurrence over the chunk, then its output norm (or the state alone)
static void recurrence_impl(float* state, const float* h, const float* gate, const float* beta, const float* z,
                            const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                            int64_t ld16, bool with_out) {
    if (T <= 0) return;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    // the norm's 16-bit output is written as 32-bit words: the row stride must keep a row word-aligned
    if ((ld16 % 2) != 0) {
        std::fprintf(stderr, "gdn_recurrence: ld16 %lld is odd, so y16's rows are not word-aligned\n",
                     (long long) ld16);
        std::exit(1);
    }
    PcGdn pc{};
    pc.HV = HV;
    pc.C = C;
    pc.T = T;
    pc.HK = HK;   // 16 k heads, so 32 q/k heads: the q/k half of h is 2*HK*S wide
    pc.ld16 = ld16;
    pc.eps = eps;

    // 1. the recurrence: block (head, quarter), 4 row groups x 32 columns
    pc.mode = 4;
    pc.a = addr(state, "gdn_recurrence");
    pc.b = addr(h, "gdn_recurrence");
    pc.c = addr(gate, "gdn_recurrence");
    pc.d = addr(beta, "gdn_recurrence");
    pc.e = addr(y, "gdn_recurrence");
    Grid g4;
    g4.x = uint32_t(HV * 4);   // HV heads, four column quarters each
    run(pc, g4, "prefill/gdn_recurrence", stream);

    // 2. the output norm: block (t, head) over the head's 128 columns
    if (!with_out) return;
    pc.mode = 5;
    pc.a = addr(y, "gdn_recurrence/norm");
    pc.b = addr(z, "gdn_recurrence/norm");
    pc.c = addr(gamma, "gdn_recurrence/norm");
    pc.d = addr(y16, "gdn_recurrence/norm");
    Grid g5;
    g5.x = uint32_t(T);
    g5.y = uint32_t(HV);
    run(pc, g5, "prefill/gdn_recurrence/norm", stream);
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    recurrence_impl(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true);
}

void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    recurrence_impl(state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T, stream, 0, /*with_out=*/false);
}

}  // namespace strata::prefill
