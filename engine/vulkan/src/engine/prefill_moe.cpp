// src/engine/prefill_moe.cpp - the prompt's MoE kernels on Vulkan:
// prefill::route, swiglu_interleaved, swiglu_split_f16, swiglu_pair, moe_combine, moe_combine16,
// moe_shared_init and moe_scatter_add over shaders/pf_moe.comp.
//
// The CUDA's `moe_combine` runs moe_combine4_kernel (four columns a thread, a float4 load a slot) whenever the
// three pointers are 16-byte aligned, which its own comment records as bitwise equal to moe_combine_kernel.  This
// port runs the scalar form: per element it is the same fma chain in the same k order, so the same bits, and the
// four-wide form is a bandwidth choice rather than a different arithmetic.
//
// `route` is the CUDA's route_kernel for a 512- or 256-expert router; any other width there falls back to
// kernels::router_top10, which this backend has not ported, so that case refuses by name instead of guessing.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/router_top10.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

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

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;      // 2560
constexpr int FFC = (int) strata::core::kCompiledGeometry.n_ff;      // 640
constexpr int KU = (int) strata::core::kCompiledGeometry.n_expert_used;   // 10 (pf_moe.comp's GEO_KU)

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
            std::fprintf(stderr, "vulkan prefill moe: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill moe: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        refuse(what, "a pointer is not a 4-byte aligned device allocation");
    }
    return a;
}

struct PcMoe {
    int32_t mode;
    int32_t C;            // the row width
    int32_t n_expert;     // route: 512 or 256
    int32_t interleaved;  // swiglu_split_f16
    int64_t T;            // tokens or rows
    int64_t n_ff;         // the SwiGLU width
    float eps;
    int32_t pad0;
    uint64_t a, b, c, d, e, f, g;
};
static_assert(sizeof(PcMoe) == 96, "pf_moe.comp's push block");

void run(PcMoe pc, Grid g, const char* what, void* stream) {
    const Error e = dispatch((Stream) stream, module_pipe("pf_moe"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

Grid blocks_for(int64_t n, int64_t per_block = 256) {   // ceil(n / per_block), at least one
    Grid g;
    const int64_t b = (n + per_block - 1) / per_block;
    g.x = uint32_t(b > 0 ? b : 1);
    return g;
}

}  // namespace

// kernels.cu: the native router, one warp a token
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, int64_t ld) {
    if (T <= 0) return;
    const char* what = "prefill/route";
    // ld: a logits row stride wider than n_expert, from HIP's R9700 concatenated router read (prefill.cpp rsh_cat_done),
    // which this backend's Gemm never takes; pf_moe.comp reads packed rows
    if (ld != 0 && ld != n_expert) refuse(what, "a logits row stride of " + std::to_string(ld) + " (packed rows only here)");
    if (n_expert != 512 && n_expert != 256) {   // kernels.cu: the generic router for any other count
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, KU, ids, weights, stream);
        return;
    }
    PcMoe pc{};
    pc.mode = 0;
    pc.n_expert = int32_t(n_expert);
    pc.T = T;
    pc.a = addr(logits, what);
    pc.b = addr(ids, what);
    pc.c = addr(weights, what);
    run(pc, blocks_for(T, 8), what, stream);
}

// kernels.cu: the interleaved gate/up (FFC wide), the Volta split form, and gate/up in two rows
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    const char* what = "prefill/swiglu_interleaved";
    PcMoe pc{};
    pc.mode = 1;
    pc.C = FFC;
    pc.n_ff = FFC;
    pc.T = n;
    pc.a = addr(gu, what);
    pc.b = addr(h16, what);
    run(pc, blocks_for((n * FFC + 1) / 2), what, stream);
}

void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream) {
    if (rows <= 0 || n_ff <= 0) return;
    const char* what = "prefill/swiglu_split_f16";
    PcMoe pc{};
    pc.mode = 2;
    pc.C = n_ff;
    pc.n_ff = n_ff;
    pc.interleaved = interleaved ? 1 : 0;
    pc.T = rows;
    pc.a = addr(gu, what);
    pc.b = addr(h16, what);
    run(pc, blocks_for((rows * int64_t(n_ff) + 1) / 2), what, stream);
}

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, bool* out_bf16) {
    if (out_bf16 != nullptr) *out_bf16 = false;   // FP16 out: the BF16 image is HIP's R9700 form
    if (n <= 0) return;
    const char* what = "prefill/swiglu_pair";
    PcMoe pc{};
    pc.mode = 3;
    pc.C = FFC;
    pc.n_ff = FFC;
    pc.T = n;
    pc.a = addr(g, what);
    pc.b = addr(u, what);
    pc.c = addr(h16, what);
    run(pc, blocks_for((n * FFC + 1) / 2), what, stream);
}

// kernels.cu: sum of the routed experts' rows, then the shared expert, gated by its sigmoid
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
    if (T <= 0) return;
    const char* what = "prefill/moe_combine";
    PcMoe pc{};
    pc.mode = 4;
    pc.C = N;
    pc.T = T;
    pc.a = addr(Dm, what);
    pc.b = addr(slot, what);
    pc.c = addr(w, what);
    pc.d = addr(shared, what);
    pc.e = addr(sg, what);
    pc.f = addr(bo, what);
    if (row_sd != nullptr) pc.g = addr(row_sd, what);
    run(pc, blocks_for(T * int64_t(N)), what, stream);
}

void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg,
                   float* bo, int64_t T, void* stream) {
    if (T <= 0) return;
    const char* what = "prefill/moe_combine16";
    PcMoe pc{};
    pc.mode = 5;
    pc.C = N;
    pc.T = T;
    pc.a = addr(Dm16, what);
    pc.b = addr(slot, what);
    pc.c = addr(w, what);
    pc.d = addr(shared, what);
    pc.e = addr(sg, what);
    pc.f = addr(bo, what);
    run(pc, blocks_for(T * int64_t(N)), what, stream);
}

void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
    const char* what = "prefill/moe_shared_init";
    PcMoe pc{};
    pc.mode = 6;
    pc.C = N;
    pc.T = T;
    pc.a = addr(shared, what);
    pc.b = addr(sg, what);
    pc.c = addr(acc, what);
    run(pc, blocks_for(T * int64_t(N)), what, stream);
}

void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0) return;
    const char* what = "prefill/moe_scatter_add";
    PcMoe pc{};
    pc.mode = 7;
    pc.C = N;
    pc.T = n_u;
    pc.a = addr(Dm, what);
    pc.b = addr(u_tok, what);
    pc.c = addr(u_off, what);
    pc.d = addr(u_rows, what);
    pc.e = addr(u_w, what);
    pc.f = addr(acc, what);
    Grid g;
    g.x = uint32_t(n_u);
    g.y = uint32_t((N + 255) / 256);
    run(pc, g, what, stream);
}

}  // namespace strata::prefill
