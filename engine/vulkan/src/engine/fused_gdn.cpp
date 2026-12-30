// src/engine/fused_gdn.cpp - the GDN layer's fused chain on Vulkan.
//
//   kernels/cuda/fused_gdn.cu  fused_gdn_conv_l2    shaders/fused_gdn_conv_l2.comp
//   kernels/cuda/fused_gdn.cu  fused_gdn_ab          shaders/fused_gdn_ab.comp
//   kernels/cuda/fused_gdn.cu  fused_gdn_step_norm   shaders/fused_gdn_step_norm.comp
//
// These are the three kernels the GDN layer reaches under the native switches (--native sets
// native_gdn_enabled and native_bf16_projections; g_fused_gdn defaults true; the compiled geometry has
// d_conv 4 and state_size 128).  The projections around them are the dense GEMV seam (mmvq.cpp), and so are the quantizers.
//
// The non-fused and batched/prompt GDN kernels are not ported here: the switches above never select
// them on this backend, so they stay named aborts.
#include "strata/kernels/fused_gdn.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cmath>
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
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan fused GDN: %s\n", err.c_str());
            std::exit(1);
        }
        cache.emplace(name, p);
        return p;
    }
    std::fprintf(stderr, "vulkan fused GDN: shader '%s' is not in the embedded set\n", name);
    std::exit(1);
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
    need((a % 4) == 0, what, "the buffer address is not 4-byte aligned");
    return a;
}

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

struct PcConv {
    int32_t channels, qk_heads;
    float eps;
    int32_t pad0;
    uint64_t history, qkv, conv_w, h;
};
static_assert(sizeof(PcConv) == 48, "fused_gdn_conv_l2.comp's push block");

struct PcAb {
    int32_t n, h_v, pad0, pad1;
    uint64_t x, wa, wb, dt, ssm_a, gate, beta;
};
static_assert(sizeof(PcAb) == 72, "fused_gdn_ab.comp's push block");

struct PcStep {
    int32_t h_k, h_v, pad0, pad1;
    float eps;
    int32_t pad2;
    uint64_t state, q, k, v, gate, beta, z, gamma, y;
};
static_assert(sizeof(PcStep) == 96, "fused_gdn_step_norm.comp's push block");

}  // namespace

// fused_gdn.cu:133
void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    need(history != nullptr && qkv != nullptr && conv_w != nullptr && h != nullptr, "fused_gdn_conv_l2",
         "a buffer is null");
    need(channels > 0 && (channels % 128) == 0, "fused_gdn_conv_l2", "channels must be a positive multiple of 128");
    need(qk_heads >= 0 && qk_heads <= channels / 128, "fused_gdn_conv_l2",
         "qk_heads must be within the channel count");
    const PcConv pc{channels,
                    qk_heads,
                    eps,
                    0,
                    addr(history, "fused_gdn_conv_l2"),
                    addr(qkv, "fused_gdn_conv_l2"),
                    addr(conv_w, "fused_gdn_conv_l2"),
                    addr(h, "fused_gdn_conv_l2")};
    Grid g;
    g.x = static_cast<uint32_t>(channels / 128);
    launched("fused_gdn_conv_l2", dispatch((Stream) stream, module_pipe("fused_gdn_conv_l2"), &pc, sizeof pc,
                                           nullptr, 0, g, Grid{128, 1, 1}));
}

// fused_gdn.cu:144
// n_tok tokens at strides n_embd (x) and h_v (gate, beta) in one dispatch (fused_gdn_ab.comp n_tok, 1..8)
void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream, int n_tok);
void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    fused_gdn_ab(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, stream, 1);
}
void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream, int n_tok) {
    need(x != nullptr && w_alpha != nullptr && w_beta != nullptr && dt != nullptr && ssm_a != nullptr &&
             gate != nullptr && beta != nullptr,
         "fused_gdn_ab", "a buffer is null");
    need(n_embd > 0 && (n_embd % 8) == 0, "fused_gdn_ab", "n_embd must be a positive multiple of 8");
    need(h_v > 0, "fused_gdn_ab", "h_v must be positive");
    const PcAb pc{n_embd,
                  h_v,
                  n_tok,
                  0,
                  addr(x, "fused_gdn_ab"),
                  addr(w_alpha, "fused_gdn_ab"),
                  addr(w_beta, "fused_gdn_ab"),
                  addr(dt, "fused_gdn_ab"),
                  addr(ssm_a, "fused_gdn_ab"),
                  addr(gate, "fused_gdn_ab"),
                  addr(beta, "fused_gdn_ab")};
    Grid g;
    g.x = static_cast<uint32_t>((2 * h_v + 7) / 8);
    launched("fused_gdn_ab", dispatch((Stream) stream, module_pipe("fused_gdn_ab"), &pc, sizeof pc, nullptr, 0, g,
                                      Grid{256, 1, 1}));
}

// fused_gdn.cu:174
void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    need(state != nullptr && q != nullptr && k != nullptr && v != nullptr && gate != nullptr && beta != nullptr &&
             z != nullptr && gamma != nullptr && y != nullptr,
         "fused_gdn_step_norm", "a buffer is null");
    need(h_k > 0 && h_v > 0 && (h_v % h_k) == 0, "fused_gdn_step_norm", "h_k must divide h_v and both be positive");
    const PcStep pc{h_k,
                    h_v,
                    0,
                    0,
                    eps,
                    0,
                    addr(state, "fused_gdn_step_norm"),
                    addr(q, "fused_gdn_step_norm"),
                    addr(k, "fused_gdn_step_norm"),
                    addr(v, "fused_gdn_step_norm"),
                    addr(gate, "fused_gdn_step_norm"),
                    addr(beta, "fused_gdn_step_norm"),
                    addr(z, "fused_gdn_step_norm"),
                    addr(gamma, "fused_gdn_step_norm"),
                    addr(y, "fused_gdn_step_norm")};
    Grid g;
    g.x = static_cast<uint32_t>(h_v);
    launched("fused_gdn_step_norm", dispatch((Stream) stream, module_pipe("fused_gdn_step_norm"), &pc, sizeof pc,
                                             nullptr, 0, g, Grid{512, 1, 1}));
}


// verify_kernels.cu:1130 - the window's per-token form.  Its contract is exact ("Bitwise `fused_gdn_ab` per
// column"), and unlike the conv and the recurrence this one carries no state between tokens: the columns are
// independent, so the loop IS the multi form.
// The window's tokens in one dispatch, eight at a time (fused_gdn_ab.comp n_tok): each row's weights are read once
// for the tokens, and every token's gate and beta are the single-token call's bit for bit (the same fmas in the same
// order).  One dispatch a token, each re-reading the weights behind its own barrier, cost a 6-token window about
// 30 us a GDN layer on the 7900 XTX.  STRATA_VK_AB_MULTI=0 keeps the per-token calls.
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_tok <= 0) return;
    static const bool multi = [] { const char* e = std::getenv("STRATA_VK_AB_MULTI"); return !(e && e[0] == '0'); }();
    if (!multi) {
        for (int t = 0; t < n_tok; ++t)
            fused_gdn_ab(x + (size_t) t * (size_t) n_embd, w_alpha, w_beta, dt, ssm_a, gate + (size_t) t * (size_t) h_v,
                         beta + (size_t) t * (size_t) h_v, n_embd, h_v, stream);
        return;
    }
    for (int t0 = 0; t0 < n_tok; t0 += 8)
        fused_gdn_ab(x + (size_t) t0 * (size_t) n_embd, w_alpha, w_beta, dt, ssm_a, gate + (size_t) t0 * (size_t) h_v,
                     beta + (size_t) t0 * (size_t) h_v, n_embd, h_v, stream, std::min(8, n_tok - t0));
}

}  // namespace strata::kernels
