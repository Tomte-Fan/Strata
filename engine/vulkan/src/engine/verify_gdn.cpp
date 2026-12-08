// src/engine/verify_gdn.cpp - the verify window's GDN kernels on Vulkan: gdn_conv_l2_multi and
// gdn_conv_commit over shaders/vw_gdn.comp.
//
// Both are verify_kernels.cu's own bodies.  `gdn_conv_l2_multi`'s contract is "Bitwise fused_gdn_conv_l2 per
// token" - but the history is NOT advanced by each token (the window reads it as a snapshot and only `commit`
// writes it), so this is a kernel rather than a loop of the per-token read: a loop would advance the history
// between tokens and change every later token's conv.
#include "strata/kernels/verify_kernels.hpp"

#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

constexpr int S = 128;   // the head width: one block a slice, 128 threads

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "vw_gdn") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan verify gdn: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan verify gdn: shader 'vw_gdn' is not in the embedded set\n");
        std::exit(1);
    }
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) refuse(what, "a pointer is not a 4-byte aligned device allocation");
    return a;
}

struct PcGdnV {
    int32_t mode, C, qk_heads, t_begin, commit, pad0;
    float eps;
    int32_t pad1;
    int64_t hist_stride, qkv_stride;   // mode 2 (the window's layers) in floats
    uint64_t hist, qkv, w, h, nkeep;
};
static_assert(sizeof(PcGdnV) == 88, "vw_gdn.comp's push block");

void run(PcGdnV pc, Grid g, const char* what, void* stream) {
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{S, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

}  // namespace

// verify_kernels.cu:1134
void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    const char* what = "gdn_conv_l2_multi";
    if (history == nullptr || qkv == nullptr || conv_w == nullptr || h == nullptr)
        refuse(what, "invalid arguments");
    if (channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || (commit && (n_tok != 1 || t_begin != 0)))
        refuse(what, "invalid arguments");
    PcGdnV pc{};
    pc.mode = 0;
    pc.C = channels;
    pc.qk_heads = qk_heads;
    pc.t_begin = t_begin;
    pc.commit = commit ? 1 : 0;
    pc.eps = eps;
    pc.hist = addr(history, what);
    pc.qkv = addr(qkv, what);
    pc.w = addr(conv_w, what);
    pc.h = addr(h, what);
    Grid g;
    g.x = static_cast<uint32_t>(channels / S);
    g.y = static_cast<uint32_t>(n_tok);
    run(pc, g, what, stream);
}

// verify_kernels.cu:1137 (gdn_conv_commit_kernel)
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    if (channels <= 0) return;
    const char* what = "gdn_conv_commit";
    PcGdnV pc{};
    pc.mode = 1;
    pc.C = channels;
    pc.hist = addr(history, what);
    pc.qkv = addr(qkv, what);
    pc.nkeep = addr(n_keep, what);
    Grid g;
    g.x = static_cast<uint32_t>((channels + S - 1) / S);
    run(pc, g, what, stream);
}

// verify_kernels.cu:1178's first launch (gdn_conv_commit_layers_kernel): the same body as gdn_conv_commit, one
// grid.y a layer, each layer's history and qkv at its own stride (floats).  Internal: gdn_commit_layers below is
// the seam that pairs it with the step commit.
static void gdn_conv_commit_layers(float* hist0, int64_t hist_stride, const float* qkv0, int64_t qkv_stride,
                                   int channels, int n_layers, const int32_t* n_keep, void* stream) {
    if (channels <= 0 || n_layers <= 0) return;
    const char* what = "gdn_conv_commit_layers";
    PcGdnV pc{};
    pc.mode = 2;
    pc.C = channels;
    pc.hist_stride = hist_stride;
    pc.qkv_stride = qkv_stride;
    pc.hist = addr(hist0, what);
    pc.qkv = addr(qkv0, what);
    pc.nkeep = addr(n_keep, what);
    Grid g;
    g.x = static_cast<uint32_t>((channels + S - 1) / S);
    g.y = static_cast<uint32_t>(n_layers);
    run(pc, g, what, stream);
}

// the step half, implemented beside gdn_step_norm_multi (verify_gdn_step.cpp): the commit's state-only body for
// the window's GDN layers, one grid.z a layer.
void gdn_step_commit_layers(float* state, int64_t state_stride, const float* h, int64_t h_stride, int conv_channels,
                            const float* gate, const float* beta, int64_t gb_stride, int h_k, int h_v, int n_layers,
                            const int32_t* n_keep, void* stream);

// verify_kernels.cu:1178 - the commit's two batched launches, and its own FALSE answers: the per-layer switch
// (STRATA_GDN_SPLIT / STRATA_GDN_COMMIT_SPLIT=0 / STRATA_DBG_GDN), a layer count or window past the bounds, a
// null n_keep, and the head divisibility.  A false answer makes verify.cpp run the per-layer loop instead.
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep,
                       void* stream) {
    static const bool per_layer = [] {
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
        return (sp && sp[0] == '1') || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
    }();
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    gdn_conv_commit_layers(state + conv_off, state_stride, qkv, qkv_stride, conv_channels, n_layers, n_keep, stream);
    gdn_step_commit_layers(state, state_stride, h, h_stride, conv_channels, gate, beta, gb_stride, h_k, h_v, n_layers,
                           n_keep, stream);
    return true;
}

}  // namespace strata::kernels
