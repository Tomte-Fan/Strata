// src/engine/verify_gdn_step.cpp - the verify window's GDN recurrence on Vulkan:
// kernels::gdn_step_norm_multi over shaders/vw_gdn_step.comp.
//
// verify_kernels.hpp's contract: "Bitwise `fused_gdn_step_norm`" per token, with `n_keep == nullptr` reading the
// state and leaving it alone (the verify case) and a count running the first *n_keep tokens and writing it (the
// commit).  The inputs are the window's rows of `hbuf` (q | k | v), so the module reads one buffer rather than
// the per-token kernel's three.
#include "strata/kernels/verify_kernels.hpp"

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

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "vw_gdn_step") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan verify gdn step: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan verify gdn step: shader 'vw_gdn_step' is not in the embedded set\n");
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

struct PcStep {
    int32_t h_k, h_v, t_out_begin, has_keep;
    float eps;
    int32_t pad0;
    int32_t mode;   // 0 = gdn_step_norm_multi, 1 = gdn_step_commit_layers (grid.z = layer)
    int32_t pad1;
    int64_t T;
    int64_t state_stride, h_stride, gb_stride;   // mode 1 in floats
    uint64_t state, hbuf, gate, beta, z, gamma, y, nkeep;
};
static_assert(sizeof(PcStep) == 128, "vw_gdn_step.comp's push block");

}  // namespace

// verify_kernels.cu:1259 (the ALL_OUT = false, Q = false instantiation)
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out) {
    if (n_tok <= 0) return;
    const char* what = "gdn_step_norm_multi";
    if (state == nullptr || h == nullptr || gate == nullptr || beta == nullptr || z == nullptr || gamma == nullptr ||
        y == nullptr)
        refuse(what, "a buffer is null");
    if (xq_out != nullptr)
        refuse(what, "the q8_1 image of the window's output is the STRATA_QFUSE path (this module's Q variant), which "
                     "this port does not carry");
    // up to kVerifyLongT, as the CUDA one: a long window's second token group (--lookup-max-t, an MTP window past 8)
    // replays the state from the window's first token and writes the outputs from t_out_begin; the shader loops over
    // the tokens, so nothing is sized by the count
    if (n_tok > kVerifyLongT) refuse(what, "the window is longer than the long verify maximum");
    if (conv_channels != 128 * (2 * h_k + h_v))
        refuse(what, "conv_channels must be the geometry's 128 (2 h_k + h_v)");
    PcStep pc{};
    pc.h_k = h_k;
    pc.h_v = h_v;
    pc.t_out_begin = t_out_begin;
    pc.has_keep = n_keep != nullptr ? 1 : 0;
    pc.eps = eps;
    pc.T = n_tok;
    pc.state = addr(state, what);
    pc.hbuf = addr(h, what);
    pc.gate = addr(gate, what);
    pc.beta = addr(beta, what);
    pc.z = addr(z, what);
    pc.gamma = addr(gamma, what);
    pc.y = addr(y, what);
    pc.nkeep = n_keep != nullptr ? addr(n_keep, what) : 0ull;
    Grid g;
    g.x = static_cast<uint32_t>(h_v);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{512, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

// verify_kernels.cu:1178's second launch (gdn_step_commit_layers_kernel -> gdn_step_commit_body): the commit's
// STATE-ONLY body, one grid.z a GDN layer, each layer's state/h/gate/beta at its own stride.  No output is
// computed and z/gamma/y are never read (the shader's mode 1), which is what distinguishes it from the
// window's gdn_step_norm_multi above.  Internal: gdn_commit_layers (verify_gdn.cpp) is the seam.
void gdn_step_commit_layers(float* state, int64_t state_stride, const float* h, int64_t h_stride, int conv_channels,
                            const float* gate, const float* beta, int64_t gb_stride, int h_k, int h_v, int n_layers,
                            const int32_t* n_keep, void* stream) {
    if (n_layers <= 0) return;
    const char* what = "gdn_step_commit_layers";
    if (state == nullptr || h == nullptr || gate == nullptr || beta == nullptr || n_keep == nullptr)
        refuse(what, "a buffer is null");
    if (conv_channels != 128 * (2 * h_k + h_v))
        refuse(what, "conv_channels must be the geometry's 128 (2 h_k + h_v)");
    PcStep pc{};
    pc.mode = 1;
    pc.h_k = h_k;
    pc.h_v = h_v;
    pc.has_keep = 1;
    pc.state_stride = state_stride;
    pc.h_stride = h_stride;
    pc.gb_stride = gb_stride;
    pc.state = addr(state, what);
    pc.hbuf = addr(h, what);
    pc.gate = addr(gate, what);
    pc.beta = addr(beta, what);
    pc.nkeep = addr(n_keep, what);
    Grid g;
    g.x = static_cast<uint32_t>(h_v);
    g.z = static_cast<uint32_t>(n_layers);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{512, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

}  // namespace strata::kernels
