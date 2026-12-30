// src/engine/moe.cpp - the MoE block on Vulkan: the router, the shared expert and the combine.
//
//   kernels/cuda/native_router.cu  native_router_top10             shaders/router_top.comp
//   kernels/cuda/shared_expert.cu  shared_expert (native branch)    shaders/shexp.comp (+ mmvq.cpp's mmvq / swiglu_q8_1)
//   kernels/cuda/native_moe.cu     native_moe_combine              shaders/moe_combine.comp
//
// WHICH PATH A SESSION TAKES.  `--native <shards>` attaches the native forms to the pack's 300 projections, sets
// native_router (512 experts / k 10 - exactly the gate the layer asks for) and native_moe_combine.  So:
//   route      bf16_gemv_fp32_mmvf (batch 2) -> native_router_top10 (this file)
//   shared     the pack's native MMVQ gate/up/down + the fused q8_1 SwiGLU (mmvq.cpp), then the LEGACY scalar gate
//              (shared_expert.cu's double dot over the bf16 operands; `--native-bf16-extra` would take the
//              batch-2 MMVF instead) and its scale
//   combine    native_moe_combine's k10 float4 arithmetic
//
// REFUSED BY NAME: the canonical S-form projections (s2_gemv_q8 / s_gemv_q8_0_split / s_gemv_q8k_split) with
// their quantize_q8_0 / quantize_q8_K images, and the double-precision legacy SwiGLU - the first three are not
// ported (they are the dense GEMV seam's refused pair plus S4/S8), and no pack this backend loads leaves the shared expert
// non-native.  They are only reachable without the native forms, where the call aborts at the seam's name.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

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
            std::fprintf(stderr, "vulkan MoE: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan MoE: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0)
        throw std::invalid_argument("MoE: a pointer is not a 4-byte aligned device allocation");
    return a;
}

void launched(Error e) {
    if (e != kSuccess) throw std::runtime_error("MoE launch: dispatch failed");
}

uint32_t blocks(int64_t n) { return uint32_t((n + 255) / 256); }

bool overlaps(const void* a, size_t an, const void* b, size_t bn) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + bn && y < x + an;
}

struct PcRouter {
    int32_t n_tok, pad0, pad1, pad2;
    uint64_t logits, ids, weights;
};
static_assert(sizeof(PcRouter) == 40, "router_top.comp's push block");

struct PcCombine {
    int32_t n_embd, k, k10, has_shared, has_gate, pad0, pad1, pad2;
    uint64_t parts, weights, sh, dst, gate;
};
static_assert(sizeof(PcCombine) == 72, "moe_combine.comp's push block");

struct PcShexp {
    int32_t mode, n, pad0, pad1;
    uint64_t a, b, c;
};
static_assert(sizeof(PcShexp) == 40, "shexp.comp's push block");

// `rows`: mode 3 (sigmoid_scale_rows) scales that many rows of n, row t by sigmoid(b[t]), one grid-y row each
void shexp(int32_t mode, int32_t n, const float* a, const float* b, float* c, uint32_t grid, void* stream,
           uint32_t rows = 1) {
    const PcShexp pc{mode, n, 0, 0, addr(a), b != nullptr ? addr(b) : 0ull, c != nullptr ? addr(c) : 0ull};
    Grid g;
    g.x = grid;
    g.y = rows;
    launched(dispatch((Stream) stream, module_pipe("shexp"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

bool fused_swiglu_q81_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FUSED_SWIGLU_Q81");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

}  // namespace

// native_router.cu:218
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || logits == nullptr || ids == nullptr || weights == nullptr ||
        (reinterpret_cast<uintptr_t>(logits) & 3u) != 0 || (reinterpret_cast<uintptr_t>(ids) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0 || overlaps(logits, 512 * 4, ids, 40) ||
        overlaps(logits, 512 * 4, weights, 40) || overlaps(ids, 40, weights, 40))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    const PcRouter pc{1, 0, 0, 0, addr(logits), addr(ids), addr(weights)};
    Grid g;
    g.x = 1;   // <<<1, dim3(32, 8)>>>, flattened to 256 with subgroup 0 working
    launched(dispatch((Stream) stream, module_pipe("router_top"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// native_router.cu:228 - the same ten selection rounds for n_tok rows: route_multi launches (n_tok+7)/8 blocks of
// 8 rows and every row is a token, which here is one workgroup a token (one warp working).  The contract is the
// single-token call's per row ("the router's exact bits" per row), so this is that dispatch with n_tok rows and a
// row stride - one transcription, not a second kernel.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (n_tok < 1) return;
    if (!stream || logits == nullptr || ids == nullptr || weights == nullptr ||
        (reinterpret_cast<uintptr_t>(logits) & 3u) != 0 || (reinterpret_cast<uintptr_t>(ids) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0)
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    if (uint64_t(n_tok) > 65535ull) throw std::invalid_argument("native router (multi): n_tok past the grid bound");
    const PcRouter pc{n_tok, 0, 0, 0, addr(logits), addr(ids), addr(weights)};
    Grid g;
    g.x = static_cast<uint32_t>(n_tok);   // one workgroup a token (route_multi's row)
    launched(dispatch((Stream) stream, module_pipe("router_top"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// router_top10.cu: the generic router (softmax over every expert in double, a stable top-k, the renormalisation with
// ggml's clamp) for a shape other than the native router's 512 / 10 - Qwen4-35B-A3B's 256 / 8 on the q4_lite build.
// shaders/router_generic.comp, one workgroup a token; CUDA's own bounds (k <= 64, n_expert <= 512 a block) narrowed to
// the shader's: 65 .. 512 experts, k <= 32 (what HIP's fast kernel takes).
// shaders/router_generic_fast.comp (HIP's router_top10_fast_kernel: the same ids and weights bit for bit, without the
// serial sum and the barrier-per-step selection; 28 -> see vk_moe_test) by default; STRATA_VK_ROUTER_OLD=1 keeps
// router_generic.comp.  variant: 0 router_generic.comp, 1 the fast module, 2 the fast module with its serial sum forced.
static void router_generic_run(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                               int variant) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (!stream || n_expert < 65 || n_expert > 512 || k > 32 || n_tokens > 65535 ||
        (reinterpret_cast<uintptr_t>(logits) & 3u) != 0 || (reinterpret_cast<uintptr_t>(ids) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0)
        throw std::invalid_argument("router_top10: a stream, 65..512 experts, k <= 32, at most 65535 tokens and aligned buffers");
    struct PcGeneric {
        int32_t n_tok, n_expert, k, force_serial;   // force_serial: router_generic_fast.comp only (pad in router_generic.comp)
        uint64_t logits, ids, weights;
    };
    static_assert(sizeof(PcGeneric) == 40, "router_generic.comp's push block");
    const PcGeneric pc{n_tokens, n_expert, k, variant == 2 ? 1 : 0, addr(logits), addr(ids), addr(weights)};
    Grid g;
    g.x = static_cast<uint32_t>(n_tokens);
    launched(dispatch((Stream) stream, module_pipe(variant == 0 ? "router_generic" : "router_generic_fast"), &pc, sizeof pc,
                      nullptr, 0, g, Grid{256, 1, 1}));
}
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream) {
    static const bool old = [] { const char* e = std::getenv("STRATA_VK_ROUTER_OLD"); return e && e[0] == '1'; }();
    router_generic_run(logits, n_tokens, n_expert, k, ids, weights, stream, old ? 0 : 1);
}
bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                          int variant) {
    if (n_tokens <= 0 || n_expert < 65 || n_expert > 512 || k <= 0 || k > 32 || variant < 0 || variant > 2) return false;
    router_generic_run(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return true;
}

// native_moe.cu:203 - the window's n_tok rows: blockIdx.y is the token, so this is the single-token dispatch
// with grid.y = n_tok and every buffer advanced a row.  CUDA picks its float4 kernel for (k == 10, shared,
// n_embd % 4 == 0, 16-byte alignment); that kernel's own comment records it bitwise the scalar one, and the port
// carries the scalar arithmetic, so the choice is a vector width, not a different result.
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (n_tok < 1) return;
    if (!stream || n_embd <= 0 || n_embd > INT_MAX || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width and 1..15 experts");
    if (uint64_t(n_tok) > 65535ull) throw std::invalid_argument("native MoE combine (multi): n_tok past the grid bound");
    const size_t row = size_t(n_embd) * sizeof(float), parts_bytes = row * size_t(k) * size_t(n_tok);
    if (parts == nullptr || weights == nullptr || output == nullptr ||
        (reinterpret_cast<uintptr_t>(parts) & 3u) || (reinterpret_cast<uintptr_t>(weights) & 3u) ||
        (reinterpret_cast<uintptr_t>(output) & 3u) || overlaps(output, row * size_t(n_tok), parts, parts_bytes) ||
        overlaps(output, row * size_t(n_tok), weights, size_t(k) * size_t(n_tok) * 4) ||
        (shared != nullptr && overlaps(output, row * size_t(n_tok), shared, row * size_t(n_tok))))
        throw std::invalid_argument("native MoE combine (multi) requires aligned spans and disjoint output");
    PcCombine pc{};
    pc.n_embd = static_cast<int32_t>(n_embd);
    pc.k = static_cast<int32_t>(k);
    pc.k10 = 1;   // the k10 arithmetic (the float4 kernel's own, bitwise the scalar form's)
    pc.has_shared = shared != nullptr ? 1 : 0;
    pc.parts = addr(parts);
    pc.weights = addr(weights);
    pc.sh = shared != nullptr ? addr(shared) : 0ull;
    pc.dst = addr(output);
    Grid g;
    g.x = static_cast<uint32_t>((n_embd + 255) / 256);
    g.y = static_cast<uint32_t>(n_tok);
    launched(dispatch((Stream) stream, module_pipe("moe_combine"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// native_moe.cu:220 - the hits-gated form: the same combine over the residency plan's hit rows, with the shared
// row scaled by sigmoid(gate[tk]) and that product rounded on its own (CUDA's __fmul_rn by hand, #5100).
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (n_tok < 1) return;
    if (!stream || n_embd <= 0 || n_embd > INT_MAX || k < 1 || k > 15 || shared == nullptr || shared_gate == nullptr)
        throw std::invalid_argument("native MoE combine (hits, gated) requires a stream, width, 1..15 experts, tokens");
    if (uint64_t(n_tok) > 65535ull)
        throw std::invalid_argument("native MoE combine (hits, gated): n_tok past the grid bound");
    const size_t row = size_t(n_embd) * sizeof(float);
    if (hits == nullptr || weights == nullptr || output == nullptr || (reinterpret_cast<uintptr_t>(hits) & 3u) ||
        (reinterpret_cast<uintptr_t>(output) & 3u) ||
        overlaps(output, row * size_t(n_tok), hits, row * size_t(k) * size_t(n_tok)))
        throw std::invalid_argument("native MoE combine (hits, gated) requires aligned spans and a disjoint output");
    // EXTENTS, measured not assumed: the shader walks n_tok rows of k*n_embd floats from `hits`, n_tok*k from
    // `weights`, n_tok from `shared_gate` and n_tok*n_embd from `output`.  A short buffer is a device loss with no
    // message, so say which one is short and by how much.
    {
        auto need_room = [&](const void* p, uint64_t need, const char* what) {
            uint64_t room = 0;
            if (!allocation_range(p, nullptr, &room)) {
                std::fprintf(stderr, "native_moe_combine_multi_hits_gated: %s is not a device allocation\n", what);
                std::exit(1);
            }
            if (room < need) {
                std::fprintf(stderr,
                             "native_moe_combine_multi_hits_gated: %s holds %llu bytes, the %d-token launch reads "
                             "%llu (%lld over)\n",
                             what, (unsigned long long) room, n_tok, (unsigned long long) need,
                             (long long) (need - room));
                std::exit(1);
            }
        };
        need_room(hits, uint64_t(n_tok) * uint64_t(k) * uint64_t(n_embd) * 4u, "hits");
        need_room(weights, uint64_t(n_tok) * uint64_t(k) * 4u, "weights");
        need_room(shared, uint64_t(n_tok) * uint64_t(n_embd) * 4u, "shared");
        need_room(shared_gate, uint64_t(n_tok) * 4u, "shared_gate");
        need_room(output, uint64_t(n_tok) * uint64_t(n_embd) * 4u, "output");
    }
    PcCombine pc{};
    pc.n_embd = static_cast<int32_t>(n_embd);
    pc.k = static_cast<int32_t>(k);
    pc.k10 = 1;
    pc.has_shared = 1;
    pc.has_gate = 1;
    pc.parts = addr(hits);
    pc.weights = addr(weights);
    pc.sh = addr(shared);
    pc.dst = addr(output);
    pc.gate = addr(shared_gate);
    Grid g;
    g.x = static_cast<uint32_t>((n_embd + 255) / 256);
    g.y = static_cast<uint32_t>(n_tok);
    launched(dispatch((Stream) stream, module_pipe("moe_combine"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// native_moe.cu:181
void native_moe_combine(const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd,
                        int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > INT_MAX || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row = size_t(n_embd) * sizeof(float), parts_bytes = row * size_t(k);
    if (parts == nullptr || weights == nullptr || output == nullptr ||
        (reinterpret_cast<uintptr_t>(parts) & 3u) || (reinterpret_cast<uintptr_t>(weights) & 3u) ||
        (reinterpret_cast<uintptr_t>(output) & 3u) || overlaps(output, row, parts, parts_bytes) ||
        overlaps(output, row, weights, size_t(k) * 4) || (shared != nullptr && overlaps(output, row, shared, row)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    // native_moe.cu picks the float4 kernel for exactly this shape; this port writes the same per-component
    // arithmetic one column a thread, so the choice is only about which arithmetic, not about vector width.
    constexpr int KU = 10;
    const bool k10 = k == KU && shared != nullptr && (n_embd & 3) == 0 &&
                     (((reinterpret_cast<uintptr_t>(parts) | reinterpret_cast<uintptr_t>(shared) |
                        reinterpret_cast<uintptr_t>(output)) & 15u) == 0);
    PcCombine pc{};
    pc.n_embd = int32_t(n_embd);
    pc.k = int32_t(k);
    pc.k10 = k10 ? 1 : 0;
    pc.has_shared = shared != nullptr ? 1 : 0;
    pc.parts = addr(parts);
    pc.weights = addr(weights);
    pc.sh = shared != nullptr ? addr(shared) : 0ull;
    pc.dst = addr(output);
    Grid g;
    g.x = blocks(n_embd);
    launched(dispatch((Stream) stream, module_pipe("moe_combine"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// shared_expert.cu:292 (the non-SM60 branch: the engine's canonical path)
void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off, const SForm& up_form,
                   const uint8_t* up_codes, const float* up_scales, const float* up_off, const SForm& down_form,
                   const uint8_t* down_codes, const float* down_scales, const float* down_off,
                   const uint16_t* gate_inp_bf16, float* scratch, float* out, int64_t n_embd, int64_t n_ff, int tpr,
                   void* stream, const float* x_f32, const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = shared_expert_native_bf16_enabled();
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, int(n_embd), int(n_ff));
        if (native_up) native_mmvq_weight_bytes(native->up_type, int(n_embd), int(n_ff));
        if (native_down) native_mmvq_weight_bytes(native->down_type, int(n_ff), int(n_embd));
    }
    if (scratch == nullptr) {
        std::fprintf(stderr, "shared_expert: scratch is null; the caller owns it (see shared_expert_scratch_bytes)\n");
        std::exit(1);
    }
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    // WHICH ACTIVATION THIS PROJECTION WANTS, read from its own form (shared_expert.cu's lambda)
    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    // gate and up
    const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
    if ((native_gate || native_up) && !x_q8_1) {
        native_quantize_q8_1(x_f32, native->q8_1, int(n_embd), 1, stream);
        x_q8_1 = native->q8_1;
    }
    if (native_gate)
        native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, int(n_embd), int(n_ff), 1, stream);
    else
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    if (native_up)
        native_mmvq(native->up_type, native->up_data, x_q8_1, up, int(n_embd), int(n_ff), 1, stream);
    else
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);

    if (native_projection && native_down && fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, native->q8_1, int(n_ff), 1, stream);
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, int(n_ff), int(n_embd), 1, stream);
    } else {
        if (native_projection) {
            shexp(0, int32_t(n_ff), gate, up, gate, blocks(n_ff), stream);   // native_swiglu_kernel
        } else {
            std::fprintf(stderr,
                         "shared_expert: the canonical (non-native) SwiGLU is double-precision and not ported on "
                         "Vulkan; no loadable pack leaves the shared expert non-native\n");
            std::exit(1);
        }
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, int(n_ff), 1, stream);
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, int(n_ff), int(n_embd), 1, stream);
        } else if (down_form.act_kind == 1) {
            if ((n_ff % 256) != 0)
                throw std::invalid_argument("shared_expert: the down weight wants Q8_K but n_ff is not a multiple of 256");
            quantize_q8_K(gate, h_q8k, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
    }

    // the per-token scalar gate, then the multiply.  From `x`, the ORIGINAL hidden state.
    if (use_native) {
        bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
        shexp(3, int32_t(n_embd), out, g, nullptr, blocks(n_embd), stream);   // sigmoid_scale_rows
    } else {
        shexp(1, int32_t(n_embd), (const float*) x_bf16, (const float*) gate_inp_bf16, g, 1, stream);   // scalar_gate
        shexp(2, int32_t(n_embd), out, g, nullptr, blocks(n_embd), stream);                              // scale
    }
    if (stream == nullptr) (void) strata::gpu::device_synchronize();
}


// verify_kernels.cu / shared_expert.cu:248 - the window's shared expert: the same composition with `n_tok` rows.
// It composes the seams this port already gated (native_quantize_q8_1, native_mmvq, native_swiglu_quantize_q8_1
// and shexp's double-accumulated gate), which is what the CUDA's body is; the two paths it does not carry are
// refused by name rather than approximated.
static bool shexp_multi_type_ok(int t) {
    return t == 8 || t == 12 || t == 13 || t == 14 || t == 11 || t == 20 || t == 22 || t == 23 || t == 42;
}

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready,
#ifdef STRATA_WITH_LOOP
                         int lfuse, int loop_pass, int64_t loop_layer) {
    // the Looped adapter's LoRA on the shared expert: this build has no adapter (loop_adapter_stub.cpp refuses
    // --loop-adapter, and loop_adapter().lora() is null), so a pass index adds nothing here, as on CUDA without one
    (void) loop_pass;
    (void) loop_layer;
#else
                         int lfuse) {
#endif
    if (n_tok < 1 || n_tok > kVerifyMaxT || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens (16 in a wide build), native weights, "
                                    "scratch and a stream");
    if (lfuse != 0)
        throw std::invalid_argument("shared_expert_multi: STRATA_LFUSE hands the gate (or the gate/up pair) to the "
                                    "caller; this composition computes it");
    if (!shexp_multi_type_ok(nw.gate_type) || !shexp_multi_type_ok(nw.up_type) || !shexp_multi_type_ok(nw.down_type))
        throw std::invalid_argument("shared_expert_multi: a weight type this port's native_mmvq does not read");
    if (n_embd <= 0 || n_ff <= 0 || n_embd > INT_MAX || n_ff > INT_MAX)
        throw std::invalid_argument("shared_expert_multi: the dimensions are outside the int32 launch fields");

    // the activation's q8_1: the caller's (STRATA_VERIFY_QDEDUP) or the descriptor's, else quantized here
    const void* x_q8_1 = x_q8_1_ready != nullptr ? x_q8_1_ready : nw.x_q8_1;
    if (x_q8_1 == nullptr) {
        native_quantize_q8_1(x, nw.q8_1, int(n_embd), n_tok, stream);
        x_q8_1 = nw.q8_1;
    }
    native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, int(n_embd), int(n_ff), n_tok, stream);
    native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, int(n_embd), int(n_ff), n_tok, stream);
    native_swiglu_quantize_q8_1(gate, up, nw.q8_1, int(n_ff), n_tok, stream);
    native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, int(n_ff), int(n_embd), n_tok, stream);

    // the gate: the native bf16 GEMV over every row in one call then sigmoid_scale_rows (the CUDA's `native_bf16
    // && batch` branch, which is what this build's switch selects), else the per-token double-accumulated dot
    if (shared_expert_native_bf16_enabled()) {
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
        // sigmoid_scale_rows over EVERY row (until 2026-12-05 the grid had one row: rows 1.. of a multi-token window
        // kept the unscaled shared expert - a wrong second row, found with STRATA_WIN_TRACE against HIP)
        shexp(3, int32_t(n_embd), out, g, nullptr, blocks(n_embd), stream, uint32_t(n_tok));
    } else {
        for (int t = 0; t < n_tok; ++t) {
            shexp(1, int32_t(n_embd), reinterpret_cast<const float*>(x_bf16 + (size_t) t * (size_t) n_embd),
                  reinterpret_cast<const float*>(gate_inp_bf16), g + t, 1, stream);
            shexp(2, int32_t(n_embd), out + (size_t) t * (size_t) n_embd, g + t, nullptr, blocks(n_embd), stream);
        }
    }
}

}  // namespace strata::kernels
