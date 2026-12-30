// src/engine/ple.cpp - the PLE block on Vulkan: the per-layer-input embedding's device half.
//
//   kernels/cuda/ple.cu              ple_block (native key + native postops branches)
//                                    to_bf16_kernel / bf16_gemv_kernel  shaders/ple_legacy.comp
//                                    ple_history_advance                shaders/ple_history.comp
//                                    ple_iq4nl_dequant                  a flat map over a table row
//   kernels/cuda/native_ple_postops.cu native_ple_postops
//                                    gate_kernel                        shaders/ple_gate.comp
//                                    broadcast_kernel                   shaders/ple_broadcast.comp
//                                    conv_residual_kernel               shaders/ple_conv.comp
//                                    (the three per-stream norms are native_gr_rms_norm_weighted, gr.cpp)
//
// WHICH BRANCH A SESSION TAKES.  `--native <shards>` loads the native dense pack with the PLE key included
// and sets ple_set_native_postops(true), so a real session runs: the native Q8_1 key projection
// (native_quantize_q8_1 + native_mmvq), the legacy BF16 value projection (ple.cu's own double-accumulated
// kernel; `--native-bf16-extra` would replace it with the batch-2 MMVF), then native_ple_postops.
//
// WHAT IS REFUSED.  The LEGACY postops (ple.cu's gnorm/gate/bcast/conv/add3 kernels) are not transcribed:
// `--native` always selects the pinned ones, and there is no pack this backend can load that would not. The
// canonical S2 key projection (`quantize_q8_0` + `s2_gemv_q8`) is reached only without the native key, and
// those two seams stay named aborts - the call here is to the seam, so the abort names the kernel.
//
// The hash and the gather are HOST operations (ple_stage_token): what this file ports is the device half.
#include "strata/kernels/ple.hpp"

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"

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
            std::fprintf(stderr, "vulkan PLE: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan PLE: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) throw std::invalid_argument("PLE: a pointer is not a 4-byte aligned device allocation");
    return a;
}

uint64_t addr2(const void* p) {   // a span whose alignment requirement is 2 bytes (conv1d_f16)
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 2u) != 0) throw std::invalid_argument("PLE: a pointer is not a 2-byte aligned device allocation");
    return a;
}

void launched(Error e) {
    if (e != kSuccess) throw std::runtime_error("PLE launch: dispatch failed");
}

uint32_t blocks(int64_t n) { return uint32_t((n + 255) / 256); }

struct PcGate {
    float scale;
    int32_t n_embd, pad0, pad1;
    uint64_t key, query, gate;
};
static_assert(sizeof(PcGate) == 40, "ple_gate.comp's push block");

struct PcBroadcast {
    int32_t n_embd, hc, pad0, pad1;
    uint64_t value, gate, gated;
};
static_assert(sizeof(PcBroadcast) == 40, "ple_broadcast.comp's push block");

struct PcConv {
    int32_t n, pads[3];
    uint64_t history, normalized, weights, hidden, gated, conv, result;
};
static_assert(sizeof(PcConv) == 72, "ple_conv.comp's push block");

struct PcHistory {
    int32_t n, rows;
    uint64_t history, normalized;
};
static_assert(sizeof(PcHistory) == 24, "ple_history.comp's push block");

struct PcLegacy {
    int32_t mode, n_in, n_out, pad0;
    uint64_t x, w, y;
};
static_assert(sizeof(PcLegacy) == 40, "ple_legacy.comp's push block");

struct PcIq4 {
    int32_t n, head_dim, row_bytes, pad0;
    uint64_t raw, dst;
};
static_assert(sizeof(PcIq4) == 32, "ple_iq4nl.comp's push block");

struct Span {
    const void* p;
    size_t bytes;
};
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}

// ple_legacy.comp mode 0 and mode 1, ple.cu:188 / ple.cu:178
void legacy_to_bf16(const float* x, uint16_t* y, int n, void* stream) {
    if (n <= 0) return;
    if ((n & 1) != 0) throw std::invalid_argument("PLE to_bf16: the Vulkan writer pairs bf16 halves, so n must be even");
    const PcLegacy pc{0, n, 0, 0, addr(x), 0, addr(y)};
    Grid g;
    g.x = blocks(int64_t(n) / 2);   // one output word a thread
    launched(dispatch((Stream) stream, module_pipe("ple_legacy"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

void legacy_bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int n_in, int n_out, void* stream) {
    const PcLegacy pc{1, n_in, n_out, 0, addr(x), addr(w), addr(y)};
    Grid g;
    g.x = blocks(n_out);   // one thread per output row, as ple.cu's <<<n_out/256, 256>>>
    launched(dispatch((Stream) stream, module_pipe("ple_legacy"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

}  // namespace

// ple.cu:202-205 are the setters; switches.cpp owns them on this backend.

// ple.cu:207
void ple_history_advance(float* hist, const float* normalized, void* stream) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (overlaps({hist, (size_t) NG_HIST * NG_HC_DIM * sizeof(float)}, {normalized, (size_t) NG_HC_DIM * sizeof(float)}))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    const PcHistory pc{NG_HC_DIM, NG_HIST, addr(hist), addr(normalized)};
    Grid g;
    g.x = blocks(NG_HC_DIM);
    launched(dispatch((Stream) stream, module_pipe("ple_history"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

bool ple_block_available() { return true; }   // ple.cu:217 answers whether a device exists; every ported path needs one

// native_ple_postops.cu: the pinned arithmetic after both projections.  Same order, same aliases.
void native_ple_postops(const float* projected_key, const float* hidden, const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM;
    const Span inputs[] = {{projected_key, (size_t) D * 4}, {hidden, (size_t) D * 4}, {value, (size_t) N * 4},
                           {history, (size_t) NG_HIST * D * 4}, {w.norm_key, (size_t) D * 4},
                           {w.norm_query, (size_t) D * 4}, {w.norm_conv, (size_t) D * 4}};
    const Span outputs[] = {{b.key, (size_t) D * 4},      {b.query, (size_t) D * 4},      {b.gate, (size_t) H * 4},
                            {b.gated, (size_t) D * 4},    {b.normalized, (size_t) D * 4}, {b.conv, (size_t) D * 4},
                            {b.result, (size_t) D * 4}};
    for (const auto& s : inputs)
        if (s.p == nullptr) throw std::invalid_argument("native PLE postops require non-null inputs");
    for (size_t i = 0; i < 7; ++i) {
        if (outputs[i].p == nullptr) throw std::invalid_argument("native PLE postops require non-null outputs");
        for (size_t j = 0; j < 7; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }

    native_gr_rms_norm_weighted(projected_key, w.norm_key, b.key, N, H, NG_RMS_EPS, stream);
    native_gr_rms_norm_weighted(hidden, w.norm_query, b.query, N, H, NG_RMS_EPS, stream);

    const PcGate pg{1.0f / std::sqrt(float(N)), N, 0, 0, addr(b.key), addr(b.query), addr(b.gate)};
    Grid g1;
    g1.x = H;
    launched(dispatch((Stream) stream, module_pipe("ple_gate"), &pg, sizeof pg, nullptr, 0, g1, Grid{512, 1, 1}));

    const PcBroadcast pb{N, H, 0, 0, addr(value), addr(b.gate), addr(b.gated)};
    Grid g2;
    g2.x = blocks(D);
    launched(dispatch((Stream) stream, module_pipe("ple_broadcast"), &pb, sizeof pb, nullptr, 0, g2, Grid{256, 1, 1}));

    native_gr_rms_norm_weighted(b.gated, w.norm_conv, b.normalized, N, H, NG_RMS_EPS, stream);

    const PcConv pconv{D, {0, 0, 0}, addr(history),     addr(b.normalized), addr2(w.conv1d_f16),
                       addr(hidden),  addr(b.gated),     addr(b.conv),       addr(b.result)};
    Grid g3;
    g3.x = blocks(D);
    launched(dispatch((Stream) stream, module_pipe("ple_conv"), &pconv, sizeof pconv, nullptr, 0, g3, Grid{256, 1, 1}));
}

// ple.cu:231
void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w, PleOut& out,
               void* scratch, void* stream) {
    const bool native_key = w.key_native_data != nullptr && w.key_bf16 == nullptr;
    if (native_key && (!emb || !hidden || !hist_rows || !out.result || !scratch || !stream || !w.key_native_q8_1 ||
                       (w.key_native_type != 42 && w.key_native_type != 18 && w.key_native_type != 23 &&
                        w.key_native_type != 8)))
        throw std::invalid_argument(
            "ple_block: native key requires Q2_0, IQ3_XXS, IQ4_XS or Q8_0 weights, input/output, private scratch and explicit stream");
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;
    const int n_embd = NG_N_EMBD, hc = NG_HC, hc_dim = NG_HC_DIM;
    if (scratch == nullptr) {
        std::fprintf(stderr, "ple_block: scratch is null; the caller owns it (see ple_block_scratch_bytes)\n");
        std::exit(1);
    }
    const size_t float_bytes = (size_t) (5 * hc_dim + n_embd + hc) * sizeof(float);
    const size_t q8_bytes = (size_t) (n_embd / 32) * 34;

    // the exports must not land in the workspace (ple.cu's table, same exceptions)
    const struct Export { const float* pointer; size_t count; const char* name; } exports[] = {
        {out.key, (size_t) hc_dim, "key"},           {out.value, (size_t) n_embd, "value"},
        {out.gate, (size_t) hc, "gate"},             {out.gated, (size_t) hc_dim, "gated"},
        {out.normalized, (size_t) hc_dim, "normalized"}, {out.conv, (size_t) hc_dim, "conv"},
        {out.result, (size_t) hc_dim, "result"}};
    for (const auto& item : exports)
        if (item.pointer != nullptr &&
            overlaps({item.pointer, item.count * sizeof(float)}, {scratch, (size_t) ple_block_scratch_bytes()}))
            throw std::invalid_argument(std::string("ple_block: output ") + item.name + " overlaps scratch");

    uint8_t* base = (uint8_t*) scratch;
    float* d_scratch = (float*) base;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t) 15);
    uint16_t* d_emb16 = (uint16_t*) (d_act + ((q8_bytes + 15) & ~(size_t) 15));
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;

    // ---- key = grouped_norm(ple_key @ emb)
    if (w.pre_key != nullptr) {
        if (strata::gpu::memcpy_async(d_key, w.pre_key, (size_t) hc_dim * sizeof(float), strata::gpu::kDeviceToDevice,
                                      (Stream) stream) != kSuccess)
            throw std::runtime_error("ple_block: pre_key copy failed");
    } else if (w.key_bf16 != nullptr) {
        bf16_gemv_fp32_mmvf(emb, w.key_bf16, d_key, n_embd, hc_dim, stream);
    } else if (native_key) {
        native_quantize_q8_1(emb, w.key_native_q8_1, n_embd, 1, stream);
        native_mmvq(w.key_native_type, w.key_native_data, w.key_native_q8_1, d_key, n_embd, hc_dim, 1, stream);
    } else {
        // quantize_q8_0 + s2_gemv_q8: the canonical S2 key projection, not selected by any loadable pack here
        quantize_q8_0(emb, d_act, n_embd, stream);
        s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, n_embd, hc_dim, 8, stream);
    }
    if (!ple_native_postops_enabled()) {
        std::fprintf(stderr,
                     "ple_block: the legacy postops (gnorm/gate/bcast/conv/add3) are not ported on Vulkan"
                     "; run with --native, which selects the pinned postops\n");
        std::exit(1);
    }

    // ---- value = ple_value @ emb, the legacy double-accumulated kernel unless --native-bf16-extra
    if (w.pre_value != nullptr) {
        if (strata::gpu::memcpy_async(d_value, w.pre_value, (size_t) n_embd * sizeof(float),
                                      strata::gpu::kDeviceToDevice, (Stream) stream) != kSuccess)
            throw std::runtime_error("ple_block: pre_value copy failed");
    } else if (ple_native_bf16_enabled()) {
        bf16_gemv_fp32_mmvf(emb, w.value_bf16, d_value, n_embd, n_embd, stream);
    } else {
        legacy_to_bf16(emb, d_emb16, n_embd, stream);
        legacy_bf16_gemv(d_emb16, w.value_bf16, d_value, n_embd, n_embd, stream);
    }

    // ---- the post-projection arithmetic
    NativePlePostopsBuffers buffers{d_query, d_norm, d_gate, d_gated, d_norm, d_conv, out.result};
    native_ple_postops(d_key, hidden, d_value, hist_rows, w, buffers, stream);
    const float* normalized_key = d_query;

    // ---- the intermediates the oracle comparison asks for (device-to-device copies, ple.cu's order)
    auto copy_out = [&](const float* dst, const float* src, size_t count) {
        if (dst == nullptr) return;
        if (strata::gpu::memcpy_async(const_cast<float*>(dst), src, count * sizeof(float),
                                      strata::gpu::kDeviceToDevice, (Stream) stream) != kSuccess)
            throw std::runtime_error("ple_block: export copy failed");
    };
    copy_out(out.key, normalized_key, (size_t) hc_dim);
    copy_out(out.value, d_value, (size_t) n_embd);
    copy_out(out.gate, d_gate, (size_t) hc);
    copy_out(out.gated, d_gated, (size_t) hc_dim);
    copy_out(out.normalized, d_norm, (size_t) hc_dim);
    copy_out(out.conv, d_conv, (size_t) hc_dim);
}

// ple.cu:376
void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream) {
    if (!projected_key || !projected_value || !hidden || !hist_rows || !out.result || !scratch) return;
    float* d_scratch = (float*) scratch;
    float* d_key = d_scratch;
    float* d_query = d_key + NG_HC_DIM;
    float* d_norm = d_query + NG_HC_DIM;
    float* d_gated = d_norm + NG_HC_DIM;
    float* d_conv = d_gated + NG_HC_DIM;
    float* d_value = d_conv + NG_HC_DIM;
    float* d_gate = d_value + NG_N_EMBD;
    float* norm_dst = out.normalized ? out.normalized : d_norm;
    NativePlePostopsBuffers buffers{d_query, norm_dst, d_gate, d_gated, norm_dst, d_conv, out.result};
    native_ple_postops(projected_key, hidden, projected_value, hist_rows, w, buffers, stream);
}

// ple.cu:400.  One thread a value over the raw IQ4_NL rows: the F16 block scale, then the low/high nibble split
// (`j < 16` low, high above).  Device in, device out, like the CUDA kernel; the caller owns both spans.
void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream) {
    const int64_t n = rows * PLE_HEAD_DIM;
    if (n <= 0) return;
    if (n > INT_MAX) throw std::invalid_argument("ple_iq4nl_dequant: element count exceeds INT_MAX");
    const PcIq4 pc{int32_t(n), PLE_HEAD_DIM, PLE_ROW_BYTES, 0, addr(raw), addr(out)};
    Grid g;
    g.x = blocks(n);
    launched(dispatch((Stream) stream, module_pipe("ple_iq4nl"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

}  // namespace strata::kernels
