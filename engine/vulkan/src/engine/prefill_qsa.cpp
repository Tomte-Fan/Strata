// src/engine/prefill_qsa.cpp - the rest of the prompt's QSA layer kernels on Vulkan:
// prefill::rms_rows, prefill::rope, prefill::rms_rope_rows and prefill::gate_attn over shaders/pf_qsa.comp.
//
// Each is its CUDA launcher's shape: rms_rows and rms_rope_rows one workgroup a row of 256 threads, rope one
// workgroup a (token, head) of 32 pairs, gate_attn one invocation a pair of columns (this backend has no 16-bit
// storage, and two lanes writing the halves of one word would race).
//
// theta_scale is the launcher's own host `pow((float) freq_base, -2/64)`, and the scaling's four YaRN fields come
// from `kernel_args(64)` - the same unpacking the CUDA does, so a scaled rope config is the same arithmetic here.
//
// The STRATA_ROPE_TABLE=1 path is refused by name.  It replaces cos/sin with the session's float64 table, so
// taking the analytic angle instead would be a different result rather than a slower one; the decode-side rope
// kernels carry the table branch, these four do not.
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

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
            std::fprintf(stderr, "vulkan prefill qsa: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill qsa: shader '%s' is not in the embedded set\n", name);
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

struct PcQsa {
    int32_t mode;
    int32_t width;
    int32_t n_rot;
    int32_t heads;
    int32_t pos0;
    int32_t pad0;
    int64_t rows;
    int64_t ld;
    int64_t in_hs;
    int64_t out_ts;
    float eps;
    float theta_scale;
    float freq_scale;
    float corr_low;
    float corr_high;
    float ext_factor;
    float mscale;
    uint64_t a, b, c, d;
};
static_assert(sizeof(PcQsa) == 120, "pf_qsa.comp's push block");
static_assert(sizeof(PcQsa) <= 128, "the runtime's push-constant budget");

void run(PcQsa pc, Grid g, const char* what, void* stream) {
    const Error e = dispatch((Stream) stream, module_pipe("pf_qsa"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

Grid blocks_for(int64_t n) {
    Grid g;
    const int64_t b = (n + 255) / 256;
    g.x = uint32_t(b > 0 ? b : 1);
    return g;
}

// the launcher's theta_scale and its four YaRN fields
void scaling_fields(PcQsa& pc, const strata::kernels::RopeScaling& sc) {
    const strata::kernels::RopeKernelArgs k = sc.kernel_args(64);
    pc.theta_scale = std::pow((float) sc.freq_base, -2.0f / 64.0f);
    pc.freq_scale = k.freq_scale;
    pc.corr_low = k.corr_low;
    pc.corr_high = k.corr_high;
    pc.ext_factor = k.ext_factor;
    pc.mscale = k.attn_factor;
}

// the opt-in table path is refused rather than skipped: it is a different angle, not a slower one
void no_table(const char* what, const strata::kernels::RopeScaling& sc) {
    const strata::kernels::RopeTab t = strata::kernels::rope_table_for(sc);
    if (t.cos == nullptr && t.sin == nullptr) return;
    refuse(what, "STRATA_ROPE_TABLE=1 registers the session's float64 rope table and the CUDA kernels read their "
                 "angles from it; these four carry the analytic angle only (the decode-side rope does have the "
                 "table branch), so run without the table");
}

}  // namespace

// kernels.cu: the per-row RMS norm (w applied after the scale)
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    const char* what = "prefill/rms_rows";
    PcQsa pc{};
    pc.mode = 0;
    pc.width = int32_t(cols);
    pc.rows = rows;
    pc.ld = ld;
    pc.eps = eps;
    pc.a = addr(x, what);
    pc.b = addr(w, what);
    Grid g;
    g.x = uint32_t(rows);
    run(pc, g, what, stream);
}

// kernels.cu: the analytic rotation of the first 64 values of every head
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    if (T <= 0) return;
    const char* what = "prefill/rope";
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling))
        refuse(what, std::string("invalid rope scaling: ") + why);
    no_table(what, scaling);
    PcQsa pc{};
    pc.mode = 1;
    pc.width = int32_t(dim);
    pc.n_rot = 64;
    pc.heads = int32_t(heads);
    pc.pos0 = int32_t(pos0);
    pc.rows = T * heads;
    pc.ld = ld;
    scaling_fields(pc, scaling);
    pc.a = addr(x, what);
    Grid g;
    g.x = uint32_t(T * heads);
    run(pc, g, what, stream);
}

// kernels.cu: the fused rms norm + rotation (the prompt's q chain)
void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream) {
    if (T <= 0) return;
    const char* what = "prefill/rms_rope_rows";
    if (dim < 64 || dim > 256) refuse(what, "dim is outside 64..256");
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling))
        refuse(what, std::string("invalid rope scaling: ") + why);
    no_table(what, scaling);
    // STRATA_VK_RMS_ROPE_SG (read at each call; vk_prefill_test runs both): not set or 1 = mode 4, a subgroup a row,
    // 8 rows a workgroup (the same bits as mode 2, a 256-thread block a row: vk_prefill_test compares them bitwise);
    // 0 = mode 2.  2026-12-22, Flash-Next IQ3_S, a 16,057-token prompt, the "qsa: norm/rope/kv append/q prep" stage
    // summed, mode 2 -> 4: RX 7900 XTX 91 -> 34 ms (HIP 0.2.37: 32), RX 9070 XT 135 -> 41 (35), RX 6900 XT 186 -> 64 (61).
    const char* sg = std::getenv("STRATA_VK_RMS_ROPE_SG");
    const bool by_sg = !(sg != nullptr && sg[0] == '0');
    PcQsa pc{};
    pc.mode = by_sg ? 4 : 2;
    pc.width = int32_t(dim);
    pc.n_rot = 64;
    pc.heads = int32_t(heads);
    pc.pos0 = int32_t(pos0);
    pc.rows = T * heads;
    pc.ld = in_ts;
    pc.in_hs = in_hs;
    pc.out_ts = out_ts;
    pc.eps = eps;
    scaling_fields(pc, scaling);
    pc.a = addr(in, what);
    pc.b = addr(out, what);
    pc.c = addr(w, what);
    if (const int32_t* mt = strata::kernels::mrope_table(); mt != nullptr) pc.d = addr(mt, what);
    Grid g;
    g.x = uint32_t(by_sg ? (T * heads + 7) / 8 : T * heads);
    run(pc, g, what, stream);
}

// kernels.cu: attn * sigmoid(q_full's gate half) into fp16 words
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    if (T <= 0) return;
    const char* what = "prefill/gate_attn";
    // the CUDA's own shape for this kernel (CompiledQsaQueryRows): the compiled model's query heads and head width,
    // 24 x 256 on Flash-Next, 16 x 256 on q4_lite
    const int64_t heads = strata::core::kCompiledGeometry.n_head, dim = strata::core::kCompiledGeometry.head_dim;
    PcQsa pc{};
    pc.mode = 3;
    pc.width = int32_t(dim);
    pc.heads = int32_t(heads);
    pc.rows = T;
    pc.out_ts = ld16;
    pc.a = addr(attn, what);
    pc.b = addr(q_full, what);
    pc.c = addr(out16, what);
    run(pc, blocks_for(T * heads * (dim / 2)), what, stream);
}

}  // namespace strata::prefill
