// src/engine/rope.cpp - the three rotation kernels on Vulkan.
//
//   rope.cu        rope_neox_apply       shaders/rope_neox.comp   (rotation over the float64 table)
//   native_rope.cu native_rope_apply     shaders/native_rope.comp (analytic, or the table when opted in)
//   native_rope.cu native_qsa_rms_norm_rope  shaders/norm_rope.comp (fused QSA k-norm + rotation)
//   native_rope.cu native_norm_rope_usable   pure policy, answered here
//
// The HOST half of these files is already compiled in rope_host.cpp: the process scaling, the float64 table
// builders, and the two registries - now including their readers (`rope_table_for`, `mrope_table`), which the
// kernels below are the only callers of.  Nothing is re-derived: theta_scale is the launcher's own host `powf`,
// the angle is rope_scaling.hpp's helper transcribed in the shaders, and the table is read row for row.
//
// Arguments are validated the way the CUDA launchers validate them (aligned f32 spans, width 128/256, rotation
// 64, a valid scaling, rows < 65536), because a silent rotation of the wrong span is exactly the bug class those
// checks exist for.  Where CUDA throws, this port prints and exits like every other Vulkan seam.
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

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
            std::fprintf(stderr, "vulkan rope: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan rope: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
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

// rope.cu's push block, word for word rope_neox.comp's.
struct PcRopeNeox {
    int64_t rows;
    int32_t head_dim, n_rot, half;
    uint64_t x, out, cos_tab, sin_tab, pos, mtab;
};
static_assert(sizeof(PcRopeNeox) == 72, "rope_neox.comp's push block");

struct PcNativeRope {
    int32_t head_dim, n_rot, use_tab, tab_max;
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    uint64_t x, out, pos, mtab, tab_cos, tab_sin;
};
static_assert(sizeof(PcNativeRope) == 88, "native_rope.comp's push block");

struct PcNormRope {
    int32_t head_dim, n_rot, in_stride, use_tab, tab_max;
    float eps, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    uint64_t x, gamma, out, pos, mtab, tab_cos, tab_sin;
};
static_assert(sizeof(PcNormRope) == 104, "norm_rope.comp's push block");

// What the analytic path needs from a scaling, as native_rope.cu's launchers unpack it.
struct ScalingArgs {
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
};
ScalingArgs scaling_args(const RopeScaling& sc, int n_rot) {
    const RopeKernelArgs k = sc.kernel_args(n_rot);
    ScalingArgs a{};
    a.theta_scale = std::pow((float) sc.freq_base, -2.0f / float(n_rot));   // the launcher's own host powf
    a.freq_scale = k.freq_scale;
    a.corr_low = k.corr_low;
    a.corr_high = k.corr_high;
    a.ext_factor = k.ext_factor;
    a.mscale = k.attn_factor;
    return a;
}

// A registered table only applies when the session built it with this scaling AND the opt-in is set; both are
// rope_table_for's rules.  `use_tab` is therefore 0 on the default path, exactly like CUDA's <false> kernel.
struct TabSel {
    uint64_t cos = 0, sin = 0;
    int32_t max_pos = 0, use = 0;
};
TabSel tab_for(const RopeScaling& sc) {
    const RopeTab t = rope_table_for(sc);
    if (t.cos == nullptr || t.sin == nullptr || t.max_pos <= 0) return TabSel{};
    TabSel s;
    s.cos = addr(t.cos, "rope table cos");
    s.sin = addr(t.sin, "rope table sin");
    s.max_pos = t.max_pos;
    s.use = 1;
    return s;
}

}  // namespace

// native_rope.cu:180, and the one thing about it that differs by backend: HIP opts in with STRATA_NORM_ROPE=1
// because rope_parity does not pass there yet; this backend is not HIP, so it answers like CUDA does - on,
// unless STRATA_NO_NORM_ROPE is set.
bool native_norm_rope_usable(int head_dim, int n_rot) {
    static const bool on = [] {
        const char* off = std::getenv("STRATA_NO_NORM_ROPE");
        if (off != nullptr && off[0] != '\0' && off[0] != '0') return false;
        return true;
    }();
    return on && (head_dim == 128 || head_dim == 256) && n_rot == 64;
}

// rope.cu:117
void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                     const float* sin_tab, const int* pos, void* stream) {
    if (rows <= 0 || n_rot <= 0) return;
    need(n_rot % 2 == 0, "rope_neox_apply", "n_rot must be even");
    need(n_rot <= head_dim, "rope_neox_apply", "n_rot must not exceed head_dim");
    need(rows <= 0xFFFFFFFFll, "rope_neox_apply", "rows exceeds the 32-bit grid bound");
    need(rows * head_dim <= 0xFFFFFFFFll, "rope_neox_apply", "rows * head_dim exceeds a 32-bit element index");
    need(x != nullptr && out != nullptr && cos_tab != nullptr && sin_tab != nullptr && pos != nullptr,
         "rope_neox_apply", "a buffer is null");
    const PcRopeNeox pc{rows, head_dim, n_rot, n_rot / 2, addr(x, "rope_neox_apply"), addr(out, "rope_neox_apply"),
                        addr(cos_tab, "rope_neox_apply"), addr(sin_tab, "rope_neox_apply"),
                        addr(pos, "rope_neox_apply"), mrope_table() ? addr(mrope_table(), "mrope table") : 0ull};
    Grid g;
    g.x = static_cast<uint32_t>((uint64_t(rows) + 127) / 128);
    launched("rope_neox_apply", dispatch((Stream) stream, module_pipe("rope_neox"), &pc, sizeof pc, nullptr, 0, g,
                                         Grid{128, 1, 1}));
}

// native_rope.cu:194
void native_rope_apply(const float* x, float* out, int rows, int head_dim, int n_rot, const RopeScaling& scaling,
                       const int* positions, void* stream) {
    need(stream != nullptr, "native_rope_apply", "an explicit stream is required (this kernel is captured)");
    need(rows >= 1 && rows <= 65535, "native_rope_apply", "rows must be in [1, 65535]");
    need(head_dim == 128 || head_dim == 256, "native_rope_apply", "head_dim must be 128 or 256");
    need(n_rot == 64, "native_rope_apply", "n_rot must be 64");
    need(rope_scaling_invalid(scaling) == nullptr, "native_rope_apply", rope_scaling_invalid(scaling));
    need(x != nullptr && out != nullptr && positions != nullptr, "native_rope_apply", "a buffer is null");
    const ScalingArgs a = scaling_args(scaling, n_rot);
    const TabSel t = tab_for(scaling);
    const PcNativeRope pc{head_dim,
                          n_rot,
                          t.use,
                          t.max_pos,
                          a.theta_scale,
                          a.freq_scale,
                          a.corr_low,
                          a.corr_high,
                          a.ext_factor,
                          a.mscale,
                          addr(x, "native_rope_apply"),
                          addr(out, "native_rope_apply"),
                          addr(positions, "native_rope_apply"),
                          mrope_table() ? addr(mrope_table(), "mrope table") : 0ull,
                          t.cos,
                          t.sin};
    Grid g;
    g.x = static_cast<uint32_t>(((head_dim / 2) + 127) / 128);
    g.y = static_cast<uint32_t>(rows);
    launched("native_rope_apply", dispatch((Stream) stream, module_pipe("native_rope"), &pc, sizeof pc, nullptr, 0, g,
                                           Grid{128, 1, 1}));
}

// native_rope.cu:225
void native_qsa_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim,
                              int n_rot, float epsilon, const RopeScaling& scaling, const int* positions,
                              void* stream) {
    need(stream != nullptr, "native_qsa_rms_norm_rope", "an explicit stream is required (this kernel is captured)");
    need(rows >= 1 && rows <= 65535, "native_qsa_rms_norm_rope", "rows must be in [1, 65535]");
    need(head_dim == 128 || head_dim == 256, "native_qsa_rms_norm_rope", "head_dim must be 128 or 256");
    need(in_stride >= head_dim, "native_qsa_rms_norm_rope", "in_stride must be at least head_dim");
    need(n_rot == 64, "native_qsa_rms_norm_rope", "n_rot must be 64");
    need(std::isfinite(epsilon) && epsilon >= 0.0f, "native_qsa_rms_norm_rope",
         "epsilon must be finite and nonnegative");
    need(rope_scaling_invalid(scaling) == nullptr, "native_qsa_rms_norm_rope", rope_scaling_invalid(scaling));
    need(x != nullptr && gamma != nullptr && out != nullptr && positions != nullptr, "native_qsa_rms_norm_rope",
         "a buffer is null");
    const ScalingArgs a = scaling_args(scaling, n_rot);
    const TabSel t = tab_for(scaling);
    const PcNormRope pc{head_dim,
                        n_rot,
                        in_stride,
                        t.use,
                        t.max_pos,
                        epsilon,
                        a.theta_scale,
                        a.freq_scale,
                        a.corr_low,
                        a.corr_high,
                        a.ext_factor,
                        a.mscale,
                        addr(x, "native_qsa_rms_norm_rope"),
                        addr(gamma, "native_qsa_rms_norm_rope"),
                        addr(out, "native_qsa_rms_norm_rope"),
                        addr(positions, "native_qsa_rms_norm_rope"),
                        mrope_table() ? addr(mrope_table(), "mrope table") : 0ull,
                        t.cos,
                        t.sin};
    Grid g;
    g.x = static_cast<uint32_t>(rows);
    launched("native_qsa_rms_norm_rope", dispatch((Stream) stream, module_pipe("norm_rope"), &pc, sizeof pc, nullptr,
                                                  0, g, Grid{256, 1, 1}));
}

}  // namespace strata::kernels
