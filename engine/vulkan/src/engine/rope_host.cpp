// src/engine/rope_host.cpp - the HOST half of src/kernels/cuda/rope.cu, on the Vulkan backend.
//
// rope.cu is two things: a process-wide rope configuration plus a float64 cos/sin table built once on the
// host, and one device kernel (`rope_neox_apply`) that is a pure rotation over that table.  Only the first
// half is here.  It touches no device at all - `rope_scaling_set` stores a struct, the builders run libm in
// float64 - so it is a transcription of the CUDA file's own host code, kept line for line: the same
// float64 `pow` / `cos` / `sin` in the same order, `rope_yarn_ramp` from rope_scaling.hpp, and the ramped
// angle `interp * (1 - ramp) + extrap * ramp`.  Nothing is re-derived; the two builders cannot drift from
// CUDA's without the pack's logits drifting first.
//
// `rope_neox_apply` is deliberately NOT here: it launches a kernel, so it stays a named abort until the
// pack's decode asks for it (rope.cpp), and the abort says so rather than rotating nothing.
//
// The TABLE REGISTRY below (native_rope.cu:141-176) is the other host half: `rope_table_set` stores the
// device pointers the session uploaded (core/layer.cpp:964) together with the scaling they were built
// with, `rope_table_release` forgets them before the memory is freed (core/session.cpp:131), and
// `mrope_table_set` stores the vision path's per-cell position table (program/generate.cpp:5916, 6484).
// A store and a load, no device call.  native_rope.cu keeps one entry per CUDA device because a layer
// split can run the rope kernels on several; this backend runs one logical device per process (the
// runtime selects one card at startup), so there is one entry and the "current device" argument goes
// away.  The kernels that read these pointers are still named aborts.
//
// Why this is compiled instead of stubbed (the `nv_defaults.cpp` / `iq_policy.cpp` rule): a seam that is
// pure host policy behind a shared header is the shared code, not a port.  The GPU-less VM links and runs
// the builders, so the float64 table is produced by real code on a machine with no GPU at all.
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace strata::kernels {

namespace {
// The process's rope config (rope_scaling.hpp): one writer - the engine's startup thread, before
// session_init builds any table - and readers after it.  Plain storage, as in rope.cu.
RopeScaling g_rope_scaling;

// native_rope.cu:146-152 without the per-device index (one logical device per process).
struct RopeReg {
    RopeTab tab;
    RopeScaling scaling;
};
RopeReg g_rope_tab;

const int32_t* g_mrope_tab = nullptr;   // native_rope.cu:141, one entry for the same reason
}  // namespace

// native_rope.cu:165 / 131 / 142: the three table registries, host-only.  The scaling is stored with the table
// because the reader (`rope_table_for`, native_rope.cu:172) hands the table out only to a caller that asks for
// the scaling it was built with; that reader belongs with the rotation kernels, which are still named aborts.
void rope_table_set(const float* cos_tab, const float* sin_tab, int max_pos, const RopeScaling& scaling) {
    g_rope_tab = RopeReg{RopeTab{cos_tab, sin_tab, max_pos}, scaling};
}
void rope_table_release(const float* cos_tab) {
    if (cos_tab != nullptr && g_rope_tab.tab.cos == cos_tab) g_rope_tab = RopeReg{};
}
void mrope_table_set(const int32_t* device_table) { g_mrope_tab = device_table; }
const int32_t* mrope_table() { return g_mrope_tab; }

namespace {
// native_rope.cu:152-158
bool same_scaling(const RopeScaling& a, const RopeScaling& b) {
    return a.type == b.type && a.freq_base == b.freq_base && a.factor == b.factor && a.freq_scale_in == b.freq_scale_in &&
           a.orig_ctx == b.orig_ctx && a.ext_factor == b.ext_factor && a.attn_factor == b.attn_factor &&
           a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow;
}
// opt-in: STRATA_ROPE_TABLE=1 (the table's angles differ from the fast-math ones in the last bits, so outputs move)
bool rope_table_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_ROPE_TABLE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
}  // namespace

// native_rope.cu:172: the table goes only to a caller asking for the scaling it was built with, and only when the
// opt-in is set - the analytic path is the default on every backend this one shares its outputs with.
RopeTab rope_table_for(const RopeScaling& scaling) {
    if (!rope_table_enabled()) return {};
    return g_rope_tab.tab.cos != nullptr && same_scaling(g_rope_tab.scaling, scaling) ? g_rope_tab.tab : RopeTab{};
}

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    const int half = n_rot / 2;
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            // float64 throughout, in the reference's order: inv, then ang, then cos/sin
            const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
            const double ang = (double) p * inv;
            cos_tab[(size_t) p * half + i] = (float) std::cos(ang);
            sin_tab[(size_t) p * half + i] = (float) std::sin(ang);
        }
    }
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab) {
    if (sc.type == RopeScalingType::None) {
        build_rope_table(n_rot, sc.freq_base, max_pos, cos_tab, sin_tab);   // the original loop, verbatim
        return;
    }
    const int half = n_rot / 2;
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;   // ggml: the correction rides on ext_factor, not the type
    for (int p = 0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double inv = std::pow(sc.freq_base, -2.0 * (double) i / (double) n_rot);
            const double extrap = (double) p * inv;    // the trained angle, ggml's theta_extrap
            const double interp = fs * extrap;         // ggml's theta_interp
            double ang = interp;
            if (correct) {
                const double ramp = (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor;
                ang = interp * (1.0 - ramp) + extrap * ramp;
            }
            cos_tab[(size_t) p * half + i] = (float) (std::cos(ang) * ms);
            sin_tab[(size_t) p * half + i] = (float) (std::sin(ang) * ms);
        }
    }
}

}  // namespace strata::kernels
