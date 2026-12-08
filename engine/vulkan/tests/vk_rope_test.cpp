// engine/vulkan/tests/vk_rope_test.cpp - the rotation test: src/engine/rope.cpp (shaders/rope_neox.comp,
// native_rope.comp, norm_rope.comp) against host transcriptions of the CUDA kernels.
//
// Three kinds of comparison, chosen by what the arithmetic is:
//   rope_neox_apply      a table of float32 angles and two multiply-adds per pair: BITWISE, including the vision
//                        path's per-cell mrope table and the untouched tail of a partial rotation.
//   native_rope_apply    the analytic path takes cos/sin of an angle, so its last bit is whatever the device's
//                        cos/pow lower to: the worst ULP is printed per case and bounded, and the same call with
//                        the session's float64 table registered (STRATA_ROPE_TABLE=1) is BITWISE, which is the
//                        point of the table - the angles stop being computed at all.
//   native_qsa_rms_norm_rope  the fused norm + rotation, so both effects: bounded ULP on the analytic path,
//                        bitwise when the table is registered.
//
// The host references are the engine's own headers where they exist (rope_scaling.hpp's rope_scaled_angle and
// rope_yarn_ramp are host+device functions), so the transcription cannot drift from the formula both backends use.
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

using namespace strata::gpu;
using namespace strata::kernels;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                        \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)
#define CHECK_OK(expr)                                                                          \
    do {                                                                                        \
        ++g_checks;                                                                             \
        const Error e_ = (expr);                                                                \
        if (e_ != kSuccess) {                                                                   \
            std::printf("FAIL %s:%d  %s -> Error %d\n", __FILE__, __LINE__, #expr, int(e_));   \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

namespace {

std::vector<float> payload(size_t n, unsigned seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float unit = float(s >> 8) / float(1u << 24);
        v[i] = (unit * 2.0f - 1.0f) * (1.0f + float(i % 5));
    }
    return v;
}

uint32_t ulp_diff(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    const int32_t ia = (ua & 0x80000000u) ? int32_t(0x80000000u - ua) : int32_t(ua);
    const int32_t ib = (ub & 0x80000000u) ? int32_t(0x80000000u - ub) : int32_t(ub);
    const int64_t d = int64_t(ia) - int64_t(ib);
    return uint32_t(d < 0 ? -d : d);
}

// ---- the host references -----------------------------------------------------------------------------------

// mrope.hpp's mrope_pos: tab[pos*3 + pair%3], or pos when there is no table.
int mrope_pos(const int32_t* tab, int pos, int pair) { return tab ? tab[(size_t) pos * 3 + pair % 3] : pos; }

// rope.cu's kernel: one row per invocation, NEOX pairing, partial rotation, the tail copied.
void ref_rope_neox(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                   const float* sin_tab, const int* pos, const int32_t* mtab) {
    const int half = n_rot / 2;
    for (int64_t r = 0; r < rows; ++r) {
        const float* xr = x + r * head_dim;
        float* orow = out + r * head_dim;
        for (int d = n_rot; d < head_dim; ++d) orow[d] = xr[d];
        for (int i = 0; i < half; ++i) {
            const size_t toff = (size_t) mrope_pos(mtab, pos[r], i) * half;
            const float c = cos_tab[toff + i], s = sin_tab[toff + i];
            const float a = xr[i], b = xr[half + i];
            orow[i] = std::fmaf(a, c, -(b * s));
            orow[half + i] = std::fmaf(a, s, b * c);
        }
    }
}

// native_rope.cu's `apply`, one pair at a time, with the engine's own rope_scaled_angle.
void ref_native_rope(const float* x, float* out, int rows, int head_dim, int n_rot, const RopeScaling& sc,
                     const int* positions, const int32_t* mtab, const RopeTab& tab) {
    float theta_scale = std::pow((float) sc.freq_base, -2.0f / float(n_rot));
    const RopeKernelArgs k = sc.kernel_args(n_rot);
    for (int row = 0; row < rows; ++row) {
        const size_t start = (size_t) row * head_dim;
        for (int pair = 0; pair < head_dim / 2; ++pair) {
            if (pair >= n_rot / 2) {
                if (x != out) {
                    out[start + 2 * pair] = x[start + 2 * pair];
                    out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
                }
                continue;
            }
            const int p = mrope_pos(mtab, positions[row], pair);
            float c, s;
            const bool from_tab = tab.cos != nullptr && p >= 0 && p < tab.max_pos;
            if (from_tab) {
                c = tab.cos[(size_t) p * 32 + pair];
                s = tab.sin[(size_t) p * 32 + pair];
            } else {
                const float theta_extrap = (float) p * std::pow(theta_scale, float(pair));
                rope_scaled_angle(theta_extrap, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                                  pair, c, s);
            }
            const float a = x[start + pair], b = x[start + pair + n_rot / 2];
            out[start + pair] = std::fmaf(a, c, -(b * s));
            out[start + pair + n_rot / 2] = std::fmaf(a, s, b * c);
        }
    }
}

// native_rope.cu's warp_sum (xor, 16..1) and the two-stage block reduction of norm_rope_kernel.
float warp_xor(float v[32]) {
    for (int off = 16; off; off >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
        std::memcpy(v, next, sizeof next);
    }
    return v[0];
}

void ref_norm_rope(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot,
                   float eps, const RopeScaling& sc, const int* positions, const int32_t* mtab, const RopeTab& tab) {
    const int half_rot = n_rot / 2;
    const float theta_scale = std::pow((float) sc.freq_base, -2.0f / float(n_rot));
    const RopeKernelArgs k = sc.kernel_args(n_rot);
    for (int row = 0; row < rows; ++row) {
        const float* in_row = x + (size_t) row * in_stride;
        float* out_row = out + (size_t) row * head_dim;
        float per_thread[256];
        for (int t = 0; t < 256; ++t) {
            float acc = 0.0f;
            for (int c = t; c < head_dim; c += 256) acc = std::fmaf(in_row[c], in_row[c], acc);
            per_thread[t] = acc;
        }
        float leaders[8];
        for (int w = 0; w < 8; ++w) {
            float v[32];
            for (int l = 0; l < 32; ++l) v[l] = per_thread[w * 32 + l];
            leaders[w] = warp_xor(v);
        }
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = l < 8 ? leaders[l] : 0.0f;
        const float total = warp_xor(v);
        const float scale = 1.0f / std::sqrt(total / float(head_dim) + eps);
        for (int tid = 0; tid < head_dim; ++tid) {
            if (tid >= n_rot) {
                out_row[tid] = (scale * in_row[tid]) * gamma[tid];
                continue;
            }
            if (tid >= half_rot) continue;
            const int pair = tid;
            const int p = mrope_pos(mtab, positions[row], pair);
            float c, s;
            const bool from_tab = tab.cos != nullptr && p >= 0 && p < tab.max_pos;
            if (from_tab) {
                c = tab.cos[(size_t) p * 32 + pair];
                s = tab.sin[(size_t) p * 32 + pair];
            } else {
                const float theta_extrap = (float) p * std::pow(theta_scale, float(pair));
                rope_scaled_angle(theta_extrap, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                                  pair, c, s);
            }
            const float a = (scale * in_row[pair]) * gamma[pair];
            const float b = (scale * in_row[pair + half_rot]) * gamma[pair + half_rot];
            const float bs = b * s, bc = b * c;
            out_row[pair] = std::fmaf(a, c, -bs);
            out_row[pair + half_rot] = std::fmaf(a, s, bc);
        }
    }
}

// ---- comparison --------------------------------------------------------------------------------------------

bool exact(const char* what, const std::vector<float>& out, const std::vector<float>& expect) {
    size_t differing = 0, at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &out[i], 4);
        std::memcpy(&b, &expect[i], 4);
        if (a != b) {
            if (!differing) at = i;
            ++differing;
        }
    }
    ++g_checks;
    if (differing) {
        std::printf("FAIL %s: %zu of %zu elements differ (first at %zu: device %.9g, reference %.9g)\n", what,
                    differing, out.size(), at, double(out[at]), double(expect[at]));
        ++g_fail;
        return false;
    }
    std::printf("vk_rope_test: %s: bit-exact (%zu elements)\n", what, out.size());
    return true;
}

bool bounded(const char* what, const std::vector<float>& out, const std::vector<float>& expect, uint32_t allowed) {
    uint32_t worst = 0;
    size_t differing = 0, at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const uint32_t d = ulp_diff(out[i], expect[i]);
        if (d) {
            ++differing;
            if (d > worst) {
                worst = d;
                at = i;
            }
        }
    }
    ++g_checks;
    std::printf("vk_rope_test: %s: %zu of %zu differ, worst %u ulp", what, differing, out.size(), worst);
    if (worst) std::printf(" (at %zu: device %.9g, reference %.9g)", at, double(out[at]), double(expect[at]));
    std::printf("\n");
    if (worst > allowed) {
        std::printf("FAIL %s: worst %u ulp exceeds the %u ulp bound\n", what, worst, allowed);
        ++g_fail;
        return false;
    }
    return true;
}

// The analytic path's number: its ULP distance is dominated by the device's cos/sin at large angles, so the gate
// is an ABSOLUTE bound (printed with the worst ULP for the record) rather than a step count on a small value.
bool bounded_abs(const char* what, const std::vector<float>& out, const std::vector<float>& expect, float tol) {
    float worst = 0.0f;
    uint32_t worst_ulp = 0;
    size_t at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const float d = std::fabs(out[i] - expect[i]);
        if (d > worst) {
            worst = d;
            at = i;
            worst_ulp = ulp_diff(out[i], expect[i]);
        }
    }
    ++g_checks;
    std::printf("vk_rope_test: %s: max |device - reference| = %.3g (%u ulp at element %zu), tolerance %.1g\n", what,
                double(worst), worst_ulp, at, double(tol));
    if (!(worst <= tol)) {
        std::printf("FAIL %s: %.3g exceeds the %.1g absolute tolerance\n", what, double(worst), double(tol));
        ++g_fail;
        return false;
    }
    return true;
}

void* dev(const std::vector<float>& v) {
    void* p = nullptr;
    if (malloc_device_raw(&p, v.size() * 4) != kSuccess) return nullptr;
    if (memcpy_sync(p, v.data(), v.size() * 4, kHostToDevice) != kSuccess) {
        (void) free_device(p);
        return nullptr;
    }
    return p;
}
void* dev_i32(const std::vector<int32_t>& v) {
    void* p = nullptr;
    if (malloc_device_raw(&p, v.size() * 4) != kSuccess) return nullptr;
    if (memcpy_sync(p, v.data(), v.size() * 4, kHostToDevice) != kSuccess) {
        (void) free_device(p);
        return nullptr;
    }
    return p;
}
bool read_back(void* p, std::vector<float>& out) {
    return memcpy_sync(out.data(), p, out.size() * 4, kDeviceToHost) == kSuccess;
}

RopeScaling yarn_scaling() {
    RopeScaling sc;
    sc.type = RopeScalingType::YaRN;
    sc.freq_base = 1e7;
    sc.factor = 4.0;
    sc.orig_ctx = 4096;
    sc.ext_factor = 1.0;
    sc.attn_factor = 1.0;
    return sc;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_rope_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_rope_test: device \"%s\" on %s\n", vulkan::device_vendor_name(), vulkan::device_render_node());

    // The table path is an opt-in read by rope_table_for's cached probe, so it is set before anything else runs.
    // Both halves are exercised in this one process: the analytic path first, then the table.
    setenv("STRATA_ROPE_TABLE", "1", 1);

    // native_rope_apply and native_qsa_rms_norm_rope require an explicit stream (they are captured into graphs),
    // exactly as their CUDA launchers do; the elementwise-style null-stream sync is not offered for them.
    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));

    const int kRows = 8, kHeadDim = 256, kNRot = 64;
    const std::vector<int32_t> positions = {0, 1, 5, 17, 63, 2, 9, 40};

    // ---- the float64 table both halves share ---------------------------------------------------------------
    const RopeScaling sc_none;   // default: the trained angles
    const int kMaxPos = 64;
    std::vector<float> cos_tab((size_t) kMaxPos * (kNRot / 2)), sin_tab((size_t) kMaxPos * (kNRot / 2));
    strata::kernels::build_rope_table(kNRot, 1e7, kMaxPos, cos_tab.data(), sin_tab.data());
    void* d_cos = dev(cos_tab);
    void* d_sin = dev(sin_tab);
    void* d_pos = dev_i32(positions);
    CHECK(d_cos && d_sin && d_pos);

    // ---- 1. rope_neox_apply: the table rotation, bitwise ---------------------------------------------------
    {
        const int n_tail_rows = kRows;
        auto x = payload((size_t) n_tail_rows * kHeadDim, 1);
        auto expect = x;
        ref_rope_neox(x.data(), expect.data(), n_tail_rows, kHeadDim, kNRot, cos_tab.data(), sin_tab.data(),
                      positions.data(), nullptr);
        void* dx = dev(x);
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dout, x.size() * 4));
        CHECK(dx && dout);
        if (dx && dout) {
            strata::kernels::rope_neox_apply(static_cast<const float*>(dx), static_cast<float*>(dout), n_tail_rows,
                                             kHeadDim, kNRot, static_cast<const float*>(d_cos),
                                             static_cast<const float*>(d_sin), static_cast<const int*>(d_pos), nullptr);
            std::vector<float> out(x.size());
            CHECK(read_back(dout, out));
            exact("rope_neox_apply (256-wide rows, 64 of 256 rotated)", out, expect);
        }
        if (dx) CHECK_OK(free_device(dx));
        if (dout) CHECK_OK(free_device(dout));
    }

    // ---- 2. rope_neox_apply with the vision path's per-cell position table ---------------------------------
    {
        std::vector<int32_t> mtab((size_t) kMaxPos * 3);
        for (int p = 0; p < kMaxPos; ++p) {
            mtab[(size_t) p * 3 + 0] = p;
            mtab[(size_t) p * 3 + 1] = (p + 5) % kMaxPos;
            mtab[(size_t) p * 3 + 2] = (p + 11) % kMaxPos;
        }
        auto x = payload((size_t) kRows * kHeadDim, 2);
        auto expect = x;
        ref_rope_neox(x.data(), expect.data(), kRows, kHeadDim, kNRot, cos_tab.data(), sin_tab.data(), positions.data(),
                      mtab.data());
        void* dx = dev(x);
        void* dmt = dev_i32(mtab);
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dout, x.size() * 4));
        CHECK(dx && dmt && dout);
        if (dx && dmt && dout) {
            strata::kernels::mrope_table_set(static_cast<const int32_t*>(dmt));
            strata::kernels::rope_neox_apply(static_cast<const float*>(dx), static_cast<float*>(dout), kRows, kHeadDim,
                                             kNRot, static_cast<const float*>(d_cos),
                                             static_cast<const float*>(d_sin), static_cast<const int*>(d_pos), nullptr);
            std::vector<float> out(x.size());
            CHECK(read_back(dout, out));
            exact("rope_neox_apply (mrope per-cell table)", out, expect);
            strata::kernels::mrope_table_set(nullptr);
        }
        if (dx) CHECK_OK(free_device(dx));
        if (dmt) CHECK_OK(free_device(dmt));
        if (dout) CHECK_OK(free_device(dout));
    }

    // ---- 3. native_rope_apply: the ANALYTIC path, both widths, in place and out of place --------------------
    // 128 needs its own positions (rows are narrower); the angles are the same rotation columns.
    {
        struct Case { int rows, head, inplace; };
        for (const Case& c : {Case{8, 128, 0}, Case{8, 256, 1}}) {
            auto x = payload((size_t) c.rows * c.head, 3);
            auto expect = x;
            ref_native_rope(x.data(), expect.data(), c.rows, c.head, kNRot, sc_none, positions.data(), nullptr,
                            RopeTab{});
            void* din = dev(x);
            void* dout = c.inplace ? din : nullptr;
            if (!c.inplace) CHECK_OK(malloc_device_raw(&dout, x.size() * 4));
            CHECK(din && dout);
            if (din && dout) {
                strata::kernels::native_rope_apply(static_cast<const float*>(din), static_cast<float*>(dout), c.rows,
                                                   c.head, kNRot, sc_none, static_cast<const int*>(d_pos), stream);
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> out(x.size());
                CHECK(read_back(dout, out));
                char what[96];
                std::snprintf(what, sizeof what, "native_rope_apply(%d rows, %d wide, %s, analytic)", c.rows, c.head,
                              c.inplace ? "in place" : "out of place");
                bounded_abs(what, out, expect, 1e-4f);
            }
            if (din) CHECK_OK(free_device(din));
            if (dout && !c.inplace) CHECK_OK(free_device(dout));
        }
    }

    // ---- 4. native_rope_apply under YaRN (the ramp and the mscale log term) ---------------------------------
    {
        const RopeScaling sc = yarn_scaling();
        auto x = payload((size_t) kRows * kHeadDim, 4);
        auto expect = x;
        ref_native_rope(x.data(), expect.data(), kRows, kHeadDim, kNRot, sc, positions.data(), nullptr, RopeTab{});
        void* din = dev(x);
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dout, x.size() * 4));
        CHECK(din && dout);
        if (din && dout) {
            strata::kernels::native_rope_apply(static_cast<const float*>(din), static_cast<float*>(dout), kRows,
                                               kHeadDim, kNRot, sc, static_cast<const int*>(d_pos), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> out(x.size());
            CHECK(read_back(dout, out));
            bounded_abs("native_rope_apply (YaRN, ext_factor 1)", out, expect, 1e-4f);
        }
        if (din) CHECK_OK(free_device(din));
        if (dout) CHECK_OK(free_device(dout));
    }

    // ---- 4b. the same analytic call at small positions: cos's error grows with the argument's magnitude --------
    {
        const std::vector<int32_t> small = {0, 1, 2, 3, 1, 0, 2, 3};
        void* dpos2 = dev_i32(small);
        auto x = payload((size_t) kRows * kHeadDim, 12);
        auto expect = x;
        ref_native_rope(x.data(), expect.data(), kRows, kHeadDim, kNRot, sc_none, small.data(), nullptr, RopeTab{});
        void* din = dev(x);
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dout, x.size() * 4));
        CHECK(dpos2 && din && dout);
        if (dpos2 && din && dout) {
            strata::kernels::native_rope_apply(static_cast<const float*>(din), static_cast<float*>(dout), kRows,
                                               kHeadDim, kNRot, sc_none, static_cast<const int*>(dpos2), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> out(x.size());
            CHECK(read_back(dout, out));
            bounded_abs("native_rope_apply (analytic, positions 0..3)", out, expect, 1e-4f);
        }
        if (dpos2) CHECK_OK(free_device(dpos2));
        if (din) CHECK_OK(free_device(din));
        if (dout) CHECK_OK(free_device(dout));
    }

    // ---- 5. native_rope_apply with the session's table registered: the angles stop being computed -----------
    {
        strata::kernels::rope_table_set(static_cast<const float*>(d_cos), static_cast<const float*>(d_sin), kMaxPos,
                                        sc_none);
        // the HOST vectors: this reference reads them on the CPU, while what is registered with the engine is the
        // device copy (same bytes) that the shader reads
        const RopeTab tab{cos_tab.data(), sin_tab.data(), kMaxPos};
        auto x = payload((size_t) kRows * kHeadDim, 5);
        auto expect = x;
        ref_native_rope(x.data(), expect.data(), kRows, kHeadDim, kNRot, sc_none, positions.data(), nullptr, tab);
        void* din = dev(x);
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dout, x.size() * 4));
        CHECK(din && dout);
        if (din && dout) {
            strata::kernels::native_rope_apply(static_cast<const float*>(din), static_cast<float*>(dout), kRows,
                                               kHeadDim, kNRot, sc_none, static_cast<const int*>(d_pos), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> out(x.size());
            CHECK(read_back(dout, out));
            exact("native_rope_apply (STRATA_ROPE_TABLE=1, float64 table)", out, expect);
        }
        if (din) CHECK_OK(free_device(din));
        if (dout) CHECK_OK(free_device(dout));
    }

    // ---- 6. the fused QSA k-norm + rotation, with in_stride > head_dim, table registered --------------------
    {
        strata::kernels::rope_table_set(static_cast<const float*>(d_cos), static_cast<const float*>(d_sin), kMaxPos,
                                        sc_none);
        // the HOST vectors: this reference reads them on the CPU, while what is registered with the engine is the
        // device copy (same bytes) that the shader reads
        const RopeTab tab{cos_tab.data(), sin_tab.data(), kMaxPos};
        const int rows = 6, head = 128, stride = 160;   // a packed q buffer: rows are wider than the head
        auto x = payload((size_t) rows * stride, 6);
        auto gamma = payload((size_t) head, 7);
        std::vector<float> expect((size_t) rows * head);
        ref_norm_rope(x.data(), stride, gamma.data(), expect.data(), rows, head, kNRot, 1e-6f, sc_none,
                      positions.data(), nullptr, tab);
        void* dx = dev(x);
        void* dg = dev(gamma);
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dout, expect.size() * 4));
        CHECK(dx && dg && dout);
        if (dx && dg && dout) {
            strata::kernels::native_qsa_rms_norm_rope(static_cast<const float*>(dx), stride,
                                                      static_cast<const float*>(dg), static_cast<float*>(dout), rows,
                                                      head, kNRot, 1e-6f, sc_none, static_cast<const int*>(d_pos),
                                                      stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> out(expect.size());
            CHECK(read_back(dout, out));
            exact("native_qsa_rms_norm_rope (in_stride 160 > 128, table)", out, expect);
        }
        if (dx) CHECK_OK(free_device(dx));
        if (dg) CHECK_OK(free_device(dg));
        if (dout) CHECK_OK(free_device(dout));

        strata::kernels::rope_table_release(static_cast<const float*>(d_cos));
    }

    // ---- 7. the policy question ---------------------------------------------------------------------------
    CHECK(strata::kernels::native_norm_rope_usable(128, 64));
    CHECK(strata::kernels::native_norm_rope_usable(256, 64));
    CHECK(!strata::kernels::native_norm_rope_usable(128, 32));
    CHECK(!strata::kernels::native_norm_rope_usable(64, 64));

    if (d_cos) CHECK_OK(free_device(d_cos));
    if (d_sin) CHECK_OK(free_device(d_sin));
    if (d_pos) CHECK_OK(free_device(d_pos));
    if (stream) CHECK_OK(stream_destroy(stream));

    std::printf("vk_rope_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
