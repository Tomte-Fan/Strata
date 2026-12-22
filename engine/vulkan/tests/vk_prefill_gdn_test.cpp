// engine/vulkan/tests/vk_prefill_gdn_test.cpp - the prompt GDN test: the GDN layer's chunk kernels
// (src/engine/prefill_gdn.cpp over shaders/pf_gdn.comp).
//
//   gdn_gates   the softplus/sigmoid pair against a float64 reference: beta tightly, gate at the CUDA's own
//               `v > 20` branch (the softplus reaches 1e-18 there, where ULP is meaningless - vk-gdn_test's bound)
//   gdn_conv    the 4-tap conv + SiLU per element, the history's advance (bitwise: copies), and the q/k heads'
//               L2 norm - all against a float64 transcription, with the history checked bitwise
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/kernels.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::prefill;
namespace strata::prefill { extern int g_gdn_chunked_force; }   // prefill_gdn.cpp: the chunked scan on (1) or off (0)
namespace strata::prefill { extern int g_gdn_fuse_force; }      // prefill_gdn.cpp: the fused conv + scan on (1) or off (0)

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

// the compiled model shape (Flash-Next 10240 / 16 / 48, q4_lite 8192 / 16 / 32): the kernels are built for it
constexpr int C = (int) strata::core::kCompiledGeometry.ssm_conv_channels, HK = (int) strata::core::kCompiledGeometry.ssm_k_heads,
              HV = (int) strata::core::kCompiledGeometry.ssm_v_heads, S = (int) strata::core::kCompiledGeometry.ssm_state_size;

uint32_t g_seed = 41;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
float unit() { return float(rnd()) / float(1u << 24); }

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}
bool upload(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kHostToDevice) == kSuccess;
}
bool download(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kDeviceToHost) == kSuccess;
}

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        d += std::fabs(double(a[i]) - double(b[i]));
        m += std::fabs(double(a[i]));
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

// the reference's xor tree, lane for lane
void xor_sum_tree(float* a) {
    for (int o = 16; o > 0; o >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = a[l] + a[l ^ o];
        std::memcpy(a, next, sizeof next);
    }
}

bool chunked_scan_check(Stream stream) {
    using strata::prefill::gdn_recurrence;
    if (!device_has_coopmat(false, true)) return false;
    for (const int64_t T : {int64_t(77), int64_t(1000), int64_t(4000)}) {
        const float eps = 1e-6f;
        const int64_t ld16 = int64_t(HV) * S;
        const int64_t n_state = int64_t(S) * HV * S;
        std::vector<float> state(static_cast<size_t>(n_state)), hgt(static_cast<size_t>(T * C)), gate(size_t(T * HV)), beta(size_t(T * HV));
        std::vector<float> z(static_cast<size_t>(T * HV * S)), gamma(static_cast<size_t>(S));
        for (auto& v : state) v = (unit() * 2.0f - 1.0f) * 0.1f;
        for (auto& v : hgt) v = unit() * 2.0f - 1.0f;
        for (int64_t t = 0; t < T; ++t)   // the q / k heads' rows have unit length, as the conv's L2 leaves them
            for (int head = 0; head < 2 * HK; ++head) {
                double ss = 0.0;
                for (int d = 0; d < S; ++d) ss += double(hgt[size_t(t * C + head * S + d)]) * hgt[size_t(t * C + head * S + d)];
                for (int d = 0; d < S; ++d) hgt[size_t(t * C + head * S + d)] = float(hgt[size_t(t * C + head * S + d)] / std::sqrt(ss));
            }
        for (auto& v : gate) v = -unit() * 1.5f;
        for (auto& v : beta) v = unit();
        for (auto& v : z) v = unit() * 6.0f - 3.0f;
        for (auto& v : gamma) v = unit() * 2.0f - 1.0f;
        void* ds = dev_alloc(state.size() * 4);
        void* dhg = dev_alloc(hgt.size() * 4);
        void* dga = dev_alloc(gate.size() * 4);
        void* dbe = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dy = dev_alloc(size_t(T * HV * S) * 4);
        void* dy16 = dev_alloc(size_t(T * ld16) * 2);
        CHECK(ds && dhg && dga && dbe && dz && dgm && dy && dy16);
        if (!(ds && dhg && dga && dbe && dz && dgm && dy && dy16)) return true;
        CHECK(upload(dhg, hgt.data(), hgt.size() * 4));
        CHECK(upload(dga, gate.data(), gate.size() * 4));
        CHECK(upload(dbe, beta.data(), beta.size() * 4));
        CHECK(upload(dz, z.data(), z.size() * 4));
        CHECK(upload(dgm, gamma.data(), gamma.size() * 4));
        std::vector<float> st_out[2];
        std::vector<uint16_t> y_out[2];
        double ms[2] = {0, 0};
        for (int k = 0; k < 2; ++k) {
            strata::prefill::g_gdn_chunked_force = k;
            for (int rep = 0; rep < 4; ++rep) {   // the last three timed
                CHECK(upload(ds, state.data(), state.size() * 4));
                CHECK_OK(stream_synchronize(stream));
                const auto t0 = std::chrono::steady_clock::now();
                gdn_recurrence(static_cast<float*>(ds), static_cast<const float*>(dhg), static_cast<const float*>(dga),
                               static_cast<const float*>(dbe), static_cast<const float*>(dz), static_cast<const float*>(dgm),
                               eps, static_cast<float*>(dy), static_cast<uint16_t*>(dy16), T, stream, ld16);
                CHECK_OK(stream_synchronize(stream));
                if (rep > 0) ms[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 3.0;
            }
            st_out[k].resize(state.size());
            y_out[k].resize(size_t(T * ld16));
            CHECK(download(st_out[k].data(), ds, state.size() * 4));
            CHECK(download(y_out[k].data(), dy16, size_t(T * ld16) * 2));
        }
        strata::prefill::g_gdn_chunked_force = -1;
        std::vector<float> ya[2];
        for (int k = 0; k < 2; ++k) {
            ya[k].resize(y_out[k].size());
            for (size_t i = 0; i < y_out[k].size(); ++i) ya[k][i] = strata::kernels::f32_from_f16(y_out[k][i]);
        }
        const double r_st = rel_l1(st_out[0], st_out[1]), r_y = rel_l1(ya[0], ya[1]);
        bool finite = true;
        for (float v : ya[1]) finite = finite && std::isfinite(v);
        for (float v : st_out[1]) finite = finite && std::isfinite(v);
        ++g_checks;
        const bool ok = finite && r_st < 2e-3 && r_y < 5e-3;
        std::printf("vk_prefill_gdn_test: chunked scan T %lld: state rel %.3e, y16 rel %.3e against the serial scan%s; "
                    "serial %.3f ms, chunked %.3f ms\n", (long long) T, r_st, r_y, ok ? "" : " *** OFF ***", ms[0], ms[1]);
        if (!ok) ++g_fail;
        for (void* p : {ds, dhg, dga, dbe, dz, dgm, dy, dy16}) if (p) CHECK_OK(free_device(p));
    }
    return true;
}

// STRATA_VK_GDN_FUSE (gdn_conv16 + gdn_chunk_prep16 + gdn_w12): conv + scan from qkv, against gdn_conv + the serial scan and
// gdn_conv + the chunked scan (gdn_chunk.comp).  h is FLOAT16 in the fused form, so a tolerance; the history bitwise.  The
// time of each over the whole layer (conv, history, scan).  Returns false where the fused form does not run here.
bool fused_check(Stream stream) {
    using strata::prefill::gdn_conv;
    using strata::prefill::gdn_recurrence;
    if (!device_has_coopmat(false, true)) return false;
    bool ran = false;
    for (const int64_t T : {int64_t(77), int64_t(1000), int64_t(4096)}) {
        const float eps = 1e-6f;
        const int64_t ld16 = int64_t(HV) * S + 64;   // the prompt's padded y16 rows
        const int64_t n_state = int64_t(S) * HV * S;
        std::vector<float> state(static_cast<size_t>(n_state)), qkv(static_cast<size_t>(T * C)), hist(size_t(C) * 3), cw(size_t(C) * 4);
        std::vector<float> gate(size_t(T * HV)), beta(size_t(T * HV)), z(static_cast<size_t>(T * HV * S)), gamma(static_cast<size_t>(S));
        for (auto& v : state) v = (unit() * 2.0f - 1.0f) * 0.1f;
        for (auto& v : qkv) v = unit() * 2.0f - 1.0f;
        for (auto& v : hist) v = unit() * 2.0f - 1.0f;
        for (auto& v : cw) v = (unit() * 2.0f - 1.0f) * 0.8f;
        for (auto& v : gate) v = -unit() * 1.5f;
        for (auto& v : beta) v = unit();
        for (auto& v : z) v = unit() * 6.0f - 3.0f;
        for (auto& v : gamma) v = unit() * 2.0f - 1.0f;
        void* ds = dev_alloc(state.size() * 4);
        void* dq = dev_alloc(qkv.size() * 4);
        void* dhi = dev_alloc(hist.size() * 4);
        void* dcw = dev_alloc(cw.size() * 4);
        void* dh = dev_alloc(qkv.size() * 4);
        void* dga = dev_alloc(gate.size() * 4);
        void* dbe = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dy = dev_alloc(size_t(T * HV * S) * 4);
        void* dy16 = dev_alloc(size_t(T * ld16) * 2);
        CHECK(ds && dq && dhi && dcw && dh && dga && dbe && dz && dgm && dy && dy16);
        if (!(ds && dq && dhi && dcw && dh && dga && dbe && dz && dgm && dy && dy16)) return true;
        CHECK(upload(dq, qkv.data(), qkv.size() * 4));
        CHECK(upload(dcw, cw.data(), cw.size() * 4));
        CHECK(upload(dga, gate.data(), gate.size() * 4));
        CHECK(upload(dbe, beta.data(), beta.size() * 4));
        CHECK(upload(dz, z.data(), z.size() * 4));
        CHECK(upload(dgm, gamma.data(), gamma.size() * 4));
        // 0: conv + serial scan, 1: conv + chunked scan, 2: fused
        std::vector<float> st_out[3], hi_out[3];
        std::vector<float> ya[3];
        double ms[3] = {0, 0, 0};
        bool fused_ran = true;
        for (int k = 0; k < 3; ++k) {
            strata::prefill::g_gdn_chunked_force = k == 0 ? 0 : 1;
            strata::prefill::g_gdn_fuse_force = k == 2 ? 1 : 0;
            for (int rep = 0; rep < 6; ++rep) {   // the last five timed
                CHECK(upload(ds, state.data(), state.size() * 4));
                CHECK(upload(dhi, hist.data(), hist.size() * 4));
                CHECK_OK(stream_synchronize(stream));
                const auto t0 = std::chrono::steady_clock::now();
                bool f = false;
                if (k == 2)
                    f = gdn_conv_recurrence_fused(static_cast<float*>(dhi), static_cast<const float*>(dq), static_cast<const float*>(dcw),
                                                  static_cast<float*>(dh), static_cast<float*>(ds), static_cast<const float*>(dga),
                                                  static_cast<const float*>(dbe), static_cast<const float*>(dz),
                                                  static_cast<const float*>(dgm), eps, eps, static_cast<float*>(dy),
                                                  static_cast<uint16_t*>(dy16), T, stream, ld16);
                if (k == 2 && !f) { fused_ran = false; break; }
                if (!f) {
                    gdn_conv(static_cast<float*>(dhi), static_cast<const float*>(dq), static_cast<const float*>(dcw), static_cast<float*>(dh),
                             T, eps, stream);
                    gdn_recurrence(static_cast<float*>(ds), static_cast<const float*>(dh), static_cast<const float*>(dga),
                                   static_cast<const float*>(dbe), static_cast<const float*>(dz), static_cast<const float*>(dgm),
                                   eps, static_cast<float*>(dy), static_cast<uint16_t*>(dy16), T, stream, ld16);
                }
                CHECK_OK(stream_synchronize(stream));
                if (rep > 0) ms[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
            }
            if (!fused_ran) break;
            st_out[k].resize(state.size());
            hi_out[k].resize(hist.size());
            std::vector<uint16_t> y16(size_t(T * ld16));
            CHECK(download(st_out[k].data(), ds, state.size() * 4));
            CHECK(download(hi_out[k].data(), dhi, hist.size() * 4));
            CHECK(download(y16.data(), dy16, y16.size() * 2));
            ya[k].clear();
            for (int64_t t = 0; t < T; ++t)   // the written columns only (the pad is not the kernels')
                for (int64_t i = 0; i < int64_t(HV) * S; ++i) ya[k].push_back(strata::kernels::f32_from_f16(y16[size_t(t * ld16 + i)]));
        }
        strata::prefill::g_gdn_chunked_force = -1;
        strata::prefill::g_gdn_fuse_force = -1;
        if (fused_ran) {
            ran = true;
            bool finite = true;
            for (float v : ya[2]) finite = finite && std::isfinite(v);
            for (float v : st_out[2]) finite = finite && std::isfinite(v);
            const double r_st0 = rel_l1(st_out[0], st_out[2]), r_y0 = rel_l1(ya[0], ya[2]);
            const double r_st1 = rel_l1(st_out[1], st_out[2]), r_y1 = rel_l1(ya[1], ya[2]);
            const double c_st = rel_l1(st_out[0], st_out[1]), c_y = rel_l1(ya[0], ya[1]);
            const bool hist_same = std::memcmp(hi_out[0].data(), hi_out[2].data(), hist.size() * 4) == 0;
            ++g_checks;
            const bool ok = finite && hist_same && r_st0 < 2e-3 && r_y0 < 5e-3;
            std::printf("vk_prefill_gdn_test: fused conv + scan T %lld: against serial state rel %.3e, y16 rel %.3e (chunked: %.3e, "
                        "%.3e); against chunked %.3e, %.3e; history %s%s; serial %.3f ms, chunked %.3f ms, fused %.3f ms\n",
                        (long long) T, r_st0, r_y0, c_st, c_y, r_st1, r_y1, hist_same ? "bitwise" : "*** DIFFERS ***",
                        ok ? "" : " *** OFF ***", ms[0], ms[1], ms[2]);
            if (!ok) ++g_fail;
        }
        for (void* p : {ds, dq, dhi, dcw, dh, dga, dbe, dz, dgm, dy, dy16}) if (p) CHECK_OK(free_device(p));
        if (!fused_ran) break;
    }
    return ran;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_prefill_gdn_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_prefill_gdn_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    const int64_t T = 5;   // small on purpose: the history's pre-chunk branch is exercised

    // ---- gdn_gates
    {
        std::vector<float> ab(static_cast<size_t>(T * 2 * HV)), dt(static_cast<size_t>(HV)), ssm_a(static_cast<size_t>(HV));
        for (auto& v : ab) v = unit() * 8.0f - 4.0f;
        for (auto& v : dt) v = unit() * 4.0f - 2.0f;
        for (auto& v : ssm_a) v = unit() * 2.0f - 1.0f;
        std::vector<float> want_g(size_t(T * HV)), want_b(size_t(T * HV));
        for (int64_t t = 0; t < T; ++t)
            for (int h = 0; h < HV; ++h) {
                const double v = double(ab[size_t(t * 2 * HV + h)]) + double(dt[size_t(h)]);
                const double sp = v > 20.0 ? v : std::log1p(std::exp(v));
                want_g[size_t(t * HV + h)] = float(sp * double(ssm_a[size_t(h)]));
                want_b[size_t(t * HV + h)] = float(1.0 / (1.0 + std::exp(-double(ab[size_t(t * 2 * HV + HV + h)]))));
            }
        void* dab = dev_alloc(ab.size() * 4);
        void* ddt = dev_alloc(dt.size() * 4);
        void* dsa = dev_alloc(ssm_a.size() * 4);
        void* dg = dev_alloc(want_g.size() * 4);
        void* db = dev_alloc(want_b.size() * 4);
        CHECK(dab && ddt && dsa && dg && db);
        if (dab && ddt && dsa && dg && db) {
            CHECK(upload(dab, ab.data(), ab.size() * 4));
            CHECK(upload(ddt, dt.data(), dt.size() * 4));
            CHECK(upload(dsa, ssm_a.data(), ssm_a.size() * 4));
            gdn_gates(static_cast<const float*>(dab), static_cast<const float*>(ddt), static_cast<const float*>(dsa),
                      static_cast<float*>(dg), static_cast<float*>(db), T, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> gg(size_t(T * HV)), gb(size_t(T * HV));
            CHECK(download(gg.data(), dg, gg.size() * 4));
            CHECK(download(gb.data(), db, gb.size() * 4));
            double abs_g = 0.0, abs_b = 0.0;
            for (size_t i = 0; i < gg.size(); ++i) {
                abs_g = std::max(abs_g, std::fabs(double(gg[i]) - double(want_g[i])));
                abs_b = std::max(abs_b, std::fabs(double(gb[i]) - double(want_b[i])));
            }
            ++g_checks;
            std::printf("vk_prefill_gdn_test: gdn_gates: gate worst |err| %.2e, beta %.2e\n", abs_g, abs_b);
            if (abs_g > 1e-6 || abs_b > 1e-7) ++g_fail;
        }
        for (void* p : {dab, ddt, dsa, dg, db}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gdn_conv (+ history + L2)
    {
        const float eps = 1e-6f;
        std::vector<float> hist(static_cast<size_t>(C * 3)), qkv(static_cast<size_t>(T * C)), w(static_cast<size_t>(C * 4));
        for (auto& v : hist) v = unit() * 2.0f - 1.0f;
        for (auto& v : qkv) v = unit() * 2.0f - 1.0f;
        for (auto& v : w) v = unit() * 0.25f - 0.125f;

        std::vector<float> want(static_cast<size_t>(T * C));
        for (int c = 0; c < C; ++c) {
            float v0 = hist[size_t(c * 3)], v1 = hist[size_t(c * 3) + 1], v2 = hist[size_t(c * 3) + 2];
            for (int64_t t = 0; t < T; ++t) {
                const float x = qkv[size_t(t * C + c)];
                const float s = v0 * w[size_t(c * 4)] + v1 * w[size_t(c * 4) + 1] + v2 * w[size_t(c * 4) + 2] +
                                x * w[size_t(c * 4) + 3];
                want[size_t(t * C + c)] = s / (1.0f + std::exp(-double(s)));
                v0 = v1; v1 = v2; v2 = x;
            }
        }
        // the L2 of the q/k heads, the kernel's own tree
        for (int64_t t = 0; t < T; ++t)
            for (int head = 0; head < 2 * HK; ++head) {
                float a[32];
                for (int l = 0; l < 32; ++l) {
                    float v[4];
                    for (int j = 0; j < 4; ++j) {
                        const float x = want[size_t(t * C + head * S + j * 32 + l)];
                        v[j] = x * x;
                    }
                    a[l] = v[0] + v[1] + v[2] + v[3];
                }
                xor_sum_tree(a);
                // four partial sums per warp, as gdn_l2_kernel's leaders
                float part[4];
                for (int wI = 0; wI < 4; ++wI) {
                    float b[32];
                    for (int l = 0; l < 32; ++l) {
                        const float x = want[size_t(t * C + head * S + wI * 32 + l)];
                        b[l] = x * x;
                    }
                    xor_sum_tree(b);
                    part[wI] = b[0];
                }
                const float ss = part[0] + part[1] + part[2] + part[3];
                const float scale = 1.0f / std::sqrt(ss + eps);
                for (int j = 0; j < S; ++j) want[size_t(t * C + head * S + j)] *= scale;
            }
        std::vector<float> want_hist(hist);
        for (int c = 0; c < C; ++c) {
            float v[3];
            for (int k = 0; k < 3; ++k) {
                const int64_t t = T - 3 + k;
                v[k] = t >= 0 ? qkv[size_t(t * C + c)] : hist[size_t(c * 3 + (t + 3))];
            }
            for (int k = 0; k < 3; ++k) want_hist[size_t(c * 3 + k)] = v[k];
        }

        void* dh = dev_alloc(hist.size() * 4);
        void* dq = dev_alloc(qkv.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dout = dev_alloc(want.size() * 4);
        CHECK(dh && dq && dw && dout);
        if (dh && dq && dw && dout) {
            CHECK(upload(dh, hist.data(), hist.size() * 4));
            CHECK(upload(dq, qkv.data(), qkv.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            gdn_conv(static_cast<float*>(dh), static_cast<const float*>(dq), static_cast<const float*>(dw),
                     static_cast<float*>(dout), T, eps, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(want.size()), ghist(hist.size());
            CHECK(download(got.data(), dout, got.size() * 4));
            CHECK(download(ghist.data(), dh, ghist.size() * 4));
            const double rel = rel_l1(want, got);
            // split: the q/k heads (normalized) against the v channels (not)
            std::vector<float> wq, gq, wv, gv;
            for (int64_t t = 0; t < T; ++t)
                for (int c = 0; c < C; ++c) {
                    if (c < 2 * HK * S) { wq.push_back(want[size_t(t * C + c)]); gq.push_back(got[size_t(t * C + c)]); }
                    else { wv.push_back(want[size_t(t * C + c)]); gv.push_back(got[size_t(t * C + c)]); }
                }
            std::printf("vk_prefill_gdn_test:   q/k heads rel %.3e, v channels rel %.3e\n", rel_l1(wq, gq),
                        rel_l1(wv, gv));
            ++g_checks;
            std::printf("vk_prefill_gdn_test: gdn_conv + L2 rel %.3e\n", rel);
            if (rel > 1e-5) ++g_fail;
            ++g_checks;
            const bool h = std::memcmp(ghist.data(), want_hist.data(), ghist.size() * 4) == 0;
            std::printf("vk_prefill_gdn_test: gdn_conv history %s\n", h ? "bitwise" : "*** DIFFER ***");
            if (!h) ++g_fail;
        }
        for (void* p : {dh, dq, dw, dout}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gdn_recurrence (+ the output norm), and gdn_recurrence_state_only
    //
    // The reference is gdn_rec_cols_kernel + gdn_out_norm_kernel written out in float: per column the same fma
    // chain in the same order, the four row-group partials added as ((0+1)+2)+3, one transcendental per token
    // (the device's exp2(x * log2e) substitution, so the comparison is about the chain, not about libm).
    {
        const float eps = 1e-6f;
        const int64_t ld16 = int64_t(HV) * S + 64;   // padded on purpose: the norm must honour the stride
        const int64_t n_state = int64_t(S) * HV * S;
        std::vector<float> state(static_cast<size_t>(n_state)), hgt(static_cast<size_t>(T * C));
        std::vector<float> gate(static_cast<size_t>(T * HV)), beta(static_cast<size_t>(T * HV));
        std::vector<float> z(static_cast<size_t>(T * HV * S)), gamma(static_cast<size_t>(S));
        for (auto& v : state) v = unit() * 2.0f - 1.0f;
        for (auto& v : hgt) v = unit() * 2.0f - 1.0f;
        for (auto& v : gate) v = unit() * 4.0f - 2.0f;
        for (auto& v : beta) v = unit();
        for (auto& v : z) v = unit() * 6.0f - 3.0f;
        for (auto& v : gamma) v = unit() * 2.0f - 1.0f;

        // ---- the reference: the state, y (the unnormalized output), then y16
        std::vector<float> rstate(state), y(static_cast<size_t>(T * HV * S));
        for (int head = 0; head < HV; ++head)
            for (int cb = 0; cb < S / 32; ++cb)
                for (int c = 0; c < 32; ++c) {
                    const int col = cb * 32 + c;
                    const int qh = head % HK;
                    float s[4][32];
                    for (int rg = 0; rg < 4; ++rg)
                        for (int r = 0; r < 32; ++r)
                            s[rg][r] = rstate[size_t(((rg * 32 + r) * HV + head) * S + col)];
                    for (int64_t t = 0; t < T; ++t) {
                        float sq[128], sk[128];
                        for (int i = 0; i < S; ++i) {
                            sq[i] = hgt[size_t(t * C + qh * S + i)];
                            sk[i] = hgt[size_t(t * C + HK * S + qh * S + i)];
                        }
                        const float g = std::exp2(gate[size_t(t * HV + head)] * 1.4426950408889634f);
                        float kv[4] = {0, 0, 0, 0};
                        for (int rg = 0; rg < 4; ++rg)
                            for (int r = 0; r < 32; ++r) kv[rg] = std::fma(s[rg][r], sk[rg * 32 + r], kv[rg]);
                        const float kv_col = ((kv[0] + kv[1]) + kv[2]) + kv[3];
                        const float v = hgt[size_t(t * C + 2 * HK * S + head * S + col)];
                        const float delta = (v - g * kv_col) * beta[size_t(t * HV + head)];
                        float o[4] = {0, 0, 0, 0};
                        for (int rg = 0; rg < 4; ++rg)
                            for (int r = 0; r < 32; ++r) {
                                s[rg][r] = std::fma(g, s[rg][r], sk[rg * 32 + r] * delta);
                                o[rg] = std::fma(s[rg][r], sq[rg * 32 + r], o[rg]);
                            }
                        const float oc = (((o[0] + o[1]) + o[2]) + o[3]) * (1.0f / std::sqrt(float(S)));
                        y[size_t((t * HV + head) * S + col)] = oc;
                    }
                    for (int rg = 0; rg < 4; ++rg)
                        for (int r = 0; r < 32; ++r)
                            rstate[size_t(((rg * 32 + r) * HV + head) * S + col)] = s[rg][r];
                }
        std::vector<float> r16(static_cast<size_t>(T * ld16), 0.0f);
        for (int64_t t = 0; t < T; ++t)
            for (int head = 0; head < HV; ++head) {
                double ss = 0.0;
                for (int d = 0; d < S; ++d) ss += double(y[size_t((t * HV + head) * S + d)]) * double(y[size_t((t * HV + head) * S + d)]);
                for (int d = 0; d < S; ++d) {
                    const size_t at = size_t((t * HV + head) * S + d);
                    const double sig = 1.0 / (1.0 + std::exp(-double(z[at])));
                    r16[size_t(t * ld16 + head * S + d)] = float(
                        double(y[at]) * (1.0 / std::sqrt(ss / double(S) + double(eps))) * double(gamma[size_t(d)]) * sig);
                }
            }

        void* ds = dev_alloc(state.size() * 4);
        void* dhg = dev_alloc(hgt.size() * 4);
        void* dga = dev_alloc(gate.size() * 4);
        void* dbe = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dy = dev_alloc(y.size() * 4);
        void* dy16 = dev_alloc(size_t(T * ld16) * 2 + 64);
        CHECK(ds && dhg && dga && dbe && dz && dgm && dy && dy16);
        if (ds && dhg && dga && dbe && dz && dgm && dy && dy16) {
            CHECK(upload(ds, state.data(), state.size() * 4));
            CHECK(upload(dhg, hgt.data(), hgt.size() * 4));
            CHECK(upload(dga, gate.data(), gate.size() * 4));
            CHECK(upload(dbe, beta.data(), beta.size() * 4));
            CHECK(upload(dz, z.data(), z.size() * 4));
            CHECK(upload(dgm, gamma.data(), gamma.size() * 4));
            CHECK_OK(memset_device(dy16, 0xCD, size_t(T * ld16) * 2 + 64));
            gdn_recurrence(static_cast<float*>(ds), static_cast<const float*>(dhg), static_cast<const float*>(dga),
                           static_cast<const float*>(dbe), static_cast<const float*>(dz),
                           static_cast<const float*>(dgm), eps, static_cast<float*>(dy),
                           static_cast<uint16_t*>(dy16), T, stream, ld16);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> gs(state.size()), gy(y.size());
            std::vector<uint16_t> g16(size_t(T * ld16) + 32);
            CHECK(download(gs.data(), ds, gs.size() * 4));
            CHECK(download(gy.data(), dy, gy.size() * 4));
            CHECK(download(g16.data(), dy16, (size_t(T * ld16) + 32) * 2));
            const double r_st = rel_l1(rstate, gs), r_y = rel_l1(y, gy);
            ++g_checks;
            std::printf("vk_prefill_gdn_test: gdn_recurrence: state rel %.3e, y (unnormalized) rel %.3e\n", r_st, r_y);
            if (r_st > 1e-6 || r_y > 1e-6) ++g_fail;
            // the padded tail of every row, and the 32 halves past the last row, are untouched
            bool tail = true;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t d = int64_t(HV) * S; d < ld16; ++d) tail = tail && g16[size_t(t * ld16 + d)] == 0xCDCD;
            for (int i = 0; i < 16; ++i) tail = tail && g16[size_t(T * ld16) + size_t(i)] == 0xCDCD;
            ++g_checks;
            std::printf("vk_prefill_gdn_test: gdn_recurrence: ld16 %lld padding %s\n", (long long) ld16,
                        tail ? "untouched" : "*** WRITTEN ***");
            if (!tail) ++g_fail;
            // y16 against the host's v (fp16's own precision)
            double worst16 = 0.0;
            for (int64_t t = 0; t < T; ++t)
                for (int head = 0; head < HV; ++head)
                    for (int d = 0; d < S; ++d) {
                        const size_t at = size_t(t * ld16 + head * S + d);
                        const uint16_t bits = g16[at];
                        const float got = strata::kernels::f32_from_f16(bits);
                        const double want = double(r16[at]);
                        worst16 = std::max(worst16, std::fabs(double(got) - want) / (std::fabs(want) + 1e-3));
                    }
            ++g_checks;
            std::printf("vk_prefill_gdn_test: gdn_recurrence: y16 worst rel %.3e (fp16's own precision)\n", worst16);
            if (worst16 > 1.0e-3) ++g_fail;

            // ---- the state-only form: the same state and y (one launch, bitwise), no y16 write
            std::vector<float> gs2(state.size()), gy2(y.size());
            CHECK(upload(ds, state.data(), state.size() * 4));            // back to the start
            CHECK_OK(memset_device(dy16, 0xCD, size_t(T * ld16) * 2 + 64));
            gdn_recurrence_state_only(static_cast<float*>(ds), static_cast<const float*>(dhg),
                                      static_cast<const float*>(dga), static_cast<const float*>(dbe),
                                      static_cast<float*>(dy), T, stream);
            CHECK_OK(stream_synchronize(stream));
            CHECK(download(gs2.data(), ds, gs2.size() * 4));
            CHECK(download(gy2.data(), dy, gy2.size() * 4));
            std::vector<uint16_t> g16b(size_t(T * ld16) + 32);
            CHECK(download(g16b.data(), dy16, (size_t(T * ld16) + 32) * 2));
            ++g_checks;
            const bool same = std::memcmp(gs2.data(), gs.data(), gs2.size() * 4) == 0 &&
                              std::memcmp(gy2.data(), gy.data(), gy2.size() * 4) == 0;
            std::printf("vk_prefill_gdn_test: gdn_recurrence_state_only: state and y %s the full call's\n",
                        same ? "bitwise" : "*** DIFFER FROM ***");
            if (!same) ++g_fail;
            ++g_checks;
            bool untouched = true;
            for (uint16_t v : g16b) untouched = untouched && v == 0xCDCD;
            std::printf("vk_prefill_gdn_test: gdn_recurrence_state_only: y16 %s\n",
                        untouched ? "untouched" : "*** WRITTEN ***");
            if (!untouched) ++g_fail;
        }
        for (void* p : {ds, dhg, dga, dbe, dz, dgm, dy, dy16}) if (p) CHECK_OK(free_device(p));
    }

    // ---- the chunked scan (gdn_chunk.comp, STRATA_GDN_CHUNKED=1) against the serial one: FLOAT16 operands, so a tolerance;
    // realistic inputs (unit q / k rows, gates <= 0), a partial last chunk, and the time of each
    if (!chunked_scan_check(stream)) std::printf("vk_prefill_gdn_test: the chunked scan: SKIP (no FLOAT16 matrices)\n");
    if (!fused_check(stream)) std::printf("vk_prefill_gdn_test: the fused conv + scan: SKIP (not on this device)\n");

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_prefill_gdn_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
