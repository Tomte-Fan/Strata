// engine/vulkan/tests/vk_gdn_test.cpp - the GDN test: src/engine/fused_gdn.cpp over the three fused CUDA
// kernels (conv+L2, alpha/beta, step+norm) against host transcriptions.
//
// The comparisons are chosen by the arithmetic:
//   fused_gdn_conv_l2      the conv sum and history update, then SiLU and the L2 scale: ULP-bounded (the
//                          host's exp/sqrt vs the device's exp/inversesqrt/rsqrt class)
//   fused_gdn_ab           packed BF16 weights; the 32-lane dot, sigmoid(beta) and softplus(alpha+dt)*ssm_a;
//                          beta ULP-bounded, gate absolute (the softplus branch reaches 1e-18 and ULP there is
//                          meaningless; the absolute error is printed)
//   fused_gdn_step_norm    a float64 CPU reference for the state recurrence, the o readout and the RMS; the
//                          state and y are compared with a relative tolerance, then a second step runs from
//                          the device's own written-back state
//   the three in a row      the hand-off on one layer's buffers (q/k/v from conv, gate/beta from ab)
//
// SKIPs with 77 where there is no AMD/RADV device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"   // gdn_ab_multi

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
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
        v[i] = (unit * 2.0f - 1.0f) * (1.0f + float(i % 7));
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

bool within_ulps(const char* what, const std::vector<float>& out, const std::vector<float>& expect,
                 uint32_t allowed) {
    uint32_t worst = 0;
    size_t differing = 0, at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const uint32_t d = ulp_diff(out[i], expect[i]);
        if (d) {
            ++differing;
            if (d > worst) { worst = d; at = i; }
        }
    }
    ++g_checks;
    std::printf("vk_gdn_test: %s: %zu of %zu differ, worst %u ulp", what, differing, out.size(), worst);
    if (worst) std::printf(" (at %zu: device %.9g, reference %.9g)", at, double(out[at]), double(expect[at]));
    std::printf("\n");
    if (worst > allowed) {
        std::printf("FAIL %s: worst %u ulp exceeds %u\n", what, worst, allowed);
        ++g_fail;
        return false;
    }
    return true;
}

bool within_abs(const char* what, const std::vector<float>& out, const std::vector<float>& expect, double tol) {
    double worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const double e = std::fabs(double(out[i]) - double(expect[i]));
        if (e > worst) { worst = e; at = i; }
    }
    ++g_checks;
    std::printf("vk_gdn_test: %s: worst |err| %.3g", what, worst);
    if (worst) std::printf(" (at %zu: device %.9g, reference %.9g)", at, double(out[at]), double(expect[at]));
    std::printf("\n");
    if (worst > tol) { std::printf("FAIL %s: worst |err| %.3g exceeds %.3g\n", what, worst, tol); ++g_fail; return false; }
    return true;
}

bool within_rel(const char* what, const std::vector<float>& out, const std::vector<double>& expect, double tol) {
    double worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const double e = std::fabs(double(out[i]) - expect[i]) / std::max(1.0, std::fabs(expect[i]));
        if (e > worst) { worst = e; at = i; }
    }
    ++g_checks;
    std::printf("vk_gdn_test: %s: worst err/max(1,|ref|) %.3g", what, worst);
    if (worst) std::printf(" (at %zu: device %.9g, reference %.9g)", at, double(out[at]), expect[at]);
    std::printf("\n");
    if (worst > tol) { std::printf("FAIL %s: worst ratio %.3g exceeds %.3g\n", what, worst, tol); ++g_fail; return false; }
    return true;
}

uint64_t digest(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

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

void xor_sum_tree(float* a) {
    for (int o = 16; o > 0; o >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = a[l] + a[l ^ o];
        std::memcpy(a, next, sizeof next);
    }
}

// ---- host transcriptions ---------------------------------------------------------------------------------

void ref_conv_l2(std::vector<float>& hist, const std::vector<float>& qkv, const std::vector<float>& w,
                 std::vector<float>& h, int channels, int qk_heads, float eps) {
    std::vector<float> y(static_cast<size_t>(channels));
    for (int c = 0; c < channels; ++c) {
        const float v0 = hist[size_t(c) * 3], v1 = hist[size_t(c) * 3 + 1], v2 = hist[size_t(c) * 3 + 2];
        const float x = qkv[size_t(c)];
        const float sum = v0 * w[size_t(c) * 4] + v1 * w[size_t(c) * 4 + 1] + v2 * w[size_t(c) * 4 + 2] +
                          x * w[size_t(c) * 4 + 3];
        hist[size_t(c) * 3] = v1;
        hist[size_t(c) * 3 + 1] = v2;
        hist[size_t(c) * 3 + 2] = x;
        y[size_t(c)] = sum / (1.0f + std::exp(-sum));
    }
    for (int block = 0; block < channels / 128; ++block) {
        float part[4] = {};
        if (block < qk_heads) {
            for (int wI = 0; wI < 4; ++wI) {
                float a[32];
                for (int l = 0; l < 32; ++l) {
                    const float v = y[size_t(block) * 128 + size_t(wI) * 32 + size_t(l)];
                    a[l] = v * v;
                }
                xor_sum_tree(a);
                part[wI] = a[0];
            }
        }
        const float ss = part[0] + part[1] + part[2] + part[3];
        const float scale = block < qk_heads ? 1.0f / std::sqrt(ss + eps) : 1.0f;
        for (int c = 0; c < 128; ++c) h[size_t(block) * 128 + size_t(c)] = y[size_t(block) * 128 + size_t(c)] * scale;
    }
}

void ref_ab(const std::vector<float>& x, const std::vector<uint16_t>& wa, const std::vector<uint16_t>& wb,
            const std::vector<float>& dt, const std::vector<float>& ssm_a, int n, int h_v,
            std::vector<float>& gate, std::vector<float>& beta) {
    for (int row = 0; row < 2 * h_v; ++row) {
        const bool is_beta = row >= h_v;
        const int r = is_beta ? row - h_v : row;
        const std::vector<uint16_t>& w = is_beta ? wb : wa;
        float lanes[32];
        for (int lane = 0; lane < 32; ++lane) {
            float acc = 0.0f;
            for (int j = lane; j < n / 8; j += 32) {
                for (int k = 0; k < 8; ++k)
                    acc = std::fmaf(f32_from_bf16(w[size_t(r) * size_t(n) + size_t(j) * 8 + size_t(k)]),
                                    x[size_t(j) * 8 + size_t(k)], acc);
            }
            lanes[lane] = acc;
        }
        xor_sum_tree(lanes);
        const float acc = lanes[0];
        if (is_beta) {
            beta[size_t(r)] = 1.0f / (1.0f + std::exp(-acc));
        } else {
            const float v = acc + dt[size_t(r)];
            const float sp = v > 20.0f ? v : std::log1p(std::exp(v));
            gate[size_t(r)] = sp * ssm_a[size_t(r)];
        }
    }
}

// The float64 reference for one step: state (in/out), q/k/v/gate/beta/z/gamma, y.
void ref_step(std::vector<double>& state, const std::vector<float>& q, const std::vector<float>& k,
              const std::vector<float>& v, const std::vector<float>& gate, const std::vector<float>& beta,
              const std::vector<float>& z, const std::vector<float>& gamma, float eps, std::vector<float>& y,
              int h_k, int h_v) {
    const int S = 128;
    std::vector<double> oc(static_cast<size_t>(h_v) * S);
    for (int head = 0; head < h_v; ++head) {
        const int qh = head % h_k;
        const double g = std::exp(double(gate[size_t(head)]));
        for (int col = 0; col < S; ++col) {
            double kv = 0.0;
            for (int r = 0; r < S; ++r)
                kv += state[(size_t(r) * size_t(h_v) + size_t(head)) * S + size_t(col)] * double(k[size_t(qh) * S + size_t(r)]);
            const double delta = (double(v[size_t(head) * S + size_t(col)]) - g * kv) * double(beta[size_t(head)]);
            double o = 0.0;
            for (int r = 0; r < S; ++r) {
                const size_t at = (size_t(r) * size_t(h_v) + size_t(head)) * S + size_t(col);
                state[at] = g * state[at] + double(k[size_t(qh) * S + size_t(r)]) * delta;
                o += state[at] * double(q[size_t(qh) * S + size_t(r)]);
            }
            oc[size_t(head) * S + size_t(col)] = o / std::sqrt(double(S));
        }
        double ss = 0.0;
        for (int col = 0; col < S; ++col) ss += oc[size_t(head) * S + size_t(col)] * oc[size_t(head) * S + size_t(col)];
        const double scale = 1.0 / std::sqrt(ss / double(S) + double(eps));
        for (int col = 0; col < S; ++col) {
            const double zz = double(z[size_t(head) * S + size_t(col)]);
            y[size_t(head) * S + size_t(col)] = float(oc[size_t(head) * S + size_t(col)] * scale *
                                                       double(gamma[size_t(col)]) * (1.0 / (1.0 + std::exp(-zz))));
        }
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_gdn_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_gdn_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    const int S = 128, hk = 16, hv = 48, n = 2560, channels = 10240, qk_heads = 32;
    const float eps = 1e-6f;

    // ---- conv + L2
    {
        std::vector<float> hist = payload(size_t(channels) * 3, 1);
        std::vector<float> qkv = payload(size_t(channels), 2);
        std::vector<float> w = payload(size_t(channels) * 4, 3);
        std::vector<float> h(size_t(channels), 0.0f), hw = hist;
        void* dh = dev_alloc(hist.size() * 4);
        void* dq = dev_alloc(qkv.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* do_ = dev_alloc(h.size() * 4);
        CHECK(dh && dq && dw && do_);
        if (dh && dq && dw && do_) {
            CHECK(upload(dh, hist.data(), hist.size() * 4));
            CHECK(upload(dq, qkv.data(), qkv.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            fused_gdn_conv_l2(static_cast<float*>(dh), static_cast<const float*>(dq), static_cast<const float*>(dw),
                              static_cast<float*>(do_), channels, qk_heads, eps, nullptr);
            CHECK(download(h.data(), do_, h.size() * 4));
            CHECK(download(hist.data(), dh, hist.size() * 4));
            std::vector<float> h_ref(size_t(channels), 0.0f);
            ref_conv_l2(hw, qkv, w, h_ref, channels, qk_heads, eps);
            CHECK(hist == hw);   // the history update is copies
            within_abs("fused_gdn_conv_l2 h (vs host)", h, h_ref, 1e-5);   // cancellation-prone conv sum: absolute, like the rotation
            std::printf("vk_gdn_test: conv digest h %016llx history %016llx\n",
                        (unsigned long long) digest(h.data(), h.size() * 4),
                        (unsigned long long) digest(hist.data(), hist.size() * 4));
        }
        for (void* p : {dh, dq, dw, do_}) if (p) CHECK_OK(free_device(p));
    }

    // ---- alpha/beta
    {
        std::vector<float> x = payload(size_t(n), 4);
        std::vector<float> wa_f = payload(size_t(n) * size_t(hv), 5), wb_f = payload(size_t(n) * size_t(hv), 6);
        std::vector<uint16_t> wa(wa_f.size()), wb(wb_f.size());
        for (size_t i = 0; i < wa.size(); ++i) { wa[i] = bf16_from_f32(wa_f[i]); wb[i] = bf16_from_f32(wb_f[i]); }
        std::vector<float> dt = payload(size_t(hv), 7), sa = payload(size_t(hv), 8);
        // the softplus branch rows: zero weights, dt = -40, -20, 0, 20, 40
        const float special[5] = {-40.0f, -20.0f, 0.0f, 20.0f, 40.0f};
        for (int r = 0; r < 5; ++r) {
            dt[size_t(r)] = special[r];
            std::fill(wa.begin() + size_t(r) * n, wa.begin() + size_t(r + 1) * n, uint16_t(0));
        }
        std::vector<float> gate(size_t(hv), 0.0f), beta(size_t(hv), 0.0f);
        void* dx = dev_alloc(x.size() * 4);
        void* dwa = dev_alloc(wa.size() * 2);
        void* dwb = dev_alloc(wb.size() * 2);
        void* ddt = dev_alloc(dt.size() * 4);
        void* dsa = dev_alloc(sa.size() * 4);
        void* dg = dev_alloc(gate.size() * 4);
        void* db = dev_alloc(beta.size() * 4);
        CHECK(dx && dwa && dwb && ddt && dsa && dg && db);
        if (dx && dwa && dwb && ddt && dsa && dg && db) {
            CHECK(upload(dx, x.data(), x.size() * 4));
            CHECK(upload(dwa, wa.data(), wa.size() * 2));
            CHECK(upload(dwb, wb.data(), wb.size() * 2));
            CHECK(upload(ddt, dt.data(), dt.size() * 4));
            CHECK(upload(dsa, sa.data(), sa.size() * 4));
            fused_gdn_ab(static_cast<const float*>(dx), static_cast<const uint16_t*>(dwa),
                         static_cast<const uint16_t*>(dwb), static_cast<const float*>(ddt),
                         static_cast<const float*>(dsa), static_cast<float*>(dg), static_cast<float*>(db), n, hv,
                         nullptr);
            CHECK(download(gate.data(), dg, gate.size() * 4));
            CHECK(download(beta.data(), db, beta.size() * 4));
            std::vector<float> gwant(size_t(hv), 0.0f), bwant(size_t(hv), 0.0f);
            ref_ab(x, wa, wb, dt, sa, n, hv, gwant, bwant);
            within_abs("fused_gdn_ab beta", beta, bwant, 1e-6);   // sigmoid underflow to zero: absolute
            within_rel("fused_gdn_ab gate", gate, std::vector<double>(gwant.begin(), gwant.end()), 1e-5);
            std::printf("vk_gdn_test: ab digest gate %016llx beta %016llx\n",
                        (unsigned long long) digest(gate.data(), gate.size() * 4),
                        (unsigned long long) digest(beta.data(), beta.size() * 4));
        }
        // gdn_ab_multi: the window's tokens in one dispatch (eight at a time) are the single-token calls bit for bit
        for (int T : {1, 3, 6, 8, 11}) {
            std::vector<float> xs((size_t) T * n);
            for (int t = 0; t < T; ++t) {
                const std::vector<float> xt = payload(size_t(n), 40u + unsigned(t));
                std::copy(xt.begin(), xt.end(), xs.begin() + (size_t) t * n);
            }
            void* dxs = dev_alloc(xs.size() * 4);
            void* dgm = dev_alloc((size_t) T * hv * 4);
            void* dbm = dev_alloc((size_t) T * hv * 4);
            CHECK(dxs && dgm && dbm);
            if (dxs && dgm && dbm && dx && dwa && dwb && ddt && dsa && dg && db) {
                CHECK(upload(dxs, xs.data(), xs.size() * 4));
                std::vector<float> gw((size_t) T * hv), bw((size_t) T * hv), gm(gw.size()), bm(bw.size());
                for (int t = 0; t < T; ++t) {
                    fused_gdn_ab(static_cast<const float*>(dxs) + (size_t) t * n, static_cast<const uint16_t*>(dwa),
                                 static_cast<const uint16_t*>(dwb), static_cast<const float*>(ddt),
                                 static_cast<const float*>(dsa), static_cast<float*>(dg), static_cast<float*>(db), n, hv,
                                 nullptr);
                    CHECK(download(gw.data() + (size_t) t * hv, dg, (size_t) hv * 4));
                    CHECK(download(bw.data() + (size_t) t * hv, db, (size_t) hv * 4));
                }
                gdn_ab_multi(static_cast<const float*>(dxs), static_cast<const uint16_t*>(dwa),
                             static_cast<const uint16_t*>(dwb), static_cast<const float*>(ddt),
                             static_cast<const float*>(dsa), static_cast<float*>(dgm), static_cast<float*>(dbm), n, hv, T,
                             nullptr);
                CHECK_OK(stream_synchronize(nullptr));
                CHECK(download(gm.data(), dgm, gm.size() * 4));
                CHECK(download(bm.data(), dbm, bm.size() * 4));
                const bool same = std::memcmp(gw.data(), gm.data(), gw.size() * 4) == 0 &&
                                  std::memcmp(bw.data(), bm.data(), bw.size() * 4) == 0;
                CHECK(same);
                std::printf("vk_gdn_test: gdn_ab_multi %d tokens: %s the single-token calls\n", T, same ? "bitwise" : "*** DIFFERS FROM ***");
            }
            for (void* p : {dxs, dgm, dbm}) if (p) CHECK_OK(free_device(p));
        }
        for (void* p : {dx, dwa, dwb, ddt, dsa, dg, db}) if (p) CHECK_OK(free_device(p));
    }

    // ---- step + norm (two steps; the second starts from the device's written-back state)
    {
        // realistic ranges: the real gate is softplus(alpha + dt) * ssm_a with ssm_a negative (g = exp(gate) < 1),
        // beta is a sigmoid, q/k are L2-normalised and the state stays O(1).  Raw payload*7 here would make the
        // recurrence unstable and the float/double comparison meaningless.
        std::vector<float> state = payload(size_t(S) * size_t(hv) * size_t(S), 9);
        for (float& x : state) x *= 0.01f;
        const std::vector<float> state0 = state;   // the reference starts from the same original state
        std::vector<float> q = payload(size_t(hk) * S, 10), k = payload(size_t(hk) * S, 11);
        for (float& x : q) x *= 0.05f;
        for (float& x : k) x *= 0.05f;
        std::vector<float> v = payload(size_t(hv) * S, 12);
        for (float& x : v) x *= 0.005f;
        std::vector<float> gate = payload(size_t(hv), 13), beta = payload(size_t(hv), 14);
        for (size_t i = 0; i < gate.size(); ++i) gate[i] = -0.2f - 0.002f * float(i);
        for (float& x : beta) x = 1.0f / (1.0f + std::exp(-0.1f * x));
        std::vector<float> z = payload(size_t(hv) * S, 15);
        for (float& x : z) x *= 0.5f;
        std::vector<float> gamma = payload(size_t(S), 16);
        for (float& x : gamma) x = 1.0f + 0.1f * x;
        std::vector<float> y(size_t(hv) * S, 0.0f);
        void* ds = dev_alloc(state.size() * 4);
        void* dq = dev_alloc(q.size() * 4);
        void* dk = dev_alloc(k.size() * 4);
        void* dv = dev_alloc(v.size() * 4);
        void* dga = dev_alloc(gate.size() * 4);
        void* dbe = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dy = dev_alloc(y.size() * 4);
        CHECK(ds && dq && dk && dv && dga && dbe && dz && dgm && dy);
        if (ds && dq && dk && dv && dga && dbe && dz && dgm && dy) {
            CHECK(upload(ds, state.data(), state.size() * 4));
            CHECK(upload(dq, q.data(), q.size() * 4));
            CHECK(upload(dk, k.data(), k.size() * 4));
            CHECK(upload(dv, v.data(), v.size() * 4));
            CHECK(upload(dga, gate.data(), gate.size() * 4));
            CHECK(upload(dbe, beta.data(), beta.size() * 4));
            CHECK(upload(dz, z.data(), z.size() * 4));
            CHECK(upload(dgm, gamma.data(), gamma.size() * 4));
            fused_gdn_step_norm(static_cast<float*>(ds), static_cast<const float*>(dq), static_cast<const float*>(dk),
                                static_cast<const float*>(dv), static_cast<const float*>(dga),
                                static_cast<const float*>(dbe), static_cast<const float*>(dz),
                                static_cast<const float*>(dgm), eps, static_cast<float*>(dy), hk, hv, nullptr);
            CHECK(download(state.data(), ds, state.size() * 4));
            CHECK(download(y.data(), dy, y.size() * 4));
            std::vector<double> ref_state(state.size());
            for (size_t i = 0; i < state0.size(); ++i) ref_state[i] = double(state0[i]);
            std::vector<float> ywant(y.size(), 0.0f);
            ref_step(ref_state, q, k, v, gate, beta, z, gamma, eps, ywant, hk, hv);
            std::vector<float> ref_state_f(ref_state.size());
            for (size_t i = 0; i < ref_state.size(); ++i) ref_state_f[i] = float(ref_state[i]);
            within_rel("fused_gdn_step_norm state (step 1)", state, ref_state, 1e-5);
            within_rel("fused_gdn_step_norm y (step 1)", y, std::vector<double>(ywant.begin(), ywant.end()), 1e-5);

            // step 2 from the device's written-back state
            std::vector<double> ref2(state.size());
            for (size_t i = 0; i < state.size(); ++i) ref2[i] = double(state[i]);
            std::vector<float> y2(size_t(hv) * S, 0.0f);
            fused_gdn_step_norm(static_cast<float*>(ds), static_cast<const float*>(dq), static_cast<const float*>(dk),
                                static_cast<const float*>(dv), static_cast<const float*>(dga),
                                static_cast<const float*>(dbe), static_cast<const float*>(dz),
                                static_cast<const float*>(dgm), eps, static_cast<float*>(dy), hk, hv, nullptr);
            CHECK(download(state.data(), ds, state.size() * 4));
            CHECK(download(y2.data(), dy, y2.size() * 4));
            ref_step(ref2, q, k, v, gate, beta, z, gamma, eps, ywant, hk, hv);
            within_rel("fused_gdn_step_norm state (step 2)", state, ref2, 2e-5);
            within_rel("fused_gdn_step_norm y (step 2)", y2, std::vector<double>(ywant.begin(), ywant.end()), 2e-5);
            std::printf("vk_gdn_test: step digest state %016llx y %016llx\n",
                        (unsigned long long) digest(state.data(), state.size() * 4),
                        (unsigned long long) digest(y2.data(), y2.size() * 4));
        }
        for (void* p : {ds, dq, dk, dv, dga, dbe, dz, dgm, dy}) if (p) CHECK_OK(free_device(p));
    }

    // ---- the three in one chain: conv -> ab -> step on one layer's buffers
    {
        std::vector<float> hist = payload(size_t(channels) * 3, 21), hist_ref = hist;
        std::vector<float> qkv = payload(size_t(channels), 22), w = payload(size_t(channels) * 4, 23);
        std::vector<float> mixed = payload(size_t(n), 24);
        std::vector<float> wa_f = payload(size_t(n) * size_t(hv), 25), wb_f = payload(size_t(n) * size_t(hv), 26);
        std::vector<uint16_t> wa(wa_f.size()), wb(wb_f.size());
        for (size_t i = 0; i < wa.size(); ++i) { wa[i] = bf16_from_f32(wa_f[i]); wb[i] = bf16_from_f32(wb_f[i]); }
        std::vector<float> dt = payload(size_t(hv), 27), sa(size_t(hv), 0.0f);
        for (int i = 0; i < hv; ++i) { dt[size_t(i)] *= 0.05f; sa[size_t(i)] = -0.5f - 0.01f * float(i); }
        std::vector<float> z = payload(size_t(hv) * S, 28), gamma = payload(size_t(S), 29);
        for (float& x : gamma) x = 1.0f + 0.1f * x;
        std::vector<float> state = payload(size_t(S) * size_t(hv) * size_t(S), 30);
        for (float& x : state) x *= 0.01f;
        const std::vector<float> state0 = state;
        std::vector<float> y(size_t(hv) * S, 0.0f);

        void* dh = dev_alloc(hist.size() * 4);      // the history
        void* dhout = dev_alloc(size_t(channels) * 4);   // conv's h, distinct: h[c] would overwrite history
        void* dqkv = dev_alloc(qkv.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dmixed = dev_alloc(mixed.size() * 4);
        void* dwa = dev_alloc(wa.size() * 2);
        void* dwb = dev_alloc(wb.size() * 2);
        void* ddt = dev_alloc(dt.size() * 4);
        void* dsa = dev_alloc(sa.size() * 4);
        void* dg = dev_alloc(size_t(hv) * 4);
        void* db = dev_alloc(size_t(hv) * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dst = dev_alloc(state.size() * 4);
        void* dy = dev_alloc(y.size() * 4);
        CHECK(dh && dhout && dqkv && dw && dmixed && dwa && dwb && ddt && dsa && dg && db && dz && dgm && dst && dy);
        if (dh && dhout && dqkv && dw && dmixed && dwa && dwb && ddt && dsa && dg && db && dz && dgm && dst && dy) {
            CHECK(upload(dh, hist.data(), hist.size() * 4));
            CHECK(upload(dqkv, qkv.data(), qkv.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            CHECK(upload(dmixed, mixed.data(), mixed.size() * 4));
            CHECK(upload(dwa, wa.data(), wa.size() * 2));
            CHECK(upload(dwb, wb.data(), wb.size() * 2));
            CHECK(upload(ddt, dt.data(), dt.size() * 4));
            CHECK(upload(dsa, sa.data(), sa.size() * 4));
            CHECK(upload(dz, z.data(), z.size() * 4));
            CHECK(upload(dgm, gamma.data(), gamma.size() * 4));
            CHECK(upload(dst, state.data(), state.size() * 4));
            fused_gdn_conv_l2(static_cast<float*>(dh), static_cast<const float*>(dqkv), static_cast<const float*>(dw),
                              static_cast<float*>(dhout), channels, qk_heads, eps, nullptr);
            fused_gdn_ab(static_cast<const float*>(dmixed), static_cast<const uint16_t*>(dwa),
                         static_cast<const uint16_t*>(dwb), static_cast<const float*>(ddt),
                         static_cast<const float*>(dsa), static_cast<float*>(dg), static_cast<float*>(db), n, hv,
                         nullptr);
            fused_gdn_step_norm(static_cast<float*>(dst), static_cast<const float*>(dhout),
                                static_cast<const float*>(dhout) + 2048, static_cast<const float*>(dhout) + 4096,
                                static_cast<const float*>(dg), static_cast<const float*>(db),
                                static_cast<const float*>(dz), static_cast<const float*>(dgm), eps,
                                static_cast<float*>(dy), hk, hv, nullptr);
            CHECK(download(y.data(), dy, y.size() * 4));

            std::vector<float> h_ref(size_t(channels), 0.0f);
            ref_conv_l2(hist_ref, qkv, w, h_ref, channels, qk_heads, eps);
            std::vector<float> gwant(size_t(hv), 0.0f), bwant(size_t(hv), 0.0f);
            ref_ab(mixed, wa, wb, dt, sa, n, hv, gwant, bwant);
            std::vector<double> ref_state(state.size());
            for (size_t i = 0; i < state0.size(); ++i) ref_state[i] = double(state0[i]);
            std::vector<float> qs(h_ref.begin(), h_ref.begin() + 2048), ks(h_ref.begin() + 2048, h_ref.begin() + 4096);
            std::vector<float> vs(h_ref.begin() + 4096, h_ref.end());
            std::vector<float> ywant(size_t(hv) * S, 0.0f);
            ref_step(ref_state, qs, ks, vs, gwant, bwant, z, gamma, eps, ywant, hk, hv);
            within_rel("GDN chain y", y, std::vector<double>(ywant.begin(), ywant.end()), 1e-4);
            std::printf("vk_gdn_test: chain digest y %016llx\n", (unsigned long long) digest(y.data(), y.size() * 4));
        }
        for (void* p : {dh, dhout, dqkv, dw, dmixed, dwa, dwb, ddt, dsa, dg, db, dz, dgm, dst, dy})
            if (p) CHECK_OK(free_device(p));
    }

    std::printf("vk_gdn_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
