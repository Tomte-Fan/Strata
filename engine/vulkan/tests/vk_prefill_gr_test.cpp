// engine/vulkan/tests/vk_prefill_gr_test.cpp - the prompt hyper-connection test: the batched hyper-connection
// (src/engine/prefill_gr.cpp over shaders/pf_gr.comp).
//
//   gr_broadcast  the embedding broadcast: bitwise (it is a copy)
//   gr_norm       per (token, stream) RMSNorm + gamma, xn against a float64 reference; the BF16 image and its low
//                 half against the DEVICE's own xn (so the reduction's last bits cannot mask a wrong image)
//   gr_silu       the bottleneck SiLU in BF16: the image against a double reference at BF16's own precision, and
//                 the 16-bit split (image + low half) against it more tightly - that is what the split is for
//   gr_mix        the gated mean against a double reference, and its BF16 / FP16 / low-half images against the
//                 device's own mixed
//   gr_mix_r      F-1's gated mean (R, rs, w): against float64, and mode 6 (column quads) against mode 8 (the first,
//                 grid-stride form) BIT FOR BIT at T = 1, 37 and 3999, signed zeros included
//   gr_upmix      the fused up projection + gated mean (pf_upmix_cm / pf_upmix_d2) against the pair it replaces
//                 (Gemm::bf16, then gr_mix_r) BIT FOR BIT at T = 33, 77, 1000 and 4000, with and without the FP32
//                 mixed, and against float64; SKIP where the card has neither form
//   hcdown        strata_pf_hcdown_bf16 (the down and inject projections as one product, prefill_hcd.cpp) against the
//                 two separate Gemm::bf16 products: lo bit for bit where it runs unsplit, and both outputs within 1e-5 of
//                 sum|term| of float64 on sampled tokens, at T = 64, 1000, 4096 and 16057 with xn16's padded stride
//   gr_write      the gated residual, against a double reference per element relative to the terms, with inj's row
//                 stride both equal to hc and padded
//   combine       moe_combine on 16-byte rows (pf_comb4) against pf_moe's form bit for bit, the rows grouped by expert
//                 in a random order, at T = 1, 37, 1000, 4096; VK_PGR_BENCH=1 times both
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/vulkan_forms.hpp"
#include "../../src/prefill/wmma_gemm.h"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::kernels;
using namespace strata::prefill;

static int g_fail = 0;
// float -> IEEE half bits, round to nearest even (finite inputs in half range; the combine16 check's Dm values)
static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {   // subnormal or zero
        if (e < -10) return uint16_t(sign);
        m |= 0x800000u;
        const uint32_t sh = uint32_t(14 - e);
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}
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

// the compiled model shape (Flash-Next 2560 / 4 / 320, q4_lite 2048 / 4 / 256): the kernels are built for it
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc, D = N * HC,
              LR = (int) strata::core::kCompiledGeometry.hc_lr;

uint32_t g_seed = 3;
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

// bf16/f16 image of a device f32 vector, element for element
bool image_is(const std::vector<uint16_t>& got, const std::vector<float>& src, bool bf16) {
    for (size_t i = 0; i < got.size() && i < src.size(); ++i) {
        const uint16_t want = bf16 ? bf16_from_f32(src[i]) : f16_from_f32(src[i]);
        if (got[i] != want) return false;
    }
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_prefill_gr_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_prefill_gr_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    const int64_t T = 2;

    // ---- gr_broadcast
    {
        std::vector<float> e(size_t(T * N)), R(size_t(T * D), 0.0f);
        for (auto& v : e) v = unit() * 2.0f - 1.0f;
        void* de = dev_alloc(e.size() * 4);
        void* dR = dev_alloc(R.size() * 4);
        CHECK(de && dR);
        if (de && dR) {
            CHECK(upload(de, e.data(), e.size() * 4));
            gr_broadcast(static_cast<const float*>(de), static_cast<float*>(dR), T, stream);
            CHECK_OK(stream_synchronize(stream));
            CHECK(download(R.data(), dR, R.size() * 4));
            std::vector<float> want(R.size());
            for (int64_t t = 0; t < T; ++t)
                for (int c = 0; c < HC; ++c)
                    for (int d = 0; d < N; ++d) want[size_t(t * D + c * N + d)] = e[size_t(t * N + d)];
            const bool ok = std::memcmp(R.data(), want.data(), R.size() * 4) == 0;
            CHECK(ok);
            std::printf("vk_prefill_gr_test: gr_broadcast %s\n", ok ? "bitwise" : "*** DIFFER ***");
        }
        for (void* p : {de, dR}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_norm
    {
        std::vector<float> R(static_cast<size_t>(T * D)), w(static_cast<size_t>(D));
        for (auto& v : R) v = unit() * 2.0f - 1.0f;
        for (auto& v : w) v = 0.5f + unit();
        const float eps = 1e-6f;
        std::vector<float> xn(static_cast<size_t>(T * D), 0.0f), want(static_cast<size_t>(T * D));
        for (int64_t row = 0; row < T * HC; ++row) {
            double ms = 0;
            for (int d = 0; d < N; ++d) {
                const double v = double(R[size_t(row * N + d)]);
                ms += v * v;
            }
            ms /= double(N);
            const double rs = 1.0 / std::sqrt(ms + double(eps));
            for (int d = 0; d < N; ++d) {
                const int c = int(row % HC);
                want[size_t(row * N + d)] = float(double(R[size_t(row * N + d)]) * rs * double(w[size_t(c * N + d)]));
            }
        }
        void* dR = dev_alloc(R.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dxn = dev_alloc(want.size() * 4);
        void* dx16 = dev_alloc(want.size() * 2);
        void* dxlo = dev_alloc(want.size() * 2);
        CHECK(dR && dw && dxn && dx16 && dxlo);
        if (dR && dw && dxn && dx16 && dxlo) {
            CHECK(upload(dR, R.data(), R.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            gr_norm(static_cast<const float*>(dR), static_cast<const float*>(dw), eps, static_cast<float*>(dxn),
                    static_cast<uint16_t*>(dx16), T, stream, static_cast<uint16_t*>(dxlo));
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(want.size());
            std::vector<uint16_t> got16(want.size()), gotlo(want.size());
            CHECK(download(got.data(), dxn, got.size() * 4));
            CHECK(download(got16.data(), dx16, got16.size() * 2));
            CHECK(download(gotlo.data(), dxlo, gotlo.size() * 2));
            const double rel = rel_l1(want, got);
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_norm xn rel %.3e\n", rel);
            if (rel > 1e-6) ++g_fail;
            // the images are of the DEVICE's xn (the reduction order is the kernel's own)
            ++g_checks;
            const bool img = image_is(got16, got, true);
            std::printf("vk_prefill_gr_test: gr_norm xn16 is bf16(xn): %s\n", img ? "yes" : "*** NO ***");
            if (!img) ++g_fail;
            ++g_checks;
            bool lo = true;
            for (size_t i = 0; i < gotlo.size(); ++i)
                lo = lo && gotlo[i] == bf16_from_f32(got[i] - f32_from_bf16(got16[i]));
            std::printf("vk_prefill_gr_test: gr_norm xn16_lo is bf16(xn - f32(xn16)): %s\n", lo ? "yes" : "*** NO ***");
            if (!lo) ++g_fail;
        }
        for (void* p : {dR, dw, dxn, dx16, dxlo}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_silu (T rows of LR)
    {
        std::vector<float> lo(static_cast<size_t>(T * LR));
        for (auto& v : lo) v = (unit() * 2.0f - 1.0f) * 3.0f;
        std::vector<float> want(static_cast<size_t>(T * LR));
        for (size_t i = 0; i < lo.size(); ++i) {
            const double x = double(lo[i]) / double(HC);
            want[i] = float(x / (1.0 + std::exp(-x)));
        }
        void* dlo = dev_alloc(lo.size() * 4);
        void* d16 = dev_alloc(lo.size() * 2);
        void* dlo16 = dev_alloc(lo.size() * 2);
        CHECK(dlo && d16 && dlo16);
        if (dlo && d16 && dlo16) {
            CHECK(upload(dlo, lo.data(), lo.size() * 4));
            gr_silu(static_cast<const float*>(dlo), static_cast<uint16_t*>(d16), T, stream,
                    static_cast<uint16_t*>(dlo16));
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got(size_t(T * LR)), lo16(size_t(T * LR));
            CHECK(download(got.data(), d16, got.size() * 2));
            CHECK(download(lo16.data(), dlo16, lo16.size() * 2));
            std::vector<float> widened(size_t(T * LR)), split(size_t(T * LR));
            for (size_t i = 0; i < got.size(); ++i) {
                widened[i] = f32_from_bf16(got[i]);
                split[i] = f32_from_bf16(got[i]) + f32_from_bf16(lo16[i]);
            }
            const double rel_img = rel_l1(want, widened), rel_split = rel_l1(want, split);
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_silu image rel %.3e (BF16's own precision), image+low half rel %.3e\n",
                        rel_img, rel_split);
            if (rel_img > 2e-3 || rel_split > 1e-3) ++g_fail;
        }
        for (void* p : {dlo, d16, dlo16}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_mix
    {
        std::vector<float> xn(size_t(T * D)), g(size_t(T * D));
        for (auto& v : xn) v = unit() * 2.0f - 1.0f;
        for (auto& v : g) v = unit() * 4.0f - 2.0f;
        std::vector<float> want(static_cast<size_t>(T * N));
        for (int64_t t = 0; t < T; ++t)
            for (int d = 0; d < N; ++d) {
                double s = 0;
                for (int c = 0; c < HC; ++c) {
                    const size_t j = size_t(t * D + c * N + d);
                    s += double(xn[j]) / (1.0 + std::exp(-double(g[j])));
                }
                want[size_t(t * N + d)] = float(s / double(HC));
            }
        void* dxn = dev_alloc(xn.size() * 4);
        void* dg = dev_alloc(g.size() * 4);
        void* dmixed = dev_alloc(want.size() * 4);
        void* d16 = dev_alloc(want.size() * 2);
        void* dh = dev_alloc(want.size() * 2);
        void* dlo = dev_alloc(want.size() * 2);
        CHECK(dxn && dg && dmixed && d16 && dh && dlo);
        if (dxn && dg && dmixed && d16 && dh && dlo) {
            CHECK(upload(dxn, xn.data(), xn.size() * 4));
            CHECK(upload(dg, g.data(), g.size() * 4));
            gr_mix(static_cast<const float*>(dxn), static_cast<const float*>(dg), static_cast<float*>(dmixed),
                   static_cast<uint16_t*>(d16), T, stream, static_cast<uint16_t*>(dh), static_cast<uint16_t*>(dlo));
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(want.size());
            std::vector<uint16_t> got16(want.size()), goth(want.size()), gotlo(want.size());
            CHECK(download(got.data(), dmixed, got.size() * 4));
            CHECK(download(got16.data(), d16, got16.size() * 2));
            CHECK(download(goth.data(), dh, goth.size() * 2));
            CHECK(download(gotlo.data(), dlo, gotlo.size() * 2));
            const double rel = rel_l1(want, got);
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_mix rel %.3e\n", rel);
            if (rel > 1e-6) ++g_fail;
            ++g_checks;
            const bool bf = image_is(got16, got, true), hf = image_is(goth, got, false);
            bool lo = true;
            for (size_t i = 0; i < gotlo.size(); ++i)
                lo = lo && gotlo[i] == bf16_from_f32(got[i] - f32_from_bf16(got16[i]));
            std::printf("vk_prefill_gr_test: gr_mix images: mixed16 bf16 %s, mixed_h f16 %s, mixed16_lo %s\n",
                        bf ? "yes" : "NO", hf ? "yes" : "NO", lo ? "yes" : "NO");
            if (!bf || !hf || !lo) ++g_fail;
        }
        for (void* p : {dxn, dg, dmixed, d16, dh, dlo}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_write, with inj's stride equal to hc and padded
    for (int padded = 0; padded < 2; ++padded) {
        const int64_t inj_ld = padded ? 7 : HC;
        std::vector<float> R(size_t(T * D)), bo(size_t(T * N)), inj(size_t(T * inj_ld));
        for (auto& v : R) v = unit() * 2.0f - 1.0f;
        for (auto& v : bo) v = unit() * 2.0f - 1.0f;
        for (auto& v : inj) v = unit() * 4.0f - 2.0f;
        std::vector<float> want(R);
        for (int64_t t = 0; t < T; ++t)
            for (int c = 0; c < HC; ++c) {
                const double sc = 2.0 / (1.0 + std::exp(-double(inj[size_t(t * inj_ld + c)]) / double(HC)));
                for (int d = 0; d < N; ++d) {
                    const size_t at = size_t(t * D + c * N + d);
                    want[at] = float(double(bo[size_t(t * N + d)]) * sc + double(R[at]));
                }
            }
        void* dR = dev_alloc(R.size() * 4);
        void* dbo = dev_alloc(bo.size() * 4);
        void* dinj = dev_alloc(inj.size() * 4);
        CHECK(dR && dbo && dinj);
        if (dR && dbo && dinj) {
            CHECK(upload(dR, R.data(), R.size() * 4));
            CHECK(upload(dbo, bo.data(), bo.size() * 4));
            CHECK(upload(dinj, inj.data(), inj.size() * 4));
            gr_write(static_cast<float*>(dR), static_cast<const float*>(dbo), static_cast<const float*>(dinj), inj_ld,
                     T, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(R.size());
            CHECK(download(got.data(), dR, got.size() * 4));
            // per element, relative to the TERMS (the sum cancels where bo*sc ~ -R)
            double worst = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double den = std::fabs(double(R[i])) + std::fabs(double(want[i] - R[i]));
                worst = std::max(worst, std::fabs(double(got[i]) - double(want[i])) / (den > 1e-30 ? den : 1e-30));
            }
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_write (inj_ld %lld) worst %.2e of the terms\n", (long long) inj_ld,
                        worst);
            if (worst > 1e-6) ++g_fail;
        }
        for (void* p : {dR, dbo, dinj}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_norm_rs / gr_mix_r: F-1's pair, against float64 built from the DEVICE's own rs
    {
        std::vector<float> R(static_cast<size_t>(T * D)), w(static_cast<size_t>(D)), g(static_cast<size_t>(T * D));
        for (auto& v : R) v = unit() * 2.0f - 1.0f;
        for (auto& v : w) v = 0.5f + unit();
        for (auto& v : g) v = unit() * 4.0f - 2.0f;
        const float eps = 1e-6f;
        const int64_t ldx = D + 6;   // a padded token stride for the image
        void* dR = dev_alloc(R.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dg = dev_alloc(g.size() * 4);
        void* drs = dev_alloc(size_t(T * HC) * 4);
        void* dx16 = dev_alloc(size_t(T) * size_t(ldx) * 2);
        void* dlo = dev_alloc(size_t(T) * size_t(ldx) * 2);
        void* dmixed = dev_alloc(size_t(T * N) * 4);
        void* dm16 = dev_alloc(size_t(T * N) * 2);
        void* dmh = dev_alloc(size_t(T * N) * 2);
        void* dmlo = dev_alloc(size_t(T * N) * 2);
        CHECK(dR && dw && dg && drs && dx16 && dlo && dmixed && dm16 && dmh && dmlo);
        if (dR && dw && dg && drs && dx16 && dlo && dmixed && dm16 && dmh && dmlo) {
            CHECK(upload(dR, R.data(), R.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            CHECK(upload(dg, g.data(), g.size() * 4));
            gr_norm_rs(static_cast<const float*>(dR), static_cast<const float*>(dw), eps, static_cast<float*>(drs),
                       static_cast<uint16_t*>(dx16), T, stream, static_cast<uint16_t*>(dlo), ldx);
            gr_mix_r(static_cast<const float*>(dR), static_cast<const float*>(drs), static_cast<const float*>(dw),
                     static_cast<const float*>(dg), static_cast<float*>(dmixed), static_cast<uint16_t*>(dm16), T,
                     stream, static_cast<uint16_t*>(dmh), static_cast<uint16_t*>(dmlo));
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> rs(size_t(T * HC));
            CHECK(download(rs.data(), drs, rs.size() * 4));
            // rs against float64
            double worst_rs = 0.0;
            for (int64_t row = 0; row < T * HC; ++row) {
                double ms = 0;
                for (int d = 0; d < N; ++d) {
                    const double v = double(R[size_t(row * N + d)]);
                    ms += v * v;
                }
                const double want = 1.0 / std::sqrt(ms / double(N) + double(eps));
                worst_rs = std::max(worst_rs, std::fabs(double(rs[size_t(row)]) - want) / want);
            }
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_norm_rs rs worst rel %.2e\n", worst_rs);
            if (worst_rs > 1e-6) ++g_fail;
            // the images, from the device's rs
            std::vector<uint16_t> x16(size_t(T) * size_t(ldx)), lo(size_t(T) * size_t(ldx));
            CHECK(download(x16.data(), dx16, x16.size() * 2));
            CHECK(download(lo.data(), dlo, lo.size() * 2));
            bool img = true;
            for (int64_t row = 0; row < T * HC; ++row) {
                const int64_t t = row / HC, c = row % HC;
                for (int d = 0; d < N; ++d) {
                    const float v = R[size_t(row * N + d)] * rs[size_t(row)] * w[size_t(c * N + d)];
                    const size_t at = size_t(t * ldx + c * N + d);
                    img = img && x16[at] == bf16_from_f32(v) &&
                          lo[at] == bf16_from_f32(v - f32_from_bf16(bf16_from_f32(v)));
                }
            }
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_norm_rs images (with ldx %lld) %s\n", (long long) ldx,
                        img ? "exact" : "*** NO ***");
            if (!img) ++g_fail;
            // mixed against float64 built from the device's rs
            std::vector<float> mixed(size_t(T * N));
            CHECK(download(mixed.data(), dmixed, mixed.size() * 4));
            std::vector<float> wantm(size_t(T * N));
            for (int64_t t = 0; t < T; ++t)
                for (int d = 0; d < N; ++d) {
                    double acc = 0;
                    for (int c = 0; c < HC; ++c) {
                        const size_t j = size_t(t * D + c * N + d);
                        const double x = double(R[j]) * double(rs[size_t(t * HC + c)]) * double(w[size_t(c * N + d)]);
                        acc += x / (1.0 + std::exp(-double(g[j])));
                    }
                    wantm[size_t(t * N + d)] = float(acc / double(HC));
                }
            const double rel = rel_l1(wantm, mixed);
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_mix_r rel %.3e\n", rel);
            if (rel > 1e-6) ++g_fail;
            std::vector<uint16_t> m16(size_t(T * N)), mh(size_t(T * N)), mlo(size_t(T * N));
            CHECK(download(m16.data(), dm16, m16.size() * 2));
            CHECK(download(mh.data(), dmh, mh.size() * 2));
            CHECK(download(mlo.data(), dmlo, mlo.size() * 2));
            ++g_checks;
            const bool mimgs = image_is(m16, mixed, true) && image_is(mh, mixed, false);
            std::printf("vk_prefill_gr_test: gr_mix_r images %s\n", mimgs ? "exact" : "*** NO ***");
            if (!mimgs) ++g_fail;
        }
        for (void* p : {dR, dw, dg, drs, dx16, dlo, dmixed, dm16, dmh, dmlo}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_mix_r (mode 6: column quads on a 2-D grid) against its first, grid-stride form (mode 8), BIT FOR BIT, on
    // the real shape (n_embd 2560, hc 4) at T = 1, 37 and 3999: mixed and the three 16-bit images, then the prompt's
    // other call shape (the FP16 image alone).  The inputs span the sigmoid's saturation and the images' rounding.
    for (const int64_t Tm : {int64_t(1), int64_t(37), int64_t(3999)}) {
        const size_t nRD = size_t(Tm) * D, nM = size_t(Tm) * N;
        std::vector<float> R(nRD), g(nRD), rs((size_t) Tm * HC), w((size_t) D);
        for (auto& v : R) v = (unit() * 2.0f - 1.0f) * (unit() < 0.01f ? 300.0f : 3.0f);
        for (auto& v : g) v = unit() * 40.0f - 20.0f;
        for (auto& v : rs) v = 0.05f + unit() * 2.0f;
        for (auto& v : w) v = unit() * 3.0f - 1.0f;
        // signed zeros: exact zeros in R, and columns where every stream's sigmoid is +0 and every x negative, so all
        // four products are -0 (fma(-0-ish, +0, +0) is +0; a compiler folding the first fma into a multiply gives -0)
        for (size_t i = 0; i < nRD; i += 61) R[i] = (i & 1u) ? -0.0f : 0.0f;
        for (int64_t t = 0; t < Tm; ++t)
            for (int d = 5; d < N; d += 97)
                for (int c = 0; c < HC; ++c) {
                    const size_t j = size_t(t * D + c * N + d);
                    R[j] = -std::fabs(R[j]) - 1.0f;
                    w[size_t(c * N + d)] = 0.5f + unit();
                    g[j] = -200.0f;
                }
        void* dR = dev_alloc(nRD * 4);
        void* dg = dev_alloc(nRD * 4);
        void* drs = dev_alloc(rs.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dm[2] = {dev_alloc(nM * 4), dev_alloc(nM * 4)};
        void* d16[2] = {dev_alloc(nM * 2), dev_alloc(nM * 2)};
        void* dh[2] = {dev_alloc(nM * 2), dev_alloc(nM * 2)};
        void* dlo[2] = {dev_alloc(nM * 2), dev_alloc(nM * 2)};
        bool ok = dR && dg && drs && dw;
        for (int k = 0; k < 2; ++k) ok = ok && dm[k] && d16[k] && dh[k] && dlo[k];
        CHECK(ok);
        if (ok) {
            // mode 6 needs 16-byte aligned f32 buffers (8 for the images); an allocation is, so mode 6 is what runs
            bool aligned = true;
            for (void* p : {dR, dg, dw, dm[0], d16[0], dh[0], dlo[0]}) {
                uint64_t a = 0;
                aligned = aligned && device_address(p, &a) && a % 16u == 0;
            }
            CHECK(aligned);
            CHECK(upload(dR, R.data(), nRD * 4));
            CHECK(upload(dg, g.data(), nRD * 4));
            CHECK(upload(drs, rs.data(), rs.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            for (int shape = 0; shape < 2; ++shape) {   // 0: all three images; 1: the FP16 image alone
                for (int k = 0; k < 2; ++k) {
                    CHECK_OK(memset_device(dm[k], 0xA5, nM * 4));
                    CHECK_OK(memset_device(d16[k], 0xA5, nM * 2));
                    CHECK_OK(memset_device(dh[k], 0xA5, nM * 2));
                    CHECK_OK(memset_device(dlo[k], 0xA5, nM * 2));
                    auto f = k == 0 ? gr_mix_r : gr_mix_r_first_form;
                    f(static_cast<const float*>(dR), static_cast<const float*>(drs), static_cast<const float*>(dw),
                      static_cast<const float*>(dg), static_cast<float*>(dm[k]),
                      shape == 0 ? static_cast<uint16_t*>(d16[k]) : nullptr, Tm, stream, static_cast<uint16_t*>(dh[k]),
                      shape == 0 ? static_cast<uint16_t*>(dlo[k]) : nullptr);
                }
                CHECK_OK(stream_synchronize(stream));
                bool same = true;
                std::vector<uint8_t> a(nM * 4), b(nM * 4);
                for (void** bufs : {dm, d16, dh, dlo}) {
                    const size_t bytes = bufs == dm ? nM * 4 : nM * 2;
                    CHECK(download(a.data(), bufs[0], bytes));
                    CHECK(download(b.data(), bufs[1], bytes));
                    same = same && std::memcmp(a.data(), b.data(), bytes) == 0;
                }
                // and the first form's mixed is the gated mean at all (not two equal wrong answers)
                std::vector<float> got(nM);
                CHECK(download(got.data(), dm[1], nM * 4));
                std::vector<float> want(nM);
                for (int64_t t = 0; t < Tm; ++t)
                    for (int d = 0; d < N; ++d) {
                        double acc = 0;
                        for (int c = 0; c < HC; ++c) {
                            const size_t j = size_t(t * D + c * N + d);
                            const double x = double(R[j]) * double(rs[size_t(t * HC + c)]) * double(w[size_t(c * N + d)]);
                            acc += x / (1.0 + std::exp(-double(g[j])));
                        }
                        want[size_t(t * N + d)] = float(acc / double(HC));
                    }
                const double rel = rel_l1(want, got);
                size_t pz = 0, nz = 0;   // the zero outputs the signed-zero columns make (they must be there)
                for (float v : got) {
                    if (v == 0.0f) ++(std::signbit(v) ? nz : pz);
                }
                ++g_checks;
                std::printf("vk_prefill_gr_test: gr_mix_r T %lld (%s): mode 6 %s mode 8; rel %.3e to float64; "
                            "zeros +%zu -%zu\n",
                            (long long) Tm, shape == 0 ? "three images" : "fp16 image", same ? "bitwise" : "*** DIFFERS FROM ***",
                            rel, pz, nz);
                CHECK(pz + nz >= size_t(Tm) * size_t(N / 97));
                if (!same || rel > 1e-6) ++g_fail;
            }
            // no FP32 mixed (prefill.cpp passes none where only the 16-bit images are read): each form's three images
            // are the bits of mode 6's with mixed
            CHECK_OK(memset_device(dm[0], 0xA5, nM * 4));
            for (void* p : {d16[0], dh[0], dlo[0]}) CHECK_OK(memset_device(p, 0xA5, nM * 2));
            gr_mix_r(static_cast<const float*>(dR), static_cast<const float*>(drs), static_cast<const float*>(dw),
                     static_cast<const float*>(dg), static_cast<float*>(dm[0]), static_cast<uint16_t*>(d16[0]), Tm, stream,
                     static_cast<uint16_t*>(dh[0]), static_cast<uint16_t*>(dlo[0]));
            for (int k = 0; k < 2; ++k) {
                for (void* p : {d16[1], dh[1], dlo[1]}) CHECK_OK(memset_device(p, 0xA5, nM * 2));
                auto f = k == 0 ? gr_mix_r : gr_mix_r_first_form;
                f(static_cast<const float*>(dR), static_cast<const float*>(drs), static_cast<const float*>(dw),
                  static_cast<const float*>(dg), nullptr, static_cast<uint16_t*>(d16[1]), Tm, stream,
                  static_cast<uint16_t*>(dh[1]), static_cast<uint16_t*>(dlo[1]));
                CHECK_OK(stream_synchronize(stream));
                bool same = true;
                std::vector<uint8_t> a(nM * 2), b(nM * 2);
                for (void** bufs : {d16, dh, dlo}) {
                    CHECK(download(a.data(), bufs[0], nM * 2));
                    CHECK(download(b.data(), bufs[1], nM * 2));
                    same = same && std::memcmp(a.data(), b.data(), nM * 2) == 0;
                }
                ++g_checks;
                std::printf("vk_prefill_gr_test: gr_mix_r T %lld, no FP32 mixed (mode %d): images %s\n", (long long) Tm,
                            k == 0 ? 6 : 8, same ? "bitwise" : "*** DIFFER ***");
                if (!same) ++g_fail;
            }
        }
        for (void* p : {dR, dg, drs, dw, dm[0], dm[1], d16[0], d16[1], dh[0], dh[1], dlo[0], dlo[1]})
            if (p) CHECK_OK(free_device(p));
    }


    // ---- gr_upmix: the up projection with gr_mix_r as its epilogue, against the pair (Gemm::bf16 + gr_mix_r) BIT FOR
    // BIT.  lo16 like the SiLU's outputs, w_up like the weights (both well inside FP16's normal range, as the kernels
    // assume), R / rs / w as in the gr_mix_r check above (saturated columns, signed zeros).
    for (const int64_t Tu : {int64_t(33), int64_t(77), int64_t(1000), int64_t(4000)}) {
        const size_t nRD = size_t(Tu) * D, nM = size_t(Tu) * N;
        std::vector<uint16_t> lo16(size_t(Tu) * LR), wu(size_t(D) * LR);
        for (auto& v : lo16) v = bf16_from_f32(unit() < 0.3f ? -0.25f * unit() : 3.0f * unit());
        for (auto& v : wu) v = bf16_from_f32((unit() * 2.0f - 1.0f) * 0.08f);
        std::vector<float> R(nRD), rs(size_t(Tu) * HC), w((size_t) D);
        for (auto& v : R) v = (unit() * 2.0f - 1.0f) * (unit() < 0.01f ? 300.0f : 3.0f);
        for (auto& v : rs) v = 0.05f + unit() * 2.0f;
        for (auto& v : w) v = unit() * 3.0f - 1.0f;
        for (size_t i = 0; i < nRD; i += 61) R[i] = (i & 1u) ? -0.0f : 0.0f;
        void* dlo = dev_alloc(lo16.size() * 2);
        void* dwu = dev_alloc(wu.size() * 2);
        void* dR = dev_alloc(nRD * 4);
        void* drs = dev_alloc(rs.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dg = dev_alloc(nRD * 4);
        void* dm[2] = {dev_alloc(nM * 4), dev_alloc(nM * 4)};
        void* d16[2] = {dev_alloc(nM * 2), dev_alloc(nM * 2)};
        void* dh[2] = {dev_alloc(nM * 2), dev_alloc(nM * 2)};
        bool ok = dlo && dwu && dR && drs && dw && dg;
        for (int k = 0; k < 2; ++k) ok = ok && dm[k] && d16[k] && dh[k];
        CHECK(ok);
        if (ok) {
            CHECK(upload(dlo, lo16.data(), lo16.size() * 2));
            CHECK(upload(dwu, wu.data(), wu.size() * 2));
            CHECK(upload(dR, R.data(), nRD * 4));
            CHECK(upload(drs, rs.data(), rs.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            Gemm gemm;
            std::string err;
            CHECK(gemm.init_external(stream, nullptr, 0, nullptr, 0, err));
            bool ran = true;
            for (int shape = 0; shape < 2 && ran; ++shape) {   // 0: FP32 mixed and both images; 1: the images alone
                for (int k = 0; k < 2; ++k) {
                    CHECK_OK(memset_device(dm[k], 0xA5, nM * 4));
                    CHECK_OK(memset_device(d16[k], 0xA5, nM * 2));
                    CHECK_OK(memset_device(dh[k], 0xA5, nM * 2));
                }
                float* m0 = shape == 0 ? static_cast<float*>(dm[0]) : nullptr;
                float* m1 = shape == 0 ? static_cast<float*>(dm[1]) : nullptr;
                gemm.bf16(static_cast<const uint16_t*>(dlo), static_cast<const uint16_t*>(dwu), static_cast<float*>(dg), Tu,
                          D, LR, 0, 0.0f);
                gr_mix_r(static_cast<const float*>(dR), static_cast<const float*>(drs), static_cast<const float*>(dw),
                         static_cast<const float*>(dg), m0, static_cast<uint16_t*>(d16[0]), Tu, stream,
                         static_cast<uint16_t*>(dh[0]));
                ran = gr_upmix(static_cast<const uint16_t*>(dlo), static_cast<const uint16_t*>(dwu),
                               static_cast<const float*>(dR), static_cast<const float*>(drs), static_cast<const float*>(dw),
                               m1, static_cast<uint16_t*>(d16[1]), static_cast<uint16_t*>(dh[1]), Tu, stream);
                CHECK_OK(stream_synchronize(stream));
                if (!ran) {
                    std::printf("vk_prefill_gr_test: gr_upmix: SKIP (no fused form on this card)\n");
                    break;
                }
                bool same = true;
                std::vector<uint8_t> a(nM * 4), b(nM * 4);
                for (void** bufs : {dm, d16, dh}) {
                    const size_t bytes = bufs == dm ? nM * 4 : nM * 2;
                    CHECK(download(a.data(), bufs[0], bytes));
                    CHECK(download(b.data(), bufs[1], bytes));
                    same = same && std::memcmp(a.data(), b.data(), bytes) == 0;
                }
                double rel = 0.0;
                if (shape == 0 && Tu <= 77) {   // and it is the fused read at all: float64 from the same inputs
                    std::vector<float> got(nM), want(nM);
                    CHECK(download(got.data(), dm[1], nM * 4));
                    std::vector<double> lod(lo16.size());
                    for (size_t i = 0; i < lo16.size(); ++i) lod[i] = f32_from_bf16(lo16[i]);
                    for (int64_t t = 0; t < Tu; ++t)
                        for (int d = 0; d < N; ++d) {
                            double acc = 0;
                            for (int c = 0; c < HC; ++c) {
                                double gg = 0;
                                const uint16_t* wr = &wu[size_t(c * N + d) * LR];
                                for (int k = 0; k < LR; ++k) gg += lod[size_t(t * LR + k)] * double(f32_from_bf16(wr[k]));
                                const size_t j = size_t(t * D + c * N + d);
                                const double x = double(R[j]) * double(rs[size_t(t * HC + c)]) * double(w[size_t(c * N + d)]);
                                acc += x / (1.0 + std::exp(-gg));
                            }
                            want[size_t(t * N + d)] = float(acc / double(HC));
                        }
                    rel = rel_l1(want, got);
                }
                ++g_checks;
                std::printf("vk_prefill_gr_test: gr_upmix T %lld (%s): %s the pair", (long long) Tu,
                            shape == 0 ? "mixed + images" : "images alone", same ? "bitwise" : "*** DIFFERS FROM ***");
                if (shape == 0 && Tu <= 77) std::printf("; rel %.3e to float64", rel);
                std::printf("\n");
                if (!same || rel > 1e-5) ++g_fail;
            }
        }
        for (void* p : {dlo, dwu, dR, drs, dw, dg, dm[0], dm[1], d16[0], d16[1], dh[0], dh[1]})
            if (p) CHECK_OK(free_device(p));
    }

    // ---- strata_pf_hcdown_bf16: down + inject in one product over the padded xn16, against the two products
    for (const int64_t Th : {int64_t(64), int64_t(1000), int64_t(4096), int64_t(16057)}) {
        const int64_t ldx = D + 64;
        std::vector<uint16_t> x(size_t(Th) * ldx), wd(size_t(LR) * D), wi(size_t(HC) * D);
        for (auto& v : x) v = bf16_from_f32((unit() * 2.0f - 1.0f) * (unit() < 0.02f ? 8.0f : 1.0f));
        for (auto& v : wd) v = bf16_from_f32((unit() * 2.0f - 1.0f) * 0.03f);
        for (auto& v : wi) v = bf16_from_f32((unit() * 2.0f - 1.0f) * 0.03f);
        void* dx = dev_alloc(x.size() * 2);
        void* dwd = dev_alloc(wd.size() * 2);
        void* dwi = dev_alloc(wi.size() * 2);
        void* dlo[2] = {dev_alloc(size_t(Th) * LR * 4), dev_alloc(size_t(Th) * LR * 4)};
        void* dinj[2] = {dev_alloc(size_t(Th) * HC * 4), dev_alloc(size_t(Th) * HC * 4)};
        const bool ok = dx && dwd && dwi && dlo[0] && dlo[1] && dinj[0] && dinj[1];
        CHECK(ok);
        if (ok) {
            CHECK(upload(dx, x.data(), x.size() * 2));
            CHECK(upload(dwd, wd.data(), wd.size() * 2));
            CHECK(upload(dwi, wi.data(), wi.size() * 2));
            Gemm gemm;
            std::string err;
            CHECK(gemm.init_external(stream, nullptr, 0, nullptr, 0, err));
            gemm.bf16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dwd), static_cast<float*>(dlo[0]), Th, LR,
                      D, 0, 0.0f, ldx);
            gemm.bf16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dwi), static_cast<float*>(dinj[0]), Th, HC,
                      D, 0, 0.0f, ldx);
            const bool ran = strata_pf_hcdown_bf16(static_cast<const uint16_t*>(dx), ldx, static_cast<const uint16_t*>(dwd),
                                                   static_cast<const uint16_t*>(dwi), LR, HC, static_cast<float*>(dlo[1]),
                                                   static_cast<float*>(dinj[1]), Th, D, stream);
            CHECK(ran);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> lo0(size_t(Th) * LR), lo1(lo0.size()), in0(size_t(Th) * HC), in1(in0.size());
            CHECK(download(lo0.data(), dlo[0], lo0.size() * 4));
            CHECK(download(lo1.data(), dlo[1], lo1.size() * 4));
            CHECK(download(in0.data(), dinj[0], in0.size() * 4));
            CHECK(download(in1.data(), dinj[1], in1.size() * 4));
            const bool lo_same = std::memcmp(lo0.data(), lo1.data(), lo0.size() * 4) == 0;
            size_t inj_same = 0;
            for (size_t i = 0; i < in0.size(); ++i) inj_same += std::memcmp(&in0[i], &in1[i], 4) == 0;
            double worst = 0.0;   // float64 on sampled tokens, relative to the sum of |term|
            for (int64_t t = 0; t < Th; t += 61)
                for (int n = 0; n < LR + HC; ++n) {
                    const uint16_t* wr = n < LR ? &wd[size_t(n) * D] : &wi[size_t(n - LR) * D];
                    double acc = 0, mag = 0;
                    for (int k = 0; k < D; ++k) {
                        const double term = double(f32_from_bf16(x[size_t(t * ldx + k)])) * double(f32_from_bf16(wr[k]));
                        acc += term;
                        mag += std::fabs(term);
                    }
                    const double got = n < LR ? lo1[size_t(t * LR + n)] : in1[size_t(t * HC + n - LR)];
                    worst = std::max(worst, std::fabs(got - acc) / (mag > 0 ? mag : 1.0));
                }
            ++g_checks;
            std::printf("vk_prefill_gr_test: hcdown T %lld: lo %s the separate down product, inj %zu of %zu the same bits; "
                        "worst %.2e of sum|term| (float64, sampled)\n", (long long) Th, lo_same ? "bitwise" : "not bitwise", inj_same,
                        in0.size(), worst);
            if (worst > 1e-5) ++g_fail;
            if (std::getenv("VK_PGR_BENCH") != nullptr && Th >= 4096) {   // GPU time of the fused product, 20 calls
                Event e0 = nullptr, e1 = nullptr;
                CHECK_OK(event_create(&e0));
                CHECK_OK(event_create(&e1));
                auto call = [&] {
                    strata_pf_hcdown_bf16(static_cast<const uint16_t*>(dx), ldx, static_cast<const uint16_t*>(dwd),
                                          static_cast<const uint16_t*>(dwi), LR, HC, static_cast<float*>(dlo[1]),
                                          static_cast<float*>(dinj[1]), Th, D, stream);
                };
                call();
                CHECK_OK(event_record(e0, stream));
                for (int i = 0; i < 20; ++i) call();
                CHECK_OK(event_record(e1, stream));
                CHECK_OK(stream_synchronize(stream));
                float ms = 0;
                event_elapsed_ms(&ms, e0, e1);
                std::printf("vk_prefill_gr_test: bench hcdown T %lld %8.1f us a call\n", (long long) Th, 1000.0 * ms / 20);
                CHECK_OK(event_destroy(e0));
                CHECK_OK(event_destroy(e1));
            }
        }
        for (void* p : {dx, dwd, dwi, dlo[0], dlo[1], dinj[0], dinj[1]}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gr_write_norm_rs: F-2 (write, then the next half's norm over the rows just written)
    {
        std::vector<float> R(static_cast<size_t>(T * D)), bo(static_cast<size_t>(T * N)),
            inj(static_cast<size_t>(T * HC)), wnext(static_cast<size_t>(D));
        for (auto& v : R) v = unit() * 2.0f - 1.0f;
        for (auto& v : bo) v = unit() * 2.0f - 1.0f;
        for (auto& v : inj) v = unit() * 4.0f - 2.0f;
        for (auto& v : wnext) v = 0.5f + unit();
        const float eps = 1e-6f;
        const int64_t ldx = D;
        std::vector<float> wantR(R);
        for (int64_t t = 0; t < T; ++t)
            for (int c = 0; c < HC; ++c) {
                const double sc = 2.0 / (1.0 + std::exp(-double(inj[size_t(t * HC + c)]) / double(HC)));
                for (int d = 0; d < N; ++d) {
                    const size_t at = size_t(t * D + c * N + d);
                    wantR[at] = float(double(bo[size_t(t * N + d)]) * sc + double(R[at]));
                }
            }
        void* dR = dev_alloc(R.size() * 4);
        void* dbo = dev_alloc(bo.size() * 4);
        void* dinj = dev_alloc(inj.size() * 4);
        void* dw = dev_alloc(wnext.size() * 4);
        void* drs = dev_alloc(size_t(T * HC) * 4);
        void* dx16 = dev_alloc(size_t(T) * size_t(ldx) * 2);
        void* dlo = dev_alloc(size_t(T) * size_t(ldx) * 2);
        CHECK(dR && dbo && dinj && dw && drs && dx16 && dlo);
        if (dR && dbo && dinj && dw && drs && dx16 && dlo) {
            CHECK(upload(dR, R.data(), R.size() * 4));
            CHECK(upload(dbo, bo.data(), bo.size() * 4));
            CHECK(upload(dinj, inj.data(), inj.size() * 4));
            CHECK(upload(dw, wnext.data(), wnext.size() * 4));
            gr_write_norm_rs(static_cast<float*>(dR), static_cast<const float*>(dbo), static_cast<const float*>(dinj),
                             HC, static_cast<const float*>(dw), eps, static_cast<float*>(drs),
                             static_cast<uint16_t*>(dx16), T, stream, static_cast<uint16_t*>(dlo), ldx);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> gotR(R.size()), rs(size_t(T * HC));
            CHECK(download(gotR.data(), dR, gotR.size() * 4));
            CHECK(download(rs.data(), drs, rs.size() * 4));
            double worst = 0.0;
            for (size_t i = 0; i < gotR.size(); ++i) {
                const double den = std::fabs(double(R[i])) + std::fabs(double(wantR[i] - R[i]));
                worst = std::max(worst, std::fabs(double(gotR[i]) - double(wantR[i])) / (den > 1e-30 ? den : 1e-30));
            }
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_write_norm_rs write worst %.2e of the terms\n", worst);
            if (worst > 1e-6) ++g_fail;
            std::vector<uint16_t> x16(size_t(T) * size_t(ldx)), lo(size_t(T) * size_t(ldx));
            CHECK(download(x16.data(), dx16, x16.size() * 2));
            CHECK(download(lo.data(), dlo, lo.size() * 2));
            bool img = true;
            double worst_rs = 0.0;
            for (int64_t row = 0; row < T * HC; ++row) {
                const int64_t t = row / HC, c = row % HC;
                double ms = 0;
                for (int d = 0; d < N; ++d) {
                    const double v = double(gotR[size_t(row * N + d)]);
                    ms += v * v;
                }
                const double wantrs = 1.0 / std::sqrt(ms / double(N) + double(eps));
                worst_rs = std::max(worst_rs, std::fabs(double(rs[size_t(row)]) - wantrs) / wantrs);
                for (int d = 0; d < N; ++d) {
                    const float v = gotR[size_t(row * N + d)] * rs[size_t(row)] * wnext[size_t(c * N + d)];
                    const size_t at = size_t(t * ldx + c * N + d);
                    img = img && x16[at] == bf16_from_f32(v) &&
                          lo[at] == bf16_from_f32(v - f32_from_bf16(bf16_from_f32(v)));
                }
            }
            ++g_checks;
            std::printf("vk_prefill_gr_test: gr_write_norm_rs rs worst rel %.2e, image %s\n", worst_rs,
                        img ? "exact" : "*** NO ***");
            if (worst_rs > 1e-6 || !img) ++g_fail;
            // the 16-byte form (pf_gr_w4) against mode 7's scalar loop, bit for bit: R, rs and both images, with the
            // padded image stride the prompt uses (D + 64) and the plain one
            for (const int64_t ldw : {int64_t(D), int64_t(D + 64)}) {
                void* p[2][4] = {};
                bool okp = true;
                for (int k = 0; k < 2; ++k) {
                    p[k][0] = dev_alloc(R.size() * 4);
                    p[k][1] = dev_alloc(size_t(T * HC) * 4);
                    p[k][2] = dev_alloc(size_t(T) * size_t(ldw) * 2);
                    p[k][3] = dev_alloc(size_t(T) * size_t(ldw) * 2);
                    for (void* q : p[k]) okp = okp && q != nullptr;
                }
                CHECK(okp);
                if (okp) {
                    for (int k = 0; k < 2; ++k) {
                        CHECK(upload(p[k][0], R.data(), R.size() * 4));
                        auto f = k == 0 ? gr_write_norm_rs_first_form
                                        : [](float* a, const float* b, const float* c, int64_t cl, const float* w, float e,
                                             float* r, uint16_t* x, int64_t tt, void* st, uint16_t* xl, int64_t l) {
                                              gr_write_norm_rs(a, b, c, cl, w, e, r, x, tt, st, xl, l);
                                          };
                        f(static_cast<float*>(p[k][0]), static_cast<const float*>(dbo), static_cast<const float*>(dinj), HC,
                          static_cast<const float*>(dw), eps, static_cast<float*>(p[k][1]), static_cast<uint16_t*>(p[k][2]), T,
                          stream, static_cast<uint16_t*>(p[k][3]), ldw);
                    }
                    CHECK_OK(stream_synchronize(stream));
                    bool same = true;
                    const size_t bytes[4] = {R.size() * 4, size_t(T * HC) * 4, size_t(T) * size_t(ldw) * 2,
                                             size_t(T) * size_t(ldw) * 2};
                    for (int j = 0; j < 4; ++j) {
                        std::vector<uint8_t> a(bytes[j]), b(bytes[j]);
                        CHECK(download(a.data(), p[0][j], bytes[j]));
                        CHECK(download(b.data(), p[1][j], bytes[j]));
                        if (j >= 2)   // the pad columns are not written by either form
                            for (int64_t t = 0; t < T; ++t)
                                for (int64_t d = D; d < ldw; ++d) {
                                    a[size_t((t * ldw + d) * 2)] = b[size_t((t * ldw + d) * 2)] = 0;
                                    a[size_t((t * ldw + d) * 2 + 1)] = b[size_t((t * ldw + d) * 2 + 1)] = 0;
                                }
                        same = same && std::memcmp(a.data(), b.data(), bytes[j]) == 0;
                    }
                    ++g_checks;
                    std::printf("vk_prefill_gr_test: gr_write_norm_rs ldx %lld: the 16-byte form %s mode 7\n", (long long) ldw,
                                same ? "bitwise" : "*** DIFFERS FROM ***");
                    if (!same) ++g_fail;
                }
                for (auto& k : p)
                    for (void* q : k) if (q) CHECK_OK(free_device(q));
            }
        }
        for (void* p : {dR, dbo, dinj, dw, drs, dx16, dlo}) if (p) CHECK_OK(free_device(p));
    }

    // ---- moe_combine on 16-byte rows (pf_comb4) against its first form (pf_moe mode 4) BIT FOR BIT, at a few chunk
    // sizes.  VK_PGR_BENCH=1 also times both (GPU timestamps, 20 calls each).
    {
        constexpr int KU = (int) strata::core::kCompiledGeometry.n_expert_used;
        const bool bench = std::getenv("VK_PGR_BENCH") != nullptr;
        for (const int64_t Tc : {int64_t(1), int64_t(37), int64_t(1000), int64_t(4096)}) {
            const size_t rows = size_t(Tc) * KU;
            std::vector<float> Dm(rows * N), w(rows), shared(size_t(Tc) * N), sg(static_cast<size_t>(Tc));
            std::vector<int32_t> slot(rows);
            for (auto& v : Dm) v = (unit() * 2.0f - 1.0f) * 3.0f;
            for (auto& v : shared) v = unit() * 2.0f - 1.0f;
            for (auto& v : sg) v = unit() * 8.0f - 4.0f;
            for (size_t i = 0; i < rows; ++i) slot[i] = int32_t(i);
            for (size_t i = rows; i > 1; --i) std::swap(slot[i - 1], slot[rnd() % i]);   // the rows grouped by expert, in any order
            for (int64_t t = 0; t < Tc; ++t) {
                float sum = 0;
                for (int k = 0; k < KU; ++k) sum += (w[size_t(t * KU + k)] = 0.05f + unit());
                for (int k = 0; k < KU; ++k) w[size_t(t * KU + k)] /= sum;
            }
            void *dDm = dev_alloc(Dm.size() * 4), *dw = dev_alloc(w.size() * 4), *dsh = dev_alloc(shared.size() * 4),
                 *dsg = dev_alloc(sg.size() * 4), *dslot = dev_alloc(slot.size() * 4), *dbo0 = dev_alloc(size_t(Tc) * N * 4),
                 *dbo1 = dev_alloc(size_t(Tc) * N * 4);
            const bool ok = dDm && dw && dsh && dsg && dslot && dbo0 && dbo1;
            CHECK(ok);
            if (ok) {
                CHECK(upload(dDm, Dm.data(), Dm.size() * 4));
                CHECK(upload(dw, w.data(), w.size() * 4));
                CHECK(upload(dsh, shared.data(), shared.size() * 4));
                CHECK(upload(dsg, sg.data(), sg.size() * 4));
                CHECK(upload(dslot, slot.data(), slot.size() * 4));
                auto comb = [&](int form, void* bo) {
                    if (form == 0)
                        moe_combine_first_form(static_cast<const float*>(dDm), static_cast<const int32_t*>(dslot),
                                               static_cast<const float*>(dw), static_cast<const float*>(dsh),
                                               static_cast<const float*>(dsg), static_cast<float*>(bo), Tc, stream);
                    else
                        CHECK(vk_combine4(static_cast<const float*>(dDm), static_cast<const int32_t*>(dslot), static_cast<const float*>(dw),
                                          static_cast<const float*>(dsh), static_cast<const float*>(dsg), static_cast<float*>(bo), Tc, stream,
                                          /*any_card=*/true));
                };
                {   // the FP16 rows (moe_combine16): pf_comb4's h16 form against pf_moe's mode 5, bit for bit
                    std::vector<uint16_t> d16(Dm.size());
                    for (size_t i = 0; i < Dm.size(); ++i) d16[i] = f32_to_f16_bits(Dm[i]);
                    void* dD16 = dev_alloc(d16.size() * 2);
                    CHECK(dD16 != nullptr);
                    if (dD16) {
                        CHECK(upload(dD16, d16.data(), d16.size() * 2));
                        moe_combine16_first_form(static_cast<const uint16_t*>(dD16), static_cast<const int32_t*>(dslot),
                                                 static_cast<const float*>(dw), static_cast<const float*>(dsh),
                                                 static_cast<const float*>(dsg), static_cast<float*>(dbo0), Tc, stream);
                        CHECK(vk_combine4(static_cast<const float*>(dD16), static_cast<const int32_t*>(dslot), static_cast<const float*>(dw),
                                          static_cast<const float*>(dsh), static_cast<const float*>(dsg), static_cast<float*>(dbo1), Tc, stream,
                                          /*any_card=*/true, /*h16=*/true));
                        CHECK_OK(stream_synchronize(stream));
                        std::vector<float> c0(size_t(Tc) * N), c1(size_t(Tc) * N);
                        CHECK(download(c0.data(), dbo0, c0.size() * 4));
                        CHECK(download(c1.data(), dbo1, c1.size() * 4));
                        const bool same16 = std::memcmp(c0.data(), c1.data(), c0.size() * 4) == 0;
                        std::printf("vk_prefill_gr_test: combine16 T %lld: pf_comb4 h16 %s pf_moe mode 5\n", (long long) Tc,
                                    same16 ? "==" : "!=");
                        CHECK(same16);
                        free_device(dD16);
                    }
                }
                comb(0, dbo0);
                comb(1, dbo1);
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> b0(size_t(Tc) * N), b1(size_t(Tc) * N);
                CHECK(download(b0.data(), dbo0, b0.size() * 4));
                CHECK(download(b1.data(), dbo1, b1.size() * 4));
                double worst = 0;   // against float64, relative to sum |term|
                for (int64_t t = 0; t < Tc; ++t)
                    for (int d = 0; d < N; d += 7) {
                        double s = 0, a = 0;
                        for (int k = 0; k < KU; ++k) {
                            const double term = double(w[size_t(t * KU + k)]) * Dm[size_t(slot[size_t(t * KU + k)]) * N + d];
                            s += term;
                            a += std::fabs(term);
                        }
                        const double g = 1.0 / (1.0 + std::exp(-double(sg[size_t(t)])));
                        s += double(shared[size_t(t * N + d)]) * g;
                        a += std::fabs(double(shared[size_t(t * N + d)]) * g);
                        worst = std::max(worst, std::fabs(double(b1[size_t(t * N + d)]) - s) / (a > 1e-30 ? a : 1e-30));
                    }
                const bool same = std::memcmp(b0.data(), b1.data(), b0.size() * 4) == 0;
                ++g_checks;
                std::printf("vk_prefill_gr_test: moe_combine T %lld: pf_comb4 %s pf_moe; worst rel %.2e of sum|term|\n",
                            (long long) Tc, same ? "bitwise" : "*** DIFFERS FROM ***", worst);
                if (!same || worst > 1e-5) ++g_fail;
                if (bench && Tc >= 1000) {   // GPU time of each form, 20 calls
                    Event e0 = nullptr, e1 = nullptr;
                    CHECK_OK(event_create(&e0));
                    CHECK_OK(event_create(&e1));
                    for (int form = 0; form < 2; ++form) {
                        comb(form, dbo0);
                        CHECK_OK(event_record(e0, stream));
                        for (int i = 0; i < 20; ++i) comb(form, dbo0);
                        CHECK_OK(event_record(e1, stream));
                        CHECK_OK(stream_synchronize(stream));
                        float ms = 0;
                        event_elapsed_ms(&ms, e0, e1);
                        std::printf("vk_prefill_gr_test: bench combine T %lld %-8s %8.1f us a call\n", (long long) Tc,
                                    form == 0 ? "pf_moe" : "pf_comb4", 1000.0 * ms / 20);
                    }
                    CHECK_OK(event_destroy(e0));
                    CHECK_OK(event_destroy(e1));
                }
            }
            for (void* q : {dDm, dw, dsh, dsg, dslot, dbo0, dbo1}) if (q) CHECK_OK(free_device(q));
        }
    }

    // ---- native_ple_postops_batch: the PLE over a chunk
    {
        const int64_t P = 2;   // tokens
        const float eps = NG_RMS_EPS;
        std::vector<float> key(static_cast<size_t>(P * D)), hidden(static_cast<size_t>(P * D)),
            value(static_cast<size_t>(P * N)), history(static_cast<size_t>(NG_HIST * D)),
            norm_key(static_cast<size_t>(D)), norm_query(static_cast<size_t>(D)), norm_conv(static_cast<size_t>(D));
        std::vector<float> convf(static_cast<size_t>(4 * D));
        for (auto& v : key) v = unit() * 2.0f - 1.0f;
        for (auto& v : hidden) v = unit() * 2.0f - 1.0f;
        for (auto& v : value) v = unit() * 2.0f - 1.0f;
        for (auto& v : history) v = unit() * 2.0f - 1.0f;
        for (auto& v : norm_key) v = 0.5f + unit();
        for (auto& v : norm_query) v = 0.5f + unit();
        for (auto& v : norm_conv) v = 0.5f + unit();
        for (auto& v : convf) v = unit() * 0.5f - 0.25f;
        std::vector<uint16_t> conv16(convf.size());
        for (size_t i = 0; i < convf.size(); ++i) conv16[i] = f16_from_f32(convf[i]);

        // the host reference, in double, in the kernel's order
        auto rms = [&](const std::vector<float>& x, const std::vector<float>& g, std::vector<float>& out) {
            out.assign(x.size(), 0.0f);
            for (int64_t row = 0; row < P * HC; ++row) {
                double ms = 0;
                for (int d = 0; d < N; ++d) {
                    const double v = double(x[size_t(row * N + d)]);
                    ms += v * v;
                }
                const double rs = 1.0 / std::sqrt(ms / double(N) + double(eps));
                for (int d = 0; d < N; ++d)
                    out[size_t(row * N + d)] = float(double(x[size_t(row * N + d)]) * rs * double(g[size_t(row % HC * N + d)]));
            }
        };
        std::vector<float> nk, nq, nconv, gate(size_t(P * HC)), gated(size_t(P * D)), want_hidden(hidden);
        rms(key, norm_key, nk);
        rms(hidden, norm_query, nq);
        for (int64_t row = 0; row < P * HC; ++row) {
            double acc = 0;
            for (int d = 0; d < N; ++d) acc += double(nk[size_t(row * N + d)]) * double(nq[size_t(row * N + d)]);
            const double s = acc / std::sqrt(double(N));
            const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
            const double sign = (s > 0) - (s < 0);
            gate[size_t(row)] = float(1.0 / (1.0 + std::exp(-(sign * mag))));
        }
        // the CUDA reads value[t*N + d%N] (each token has its OWN value row) and gate[t*H + d/N]
        for (int64_t t = 0; t < P; ++t)
            for (int64_t c = 0; c < D; ++c)
                gated[size_t(t * D + c)] = float(double(value[size_t(t * N + c % N)]) * double(gate[size_t(t * HC + c / N)]));
        rms(gated, norm_conv, nconv);
        for (int64_t t = 0; t < P; ++t)
            for (int64_t c = 0; c < D; ++c) {
                double sum = 0;
                for (int k = 0; k < 4; ++k) {
                    const int64_t p = t - 9 + 3 * k;
                    const double x = p >= 0 ? double(nconv[size_t(p * D + c)]) : double(history[size_t(c * NG_HIST + (9 + p))]);
                    const double w = double(f32_from_f16(conv16[size_t(c * 4 + k)]));
                    const double term = x * w;
                    sum = k == 0 ? term : sum + term;
                }
                const float act = float(sum / (1.0 + std::exp(-sum)));
                want_hidden[size_t(t * D + c)] = float(double(hidden[size_t(t * D + c)]) + (double(gated[size_t(t * D + c)]) + double(act)));
            }
        // (the history check is built after the call, from the DEVICE's own normalized rows: its copies are exact)

        void* dkey = dev_alloc(key.size() * 4);
        void* dhidden = dev_alloc(hidden.size() * 4);
        void* dvalue = dev_alloc(value.size() * 4);
        void* dhist = dev_alloc(history.size() * 4);
        void* dnk = dev_alloc(norm_key.size() * 4);
        void* dnq = dev_alloc(norm_query.size() * 4);
        void* dnc = dev_alloc(norm_conv.size() * 4);
        void* dconv = dev_alloc(conv16.size() * 2);
        void* dqn = dev_alloc(nq.size() * 4);
        void* dgated = dev_alloc(gated.size() * 4);
        void* dgate = dev_alloc(gate.size() * 4);
        CHECK(dkey && dhidden && dvalue && dhist && dnk && dnq && dnc && dconv && dqn && dgated && dgate);
        if (dkey && dhidden && dvalue && dhist && dnk && dnq && dnc && dconv && dqn && dgated && dgate) {
            CHECK(upload(dkey, key.data(), key.size() * 4));
            CHECK(upload(dhidden, hidden.data(), hidden.size() * 4));
            CHECK(upload(dvalue, value.data(), value.size() * 4));
            CHECK(upload(dhist, history.data(), history.size() * 4));
            CHECK(upload(dnk, norm_key.data(), norm_key.size() * 4));
            CHECK(upload(dnq, norm_query.data(), norm_query.size() * 4));
            CHECK(upload(dnc, norm_conv.data(), norm_conv.size() * 4));
            CHECK(upload(dconv, conv16.data(), conv16.size() * 2));
            PleWeights w;
            w.norm_key = static_cast<const float*>(dnk);
            w.norm_query = static_cast<const float*>(dnq);
            w.norm_conv = static_cast<const float*>(dnc);
            w.conv1d_f16 = static_cast<const uint16_t*>(dconv);
            native_ple_postops_batch(static_cast<float*>(dkey), static_cast<float*>(dhidden),
                                     static_cast<const float*>(dvalue), static_cast<float*>(dhist), w,
                                     static_cast<float*>(dqn), static_cast<float*>(dgated), static_cast<float*>(dgate),
                                     int(P), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> g_gate(size_t(P * HC)), g_gated(size_t(P * D)), g_hidden(size_t(P * D)), g_hist(history.size());
            CHECK(download(g_gate.data(), dgate, g_gate.size() * 4));
            CHECK(download(g_gated.data(), dgated, g_gated.size() * 4));
            CHECK(download(g_hidden.data(), dhidden, g_hidden.size() * 4));
            CHECK(download(g_hist.data(), dhist, g_hist.size() * 4));
            const double r_gate = rel_l1(gate, g_gate), r_gated = rel_l1(gated, g_gated);
            double worst = 0.0;
            for (size_t i = 0; i < g_hidden.size(); ++i) {
                const double den = std::fabs(double(hidden[i])) + std::fabs(double(want_hidden[i] - hidden[i]));
                worst = std::max(worst, std::fabs(double(g_hidden[i]) - double(want_hidden[i])) / (den > 1e-30 ? den : 1e-30));
            }
            std::vector<float> g_nconv(nconv.size());
            CHECK(download(g_nconv.data(), dqn, g_nconv.size() * 4));
            std::vector<float> want_hist(history);
            for (int64_t c = 0; c < D; ++c) {
                float h[NG_HIST];
                for (int r = 0; r < NG_HIST; ++r) {
                    const int64_t p = P - NG_HIST + r;
                    h[r] = p >= 0 ? g_nconv[size_t(p * D + c)] : history[size_t(c * NG_HIST + (P + r))];
                }
                for (int r = 0; r < NG_HIST; ++r) want_hist[size_t(c * NG_HIST + r)] = h[r];
            }
            const bool hist_ok = std::memcmp(g_hist.data(), want_hist.data(), g_hist.size() * 4) == 0;
            ++g_checks;
            std::printf("vk_prefill_gr_test: native_ple_postops_batch: gate rel %.2e, gated rel %.2e, hidden worst %.2e of the terms, history %s\n",
                        r_gate, r_gated, worst, hist_ok ? "exact" : "*** NO ***");
            // worst is the conv's SiLU against a double reference: the kernel's argument is the CUDA's __expf, so a
            // transcendental's bound (~1e-6), not a structural one
            if (r_gate > 1e-6 || r_gated > 1e-6 || worst > 1e-5 || !hist_ok) {
                std::printf("FAIL native_ple_postops_batch: gate %.2e, gated %.2e, hidden %.2e, history %s\n", r_gate,
                            r_gated, worst, hist_ok ? "exact" : "differs");
                ++g_fail;
            }
        }
        for (void* p : {dkey, dhidden, dvalue, dhist, dnk, dnq, dnc, dconv, dqn, dgated, dgate})
            if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_prefill_gr_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
