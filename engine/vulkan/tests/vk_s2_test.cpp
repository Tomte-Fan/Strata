// engine/vulkan/tests/vk_s2_test.cpp - the expert-cache hit test: src/engine/s2_expert.cpp and
// src/engine/quantize_act.cpp.
//
//   quantize_q8_0 / _scaled   the two rules' own bytes: a float32/double host transcription of each, BITWISE
//                             (including one value that lands exactly on a .5 boundary, where the two rules
//                             differ by design: rint is half-to-even, the CPU rule is half-away-from-zero)
//   moe_hit_select            a residency row with resident and absent experts: slots, router slots and the
//                             device count in ascending entry order
//   moe_hit_add               parts[dst[h]] += hit_out[dst[h]] for h < count, nothing outside
//   moe_hit_grouped_s2(_dev)  one expert blob at the real geometry (H 2560, FF 640), three hits, against a
//                             float64 transcription of the CPU expert's own terms
//                             `(c-1)*d_w*d_x*xhat`, judged by the CUDA parity test's bar (4e-5 of sum|term|),
//                             with the device-count variant leaving the rows past the count untouched
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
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
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"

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

// the compiled model shape (Flash-Next 2560 / 640, q4_lite 2048 / 512): s2_expert.cpp is built for it
constexpr int H = (int) strata::core::kCompiledGeometry.n_embd, FF = (int) strata::core::kCompiledGeometry.n_ff;
constexpr int ROW_GU = H / 4, ROW_D = FF / 4, SC_GU = H / 64, SC_D = FF / 64;
constexpr size_t O_D_CODES = (size_t) 2 * FF * ROW_GU;
constexpr size_t O_GU_SCALES = O_D_CODES + (size_t) H * ROW_D;
constexpr size_t O_D_SCALES = O_GU_SCALES + (size_t) 2 * FF * SC_GU * 2;
constexpr size_t BLOB = O_D_SCALES + (size_t) H * SC_D * 2;

uint32_t g_seed = 1;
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

// quantize_q8_0_block: f32 d32, a DOUBLE quotient, rint, clamp -128..127
void ref_q8_0(const std::vector<float>& x, std::vector<uint8_t>& blocks) {
    const size_t nb = x.size() / 32;
    blocks.assign(nb * 34, 0);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + size_t(i)]));
        uint8_t* out = blocks.data() + b * 34;
        if (amax == 0.0f) continue;
        const float d32 = amax / 127.0f;
        const uint16_t d16 = f16_from_f32(d32);
        out[0] = uint8_t(d16 & 0xFF);
        out[1] = uint8_t(d16 >> 8);
        for (int i = 0; i < 32; ++i) {
            double q = std::rint(double(x[b * 32 + size_t(i)]) / double(d32));
            if (q > 127.0) q = 127.0;
            if (q < -128.0) q = -128.0;
            out[2 + i] = uint8_t(int8_t(q));
        }
    }
}

// quantize_q8_0_scaled_block: the f32 reciprocal, round half away from zero, clamp -127, plus the scale
void ref_q8_0_scaled(const std::vector<float>& x, std::vector<uint8_t>& blocks, std::vector<float>& scales) {
    const size_t nb = x.size() / 32;
    blocks.assign(nb * 34, 0);
    scales.assign(nb, 0.0f);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + size_t(i)]));
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        scales[b] = s;
        uint8_t* out = blocks.data() + b * 34;
        const uint16_t d16 = f16_from_f32(s);
        out[0] = uint8_t(d16 & 0xFF);
        out[1] = uint8_t(d16 >> 8);
        for (int i = 0; i < 32; ++i) {
            const float t = x[b * 32 + size_t(i)] * inv;
            const float r = t + (t >= 0.0f ? 0.5f : -0.5f);
            int v = int(r);
            v = v < -127 ? -127 : (v > 127 ? 127 : v);
            out[2 + i] = uint8_t(int8_t(v));
        }
    }
}

// The CPU expert's terms: sum_e (c_e - 1) * d_w(e/64) * d_x(e/32) * xq_e
double s2_row(const std::vector<uint8_t>& blob, size_t codes_off, size_t scales_off, const uint8_t* xq,
              const float* xs, int n_in) {
    double acc = 0.0;
    for (int e = 0; e < n_in; ++e) {
        const uint8_t cbyte = blob[codes_off + size_t(e / 4)];
        const int code = (cbyte >> (2 * (e % 4))) & 3;
        const uint16_t sbits = uint16_t(blob[scales_off + size_t(e / 64) * 2] |
                                        (uint16_t(blob[scales_off + size_t(e / 64) * 2 + 1]) << 8));
        const float dw = f32_from_f16(sbits);
        const int8_t xv = reinterpret_cast<const int8_t*>(xq + size_t(e / 32) * 34 + 2)[e % 32];
        const double dx = xs != nullptr ? double(xs[e / 32]) : 0.0;
        acc += double(code - 1) * double(dw) * dx * double(xv);
    }
    return acc;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_s2_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_s2_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));

    // ---- 1. the two quantizers' own bytes
    {
        std::vector<float> x(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) x[size_t(i)] = (unit() * 2.0f - 1.0f) * 3.0f;
        // A block whose quotients are chosen, not random: amax = 127 makes d32 = 1, so the quotients ARE the
        // values, and 62.5 is the case the two rules disagree on (rint -> 62, away-from-zero -> 63).  -128 is the
        // other: the plain rule keeps it, the CPU rule clamps at -127.
        for (int i = 0; i < 32; ++i) x[size_t(i)] = 0.0f;
        x[0] = 127.0f;
        x[1] = 62.5f;
        x[2] = -62.5f;
        x[3] = 63.5f;
        x[4] = -63.5f;
        x[32] = -128.0f;   // block 1: the clamp the two rules disagree on (-128 vs -127)

        std::vector<uint8_t> want_plain, want_scaled;
        std::vector<float> want_scales;
        ref_q8_0(x, want_plain);
        ref_q8_0_scaled(x, want_scaled, want_scales);

        void* dx = dev_alloc(x.size() * 4);
        void* dp = dev_alloc(want_plain.size());
        void* ds = dev_alloc(want_scaled.size());
        void* dsc = dev_alloc(want_scales.size() * 4);
        CHECK(dx && dp && ds && dsc);
        if (dx && dp && ds && dsc) {
            CHECK(upload(dx, x.data(), x.size() * 4));
            quantize_q8_0(static_cast<const float*>(dx), static_cast<uint8_t*>(dp), H, stream);
            quantize_q8_0_scaled(static_cast<const float*>(dx), static_cast<uint8_t*>(ds),
                                 static_cast<float*>(dsc), H, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint8_t> got_plain(want_plain.size()), got_scaled(want_scaled.size());
            std::vector<float> got_scales(want_scales.size());
            CHECK(download(got_plain.data(), dp, got_plain.size()));
            CHECK(download(got_scaled.data(), ds, got_scaled.size()));
            CHECK(download(got_scales.data(), dsc, got_scales.size() * 4));
            ++g_checks;
            const bool plain = std::memcmp(got_plain.data(), want_plain.data(), got_plain.size()) == 0;
            const bool scaled = std::memcmp(got_scaled.data(), want_scaled.data(), got_scaled.size()) == 0 &&
                                std::memcmp(got_scales.data(), want_scales.data(), got_scales.size() * 4) == 0;
            std::printf("vk_s2_test: quantize_q8_0: %s, quantize_q8_0_scaled: %s\n", plain ? "bitwise" : "DIFFER",
                        scaled ? "bitwise" : "DIFFER");
            if (!scaled) {
                for (size_t i = 0; i < want_scaled.size(); ++i)
                    if (got_scaled[i] != want_scaled[i]) {
                        const size_t b = i / 34, at = i % 34;
                        std::printf("   first differing byte %zu = block %zu field %zu: got %d want %d | x[%d]=%.9g d16 want %02x%02x\n",
                                    i, b, at, int(got_scaled[i]), int(want_scaled[i]), int(at >= 2 ? at - 2 : 0),
                                    double(x[b * 32 + (at >= 2 ? at - 2 : 0)]), want_scaled[b * 34 + 1], want_scaled[b * 34]);
                        break;
                    }
                for (size_t b = 0; b < want_scales.size(); ++b)
                    if (std::memcmp(&got_scales[b], &want_scales[b], 4) != 0) {
                        uint32_t g = 0, w = 0;
                        std::memcpy(&g, &got_scales[b], 4);
                        std::memcpy(&w, &want_scales[b], 4);
                        std::printf("   first differing scale %zu: got 0x%08x (%.9g) want 0x%08x (%.9g)\n", b, g,
                                    double(got_scales[b]), w, double(want_scales[b]));
                        break;
                    }
                for (size_t b = 0; b < want_scaled.size() / 34 && b < 4; ++b) {
                    std::printf("   block %zu d: got %02x%02x want %02x%02x | codes got", b,
                                got_scaled[b * 34 + 1], got_scaled[b * 34], want_scaled[b * 34 + 1], want_scaled[b * 34]);
                    for (int i = 0; i < 6; ++i) std::printf(" %d", int(got_scaled[b * 34 + 2 + size_t(i)]));
                    std::printf(" want");
                    for (int i = 0; i < 6; ++i) std::printf(" %d", int(want_scaled[b * 34 + 2 + size_t(i)]));
                    std::printf(" | scale got %.9g want %.9g\n", double(got_scales[b]), double(want_scales[b]));
                }
            }
            if (!plain || !scaled) ++g_fail;
            // the two rules must be observably different somewhere (a rule that agreed everywhere is not tested)
            ++g_checks;
            const bool differ = std::memcmp(got_plain.data() + 2, got_scaled.data() + 2, 32) != 0 ||
                                std::memcmp(got_plain.data(), got_scaled.data(), 2) != 0;
            std::printf("vk_s2_test: the two rules differ on the .5 block: %s\n", differ ? "yes" : "*** NO ***");
            if (!differ) ++g_fail;
        }
        for (void* p : {dx, dp, ds, dsc}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 2. the hit path at the real geometry
    {
        std::vector<uint8_t> blob(BLOB);
        for (size_t i = 0; i < O_D_CODES; ++i) blob[i] = uint8_t(rnd());
        for (size_t i = 0; i < (size_t) 2 * FF * SC_GU * 2; i += 2) {   // gate/up scales: fp16, |.| in [1e-3, 3e-2]
            const float mag = 1e-3f + unit() * 2.9e-2f;
            const uint16_t bits = f16_from_f32(mag);
            blob[O_GU_SCALES + i] = uint8_t(bits & 0xFF);
            blob[O_GU_SCALES + i + 1] = uint8_t(bits >> 8);
        }
        for (size_t i = 0; i < size_t(H) * SC_D * 2; i += 2) {
            const float mag = 1e-3f + unit() * 2.9e-2f;
            const uint16_t bits = f16_from_f32(mag);
            blob[O_D_SCALES + i] = uint8_t(bits & 0xFF);
            blob[O_D_SCALES + i + 1] = uint8_t(bits >> 8);
        }
        // three experts in one allocation, each BLOB bytes apart
        const int hits = 3, K = 10;
        std::vector<uint8_t> blobs(BLOB * size_t(hits));
        for (int h = 0; h < hits; ++h) std::memcpy(blobs.data() + size_t(h) * BLOB, blob.data(), BLOB);
        std::vector<int32_t> slot = {0, 1, 2}, dst = {5, 2, 9};

        std::vector<float> x(static_cast<size_t>(H));
        for (int i = 0; i < H; ++i) x[size_t(i)] = (unit() * 2.0f - 1.0f) * (1.0f + float(i % 7));
        std::vector<uint8_t> xq;
        std::vector<float> xs;
        ref_q8_0_scaled(x, xq, xs);

        const uint64_t scratch_bytes = moe_hit_grouped_scratch_bytes(hits, H, FF);
        void* dblob = dev_alloc(blobs.size());
        void* dslot = dev_alloc(size_t(hits) * 4);
        void* ddst = dev_alloc(size_t(hits) * 4);
        void* dcount = dev_alloc(4);
        void* dx = dev_alloc(x.size() * 4);
        void* dxq = dev_alloc(xq.size());
        void* dxs = dev_alloc(xs.size() * 4);
        void* dscratch = dev_alloc(scratch_bytes);
        void* dout = dev_alloc(size_t(K * H) * 4);
        void* dparts = dev_alloc(size_t(K * H) * 4);
        CHECK(dblob && dslot && ddst && dcount && dx && dxq && dxs && dscratch && dout && dparts);
        if (dblob && dslot && ddst && dcount && dx && dxq && dxs && dscratch && dout && dparts) {
            CHECK(upload(dblob, blobs.data(), blobs.size()));
            CHECK(upload(dslot, slot.data(), slot.size() * 4));
            CHECK(upload(ddst, dst.data(), dst.size() * 4));
            int32_t three = hits;
            CHECK(upload(dcount, &three, 4));
            CHECK(upload(dxq, xq.data(), xq.size()));
            CHECK(upload(dxs, xs.data(), xs.size() * 4));
            std::vector<float> sentinel(static_cast<size_t>(K * H), -1234.5f);
            CHECK(upload(dout, sentinel.data(), sentinel.size() * 4));

            moe_hit_grouped_s2(static_cast<const uint8_t*>(dblob), static_cast<const int32_t*>(dslot),
                               static_cast<const int32_t*>(ddst), hits, (int64_t) BLOB,
                               static_cast<const uint8_t*>(dxq), dscratch, static_cast<float*>(dout), stream,
                               static_cast<const float*>(dxs));
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(sentinel.size());
            CHECK(download(got.data(), dout, got.size() * 4));

            // the reference, in double, from the same blob bytes and the same quantized activation
            double worst = 0.0;
            long bad = 0, checked = 0;
            double hit_worst[3] = {0.0, 0.0, 0.0};
            long hit_bad[3] = {0, 0, 0};
            for (int h = 0; h < hits; ++h) {
                const std::vector<uint8_t> one(blobs.begin() + std::ptrdiff_t(h) * BLOB,
                                               blobs.begin() + std::ptrdiff_t(h + 1) * BLOB);
                std::vector<double> gu(static_cast<size_t>(2 * FF));
                for (int i = 0; i < 2 * FF; ++i)
                    gu[size_t(i)] = s2_row(one, size_t(i) * ROW_GU, O_GU_SCALES + size_t(i) * SC_GU * 2, xq.data(),
                                           xs.data(), H);
                std::vector<float> inter(static_cast<size_t>(FF));
                for (int r = 0; r < FF; ++r) {
                    const double g = gu[size_t(2 * r)];
                    inter[size_t(r)] = float((g / (1.0 + std::exp(-g))) * gu[size_t(2 * r + 1)]);
                }
                std::vector<uint8_t> hq;
                std::vector<float> hs;
                ref_q8_0_scaled(inter, hq, hs);
                for (int r = 0; r < H; ++r) {
                    const double ref = s2_row(one, O_D_CODES + size_t(r) * ROW_D, O_D_SCALES + size_t(r) * SC_D * 2,
                                              hq.data(), hs.data(), FF);
                    const float want = float(ref);
                    const float gotv = got[size_t(dst[size_t(h)]) * H + size_t(r)];
                    // the CUDA parity test's bar: 4e-5 of the sum of |term|
                    double mag = 0.0;
                    for (int e = 0; e < FF; ++e) {
                        const uint8_t cbyte = one[O_D_CODES + size_t(r) * ROW_D + size_t(e / 4)];
                        const int code = (cbyte >> (2 * (e % 4))) & 3;
                        const uint16_t sbits = uint16_t(one[O_D_SCALES + size_t(r) * SC_D * 2 + size_t(e / 64) * 2] |
                                                        (uint16_t(one[O_D_SCALES + size_t(r) * SC_D * 2 +
                                                                     size_t(e / 64) * 2 + 1]) << 8));
                        const int8_t xv = reinterpret_cast<const int8_t*>(hq.data() + size_t(e / 32) * 34 + 2)[e % 32];
                        mag += std::fabs(double(code - 1) * double(f32_from_f16(sbits)) * double(hs[size_t(e / 32)]) *
                                         double(xv));
                    }
                    ++checked;
                    const double err = std::fabs(double(gotv) - ref);
                    if (mag > 0) worst = std::max(worst, err / mag);
                    if (!(err <= 4e-5 * mag + 1e-30)) { ++bad; ++hit_bad[h]; }
                    if (mag > 0) hit_worst[h] = std::max(hit_worst[h], err / mag);
                }
            }
            ++g_checks;
            std::printf("vk_s2_test: moe_hit_grouped_s2: %ld rows, %ld outside 4e-5 of sum|term|, worst %.2e\n",
                        checked, bad, worst);
            for (int h = 0; h < hits; ++h)
                std::printf("   hit %d -> dst %d: %ld outside, worst %.2e\n", h, dst[size_t(h)], hit_bad[h],
                            hit_worst[h]);
            if (bad) ++g_fail;

            // the device-count variant: only the first two hits, the third destination untouched
            std::vector<float> sentinel2(static_cast<size_t>(K * H), 7.5f);
            CHECK(upload(dout, sentinel2.data(), sentinel2.size() * 4));
            int32_t two = 2;
            CHECK(upload(dcount, &two, 4));
            moe_hit_grouped_s2_dev(static_cast<const uint8_t*>(dblob), static_cast<const int32_t*>(dslot),
                                   static_cast<const int32_t*>(ddst), static_cast<const int32_t*>(dcount), hits,
                                   (int64_t) BLOB, static_cast<const uint8_t*>(dxq), dscratch,
                                   static_cast<float*>(dout), stream, static_cast<const float*>(dxs));
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got2(sentinel2.size());
            CHECK(download(got2.data(), dout, got2.size() * 4));
            ++g_checks;
            bool guarded = true;
            for (int r = 0; r < H; ++r) {
                guarded = guarded && got2[size_t(dst[0]) * H + size_t(r)] == got[size_t(dst[0]) * H + size_t(r)];
                guarded = guarded && got2[size_t(dst[1]) * H + size_t(r)] == got[size_t(dst[1]) * H + size_t(r)];
                guarded = guarded && got2[size_t(dst[2]) * H + size_t(r)] == 7.5f;
            }
            std::printf("vk_s2_test: moe_hit_grouped_s2_dev (count 2 of 3): first two kept, third untouched: %s\n",
                        guarded ? "yes" : "*** NO ***");
            if (!guarded) ++g_fail;

            // ---- moe_hit_add at the router's slots
            std::vector<float> parts(static_cast<size_t>(K * H), 1.0f), hit_out(static_cast<size_t>(K * H), 0.0f);
            for (size_t i = 0; i < hit_out.size(); ++i) hit_out[i] = float(i % 13) * 0.25f;
            CHECK(upload(dparts, parts.data(), parts.size() * 4));
            std::vector<int32_t> add_dst = {3, 7};
            void* dadd_dst = dev_alloc(2 * 4);
            CHECK(upload(dadd_dst, add_dst.data(), 8));
            int32_t two2 = 2;
            CHECK(upload(dcount, &two2, 4));
            CHECK(upload(dout, hit_out.data(), hit_out.size() * 4));
            moe_hit_add(static_cast<float*>(dparts), static_cast<const float*>(dout),
                        static_cast<const int32_t*>(dadd_dst), static_cast<const int32_t*>(dcount), 2, H, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> gotp(parts.size());
            CHECK(download(gotp.data(), dparts, gotp.size() * 4));
            ++g_checks;
            bool add_ok = true;
            for (int d = 0; d < K; ++d)
                for (int i = 0; i < H; ++i) {
                    const float wantv = (d == 3 || d == 7) ? 1.0f + hit_out[size_t(d) * H + size_t(i)] : 1.0f;
                    add_ok = add_ok && gotp[size_t(d) * H + size_t(i)] == wantv;
                }
            std::printf("vk_s2_test: moe_hit_add: two rows added, the rest untouched: %s\n", add_ok ? "yes" : "*** NO ***");
            if (!add_ok) ++g_fail;
            CHECK_OK(free_device(dadd_dst));
        }
        for (void* p : {dblob, dslot, ddst, dcount, dx, dxq, dxs, dscratch, dout, dparts})
            if (p) CHECK_OK(free_device(p));

        // ---- moe_hit_select
        const int k = 10, n_expert = 512;
        std::vector<int32_t> ids = {7, 100, 8, 511, 9, -1, 600, 42, 43, 44};
        std::vector<int32_t> res(size_t(n_expert), -1);
        res[7] = 11; res[8] = 12; res[511] = 13; res[9] = 14; res[42] = 15; res[44] = 16;   // 100, 43 absent
        void* dids = dev_alloc(size_t(k) * 4);
        void* dres = dev_alloc(size_t(n_expert) * 4);
        void* sel_slot = dev_alloc(size_t(k) * 4);
        void* sel_dst = dev_alloc(size_t(k) * 4);
        void* sel_count = dev_alloc(4);
        CHECK(dids && dres && sel_slot && sel_dst && sel_count);
        if (dids && dres && sel_slot && sel_dst && sel_count) {
            CHECK(upload(dids, ids.data(), size_t(k) * 4));
            CHECK(upload(dres, res.data(), size_t(n_expert) * 4));
            moe_hit_select(static_cast<const int32_t*>(dids), static_cast<const int32_t*>(dres), k, n_expert,
                           static_cast<int32_t*>(sel_slot), static_cast<int32_t*>(sel_dst),
                           static_cast<int32_t*>(sel_count), stream);
            CHECK_OK(stream_synchronize(stream));
            int count = -1;
            std::vector<int32_t> got_slot(size_t(k), -1), got_dst(size_t(k), -1);
            CHECK(download(&count, sel_count, 4));
            CHECK(download(got_slot.data(), sel_slot, size_t(k) * 4));
            CHECK(download(got_dst.data(), sel_dst, size_t(k) * 4));
            const std::vector<int32_t> want_slot = {11, 12, 13, 14, 15, 16};
            const std::vector<int32_t> want_dst = {0, 2, 3, 4, 7, 9};
            ++g_checks;
            const bool sel = count == 6 && std::memcmp(got_slot.data(), want_slot.data(), 6 * 4) == 0 &&
                             std::memcmp(got_dst.data(), want_dst.data(), 6 * 4) == 0;
            std::printf("vk_s2_test: moe_hit_select: count %d, slots/router slots %s\n", count, sel ? "match" : "*** DIFFER ***");
            if (!sel) {
                std::printf("   got slots"); for (int i = 0; i < count; ++i) std::printf(" %d", got_slot[size_t(i)]);
                std::printf(", dst"); for (int i = 0; i < count; ++i) std::printf(" %d", got_dst[size_t(i)]);
                std::printf("\n");
                ++g_fail;
            }
        }
        for (void* p : {dids, dres, sel_slot, sel_dst, sel_count}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 3. the MTP layer's grouped experts: moe_group_resident + moe_grouped_s2, each entry bitwise one
    // moe_hit_grouped_s2 call of its own (its expert, its token's activation)
    {
        const int NE = 6, T = 2, KT = 4, n = T * KT;
        std::vector<uint8_t> blobs(BLOB * size_t(NE));
        for (size_t i = 0; i < blobs.size(); ++i) blobs[i] = uint8_t(rnd());
        for (int e = 0; e < NE; ++e) {
            uint8_t* b = blobs.data() + size_t(e) * BLOB;
            for (size_t i = O_GU_SCALES; i < BLOB; i += 2) {
                const uint16_t bits = f16_from_f32(1e-3f + unit() * 2.9e-2f);
                b[i] = uint8_t(bits & 0xFF);
                b[i + 1] = uint8_t(bits >> 8);
            }
        }
        const std::vector<int32_t> ids = {3, 0, 5, 1, 0, 2, 3, 4};   // token 0: 3 0 5 1, token 1: 0 2 3 4 (0, 3 shared)
        std::vector<uint8_t> xq;
        std::vector<float> xs;
        for (int t = 0; t < T; ++t) {
            std::vector<float> x(static_cast<size_t>(H));
            for (int i = 0; i < H; ++i) x[size_t(i)] = (unit() * 2.0f - 1.0f) * (1.0f + float((i + t) % 5));
            std::vector<uint8_t> q;
            std::vector<float> sc;
            ref_q8_0_scaled(x, q, sc);
            xq.insert(xq.end(), q.begin(), q.end());
            xs.insert(xs.end(), sc.begin(), sc.end());
        }
        const uint64_t scratch_bytes = moe_hit_grouped_scratch_bytes(n, H, FF);
        void* dblob = dev_alloc(blobs.size());
        void* dids = dev_alloc(size_t(n) * 4);
        void* dgp = dev_alloc(size_t(n) * 8);
        void* dgs = dev_alloc(size_t(n + 1) * 4);
        void* dcnt = dev_alloc(8);
        void* dedst = dev_alloc(size_t(n) * 4);
        void* detok = dev_alloc(size_t(n) * 4);
        void* dxq = dev_alloc(xq.size());
        void* dxs = dev_alloc(xs.size() * 4);
        void* dscratch = dev_alloc(scratch_bytes);
        void* dout = dev_alloc(size_t(n) * H * 4);
        void* dref = dev_alloc(size_t(H) * 4);
        void* dslot = dev_alloc(4);
        void* ddst = dev_alloc(4);
        CHECK(dblob && dids && dgp && dgs && dcnt && dedst && detok && dxq && dxs && dscratch && dout && dref && dslot && ddst);
        if (dblob && dids && dgp && dgs && dcnt && dedst && detok && dxq && dxs && dscratch && dout && dref && dslot && ddst) {
            CHECK(upload(dblob, blobs.data(), blobs.size()));
            CHECK(upload(dids, ids.data(), size_t(n) * 4));
            CHECK(upload(dxq, xq.data(), xq.size()));
            CHECK(upload(dxs, xs.data(), xs.size() * 4));
            moe_group_resident(static_cast<const int32_t*>(dids), n, KT, static_cast<const uint8_t*>(dblob), (int64_t) BLOB,
                               static_cast<unsigned long long*>(dgp), static_cast<int32_t*>(dgs), static_cast<int32_t*>(dcnt),
                               static_cast<int32_t*>(dedst), static_cast<int32_t*>(detok), stream);
            moe_grouped_s2(static_cast<const unsigned long long*>(dgp), static_cast<const int32_t*>(dgs),
                           static_cast<const int32_t*>(dcnt), static_cast<const int32_t*>(dedst), static_cast<const int32_t*>(detok),
                           n, n, static_cast<const uint8_t*>(dxq), static_cast<const float*>(dxs), dscratch,
                           static_cast<float*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            int32_t cnt[2] = {0, 0};
            std::vector<int32_t> gs(static_cast<size_t>(n + 1)), edst(static_cast<size_t>(n)), etok(static_cast<size_t>(n));
            std::vector<unsigned long long> gp(static_cast<size_t>(n));
            CHECK(download(cnt, dcnt, 8));
            CHECK(download(gs.data(), dgs, gs.size() * 4));
            CHECK(download(edst.data(), dedst, edst.size() * 4));
            CHECK(download(etok.data(), detok, etok.size() * 4));
            CHECK(download(gp.data(), dgp, gp.size() * 8));
            // the groups: first-seen order 3 0 5 1 2 4, sizes 2 2 1 1 1 1; entries in routing order inside a group
            const std::vector<int32_t> want_gs = {0, 2, 4, 5, 6, 7, 8};
            const std::vector<int32_t> want_dst = {0, 6, 1, 4, 2, 3, 5, 7};
            const std::vector<int> want_e = {3, 0, 5, 1, 2, 4};
            uint64_t base = 0;
            CHECK(device_address(dblob, &base));
            bool groups_ok = cnt[0] == 6 && cnt[1] == n && std::memcmp(gs.data(), want_gs.data(), 7 * 4) == 0 &&
                             std::memcmp(edst.data(), want_dst.data(), size_t(n) * 4) == 0;
            for (int i = 0; i < n; ++i) groups_ok = groups_ok && etok[size_t(i)] == want_dst[size_t(i)] / KT;
            for (int g = 0; g < 6; ++g) groups_ok = groups_ok && gp[size_t(g)] == base + uint64_t(want_e[size_t(g)]) * BLOB;
            ++g_checks;
            std::printf("vk_s2_test: moe_group_resident: %d groups, %d entries, order and pointers %s\n", cnt[0], cnt[1],
                        groups_ok ? "match" : "*** DIFFER ***");
            if (!groups_ok) ++g_fail;

            std::vector<float> got(static_cast<size_t>(n) * H);
            CHECK(download(got.data(), dout, got.size() * 4));
            long differ = 0;
            for (int i = 0; i < n; ++i) {   // routing index i: expert ids[i], token i / KT, out row i
                const int32_t slot = ids[size_t(i)], zero = 0;
                CHECK(upload(dslot, &slot, 4));
                CHECK(upload(ddst, &zero, 4));
                const int t = i / KT;
                moe_hit_grouped_s2(static_cast<const uint8_t*>(dblob), static_cast<const int32_t*>(dslot),
                                   static_cast<const int32_t*>(ddst), 1, (int64_t) BLOB,
                                   static_cast<const uint8_t*>(dxq) + size_t(t) * (H / 32) * 34, dscratch,
                                   static_cast<float*>(dref), stream, static_cast<const float*>(dxs) + size_t(t) * (H / 32));
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> ref(static_cast<size_t>(H));
                CHECK(download(ref.data(), dref, size_t(H) * 4));
                differ += std::memcmp(ref.data(), got.data() + size_t(i) * H, size_t(H) * 4) != 0;
            }
            ++g_checks;
            std::printf("vk_s2_test: moe_grouped_s2: %d entries in 6 groups, %ld differ from the per-entry hit kernel\n", n,
                        differ);
            if (differ) ++g_fail;
        }
        for (void* p : {dblob, dids, dgp, dgs, dcnt, dedst, detok, dxq, dxs, dscratch, dout, dref, dslot, ddst})
            if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_s2_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
