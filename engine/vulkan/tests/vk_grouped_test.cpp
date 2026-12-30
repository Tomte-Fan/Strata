// engine/vulkan/tests/vk_grouped_test.cpp - the native_expert_grouped test: the three shaders of
// engine/experts.cpp (iq_gu / swiglu_q8_1 / iq_down) against a host reference transcribed from
// iq_kernels.cu's canonical path.
//
// Every gate/up x down pair the flagship pack's experts carry is run at the pack's geometry (n_embd 2560,
// n_ff 640: the formats counted from the pack's expert table; the K-quant downs of Qwen4's UD-Q4_K_XL at 2048 / 512),
// with 3 groups of 1..3 entries,
// entries from past 0, scattered destinations, entries outside the used range (their outputs must stay
// untouched), a strided call (grid_groups 1) and an empty call (*n_groups 0).  The scratch and the output start
// as an exact NaN pattern, so "must not write" is checked, not assumed.
//
// The gate is decomposed so a failure names its stage:
//   1. gate/up rows    bitwise vs iqhost::row_dot (integer dots, the CUDA 32-lane xor tree)
//   2. SwiGLU + q8_1   the CPU reference runs on the DEVICE's gate/up, so only the transcendental and the q8_1
//                      rounding are under test; exact block counts are reported
//   3. down rows       bitwise vs iqhost::row_dot on the DEVICE's q8_1 image, so the wiring is checked
//                      whatever stage 2 measured
// 1 and 3 contain no transcendental and must be exact; 2 is where a hardware exp can differ by an ulp, and the
// report says how many blocks it did (and which half: the {d, s} pair or the 32 codes).
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "iq_host_dots.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/dequant.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace iqhost;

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

constexpr int kNEmbd = 2560;   // the flagship pack's geometry
constexpr int kNff = 640;
constexpr int kCapGroups = 3;
constexpr int kCapEntries = 8;
constexpr int32_t kGrpStart[kCapGroups + 1] = {2, 4, 7, 8};   // entries 0..1 unused: must not be written
constexpr int32_t kEntTok[kCapEntries] = {0, 4, 1, 5, 2, 3, 6, 7};
constexpr int32_t kEntDst[kCapEntries] = {5, 0, 4, 1, 3, 2, 7, 6};   // scattered; destinations 0, 5 unused
constexpr uint32_t kNaNBits = 0x7FC00000u;

struct Pair {
    int gu, d;
    const char* name;
    int n_embd = kNEmbd, n_ff = kNff;   // a K-quant down row needs n_ff a multiple of 256: those pairs run at their model's sizes
};

// the pack's census: gate/up IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS, down IQ4_NL / Q2_0
const Pair kPairs[] = {
    {18, 20, "IQ3_XXS/IQ4_NL"}, {18, 42, "IQ3_XXS/Q2_0"}, {21, 20, "IQ3_S/IQ4_NL"},
    {21, 42, "IQ3_S/Q2_0"},     {22, 20, "IQ2_S/IQ4_NL"}, {22, 42, "IQ2_S/Q2_0"},
    {23, 20, "IQ4_XS/IQ4_NL"},
    // Unsloth's UD-Q4_K_XL of Qwen3.8-Flash-Next: Q4_K gate/up with Q5_1 or Q8_0 down, one layer Q5_K / Q8_0
    {12, 7, "Q4_K/Q5_1"},       {12, 8, "Q4_K/Q8_0"},     {13, 8, "Q5_K/Q8_0"},
    // Unsloth's UD-Q4_K_XL of Qwen4-35B-A3B: Q4_K gate/up with Q5_K or Q6_K down, Q5_K gate/up with Q6_K down
    // (n_embd 2048, n_ff 512)
    {12, 13, "Q4_K/Q5_K", 2048, 512}, {12, 14, "Q4_K/Q6_K", 2048, 512}, {13, 14, "Q5_K/Q6_K", 2048, 512},
    // ISTA-DASLab's K-quant GGUFs of Qwen4-35B-A3B (Q2_K, Q3_K, Q4_K, Q5_K, IQ4_XS, Q2_0), and Q2_K / Q3_K gate/up at
    // n_embd 2560 (80 calls a row: row_dot_80_sub16's per-format bodies)
    {10, 11, "Q2_K/Q3_K", 2048, 512}, {11, 10, "Q3_K/Q2_K", 2048, 512}, {11, 12, "Q3_K/Q4_K", 2048, 512},
    {23, 10, "IQ4_XS/Q2_K", 2048, 512}, {10, 42, "Q2_K/Q2_0", 2048, 512}, {11, 13, "Q3_K/Q5_K", 2048, 512},
    {10, 20, "Q2_K/IQ4_NL"}, {11, 42, "Q3_K/Q2_0"},
    // ISTA-DASLab's GSQ-RCO IQ GGUFs of Qwen4-35B-A3B: IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S gate/up, IQ1_S .. IQ3_S down
    {16, 21, "IQ2_XXS/IQ3_S", 2048, 512}, {17, 17, "IQ2_XS/IQ2_XS", 2048, 512}, {19, 16, "IQ1_S/IQ2_XXS", 2048, 512},
    {29, 22, "IQ1_M/IQ2_S", 2048, 512},   {21, 18, "IQ3_S/IQ3_XXS", 2048, 512}, {22, 19, "IQ2_S/IQ1_S", 2048, 512},
    {16, 20, "IQ2_XXS/IQ4_NL"},           {29, 42, "IQ1_M/Q2_0"},
};

bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

bool is_nan_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    return x == kNaNBits;
}

// fp16 ulp distance: the bits mapped onto a monotonic integer (sign-magnitude flips around zero)
int f16_ulp(uint16_t a, uint16_t b) {
    auto key = [](uint16_t u) { return (u & 0x8000u) ? -(int) (u & 0x7FFFu) : (int) u; };
    return std::abs(key(a) - key(b));
}

uint16_t h16_of(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

bool nan_word(const uint8_t* p) {
    uint32_t x;
    std::memcpy(&x, p, 4);
    return x == kNaNBits;
}

int group_of(int e) {
    for (int g = 0; g < kCapGroups; ++g)
        if (e >= kGrpStart[g] && e < kGrpStart[g + 1]) return g;
    return -1;
}

// blob bytes: random codes (every grid index of every format is in range for any byte), then the fp16 block
// scales overwritten with small values so the SwiGLU stays finite
void fill_blob(std::vector<uint8_t>& blob, const strata::kernels::NativeExpertLayout& L, unsigned seed) {
    std::mt19937 rng(seed);
    for (auto& b : blob) b = (uint8_t) rng();
    auto scales = [&](size_t base, size_t row_bytes, int nrows, int t) {
        const int bb = block_bytes(t);
        const size_t span = base + row_bytes * (size_t) nrows;
        // d at block offset 0, Q6_K's at 208, Q2_K's at 80 (dmin at 82), Q3_K's at 108 (IQ3_S's 110-byte blocks keep 0)
        const size_t d_at = t == 14 ? 208 : t == 10 ? 80 : t == 11 ? 108 : 0;
        for (size_t off = base; off + (size_t) bb <= span; off += (size_t) bb) {
            const float v = 0.002f + 0.0005f * float((off / (size_t) bb) % 7);
            const uint16_t h = f32_to_f16_bits(v);
            if (t == 29) {   // IQ1_M: d is the top nibbles of the four scale u16s at 48
                for (int i = 0; i < 4; ++i) blob[off + 49 + 2 * i] = (uint8_t) ((blob[off + 49 + 2 * i] & 0x0F) | (((h >> (4 * i)) & 0xF) << 4));
                continue;
            }
            std::memcpy(&blob[off + d_at], &h, 2);
            if (t == 12 || t == 13 || t == 7 || t == 10) {   // Q4_K / Q5_K / Q2_K dmin, Q5_1 m: the second half, finite too
                const uint16_t m = f32_to_f16_bits(0.0005f + 0.0001f * float((off / (size_t) bb) % 5));
                std::memcpy(&blob[off + d_at + 2], &m, 2);
            }
        }
    };
    scales(0, L.gu_row, (int) L.n_ff, L.gu_type);
    scales(L.up_off, L.gu_row, (int) L.n_ff, L.gu_type);
    scales(L.down_off, L.d_row, (int) L.n_embd, L.d_type);
}

// q8_1 activations, one row of n_embd/32 blocks per token: d @0, s @2, 32 int8 codes @4
void fill_xq(std::vector<uint8_t>& x, int tokens, int n, unsigned seed) {
    std::mt19937 rng(seed);
    const int blk = n / 32;
    x.assign((size_t) tokens * blk * 36, 0);
    for (int t = 0; t < tokens; ++t)
        for (int b = 0; b < blk; ++b) {
            uint8_t* p = &x[((size_t) t * blk + b) * 36];
            for (int i = 0; i < 32; ++i) p[4 + i] = (uint8_t) (int8_t) ((int) (rng() % 255u) - 127);
            const uint16_t hd = f32_to_f16_bits(0.01f + 0.001f * float(rng() % 9u));
            const uint16_t hs = f32_to_f16_bits(float((int) (rng() % 200u) - 100));
            std::memcpy(p + 0, &hd, 2);
            std::memcpy(p + 2, &hs, 2);
        }
}

void fill_nan(void* dev, size_t bytes) {
    std::vector<uint32_t> nan((bytes + 3) / 4, kNaNBits);
    memcpy_sync(dev, nan.data(), nan.size() * 4, kHostToDevice);
}

}  // namespace

// The host dots of ISTA-DASLab's IQ files' formats (transcribed from iq_kernels.cu) against an independent reference: the
// quant layer's dequant_row (ggml's dequantize_row_*) times the q8_1 values, per 32-value call.  The shaders are checked
// bitwise against the host dots below, so this ties them to the format.  IQ2_XXS / IQ2_XS truncate their integer sums
// (sumi * ls / 8, (..) / 4) as CUDA does: allowed 1.25 d d8 apart; IQ1_S / IQ1_M are exact up to rounding.
static int host_ref_check() {
    int fails = 0, checks = 0;
    std::mt19937 rng(7);
    for (int t : {16, 17, 19, 29}) {
        const int bb = iqhost::block_bytes(t);
        const int step = (t == 16 || t == 17) ? 2 : 1;
        double worst = 0.0;
        for (int it = 0; it < 400; ++it) {
            std::vector<uint8_t> w((size_t) bb), y(8 * 36);
            for (auto& b : w) b = (uint8_t) rng();
            const uint16_t dh = (uint16_t) (0x2C00 + rng() % 0x0800);   // 0.0625 .. 0.25
            if (t == 29) {
                for (int i = 0; i < 4; ++i) w[49 + 2 * i] = (uint8_t) ((w[49 + 2 * i] & 0x0F) | (((dh >> (4 * i)) & 0xF) << 4));
            } else {
                std::memcpy(w.data(), &dh, 2);
            }
            for (int j = 0; j < 8; ++j) {
                const uint16_t d8 = (uint16_t) (0x2000 + rng() % 0x0800);
                std::memcpy(&y[36 * j], &d8, 2);
                for (int i = 0; i < 32; ++i) y[36 * j + 4 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            }
            float wf[256];
            if (!strata::quant::dequant_row((strata::quant::Type) t, w.data(), wf, 256)) {
                std::printf("vk_grouped_test: dequant_row has no type %d\n", t);
                return 1;
            }
            const float dw = iqhost::f16_to_f32(dh);
            for (int j = 0; j < 8; ++j) {
                const float d8 = iqhost::f16_to_f32((uint16_t) (y[36 * j] | (y[36 * j + 1] << 8)));
                double ref = 0.0, mag = 0.0;
                for (int i = 0; i < 32; ++i) {
                    const double v = (double) wf[32 * j + i] * d8 * (int8_t) y[36 * j + 4 + i];
                    ref += v;
                    mag += std::fabs(v);
                }
                const float got = iqhost::dot(t, w.data(), y.data(), 0, step * j);
                const double tol = ((t == 16 || t == 17) ? 1.25 * dw * d8 : 0.0) + 1e-5 * mag + 1e-30;
                const double e = std::fabs((double) got - ref);
                worst = std::max(worst, e / (mag + 1e-30));
                ++checks;
                if (e > tol) {
                    if (fails < 8) std::printf("vk_grouped_test: host dot %d call %d: %.6g vs dequant %.6g (tol %.3g)\n", t, j, got, ref, tol);
                    ++fails;
                }
            }
        }
        std::printf("vk_grouped_test: host %-7s dot vs dequant_row: worst %.3g of the terms' sum\n",
                    t == 16 ? "IQ2_XXS" : t == 17 ? "IQ2_XS" : t == 19 ? "IQ1_S" : "IQ1_M", worst);
    }
    std::printf("vk_grouped_test: host reference %d checks, %d failures\n", checks, fails);
    return fails;
}

int main() {
    if (host_ref_check() != 0) return 1;
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_grouped_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_grouped_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    // ---- 0. the host policy: the pack's pairs yes, everything this backend has no dot for no ------------------
    for (const Pair& p : kPairs) {
        const bool ok = strata::kernels::native_expert_supported(p.gu, p.d, p.n_embd, p.n_ff);
        CHECK(ok);
        if (!ok) std::printf("FAIL native_expert_supported(%d, %d) is false\n", p.gu, p.d);
    }
    CHECK(!strata::kernels::native_expert_supported(40, 20, kNEmbd, kNff));    // NVFP4: no kernel here
    CHECK(!strata::kernels::native_expert_supported(144, 20, kNEmbd, kNff));   // APR trellis: no block struct
    CHECK(!strata::kernels::native_expert_supported(18, 6, kNEmbd, kNff));     // Q5_0 down: no dot here
    CHECK(!strata::kernels::native_expert_supported(18, 20, 2500, kNff));      // n_embd % 256
    CHECK(!strata::kernels::native_expert_supported(18, 20, kNEmbd, 600));     // n_ff % 32
    CHECK(!strata::kernels::native_expert_supported(12, 14, kNEmbd, kNff));    // a Q6_K down row of 640: not whole blocks

    int total_swiglu_blocks = 0, total_swiglu_exact = 0, total_ds_bad = 0, total_qs_bad = 0;

    for (const Pair& pair : kPairs) {
        const int ne = pair.n_embd, nf = pair.n_ff;
        strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(pair.gu, pair.d, ne, nf);
        FmtC fg{}, fd{};
        fmt_of(pair.gu, &fg);
        fmt_of(pair.d, &fd);

        // ---- host side: every group's blob, activations for every token --------------------------------------
        std::vector<uint8_t> blobs_host((size_t) kCapGroups * L.bytes);
        for (int g = 0; g < kCapGroups; ++g) {
            std::vector<uint8_t> one(L.bytes);
            fill_blob(one, L, 100u + (unsigned) g);
            std::memcpy(blobs_host.data() + (size_t) g * L.bytes, one.data(), L.bytes);
        }
        std::vector<uint8_t> xhost;
        fill_xq(xhost, kCapEntries, ne, 7);

        // ---- device side -------------------------------------------------------------------------------------
        void* dblobs = nullptr;
        CHECK_OK(malloc_device_raw(&dblobs, blobs_host.size()));
        CHECK_OK(memcpy_sync(dblobs, blobs_host.data(), blobs_host.size(), kHostToDevice));
        std::vector<uint64_t> grp_host(kCapGroups);
        // the shaders deref the table entries directly (the verify path fills addresses into the plan slot,
        // Verifier::fixup_plan_ptrs), so the table carries device addresses, not the port's tokens
        for (int g = 0; g < kCapGroups; ++g) {
            uint64_t ga = 0;
            CHECK(device_address((const uint8_t*) dblobs + (size_t) g * L.bytes, &ga));
            grp_host[(size_t) g] = ga;
        }
        void* dgrp = nullptr;
        void* dstart = nullptr;
        void* dng = nullptr;
        void* dtok = nullptr;
        void* ddst = nullptr;
        void* dx = nullptr;
        CHECK_OK(malloc_device_raw(&dgrp, grp_host.size() * 8));
        CHECK_OK(malloc_device_raw(&dstart, sizeof kGrpStart));
        CHECK_OK(malloc_device_raw(&dng, 4));
        CHECK_OK(malloc_device_raw(&dtok, sizeof kEntTok));
        CHECK_OK(malloc_device_raw(&ddst, sizeof kEntDst));
        CHECK_OK(malloc_device_raw(&dx, xhost.size()));
        CHECK_OK(memcpy_sync(dgrp, grp_host.data(), grp_host.size() * 8, kHostToDevice));
        CHECK_OK(memcpy_sync(dstart, kGrpStart, sizeof kGrpStart, kHostToDevice));
        const int32_t ng3 = kCapGroups;
        CHECK_OK(memcpy_sync(dng, &ng3, 4, kHostToDevice));
        CHECK_OK(memcpy_sync(dtok, kEntTok, sizeof kEntTok, kHostToDevice));
        CHECK_OK(memcpy_sync(ddst, kEntDst, sizeof kEntDst, kHostToDevice));
        CHECK_OK(memcpy_sync(dx, xhost.data(), xhost.size(), kHostToDevice));
        const size_t f1 = (size_t) kCapEntries * nf * sizeof(float), fa = (f1 + 255) & ~(size_t) 255;
        void* dscratch = nullptr;
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dscratch, strata::kernels::native_expert_scratch_bytes(kCapEntries, nf)));
        CHECK_OK(malloc_device_raw(&dout, (size_t) kCapEntries * ne * sizeof(float)));
        fill_nan(dscratch, 3 * fa + (size_t) kCapEntries * (nf / 32) * 36);
        fill_nan(dout, (size_t) kCapEntries * ne * sizeof(float));

        auto run = [&](int grid_groups) {
            strata::kernels::native_expert_grouped(
                L, (const unsigned long long*) dgrp, (const int32_t*) dstart, (const int32_t*) dng,
                (const int32_t*) ddst, (const int32_t*) dtok, kCapGroups, kCapEntries, dx, dscratch, (float*) dout,
                nullptr, grid_groups);
            return stream_synchronize(nullptr);
        };

        std::vector<float> gate((size_t) kCapEntries * nf), up((size_t) kCapEntries * nf);
        std::vector<float> out((size_t) kCapEntries * ne);
        std::vector<uint8_t> hq((size_t) kCapEntries * (nf / 32) * 36);
        auto read_back = [&] {
            CHECK_OK(memcpy_sync(gate.data(), (uint8_t*) dscratch + 0 * fa, f1, kDeviceToHost));
            CHECK_OK(memcpy_sync(up.data(), (uint8_t*) dscratch + 1 * fa, f1, kDeviceToHost));
            CHECK_OK(memcpy_sync(hq.data(), (uint8_t*) dscratch + 3 * fa, hq.size(), kDeviceToHost));
            CHECK_OK(memcpy_sync(out.data(), dout, out.size() * 4, kDeviceToHost));
        };

        CHECK_OK(run(0));
        read_back();

        // ---- 1. gate/up rows: bitwise vs the host row_dot ------------------------------------------------
        int gu_bad = 0, untouched_bad = 0;
        for (int e = 0; e < kCapEntries; ++e) {
            const uint8_t* blob = blobs_host.data() + (size_t) group_of(e) * L.bytes;
            const uint8_t* xr = xhost.data() + (size_t) kEntTok[e] * (ne / 32) * 36;
            for (int r = 0; r < nf; ++r) {
                // an unused entry has no group: its blob pointer is before the buffer, never read
                const float wg = group_of(e) < 0 ? 0.0f : row_dot(pair.gu, blob + (size_t) r * L.gu_row, xr, ne / fg.qk);
                const float wu = group_of(e) < 0 ? 0.0f : row_dot(pair.gu, blob + L.up_off + (size_t) r * L.gu_row, xr, ne / fg.qk);
                if (group_of(e) < 0) {   // unused entry: untouched
                    if (!is_nan_bits(gate[(size_t) e * nf + r]) || !is_nan_bits(up[(size_t) e * nf + r])) {
                        if (untouched_bad++ == 0) std::printf("FAIL %s: unused entry %d row %d was written\n", pair.name, e, r);
                    }
                    continue;
                }
                if (!same_bits(wg, gate[(size_t) e * nf + r]) || !same_bits(wu, up[(size_t) e * nf + r])) {
                    if (gu_bad++ == 0)
                        std::printf("FAIL %s: entry %d row %d gate %g/%g up %g/%g\n", pair.name, e, r, gate[(size_t) e * nf + r], wg, up[(size_t) e * nf + r], wu);
                }
            }
        }
        CHECK(gu_bad == 0);
        if (gu_bad) ++g_fail;

        // ---- 2. SwiGLU + q8_1 from the DEVICE's gate/up: how exact is the exp? ------------------------------
        std::vector<uint8_t> hq_cpu(hq.size(), 0);
        int blocks = 0, exact = 0, ds_bad = 0, qs_bad = 0, code_bad = 0, code_bad_1ulp = 0, code_bad_more = 0;
        int d_bad_n = 0, s_bad_n = 0, shown = 0, d_ulp_max = 0, s_ulp_max = 0, d_over1 = 0, s_over1 = 0, s_clamped = 0;
        for (int e = 0; e < kCapEntries; ++e)
            for (int b = 0; b < nf / 32; ++b) {
                float h[32];
                for (int i = 0; i < 32; ++i)
                    h[i] = swiglu(gate[(size_t) e * nf + b * 32 + i], up[(size_t) e * nf + b * 32 + i]);
                uint8_t* cpu = &hq_cpu[((size_t) e * (nf / 32) + b) * 36];
                q8_1_store_block(h, cpu);
                const uint8_t* dev = &hq[((size_t) e * (nf / 32) + b) * 36];
                if (group_of(e) < 0) {   // untouched
                    if (!nan_word(dev))
                        if (untouched_bad++ == 0) std::printf("FAIL %s: unused entry %d hq block was written\n", pair.name, e);
                    continue;
                }
                ++blocks;
                const bool ds_same = std::memcmp(dev, cpu, 4) == 0;
                const bool qs_same = std::memcmp(dev + 4, cpu + 4, 32) == 0;
                const int du = f16_ulp(h16_of(dev), h16_of(cpu));           // the block scale (fp16)
                const int su = f16_ulp(h16_of(dev + 2), h16_of(cpu + 2));   // the block sum (fp16)
                d_bad_n += du != 0;
                s_bad_n += su != 0;
                d_ulp_max = std::max(d_ulp_max, du);
                // q8_1_finite clamps the sum at the largest half value: a 1-ulp h difference decides the clamp,
                // which the fp16 ulp measure reads as a jump across the whole exponent range.  Count those apart.
                const bool clamped = h16_of(dev + 2) == 0x7BFFu || h16_of(dev + 2) == 0xFBFFu ||
                                     h16_of(cpu + 2) == 0x7BFFu || h16_of(cpu + 2) == 0xFBFFu;
                if (su > 1 && clamped) {
                    ++s_clamped;
                    if (shown < 6) {
                        float hmax = 0.0f;
                        bool finite = true;
                        for (int i = 0; i < 32; ++i) {
                            hmax = std::max(hmax, std::fabs(h[i]));
                            finite = finite && std::isfinite(h[i]);
                        }
                        std::printf("  %s e %d block %d: ds dev %02x%02x%02x%02x cpu %02x%02x%02x%02x, h max %.6g %s\n",
                                    pair.name, e, b, dev[3], dev[2], dev[1], dev[0], cpu[3], cpu[2], cpu[1], cpu[0],
                                    hmax, finite ? "finite" : "NOT FINITE");
                    }
                } else {
                    s_ulp_max = std::max(s_ulp_max, su);
                    s_over1 += su > 1;
                }
                d_over1 += du > 1;
                ds_bad += ds_same ? 0 : 1;
                qs_bad += qs_same ? 0 : 1;
                exact += (ds_same && qs_same) ? 1 : 0;
                for (int i = 0; i < 32; ++i) {
                    if (dev[4 + i] == cpu[4 + i]) continue;
                    ++code_bad;
                    // a code that moved by at most one step is a rounding boundary; anything else is a value
                    const int dd = std::abs(int(dev[4 + i]) - int(cpu[4 + i]));
                    ++(dd <= 1 ? code_bad_1ulp : code_bad_more);
                    if (shown++ < 6)
                        std::printf("  %s e %d block %d lane %d: h %.9g (up %.9g gate %.9g) code %d/%d\n", pair.name, e,
                                    b, i, h[i], up[(size_t) e * nf + b * 32 + i], gate[(size_t) e * nf + b * 32 + i],
                                    (int) (int8_t) dev[4 + i], (int) (int8_t) cpu[4 + i]);
                }
            }
        total_swiglu_blocks += blocks;
        total_swiglu_exact += exact;
        total_ds_bad += ds_bad;
        total_qs_bad += qs_bad;
        // the ds pair can differ by an ulp; the codes are the values the down product consumes, so they must match
        CHECK(qs_bad == 0);
        if (qs_bad) ++g_fail;

        // ---- 3. down rows from the DEVICE's q8_1 image: bitwise vs the host row_dot -------------------------
        int d_bad = 0;
        for (int e = 0; e < kCapEntries; ++e) {
            const uint8_t* blob = blobs_host.data() + (size_t) group_of(e) * L.bytes;
            const uint8_t* hr = hq.data() + (size_t) e * (nf / 32) * 36;
            for (int r = 0; r < ne; ++r) {
                const int dst_row = kEntDst[e];
                if (group_of(e) < 0) continue;   // before the read: an unused entry's blob is before the buffer
                const float w = row_dot(pair.d, blob + L.down_off + (size_t) r * L.d_row, hr, nf / fd.qk);
                if (!same_bits(w, out[(size_t) dst_row * ne + r])) {
                    if (d_bad++ == 0)
                        std::printf("FAIL %s: entry %d row %d down %g/%g\n", pair.name, e, r, out[(size_t) dst_row * ne + r], w);
                }
            }
        }
        for (int dst_row = 0; dst_row < kCapEntries; ++dst_row) {
            bool used = false;
            for (int e = 0; e < kCapEntries; ++e) used = used || (group_of(e) >= 0 && kEntDst[e] == dst_row);
            if (used) continue;
            for (int r = 0; r < ne; ++r)
                if (!is_nan_bits(out[(size_t) dst_row * ne + r]))
                    if (untouched_bad++ == 0) std::printf("FAIL %s: unused destination %d was written\n", pair.name, dst_row);
        }
        if (d_bad) {   // how far: rows and the largest distance in f32 ulps
            int rows = 0;
            long worst = 0;
            for (int e = 0; e < kCapEntries; ++e) {
                if (group_of(e) < 0) continue;
                const uint8_t* blob = blobs_host.data() + (size_t) group_of(e) * L.bytes;
                const uint8_t* hr = hq.data() + (size_t) e * (nf / 32) * 36;
                for (int r = 0; r < ne; ++r) {
                    const float w = row_dot(pair.d, blob + L.down_off + (size_t) r * L.d_row, hr, nf / fd.qk);
                    const float v = out[(size_t) kEntDst[e] * ne + r];
                    int32_t a, b;
                    std::memcpy(&a, &w, 4);
                    std::memcpy(&b, &v, 4);
                    if (a != b) { ++rows; worst = std::max<long>(worst, std::labs((long) a - (long) b)); }
                }
            }
            std::printf("     %s down: %d of %d rows differ, at most %ld ulp\n", pair.name, rows,
                        ne * (kCapEntries - 2), worst);
        }
        CHECK(d_bad == 0);
        CHECK(untouched_bad == 0);
        if (d_bad || untouched_bad) ++g_fail;

        std::printf("vk_grouped_test: %-16s gu %s, swiglu %d/%d blocks exact (fp16 d %d blocks, %d ulp; s %d blocks, "
                    "%d ulp, %d at the clamp), codes %d in %d blocks: %d by one step, %d more, down %s\n",
                    pair.name, gu_bad ? "MISMATCH" : "bit-exact", exact, blocks, d_bad_n, d_ulp_max, s_bad_n, s_ulp_max,
                    s_clamped, code_bad, qs_bad, code_bad_1ulp, code_bad_more, d_bad ? "MISMATCH" : "bit-exact");
        // The gate: the int8 codes above (what the down rows consume) and nothing worse than one fp16 ulp in the
        // two scale words, which is the transcendental's own precision - not something this side can force.
        CHECK(d_over1 == 0 && s_over1 == 0);
        if (d_over1 || s_over1) ++g_fail;

        // ---- 4. the same call with grid_groups 1 (the y-stride loop): bitwise the same output ----------------
        std::vector<float> gate0 = gate, up0 = up, out0 = out;
        std::vector<uint8_t> hq0 = hq;
        fill_nan(dscratch, 3 * fa + (size_t) kCapEntries * (nf / 32) * 36);
        fill_nan(dout, (size_t) kCapEntries * ne * sizeof(float));
        CHECK_OK(run(1));
        read_back();
        CHECK(std::memcmp(gate0.data(), gate.data(), f1) == 0);
        CHECK(std::memcmp(up0.data(), up.data(), f1) == 0);
        CHECK(std::memcmp(hq0.data(), hq.data(), hq.size()) == 0);
        CHECK(std::memcmp(out0.data(), out.data(), out.size() * 4) == 0);
        if (std::memcmp(out0.data(), out.data(), out.size() * 4) != 0) ++g_fail;

        // ---- 5. an empty call (*n_groups 0): nothing written, no crash ---------------------------------------
        const int32_t ng0 = 0;
        CHECK_OK(memcpy_sync(dng, &ng0, 4, kHostToDevice));
        fill_nan(dscratch, 3 * fa + (size_t) kCapEntries * (nf / 32) * 36);
        fill_nan(dout, (size_t) kCapEntries * ne * sizeof(float));
        CHECK_OK(run(0));
        read_back();
        bool any = false;
        for (float v : gate) any = any || !is_nan_bits(v);
        for (float v : up) any = any || !is_nan_bits(v);
        for (float v : out) any = any || !is_nan_bits(v);
        CHECK(!any);
        if (any) ++g_fail;

        free_device(dblobs);
        free_device(dgrp);
        free_device(dstart);
        free_device(dng);
        free_device(dtok);
        free_device(ddst);
        free_device(dx);
        free_device(dscratch);
        free_device(dout);
    }

    std::printf("vk_grouped_test: swiglu totals: %d/%d blocks bit-exact (codes %d)\n", total_swiglu_exact,
                total_swiglu_blocks, total_qs_bad);
    std::printf("vk_grouped_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
