// vk-coopmat: the device's cooperative matrices (cm_probe.comp through strata/kernels/coopmat.hpp) - the accumulator's
// element map is a permutation of the 16x16 cells with 8 elements a lane, and one int8 and one float16 16x16x16
// product equal the CPU's (int8 exactly; float16 within 1e-5 relative, see below).  77 = skipped: the device
// lists no 16x16x16 subgroup matrices (RDNA2 may list emulated ones: then the test runs there too).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/coopmat.hpp"

using namespace strata::gpu;

namespace {
int g_fail = 0, g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

uint16_t half_of_int(int v) {   // a small integer as IEEE half
    if (v == 0) return 0;
    const uint16_t sign = v < 0 ? 0x8000 : 0;
    unsigned m = unsigned(v < 0 ? -v : v);
    int e = 0;
    while ((m >> e) > 1) ++e;
    const unsigned frac = (m << (10 - e)) & 0x3FF;
    return uint16_t(sign | ((e + 15) << 10) | frac);
}
}  // namespace

int main() {
    int n_dev = 0;
    if (device_count(&n_dev) != kSuccess || n_dev < 1) { std::printf("SKIP: no Vulkan device\n"); return 77; }
    const bool s8 = vulkan::device_has_coopmat(true, false), f16 = vulkan::device_has_coopmat(false, true);
    if (!s8 && !f16) { std::printf("SKIP: no 16x16x16 subgroup cooperative matrices on this device\n"); return 77; }
    std::printf("cooperative matrices: int8 %d, float16 %d\n", int(s8), int(f16));

    const strata::kernels::CoopmatLayout& L = strata::kernels::coopmat_layout();
    CHECK(L.ok);
    CHECK(L.elems == 8);
    CHECK(L.dev != nullptr);
    if (L.ok) {
        bool g11 = true, g12 = true;   // the two orders known from RDNA3 / RDNA4 (information only)
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < 8; ++i) {
                const uint32_t rc = L.rc[l * 8 + i], r = rc >> 4, c = rc & 15;
                if (c != uint32_t(l % 16)) g11 = g12 = false;
                if (r != uint32_t(2 * i + l / 16)) g11 = false;
                if (r != uint32_t(8 * (l / 16) + i)) g12 = false;
            }
        std::printf("accumulator order: %s\n", g11 ? "row 2i + lane/16 (the RDNA3 order)" : g12 ? "row 8(lane/16) + i (the RDNA4 order)"
                                                                                           : "neither known order (the map is used as measured)");
    }

    if (f16) std::printf("float16 operand orders: A %d, B %d (8 = RDNA4's, 16 = RDNA3's, 0 = other)\n",
                         strata::kernels::coopmat_a_layout(), strata::kernels::coopmat_b_layout());

    std::mt19937 rng(7);
    if (s8) {
        int8_t a[256], b[256];
        for (int i = 0; i < 256; ++i) { a[i] = int8_t(int(rng() % 256) - 128); b[i] = int8_t(int(rng() % 256) - 128); }
        int32_t c[256] = {}, want[256] = {};
        for (int r = 0; r < 16; ++r)
            for (int n = 0; n < 16; ++n)
                for (int k = 0; k < 16; ++k) want[r * 16 + n] += int(a[r * 16 + k]) * int(b[k * 16 + n]);
        CHECK(strata::kernels::coopmat_product_s8(a, b, c));
        int bad = 0;
        for (int i = 0; i < 256; ++i) bad += c[i] != want[i];
        CHECK(bad == 0);
        std::printf("int8 product: %d of 256 differ\n", bad);
    }
    if (f16) {
        uint16_t a[256], b[256];
        int ai[256], bi[256];
        for (int i = 0; i < 256; ++i) {
            ai[i] = int(rng() % 17) - 8; bi[i] = int(rng() % 17) - 8;
            a[i] = half_of_int(ai[i]); b[i] = half_of_int(bi[i]);
        }
        float c[256] = {};
        float want[256] = {};
        for (int r = 0; r < 16; ++r)
            for (int n = 0; n < 16; ++n) {
                int s = 0;
                for (int k = 0; k < 16; ++k) s += ai[r * 16 + k] * bi[k * 16 + n];
                want[r * 16 + n] = float(s);
            }
        CHECK(strata::kernels::coopmat_product_f16(a, b, c));
        // RDNA4 gives the exact sums; the RX 7900 XTX (gfx1100, Mesa 26.2.8) is a few ULPs off on some of them (-40 as
        // -40.0000114; 1.9e-6 of a sum at most), so the gate is relative: 1e-5 of each sum's magnitude plus one.
        int bad = 0;
        double worst = 0.0;
        for (int i = 0; i < 256; ++i) {
            const double e = std::fabs(double(c[i]) - double(want[i])) / (std::fabs(double(want[i])) + 1.0);
            worst = e > worst ? e : worst;
            bad += e > 1e-5;
        }
        CHECK(bad == 0);
        std::printf("float16 product: %d of 256 beyond 1e-5 (largest relative error %.2g)\n", bad, worst);
    }
    std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
