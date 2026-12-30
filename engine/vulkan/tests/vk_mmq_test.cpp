// vk-mmq: the prompt's int8 expert tiles (iq_mmq.comp, through native_expert_i8) against the grouped kernels
// (native_expert_grouped) on the same groups.  The two sum in different orders (an int8 tile's per-block scale
// products against the grouped kernels' per-call ones and their xor tree), and the SwiGLU's q8_1 rounding of H
// can follow either side by one step, so the gate is a bound, not bits: every output within 5e-3 of the largest
// reference output's magnitude, the median within 1e-5 (a wrong decode or scale moves the median, not just the tail).
// The bound is wider than the formats with one plain scale need (~2e-4): the grouped kernels' IQ3_XXS and IQ2_S
// dots truncate their scale tails in integers ((ls * sumi + sumi / 2) / 2, ... / 4, as CUDA's do), the tiles scale
// in float, and on random data that alone reaches ~2e-3.
//
// Random blobs (bytes & 0x3F: finite FP16 scales), random q8_1 activations, groups of 1 .. 200 entries with
// scattered tokens and output rows.
//
// Where the device has int8 cooperative matrices, native_expert_i8 takes iq_mmq_cm.comp (the same tiles on the matrix
// cores): each case then runs both modules (STRATA_VK_MMQ_CM=0 for iq_mmq) under the same bound against the grouped
// kernels, and iq_mmq_cm against iq_mmq directly - the same integer dots and scales in another float order, so their
// median difference stays at float rounding (<= 1e-6 of max |out|).  A device without them runs iq_mmq only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/coopmat.hpp"
#include "strata/kernels/iq_kernels.hpp"

using namespace strata::gpu;

namespace {
int g_fail = 0, g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

// does native_expert_i8 take iq_mmq_cm here (the device has the matrices, the map, and the pipeline builds)?
bool cm_here() {
    if (!vulkan::device_has_coopmat(true, false) || !strata::kernels::coopmat_layout().ok ||
        strata::kernels::coopmat_layout().elems != 8)
        return false;
    for (int i = 0; i < vulkan::shader_count(); ++i)
        if (std::strcmp(vulkan::shader_info(i).name, "iq_mmq_cm") == 0) {
            std::string err;
            return vulkan::pipeline_module(i, err) != nullptr;
        }
    return false;
}

struct Err { double worst, median; bool finite; };
Err compare(const std::vector<float>& a, const std::vector<float>& b, double mag) {
    std::vector<double> err(a.size());
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) finite = false;
        err[i] = std::fabs(double(a[i]) - double(b[i])) / (mag > 0 ? mag : 1.0);
    }
    std::sort(err.begin(), err.end());
    return {err.back(), err[err.size() / 2], finite};
}

void run_case(int gu_t, int d_t, int n_embd, int n_ff, const std::vector<int>& counts) {
    const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(gu_t, d_t, n_embd, n_ff);
    std::mt19937 rng(uint32_t(gu_t * 131 + d_t));
    const int ng = int(counts.size());
    int ne = 0;
    std::vector<int32_t> start(1, 0);
    for (int c : counts) start.push_back(ne += c);
    const int tokens = 96;
    std::vector<unsigned char> hb((size_t) ng * L.bytes);
    for (auto& b : hb) b = (unsigned char) (rng() & 0x3F);
    std::vector<unsigned char> hx((size_t) tokens * (n_embd / 32) * 36);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (unsigned char) ((i % 36) < 4 ? 0x10 : rng());
    std::vector<int32_t> tok(ne), dst(ne);
    for (int e = 0; e < ne; ++e) tok[e] = int32_t(rng() % tokens);
    for (int e = 0; e < ne; ++e) dst[e] = e;
    std::shuffle(dst.begin(), dst.end(), rng);

    void *blobs = nullptr, *dgrp = nullptr, *dstart = nullptr, *dng = nullptr, *dtok = nullptr, *ddst = nullptr;
    void *dx = nullptr, *scr = nullptr, *out_a = nullptr, *out_b = nullptr, *out_c = nullptr, *out_d = nullptr;
    malloc_device_raw(&blobs, hb.size());
    memcpy_sync(blobs, hb.data(), hb.size(), kHostToDevice);
    std::vector<uint64_t> grp(ng);
    for (int g = 0; g < ng; ++g) vulkan::device_address((const uint8_t*) blobs + (size_t) g * L.bytes, &grp[g]);
    malloc_device_raw(&dgrp, grp.size() * 8);
    memcpy_sync(dgrp, grp.data(), grp.size() * 8, kHostToDevice);
    malloc_device_raw(&dstart, start.size() * 4);
    memcpy_sync(dstart, start.data(), start.size() * 4, kHostToDevice);
    malloc_device_raw(&dng, 4);
    memcpy_sync(dng, &ng, 4, kHostToDevice);
    malloc_device_raw(&dtok, tok.size() * 4);
    memcpy_sync(dtok, tok.data(), tok.size() * 4, kHostToDevice);
    malloc_device_raw(&ddst, dst.size() * 4);
    memcpy_sync(ddst, dst.data(), dst.size() * 4, kHostToDevice);
    malloc_device_raw(&dx, hx.size());
    memcpy_sync(dx, hx.data(), hx.size(), kHostToDevice);
    malloc_device_raw(&scr, strata::kernels::native_expert_scratch_bytes(ne, n_ff));
    const size_t ob = (size_t) ne * n_embd * 4;
    malloc_device_raw(&out_a, ob);
    malloc_device_raw(&out_b, ob);
    malloc_device_raw(&out_c, ob);
    malloc_device_raw(&out_d, ob);
    memset_device(out_d, 0, ob);
    memset_device(out_a, 0, ob);
    memset_device(out_b, 0, ob);
    memset_device(out_c, 0, ob);
    Stream s = nullptr;
    stream_create(&s, 0);
    const bool cm = cm_here();
    // iq_mmq_h11 (FLOAT16 gate/up for IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS / Q4_K / Q5_K) where the device has float16 matrices:
    // checked on its own (its down mode: IQ4_NL / Q2_0 / Q4_K / Q5_K / Q6_K with n_embd a multiple of 128; a case with
    // neither part runs it not at all)
    auto h11_fmt = [](int t) {   // experts.cpp's h11_fmt
        return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 ||
               (t >= 10 && t <= 14);
    };
    const bool h11_gu = h11_fmt(gu_t) && gu_t != 20 && gu_t != 42 && gu_t != 14;
    const bool h11_dn = h11_fmt(d_t) && n_embd % 128 == 0;
    const bool h11 = cm && (h11_gu || h11_dn) && vulkan::device_has_coopmat(false, true);
    setenv("STRATA_VK_MMQ_H11", "0", 1);
    setenv("STRATA_VK_MMQ_CM", "0", 1);   // iq_mmq
    strata::kernels::native_expert_i8(L, (const unsigned long long*) dgrp, (const int32_t*) dstart, (const int32_t*) dng,
                                      (const int32_t*) ddst, (const int32_t*) dtok, ng, ne, dx, nullptr, (float*) out_a, s);
    unsetenv("STRATA_VK_MMQ_CM");         // iq_mmq_cm where the device has it
    if (cm)
        strata::kernels::native_expert_i8(L, (const unsigned long long*) dgrp, (const int32_t*) dstart, (const int32_t*) dng,
                                          (const int32_t*) ddst, (const int32_t*) dtok, ng, ne, dx, nullptr, (float*) out_c, s);
    setenv("STRATA_VK_MMQ_H11", "1", 1);
    if (h11)
        strata::kernels::native_expert_i8(L, (const unsigned long long*) dgrp, (const int32_t*) dstart, (const int32_t*) dng,
                                          (const int32_t*) ddst, (const int32_t*) dtok, ng, ne, dx, nullptr, (float*) out_d, s);
    unsetenv("STRATA_VK_MMQ_H11");
    strata::kernels::native_expert_grouped(L, (const unsigned long long*) dgrp, (const int32_t*) dstart,
                                           (const int32_t*) dng, (const int32_t*) ddst, (const int32_t*) dtok, ng, ne,
                                           dx, scr, (float*) out_b, s, 0);
    CHECK(stream_synchronize(s) == kSuccess);
    std::vector<float> a((size_t) ne * n_embd), b(a.size()), c(a.size());
    memcpy_sync(a.data(), out_a, ob, kDeviceToHost);
    memcpy_sync(b.data(), out_b, ob, kDeviceToHost);
    if (cm) memcpy_sync(c.data(), out_c, ob, kDeviceToHost);
    if (const char* hv = std::getenv("VK_MMQ_HASH"); hv != nullptr && hv[0] == '1') {   // iq_mmq's bits (two runs compare two tiles)
        uint64_t h = 1469598103934665603ull;
        for (float f : a) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            for (int k = 0; k < 4; ++k) h = (h ^ ((u >> (8 * k)) & 0xFFu)) * 1099511628211ull;
        }
        std::printf("vk_mmq_test: bits gu %d down %d %016llx\n", gu_t, d_t, (unsigned long long) h);
    }
    double mag = 0.0;
    for (float v : b) mag = std::max(mag, double(std::fabs(v)));
    const Err ea = compare(a, b, mag);
    std::printf("vk_mmq_test: gu %d down %d n_embd %d n_ff %d, %d groups %d entries: iq_mmq worst %.2e median %.2e of max |out| %.3g\n",
                gu_t, d_t, n_embd, n_ff, ng, ne, ea.worst, ea.median, mag);
    CHECK(ea.finite);
    CHECK(mag > 0);
    CHECK(ea.worst <= 5e-3);
    CHECK(ea.median <= 1e-5);
    if (cm) {
        const Err ec = compare(c, b, mag), ed = compare(c, a, mag);
        std::printf("vk_mmq_test:   iq_mmq_cm worst %.2e median %.2e; against iq_mmq worst %.2e median %.2e\n", ec.worst,
                    ec.median, ed.worst, ed.median);
        CHECK(ec.finite);
        CHECK(ec.worst <= 5e-3);
        CHECK(ec.median <= 1e-5);
        CHECK(ed.median <= 1e-6);
    }
    if (h11) {   // the weights and activations rounded to FLOAT16 once each (HIP's gfx11 kernel rounds the same way)
        std::vector<float> d(a.size());
        memcpy_sync(d.data(), out_d, ob, kDeviceToHost);
        const Err eh = compare(d, b, mag);
        std::printf("vk_mmq_test:   iq_mmq_h11 (%s) worst %.2e median %.2e\n",
                    h11_gu ? (h11_dn ? "gate/up + down" : "gate/up") : "down",
                    eh.worst, eh.median);
        CHECK(eh.finite);
        CHECK(eh.worst <= 2e-2);
        CHECK(eh.median <= 2e-4);
    }
    stream_destroy(s);
    for (void* p : {blobs, dgrp, dstart, dng, dtok, ddst, dx, scr, out_a, out_b, out_c, out_d}) free_device(p);
}
}  // namespace

int main() {
    int n = 0;
    if (device_count(&n) != kSuccess || n < 1) {
        std::printf("vk_mmq_test: no Vulkan device - skipped\n");
        return 77;
    }
    // iq_mmq_cm's tiles are 64 entries (16-entry sub-tiles inside): 65, 127, 129 and 200 cross them
    const std::vector<int> counts = {1, 7, 33, 64, 3, 40, 70, 0, 12, 31, 32, 9, 16, 2, 5, 48, 65, 127, 129, 200};
    std::printf("vk_mmq_test: iq_mmq_cm %s\n", cm_here() ? "runs here (both modules checked)" : "not on this device (iq_mmq only)");
    run_case(21, 20, 2560, 640, counts);    // the IQ3_S pack: IQ3_S gate/up, IQ4_NL down
    run_case(23, 20, 2560, 640, counts);    // IQ4_XS gate/up
    run_case(20, 23, 1024, 512, counts);    // IQ4_NL gate/up, IQ4_XS down (n_ff a whole number of 256 blocks)
    run_case(22, 42, 2560, 640, counts);    // the flagship pack's other layers: IQ2_S / IQ3_XXS gate/up, Q2_0 down
    run_case(18, 20, 2560, 640, counts);
    run_case(18, 42, 2560, 640, counts);
    run_case(12, 7, 2560, 640, counts);     // Unsloth UD-Q4_K_XL: Q4_K gate/up with Q5_1 or Q8_0 down, one layer Q5_K
    run_case(12, 8, 2560, 640, counts);
    run_case(13, 8, 2560, 640, counts);
    run_case(12, 13, 2048, 512, counts);    // Qwen4-35B-A3B UD-Q4_K_XL: Q4_K gate/up with Q5_K or Q6_K down, Q5_K with Q6_K
    run_case(12, 14, 2048, 512, counts);
    run_case(13, 14, 2048, 512, counts);
    run_case(23, 12, 2048, 512, counts);    // UD-IQ4_XS: IQ4_XS gate/up, Q4_K down
    run_case(10, 11, 2048, 512, counts);    // ISTA-DASLab's K-quant GGUFs: Q2_K / Q3_K
    run_case(11, 10, 2048, 512, counts);
    run_case(23, 11, 2048, 512, counts);
    run_case(11, 12, 2048, 512, counts);
    run_case(10, 42, 2048, 512, counts);
    run_case(11, 23, 2048, 512, counts);    // GSQ-RCO-Q3_K_XL: IQ4_XS down in 25 of its 40 layers
    run_case(23, 23, 2048, 512, counts);
    run_case(16, 21, 2048, 512, counts);    // GSQ-RCO's IQ files: IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M, IQ3_S / IQ3_XXS / IQ2_S down
    run_case(17, 17, 2048, 512, counts);
    run_case(19, 16, 2048, 512, counts);
    run_case(29, 22, 2048, 512, counts);
    run_case(21, 18, 2048, 512, counts);
    run_case(22, 19, 2048, 512, counts);
    run_case(29, 29, 2048, 512, counts);
    std::printf("vk_mmq_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
