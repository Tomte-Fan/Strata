// vk-fused: the prompt path's fused experts (fused_native.cpp: fused::group, experts_native over iq_mmq_h11's tiled
// modes) against the host-grouped walk's kernels (native_expert_i8 on iq_mmq_h11's group modes) on the same routing.
//
// Both compute each routed row with the same FLOAT16 products and the same q8_1 rounding of H, so every row's output
// must be the same bits: the fused path's row slot[i] against the walk's row i.  Random blobs (bytes & 0x3F: finite
// FP16 scales; 16 distinct blobs shared by the 512 experts), random activations, routing skewed toward a few experts
// (k = 8 distinct experts a token), at 1,000 to 16,000 tokens - the prompt sizes where the 16K chunk first showed a
// difference.  Needs FLOAT16 cooperative matrices (RX 7000 / 9000); elsewhere it skips (77).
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
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

using namespace strata::gpu;
namespace fused = strata::prefill::fused;

namespace {
int g_fail = 0, g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

void* dev(size_t bytes) {
    void* p = nullptr;
    if (malloc_device_raw(&p, std::max<size_t>(bytes, 256)) != kSuccess) {
        std::printf("vk_fused_test: no device memory for %zu bytes\n", bytes);
        std::exit(1);
    }
    return p;
}

void run_case(int gu_t, int d_t, int tokens, int n_embd = 2560, int n_ff = 640) {
    const int NE = 512, K = 8, NB = 16;
    const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(gu_t, d_t, n_embd, n_ff);
    std::mt19937 rng(uint32_t(gu_t * 131 + d_t * 7 + tokens));
    const int64_t n = (int64_t) tokens * K;

    // the routing: k distinct experts a token, a quarter of the picks among 16 hot experts
    std::vector<int32_t> ids((size_t) n);
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < K; ++j) {
            int32_t e;
            bool dup;
            do {
                e = (rng() % 4 == 0) ? int32_t(rng() % 16) : int32_t(rng() % NE);
                dup = false;
                for (int q = 0; q < j; ++q) dup = dup || ids[(size_t) t * K + q] == e;
            } while (dup);
            ids[(size_t) t * K + j] = e;
        }
    }
    std::vector<unsigned char> hb((size_t) NB * L.bytes);
    for (auto& b : hb) b = (unsigned char) (rng() & 0x3F);
    std::vector<float> hx((size_t) tokens * n_embd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : hx) v = nd(rng);

    void* blobs = dev(hb.size());
    memcpy_sync(blobs, hb.data(), hb.size(), kHostToDevice);
    std::vector<const uint8_t*> blob_of(NE);
    for (int e = 0; e < NE; ++e) blob_of[e] = (const uint8_t*) blobs + (size_t) (e % NB) * L.bytes;
    void* dx = dev(hx.size() * 4);
    memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
    void* dids = dev((size_t) n * 4);
    memcpy_sync(dids, ids.data(), (size_t) n * 4, kHostToDevice);
    void* xa = dev(fused::act_bytes(tokens, n_embd));
    Stream s = nullptr;
    stream_create(&s, 0);
    fused::quantize_act_native((const float*) dx, tokens, n_embd, xa, s);

    // the fused path
    void* scratch = dev(fused::group_bytes(n, NE));
    void* slot = dev((size_t) n * 4);
    void* src = dev((size_t) n * 4);
    void* ha = dev(fused::act_bytes(n, n_ff));
    void* dm = dev((size_t) n * n_embd * 4);
    fused::group((const int32_t*) dids, n, K, NE, scratch, (int32_t*) slot, (int32_t*) src, s);
    const fused::NativeGeom g{gu_t, d_t, L.gu_row, L.d_row, L.up_off, L.down_off};
    for (int e0 = 0; e0 < NE; e0 += fused::kMaxBatch) {
        fused::Batch b;
        b.e0 = e0;
        b.e1 = std::min(NE, e0 + fused::kMaxBatch);
        for (int e = b.e0; e < b.e1; ++e) b.blob[e - b.e0] = blob_of[e];
        fused::experts_native(b, g, NE, n, scratch, xa, (const int32_t*) src, ha, (float*) dm, s);
    }

    // the host-grouped walk's kernels: one group an expert (its pairs in order), entry -> token and output row = pair
    std::vector<int32_t> start(1, 0), tok, dst;
    std::vector<uint64_t> grp;
    int ng = 0;
    for (int e = 0; e < NE; ++e) {
        int c = 0;
        for (int64_t i = 0; i < n; ++i)
            if (ids[(size_t) i] == e) {
                tok.push_back(int32_t(i / K));
                dst.push_back(int32_t(i));
                ++c;
            }
        if (c == 0) continue;
        uint64_t a = 0;
        vulkan::device_address(blob_of[e], &a);
        grp.push_back(a);
        start.push_back(start.back() + c);
        ++ng;
    }
    void* dgrp = dev(grp.size() * 8);
    memcpy_sync(dgrp, grp.data(), grp.size() * 8, kHostToDevice);
    void* dstart = dev(start.size() * 4);
    memcpy_sync(dstart, start.data(), start.size() * 4, kHostToDevice);
    void* dng = dev(4);
    memcpy_sync(dng, &ng, 4, kHostToDevice);
    void* dtok = dev(tok.size() * 4);
    memcpy_sync(dtok, tok.data(), tok.size() * 4, kHostToDevice);
    void* ddst = dev(dst.size() * 4);
    memcpy_sync(ddst, dst.data(), dst.size() * 4, kHostToDevice);
    void* out = dev((size_t) n * n_embd * 4);
    strata::kernels::native_expert_i8(L, (const unsigned long long*) dgrp, (const int32_t*) dstart, (const int32_t*) dng,
                                      (const int32_t*) ddst, (const int32_t*) dtok, ng, n, xa, nullptr, (float*) out, s);
    CHECK(stream_synchronize(s) == kSuccess);

    std::vector<int32_t> hslot((size_t) n), hsrc((size_t) n);
    memcpy_sync(hslot.data(), slot, (size_t) n * 4, kDeviceToHost);
    memcpy_sync(hsrc.data(), src, (size_t) n * 4, kDeviceToHost);
    std::vector<float> a((size_t) n * n_embd), r((size_t) n * n_embd);
    memcpy_sync(a.data(), dm, a.size() * 4, kDeviceToHost);
    memcpy_sync(r.data(), out, r.size() * 4, kDeviceToHost);
    // the grouping: slot is a permutation, src its tokens
    std::vector<char> seen((size_t) n, 0);
    bool perm = true, tokens_ok = true;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t row = hslot[(size_t) i];
        if (row < 0 || row >= n || seen[(size_t) row]) { perm = false; break; }
        seen[(size_t) row] = 1;
        tokens_ok = tokens_ok && hsrc[(size_t) row] == int32_t(i / K);
    }
    CHECK(perm);
    CHECK(tokens_ok);
    int64_t bad_rows = 0, first_bad = -1;
    double worst = 0.0, mag = 0.0;
    bool finite = true;
    for (int64_t i = 0; perm && i < n; ++i) {
        const float* fa = &a[(size_t) hslot[(size_t) i] * n_embd];
        const float* fr = &r[(size_t) i * n_embd];
        if (std::memcmp(fa, fr, (size_t) n_embd * 4) != 0) {
            ++bad_rows;
            if (first_bad < 0) first_bad = i;
        }
        for (int c = 0; c < n_embd; ++c) {
            finite = finite && std::isfinite(fa[c]);
            mag = std::max(mag, double(std::fabs(fr[c])));
            worst = std::max(worst, double(std::fabs(fa[c] - fr[c])));
        }
    }
    std::printf("vk_fused_test: gu %d down %d, %d tokens (%lld rows): %lld rows differ (first pair %lld), worst %.3g of max |out| %.3g\n",
                gu_t, d_t, tokens, (long long) n, (long long) bad_rows, (long long) first_bad, worst, mag);
    CHECK(finite);
    CHECK(mag > 0);
    CHECK(bad_rows == 0);
    stream_destroy(s);
    for (void* p : {blobs, dx, dids, xa, scratch, slot, src, ha, dm, dgrp, dstart, dng, dtok, ddst, out}) free_device(p);
}
}  // namespace

int main() {
    void* probe = nullptr;   // brings the runtime up (device_has_coopmat answers false before)
    if (malloc_device_raw(&probe, 256) != kSuccess) {
        std::printf("vk_fused_test: no Vulkan device: skipped\n");
        return 77;
    }
    free_device(probe);
    if (!vulkan::device_has_coopmat(false, true) || !fused::native_supported(21, 20)) {
        std::printf("vk_fused_test: no FLOAT16 cooperative matrices here (or STRATA_VK_FUSED=0): skipped\n");
        return 77;
    }
    const char* only = std::getenv("VK_FUSED_TOKENS");   // one size (a bisection)
    std::vector<int> sizes = only ? std::vector<int>{std::atoi(only)} : std::vector<int>{1000, 4000, 13600, 16000};
    for (int t : sizes) run_case(21, 20, t);   // the IQ3_S pack's IQ3_S gate/up with IQ4_NL down
    run_case(23, 20, 4000);                    // its IQ4_XS gate/up layer
    run_case(22, 42, 4000);                    // IQ2_S gate/up, Q2_0 down
    run_case(18, 42, 4000);                    // IQ3_XXS gate/up, Q2_0 down
    run_case(12, 7, 4000);                     // Unsloth's Flash-Next UD-Q4_K_XL: Q4_K gate/up with Q5_1 down, Q5_K or Q6_K with Q8_0
    run_case(13, 8, 4000);
    run_case(14, 8, 4000);
    run_case(23, 7, 4000);
    run_case(14, 14, 4000, 2048, 512);         // Qwen4's UD-Q6_K_XL
    run_case(14, 8, 4000, 2048, 512);
    run_case(8, 8, 4000, 2048, 512);
    // Qwen4-35B-A3B's Unsloth files (n_embd 2048, n_ff 512): UD-Q4_K_XL's three pairs, UD-IQ4_XS's IQ4_XS / Q4_K
    run_case(12, 13, 4000, 2048, 512);
    run_case(12, 14, 4000, 2048, 512);
    run_case(13, 14, 4000, 2048, 512);
    run_case(23, 12, 4000, 2048, 512);
    run_case(10, 11, 4000, 2048, 512);   // ISTA-DASLab's K-quant GGUFs
    run_case(11, 10, 4000, 2048, 512);
    run_case(23, 11, 4000, 2048, 512);
    run_case(11, 23, 4000, 2048, 512);
    run_case(23, 23, 4000, 2048, 512);
    run_case(16, 21, 4000, 2048, 512);   // GSQ-RCO's IQ files
    run_case(17, 17, 4000, 2048, 512);
    run_case(19, 16, 4000, 2048, 512);
    run_case(29, 22, 4000, 2048, 512);
    run_case(21, 18, 4000, 2048, 512);
    std::printf("vk_fused_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
