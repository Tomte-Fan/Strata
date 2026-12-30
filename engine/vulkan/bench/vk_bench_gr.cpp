// vk_bench_gr - GPU time of the hyper-connection read (fused_gr_read_multi) at Qwen3.8-Flash-Next's shape (n_embd 2560,
// hc 4, hc_lr 320): the Q8_0 copies (gr_q8.comp, STRATA_HC_Q8) and the bf16 rows (rdna_gr.comp), T tokens evenly spaced
// as the verify window lays them out, the pending write on.  `nsets` weight sets (24: ~400 MB, past the XTX's 96 MB
// Infinity Cache) are read in turn, as the layers' are.  Timed with GPU timestamps around `reps` calls.  Not a test.
//   vk-bench-gr [reps] [T, 0 = 1 2 4 6 8]      STRATA_BENCH_HOT=1: one set (cache-resident)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/fused_gr.hpp"

using namespace strata::gpu;
using strata::kernels::FusedGrArgs;

int main(int argc, char** argv) {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("no device\n"); return 77; }
    const int reps = argc > 1 ? std::atoi(argv[1]) : 400;
    const int only_t = argc > 2 ? std::atoi(argv[2]) : 0;
    const int N = 2560, HC = 4, LR = 320, D = HC * N, MAXT = 8;
    const bool hot = std::getenv("STRATA_BENCH_HOT") != nullptr;
    const int nsets = hot ? 1 : 24;
    std::mt19937 rng(7);
    auto rnd_bytes = [&](size_t n, bool q8) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = (uint8_t) (rng() & 0x3f);        // small values: finite fp16 / bf16
        if (q8) for (size_t i = 0; i + 1 < n; i += 34) { v[i] = 0x00; v[i + 1] = 0x20; }   // fp16 scales 2^-7
        return v;
    };
    struct Set { void *q8d, *q8u, *bfd, *bfu, *inj, *norm; };
    std::vector<Set> sets((size_t) nsets);
    const size_t q8d_b = (size_t) LR * (D / 32) * 34, q8u_b = (size_t) D * (LR / 32) * 34;
    const size_t bfd_b = (size_t) LR * D * 2, bfu_b = (size_t) D * LR * 2, inj_b = (size_t) HC * D * 2;
    const std::vector<uint8_t> hq8d = rnd_bytes(q8d_b, true), hq8u = rnd_bytes(q8u_b, true), hbfd = rnd_bytes(bfd_b, false),
                               hbfu = rnd_bytes(bfu_b, false), hinj = rnd_bytes(inj_b, false);
    std::vector<float> hnorm((size_t) D, 1.0f);
    for (Set& s : sets) {
        malloc_device_raw(&s.q8d, q8d_b); memcpy_sync(s.q8d, hq8d.data(), q8d_b, kHostToDevice);
        malloc_device_raw(&s.q8u, q8u_b); memcpy_sync(s.q8u, hq8u.data(), q8u_b, kHostToDevice);
        malloc_device_raw(&s.bfd, bfd_b); memcpy_sync(s.bfd, hbfd.data(), bfd_b, kHostToDevice);
        malloc_device_raw(&s.bfu, bfu_b); memcpy_sync(s.bfu, hbfu.data(), bfu_b, kHostToDevice);
        malloc_device_raw(&s.inj, inj_b); memcpy_sync(s.inj, hinj.data(), inj_b, kHostToDevice);
        malloc_device_raw(&s.norm, (size_t) D * 4); memcpy_sync(s.norm, hnorm.data(), (size_t) D * 4, kHostToDevice);
    }
    std::vector<float> hR((size_t) MAXT * D), hbo((size_t) MAXT * N), hip((size_t) MAXT * HC);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& x : hR) x = nd(rng);
    for (float& x : hbo) x = 0.5f * nd(rng);
    for (float& x : hip) x = nd(rng);
    void *dR, *dbo, *dip, *dlo, *drs, *dio, *dmix, *dxn;
    malloc_device_raw(&dR, hR.size() * 4); memcpy_sync(dR, hR.data(), hR.size() * 4, kHostToDevice);
    malloc_device_raw(&dbo, hbo.size() * 4); memcpy_sync(dbo, hbo.data(), hbo.size() * 4, kHostToDevice);
    malloc_device_raw(&dip, hip.size() * 4); memcpy_sync(dip, hip.data(), hip.size() * 4, kHostToDevice);
    malloc_device_raw(&dlo, (size_t) MAXT * LR * 4);
    malloc_device_raw(&drs, (size_t) MAXT * HC * 4);
    malloc_device_raw(&dio, (size_t) MAXT * HC * 4);
    malloc_device_raw(&dmix, (size_t) MAXT * N * 4);
    malloc_device_raw(&dxn, (size_t) MAXT * D * 4);
    Stream s = nullptr;
    stream_create(&s, kStreamNonBlocking);
    Event e0 = nullptr, e1 = nullptr;
    event_create(&e0);
    event_create(&e1);
    std::printf("hyper-connection read, %d weight sets (%s), %d reps\n", nsets, hot ? "hot" : "rotating past the cache", reps);
    for (int T : {1, 2, 4, 6, 8}) {
        if (only_t > 0 && T != only_t) continue;
        for (int q8 = 1; q8 >= 0; --q8) {
            int rep = 0;
            auto call = [&] {
                const Set& w = sets[(size_t) (rep++ % nsets)];
                FusedGrArgs fa[8];
                for (int t = 0; t < T; ++t) {
                    FusedGrArgs& a = fa[t];
                    a.R = (const float*) dR + (size_t) t * D; a.R_out = (float*) dR + (size_t) t * D; a.apply = true;
                    a.bo_prev = (const float*) dbo + (size_t) t * N; a.inj_prev = (const float*) dip + (size_t) t * HC;
                    a.w_norm = (const float*) w.norm; a.w_down = (const uint16_t*) w.bfd; a.w_up = (const uint16_t*) w.bfu;
                    a.w_inject = (const uint16_t*) w.inj;
                    if (q8) { a.q8_down = (const uint8_t*) w.q8d; a.q8_up = (const uint8_t*) w.q8u; }
                    a.eps = 1e-6f; a.lo = (float*) dlo + (size_t) t * LR; a.rs = (float*) drs + (size_t) t * HC;
                    a.inject_out = (float*) dio + (size_t) t * HC; a.mixed = (float*) dmix + (size_t) t * N;
                }
                (void) strata::kernels::fused_gr_read_multi(fa, T, (float*) dxn, s);
            };
            for (int r = 0; r < 5; ++r) call();
            event_record(e0, s);
            for (int r = 0; r < reps; ++r) call();
            event_record(e1, s);
            stream_synchronize(s);
            float ms = 0;
            event_elapsed_ms(&ms, e0, e1);
            const double us = 1000.0 * ms / reps;
            const double bytes = q8 ? double(q8d_b + q8u_b) : double(bfd_b + bfu_b);
            std::printf("  T %d  %-5s %7.1f us  %6.0f GB/s of weights\n", T, q8 ? "q8" : "bf16", us, bytes / (us * 1e3));
        }
    }
    return 0;
}
