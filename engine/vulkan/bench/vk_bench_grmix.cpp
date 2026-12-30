// vk_bench_grmix - GPU time of the prompt's gated stream mean (gr_mix_r, the 'hc read: mix' stage) at Qwen3.8-Flash-Next's
// shape (n_embd 2560, hc 4): pf_gr.comp's mode 6 (column quads, 2-D grid) against mode 8 (the first, grid-stride
// form), with the BF16 and FP16 images on as the prompt path writes them.  Every call reads R and gated (2 x T x 40 KB)
// and writes mixed and the images (T x 20 KB), so at 4000 tokens the working set is far past the caches.  Timed with
// GPU timestamps around `reps` calls.  Not a test (vk-pgr checks the bits).
//   vk-bench-grmix [reps] [T]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/prefill/vulkan_forms.hpp"
#include "strata/prefill/kernels.hpp"

using namespace strata::gpu;

int main(int argc, char** argv) {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("no device\n"); return 77; }
    const int reps = argc > 1 ? std::atoi(argv[1]) : 40;
    const int T = argc > 2 ? std::atoi(argv[2]) : 4000;
    const int N = 2560, HC = 4, D = HC * N;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hR((size_t) T * D), hg((size_t) T * D), hrs((size_t) T * HC), hw((size_t) D);
    for (float& x : hR) x = nd(rng);
    for (float& x : hg) x = 2.0f * nd(rng);
    for (float& x : hrs) x = 0.5f + 0.1f * std::fabs(nd(rng));
    for (float& x : hw) x = 1.0f + 0.1f * nd(rng);
    void *dR, *dg, *drs, *dw, *dmix, *d16, *dh;
    malloc_device_raw(&dR, hR.size() * 4); memcpy_sync(dR, hR.data(), hR.size() * 4, kHostToDevice);
    malloc_device_raw(&dg, hg.size() * 4); memcpy_sync(dg, hg.data(), hg.size() * 4, kHostToDevice);
    malloc_device_raw(&drs, hrs.size() * 4); memcpy_sync(drs, hrs.data(), hrs.size() * 4, kHostToDevice);
    malloc_device_raw(&dw, hw.size() * 4); memcpy_sync(dw, hw.data(), hw.size() * 4, kHostToDevice);
    malloc_device_raw(&dmix, (size_t) T * N * 4);
    malloc_device_raw(&d16, (size_t) T * N * 2);
    malloc_device_raw(&dh, (size_t) T * N * 2);
    Stream s = nullptr;
    stream_create(&s, kStreamNonBlocking);
    Event e0 = nullptr, e1 = nullptr;
    event_create(&e0);
    event_create(&e1);
    const double bytes = double(T) * (2.0 * D * 4 + N * 4 + 2.0 * N * 2);
    std::printf("gr_mix_r, T %d, %d reps, %.0f MB a call\n", T, reps, bytes / 1e6);
    for (int round = 0; round < 3; ++round) {
        for (int first = 0; first < 2; ++first) {
            auto call = [&] {
                if (first)
                    strata::prefill::gr_mix_r_first_form((const float*) dR, (const float*) drs, (const float*) dw,
                                                         (const float*) dg, (float*) dmix, (uint16_t*) d16, T, s,
                                                         (uint16_t*) dh);
                else
                    strata::prefill::gr_mix_r((const float*) dR, (const float*) drs, (const float*) dw, (const float*) dg,
                                              (float*) dmix, (uint16_t*) d16, T, s, (uint16_t*) dh);
            };
            for (int r = 0; r < 3; ++r) call();
            event_record(e0, s);
            for (int r = 0; r < reps; ++r) call();
            event_record(e1, s);
            stream_synchronize(s);
            float ms = 0;
            event_elapsed_ms(&ms, e0, e1);
            const double us = 1000.0 * ms / reps;
            std::printf("  %-28s %8.1f us  %6.0f GB/s\n", first ? "mode 8 (first form)" : "mode 6 (quads, 2-D grid)", us,
                        bytes / (us * 1e3));
        }
    }
    return 0;
}
