// vk_bench_experts - GPU time of native_expert_grouped (gate/up, SwiGLU + q8_1, down) at the verify window's shapes
// (Qwen3.8-Flash-Next, IQ3_S gate/up and IQ4_NL down, n_embd 2560, n_ff 640): `ng` groups of `per` entries each, the
// blobs distinct so every group reads its own weights from VRAM.  Timed with GPU timestamps around `reps` calls.
// Blob bytes are small random values (fp16 scales stay finite): the timing does not depend on them.  Not a test.
//   vk-bench-experts [reps] [gu_type] [d_type] [case] [grid_groups]   (case: a row of the table below, -1 all;
//   grid_groups as native_expert_grouped's: 0 = cap_groups block rows, n = n rows striding over the groups)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/iq_kernels.hpp"

using namespace strata::gpu;

int main(int argc, char** argv) {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("no device\n"); return 77; }
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    const int gu_t = argc > 2 ? std::atoi(argv[2]) : 21, d_t = argc > 3 ? std::atoi(argv[3]) : 20;
    const int only = argc > 4 ? std::atoi(argv[4]) : -1;
    const int grid_groups = argc > 5 ? std::atoi(argv[5]) : 0;
    const bool i8 = std::getenv("BENCH_I8") != nullptr;   // native_expert_i8 (the prompt's int8 tiles) in place of grouped
    // BENCH_EMBD / BENCH_FF: other shapes (Qwen4-35B-A3B: 2048 / 512)
    const int n_embd = std::getenv("BENCH_EMBD") ? std::atoi(std::getenv("BENCH_EMBD")) : 2560;
    const int n_ff = std::getenv("BENCH_FF") ? std::atoi(std::getenv("BENCH_FF")) : 640;
    const int cap_groups = 96, cap_entries = 8192;
    const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(gu_t, d_t, n_embd, n_ff);
    std::mt19937 rng(1);
    const int max_groups = 80;
    std::vector<unsigned char> hb((size_t) max_groups * L.bytes);
    for (auto& b : hb) b = (unsigned char) (rng() & 0x3F);
    // sets of blobs past the last-level cache (the XTX's 96 MB Infinity Cache): call r reads set r % nsets, so its
    // weights come from DRAM as a verify window's do; STRATA_BENCH_HOT=1 reads one set
    const bool hot = std::getenv("STRATA_BENCH_HOT") != nullptr;
    const int nsets = hot ? 1 : int((256u << 20) / hb.size()) + 1;
    std::vector<void*> dgrps((size_t) nsets, nullptr);
    for (int k = 0; k < nsets; ++k) {
        void* blobs = nullptr;
        malloc_device_raw(&blobs, hb.size());
        memcpy_sync(blobs, hb.data(), hb.size(), kHostToDevice);
        std::vector<uint64_t> grp(cap_groups, 0);
        for (int g = 0; g < max_groups; ++g) vulkan::device_address((const uint8_t*) blobs + (size_t) g * L.bytes, &grp[(size_t) g]);
        malloc_device_raw(&dgrps[(size_t) k], grp.size() * 8);
        memcpy_sync(dgrps[(size_t) k], grp.data(), grp.size() * 8, kHostToDevice);
    }
    void *dstart = nullptr, *dng = nullptr, *dtok = nullptr, *ddst = nullptr, *dx = nullptr;
    malloc_device_raw(&dstart, (cap_groups + 1) * 4);
    malloc_device_raw(&dng, 4);
    malloc_device_raw(&dtok, cap_entries * 4);
    malloc_device_raw(&ddst, cap_entries * 4);
    const int tokens = 64;
    std::vector<unsigned char> hx((size_t) tokens * (n_embd / 32) * 36);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = (unsigned char) ((i % 36) < 4 ? 0x10 : rng());
    malloc_device_raw(&dx, hx.size());
    memcpy_sync(dx, hx.data(), hx.size(), kHostToDevice);
    void *scratch = nullptr, *out = nullptr;
    malloc_device_raw(&scratch, strata::kernels::native_expert_scratch_bytes(cap_entries, n_ff));
    malloc_device_raw(&out, (size_t) cap_entries * n_embd * 4);
    Stream s = nullptr;
    stream_create(&s, kStreamNonBlocking);
    Event e0 = nullptr, e1 = nullptr;
    event_create(&e0);
    event_create(&e1);
    std::printf("gate/up %d, down %d, %.2f MB a blob\n", gu_t, d_t, L.bytes / 1e6);
    struct Case { int ng, per; } cases[] = {{1, 1}, {4, 1}, {10, 1}, {16, 1}, {10, 2}, {24, 1},
                                     {16, 8}, {16, 16}, {16, 32}, {16, 64}, {8, 128}, {80, 16}, {80, 32}, {80, 64},   // prompt groups
                                     {80, 1}, {80, 2}, {80, 4}, {80, 8},
                                     {16, 128}, {16, 256}};   // an 8K-token prompt chunk's groups (Flash-Next: ~256 tokens an expert)      // a short prompt's layer (Qwen4, 64-256 tokens)
    for (int ci = 0; ci < int(sizeof cases / sizeof cases[0]); ++ci) {
        if (only >= 0 && ci != only) continue;
        const Case& c = cases[ci];
        std::vector<int32_t> start(cap_groups + 1, c.ng * c.per), tok(cap_entries, 0), dst(cap_entries, 0);
        for (int g = 0; g <= c.ng; ++g) start[(size_t) g] = g * c.per;
        for (int e = 0; e < c.ng * c.per; ++e) { tok[(size_t) e] = e % tokens; dst[(size_t) e] = e; }
        memcpy_sync(dstart, start.data(), start.size() * 4, kHostToDevice);
        memcpy_sync(dng, &c.ng, 4, kHostToDevice);
        memcpy_sync(dtok, tok.data(), tok.size() * 4, kHostToDevice);
        memcpy_sync(ddst, dst.data(), dst.size() * 4, kHostToDevice);
        // the engine passes the window's cap (tokens x top-k: 64 for an 8-token window) as cap_groups and cap_entries,
        // which sizes every grid; a prompt group case passes its own entry count
        const int cap = c.ng * c.per > 64 ? c.ng * c.per : 64;
        int rep = 0;
        auto call = [&] {
            const void* dgrp = dgrps[(size_t) (rep++ % nsets)];
            if (i8)
                strata::kernels::native_expert_i8(L, (const unsigned long long*) dgrp, (const int32_t*) dstart,
                                                  (const int32_t*) dng, (const int32_t*) ddst, (const int32_t*) dtok,
                                                  c.ng, c.ng * c.per, dx, nullptr, (float*) out, s);
            else
                strata::kernels::native_expert_grouped(L, (const unsigned long long*) dgrp, (const int32_t*) dstart,
                                                       (const int32_t*) dng, (const int32_t*) ddst, (const int32_t*) dtok,
                                                       cap, cap, dx, scratch, (float*) out, s, grid_groups);
        };
        for (int r = 0; r < 5; ++r) call();
        event_record(e0, s);
        for (int r = 0; r < reps; ++r) call();
        event_record(e1, s);
        stream_synchronize(s);
        float ms = 0;
        event_elapsed_ms(&ms, e0, e1);
        const double us = 1000.0 * ms / reps;
        const double bytes = double(c.ng) * double(L.bytes);
        const double ops = 2.0 * double(c.ng) * double(c.per) * 3.0 * double(n_embd) * double(n_ff);   // gate, up, down
        std::printf("  %2d groups x %d entries: %7.1f us  %6.0f GB/s  %5.2f TOPS\n", c.ng, c.per, us, bytes / (us * 1e3),
                    ops / (us * 1e6));
    }
    return 0;
}
