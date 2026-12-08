// vk_bench_mmvq - GPU time of native_mmvq at the decode window's shapes (Qwen3.8-Flash-Next, IQ3_S pack), each call
// a separate dispatch as in the engine, timed with GPU timestamps around `reps` back-to-back calls.
// Weights and activations are random bytes: the timing does not depend on the values.  Not a correctness test.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <iterator>
#include <vector>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/native_mmvq.hpp"

using namespace strata::gpu;

int main(int argc, char** argv) {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("no device\n"); return 77; }
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    struct Shape { int fmt, n_in, n_out; } shapes[] = {
        {20, 640, 2560}, {14, 6144, 2560}, {12, 2560, 640}, {23, 2560, 640}, {14, 2560, 640}, {14, 2560, 10240},
        {14, 2560, 512}, {14, 2560, 6144}, {13, 2560, 640}, {13, 2560, 10240}, {12, 2560, 6144}, {23, 2560, 6144},
        {14, 2560, 12288}};
    // STRATA_BENCH_SHAPE=fmt,n_in,n_out: that one shape instead of the table (the DFlash2 draft head: 14,2560,106299);
    // STRATA_BENCH_COLS=a,b,..: those column counts (up to 5) instead of 1,2,4,6,8
    std::vector<Shape> shape_list(std::begin(shapes), std::end(shapes));
    if (const char* sv = std::getenv("STRATA_BENCH_SHAPE")) {
        Shape one{};
        if (std::sscanf(sv, "%d,%d,%d", &one.fmt, &one.n_in, &one.n_out) == 3) shape_list.assign(1, one);
    }
    std::vector<int> col_list = {1, 2, 4, 6, 8};
    if (const char* cv = std::getenv("STRATA_BENCH_COLS")) {
        col_list.clear();
        for (const char* p = cv; *p && col_list.size() < 5;) {
            col_list.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    }
    Stream s = nullptr;
    stream_create(&s, kStreamNonBlocking);
    Event e0 = nullptr, e1 = nullptr;
    event_create(&e0);
    event_create(&e1);
    std::mt19937 rng(1);
    double tot_us[5] = {0, 0, 0, 0, 0};
    for (const Shape& sh : shape_list) {
        const size_t wb = strata::kernels::native_mmvq_weight_bytes(sh.fmt, sh.n_in, sh.n_out);
        std::vector<unsigned char> hw(wb);
        for (auto& b : hw) b = (unsigned char) (rng() & 0x3F);   // small values: fp16 scales stay finite
        void *x = nullptr, *q = nullptr, *y = nullptr;
        // copies of the weights past the card's last-level cache (the XTX's 96 MB Infinity Cache): a call reads copy
        // r % nw, so each call's weights come from DRAM as in a decode window; STRATA_BENCH_HOT=1 reads one copy
        static const bool hot = std::getenv("STRATA_BENCH_HOT") != nullptr;
        const int nw = hot ? 1 : int(std::min<size_t>(64, (256u << 20) / wb + 1));
        std::vector<void*> ws(size_t(nw), nullptr);
        for (void*& w : ws) { malloc_device_raw(&w, wb); memcpy_sync(w, hw.data(), wb, kHostToDevice); }
        malloc_device_raw(&x, size_t(sh.n_in) * 8 * 4);
        std::vector<float> hx(size_t(sh.n_in) * 8);
        for (auto& v : hx) v = float(int(rng() % 200) - 100) / 64.0f;
        memcpy_sync(x, hx.data(), hx.size() * 4, kHostToDevice);
        malloc_device_raw(&q, strata::kernels::native_q8_1_bytes(sh.n_in, 8));
        malloc_device_raw(&y, size_t(sh.n_out) * 8 * 4);
        std::printf("fmt %2d %5d -> %5d (%6.2f MB):", sh.fmt, sh.n_in, sh.n_out, wb / 1e6);
        int ci = 0;
        for (int ncols : col_list) {
            strata::kernels::native_quantize_q8_1((const float*) x, q, sh.n_in, ncols, s);
            for (int r = 0; r < 5; ++r) strata::kernels::native_mmvq(sh.fmt, ws[size_t(r % nw)], q, (float*) y, sh.n_in, sh.n_out, ncols, s);
            event_record(e0, s);
            for (int r = 0; r < reps; ++r) strata::kernels::native_mmvq(sh.fmt, ws[size_t(r % nw)], q, (float*) y, sh.n_in, sh.n_out, ncols, s);
            event_record(e1, s);
            stream_synchronize(s);
            float ms = 0;
            event_elapsed_ms(&ms, e0, e1);
            const double us = 1000.0 * ms / reps;
            // STRATA_BENCH_DUMP=file: every call's outputs appended (fmt, n_in, n_out, ncols, then the floats), to compare
            // the engines' bits on the same inputs (hip_bench_mmvq draws the same weights and activations)
            if (const char* dump = std::getenv("STRATA_BENCH_DUMP")) {
                std::vector<float> yh(size_t(sh.n_out) * size_t(ncols));
                memcpy_sync(yh.data(), y, yh.size() * 4, kDeviceToHost);
                if (FILE* f = std::fopen(dump, "ab")) {
                    const int hdr[4] = {sh.fmt, sh.n_in, sh.n_out, ncols};
                    std::fwrite(hdr, sizeof hdr, 1, f);
                    std::fwrite(yh.data(), 4, yh.size(), f);
                    std::fclose(f);
                }
            }
            tot_us[ci++] += us;
            std::printf("  c%d %6.1f us %4.0f GB/s", ncols, us, wb / (us * 1e3));
        }
        std::printf("\n");
        for (void* w : ws) free_device(w);
        free_device(x); free_device(q); free_device(y);
    }
    std::printf("sum over the shapes: c1 %.1f us, c2 %.1f us, c4 %.1f us, c6 %.1f us, c8 %.1f us\n", tot_us[0], tot_us[1], tot_us[2], tot_us[3], tot_us[4]);
    return 0;
}
