// vk-bench-copy: host-to-device copy rate the way the prompt path streams experts - pieces of one expert blob
// (2,176,000 bytes, Qwen3.8-Flash-Next IQ3_S) from registered (pinned) host memory into a device ring, on a stream
// of the engine's queue family and on one of the SDMA family (stream_own_queue).  Times are host wall clock around
// a stream_synchronize.
//
//   vk-bench-copy [MiB of host memory = 1024] [piece bytes = 2176000] [rounds = 3]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <sys/mman.h>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

using namespace strata::gpu;

int main(int argc, char** argv) {
    const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024;
    const size_t piece = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 2176000;
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 3;
    const size_t bytes = mib << 20, n = bytes / piece;
    const bool reg = std::getenv("BENCH_REGISTER") != nullptr;   // mmap + host_register; default host_alloc_raw
    void* h = nullptr;
    if (reg) {
        h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (h == MAP_FAILED) { std::fprintf(stderr, "mmap failed\n"); return 1; }
        // BENCH_REGISTER=2: registered while untouched (the engine's expert arena: driver memory placed under it)
        const bool untouched = std::getenv("BENCH_REGISTER")[0] == '2';
        if (!untouched) std::memset(h, 1, bytes);
        if (host_register(h, bytes, 0) != kSuccess) { std::fprintf(stderr, "host_register failed\n"); return 1; }
        if (untouched) std::memset(h, 1, bytes);
    } else {
        if (host_alloc_raw(&h, bytes, 0) != kSuccess) { std::fprintf(stderr, "host_alloc_raw failed\n"); return 1; }
        std::memset(h, 1, bytes);
    }
    std::printf("host memory: %s\n", reg ? (std::getenv("BENCH_REGISTER")[0] == '2' ? "mmap + host_register while untouched" : "mmap + host_register") : "host_alloc_raw");
    const size_t ring_n = 64;
    void* d = nullptr;
    if (malloc_device_raw(&d, ring_n * piece) != kSuccess) { std::fprintf(stderr, "device alloc failed\n"); return 1; }
    for (int fam = 0; fam < 2; ++fam) {
        Stream s = nullptr;
        stream_create(&s, 0);
        const bool own = fam == 1 ? vulkan::stream_own_queue(s) : false;
        if (fam == 1 && !own) { std::printf("no second queue for the copy stream\n"); break; }
        std::vector<Event> evs(ring_n);
        for (auto& e : evs) event_create(&e, kEventDisableTiming);
        for (int mode = 0; mode < 3; ++mode) {   // 0: all pieces then one sync; 1: a sync after every piece;
                                                 // 2: an event recorded after every piece (the prompt's expert stream)
            double issue = 0.0;
            double best = 1e30;
            for (int r = 0; r < rounds; ++r) {
                stream_synchronize(s);
                const auto t0 = std::chrono::steady_clock::now();
                double t_copy = 0.0, t_rec = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    const auto a = std::chrono::steady_clock::now();
                    memcpy_async((char*) d + (i % ring_n) * piece, (const char*) h + i * piece, piece, kHostToDevice, s);
                    const auto b = std::chrono::steady_clock::now();
                    if (mode == 1) stream_synchronize(s);
                    if (mode == 2) event_record(evs[i % ring_n], s);
                    t_copy += std::chrono::duration<double>(b - a).count();
                    t_rec += std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
                }
                if (r == rounds - 1 && mode == 2)
                    std::printf("  (last round: copy calls %.1f us, record calls %.1f us a piece)\n", t_copy * 1e6 / double(n),
                                t_rec * 1e6 / double(n));
                issue = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                stream_synchronize(s);
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            static const char* const names[3] = {"one sync", "sync each", "event each"};
            std::printf("%-15s %-11s %zu pieces of %zu bytes: %.1f ms, %.2f GB/s (host issue %.1f us a piece)\n",
                        fam ? "SDMA queue" : "compute queue", names[mode], n, piece, best * 1e3,
                        double(n * piece) / best / 1e9, issue * 1e6 / double(n));
        }
        for (auto& e : evs) event_destroy(e);
        stream_destroy(s);
    }
    free_device(d);
    if (reg) { host_unregister(h); munmap(h, bytes); } else free_host(h);
    return 0;
}
