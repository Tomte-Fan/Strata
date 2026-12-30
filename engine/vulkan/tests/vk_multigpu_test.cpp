// vk_multigpu_test - two cards in one process, as a layer split uses them: the current card is the thread's, a stream and
// a buffer belong to a card, pinned host memory is its card's and staged for the other, registered memory is read and
// written by both, an event of one card is waited on by the other's stream, and a flag the host raises ends a GPU wait on
// the card the flag belongs to.  Every wait is bounded by ctest's timeout.  SKIPs with 77 where fewer than two cards are visible.
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

using namespace strata::gpu;

static std::atomic<int> g_fail{0};
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)
#define OK(e) do { const Error r_ = (e); if (r_ != kSuccess) { std::printf("FAIL %s:%d  %s -> Error %d\n", __FILE__, __LINE__, #e, int(r_)); ++g_fail; } } while (0)

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
static uint32_t word(size_t i, uint32_t seed) { return uint32_t(i) * 2654435761u + seed; }
static void fill(void* p, size_t bytes, uint32_t seed) {
    auto* w = static_cast<uint32_t*>(p);
    for (size_t i = 0; i < bytes / 4; ++i) w[i] = word(i, seed);
}
static size_t wrong(const void* p, size_t bytes, uint32_t seed) {
    auto* w = static_cast<const uint32_t*>(p);
    size_t n = 0;
    for (size_t i = 0; i < bytes / 4; ++i) n += w[i] != word(i, seed);
    return n;
}

// `h` (pinned host memory made on card `own`): card a writes it, card b reads it, both ways, with an event between.
static void ping(const char* what, void* h, size_t bytes, int rounds) {
    void* d[2] = {};
    Stream s[2] = {};
    Event e[2] = {};
    for (int c = 0; c < 2; ++c) {
        OK(set_device(c));
        OK(malloc_device_raw(&d[c], bytes));
        OK(stream_create(&s[c], kStreamNonBlocking));
        OK(event_create(&e[c], kEventDisableTiming));
    }
    std::vector<uint32_t> back(bytes / 4);
    size_t bad = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) {
        const int a = r & 1, b = 1 - a;
        const uint32_t seed = uint32_t(r) * 77u + 5u;
        fill(back.data(), bytes, seed);
        OK(set_device(a));
        OK(memcpy_sync(d[a], back.data(), bytes, kHostToDevice));
        OK(memcpy_async(h, d[a], bytes, kDeviceToHost, s[a]));
        OK(event_record(e[a], s[a]));
        OK(set_device(b));
        OK(stream_wait_event(s[b], e[a]));
        OK(memcpy_async(d[b], h, bytes, kHostToDevice, s[b]));
        OK(stream_synchronize(s[b]));
        std::memset(back.data(), 0, bytes);
        OK(memcpy_sync(back.data(), d[b], bytes, kDeviceToHost));
        bad += wrong(back.data(), bytes, seed);
    }
    std::printf("vk_multigpu_test: %s, %zu KiB, %d hand-offs: %zu wrong words, %.2f ms each\n", what, bytes >> 10, rounds, bad,
                ms_since(t0) / rounds);
    CHECK(bad == 0);
    for (int c = 0; c < 2; ++c) {
        OK(event_destroy(e[c]));
        OK(stream_destroy(s[c]));
        OK(free_device(d[c]));   // the thread's card is card 1 here: a free goes to the buffer's own card
    }
}

int main() {
    setenv("STRATA_VK_GTT_CHUNK_MIB", "32", 0);
    int n = 0;
    if (device_count(&n) != kSuccess || n < 2) { std::printf("vk_multigpu_test: SKIP (%d card)\n", n); return 77; }
    for (int c = 0; c < n; ++c) {
        DeviceProp p{};
        OK(get_device_properties(&p, c));
        std::printf("vk_multigpu_test: card %d: %s %s, %zu MiB\n", c, p.name, device_gfx(c), p.totalGlobalMem >> 20);
    }
    CHECK(set_device(n) != kSuccess);
    CHECK(set_device(-1) != kSuccess);

    // ---- the current card is the thread's ----------------------------------------------------------------
    OK(set_device(1));
    std::thread([] { int d = -1; OK(get_device(&d)); CHECK(d == 0); OK(set_device(0)); }).join();
    { int d = -1; OK(get_device(&d)); CHECK(d == 1); CHECK(vulkan::card() == 1); }

    // ---- memory: each card's own, and pointers that name it -------------------------------------------------
    constexpr size_t kMiB = size_t(1) << 20;
    {
        void* p[2] = {};
        size_t f0[2], f1[2], tot;
        for (int c = 0; c < 2; ++c) { OK(set_device(c)); OK(mem_get_info(&f0[c], &tot)); }
        OK(set_device(1));
        OK(malloc_device_raw(&p[1], 512 * kMiB));
        for (int c = 0; c < 2; ++c) { OK(set_device(c)); OK(mem_get_info(&f1[c], &tot)); }
        CHECK(f0[1] >= f1[1] + 400 * kMiB);
        CHECK(f0[0] < f1[0] + 200 * kMiB);
        OK(set_device(0));
        OK(malloc_device_raw(&p[0], 4 * kMiB));
        for (int c = 0; c < 2; ++c) { int d = -1; OK(pointer_device(static_cast<char*>(p[c]) + 4096, &d)); CHECK(d == c); }
        // blocking copies and fills follow the pointer, not the current card
        std::vector<uint32_t> a(kMiB), b(kMiB);
        fill(a.data(), 4 * kMiB, 9);
        for (int cur = 0; cur < 2; ++cur) {
            OK(set_device(cur));
            for (int c = 0; c < 2; ++c) {
                OK(memset_device(p[c], 0x5a, 4 * kMiB));
                OK(memcpy_sync(b.data(), p[c], 4 * kMiB, kDeviceToHost));
                CHECK(b[0] == 0x5a5a5a5au && b[kMiB - 1] == 0x5a5a5a5au);
            }
            OK(memcpy_sync(p[cur], a.data(), 4 * kMiB, kHostToDevice));
            OK(memcpy_sync(p[1 - cur], p[cur], 4 * kMiB, kDeviceToDevice));   // card to card, through the host
            OK(memcpy_sync(b.data(), p[1 - cur], 4 * kMiB, kDeviceToHost));
            CHECK(wrong(b.data(), 4 * kMiB, 9) == 0);
        }
        // a stream of card 1, used while card 0 is current
        Stream s1 = nullptr;
        OK(set_device(1)); OK(stream_create(&s1, kStreamNonBlocking));
        OK(set_device(0));
        OK(poison_fill(p[1], 4 * kMiB, s1));
        OK(stream_synchronize(s1));
        OK(memcpy_sync(b.data(), p[1], 4 * kMiB, kDeviceToHost));
        CHECK(b[0] == 0x7fc00000u && b[kMiB - 1] == 0x7fc00000u);
        OK(stream_destroy(s1));
        OK(free_device(p[0])); OK(free_device(p[1]));
    }

    // ---- pinned host memory made on either card, used by both ---------------------------------------------
    for (int own = 0; own < 2; ++own) {
        const std::string of = " of card " + std::to_string(own);
        for (unsigned fl : {kHostAllocDefault, kHostAllocMapped | kHostAllocPortable}) {
            void* h = nullptr;
            OK(set_device(own));
            OK(host_alloc_raw(&h, 32 * kMiB, fl));
            ping(((fl ? "mapped memory" : "pinned memory") + of).c_str(), h, 256 << 10, 40);
            ping(((fl ? "mapped memory" : "pinned memory") + of).c_str(), h, 32 * kMiB, 4);
            OK(set_device(1 - own));
            OK(free_host(h));   // from the card that did not make it: both views go
        }
        void* m = mmap(nullptr, 80 * kMiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        std::memset(m, 1, 80 * kMiB);
        OK(set_device(own));
        OK(host_register(m, 80 * kMiB, kHostRegisterPortable | kHostRegisterMapped));
        ping(("registered memory" + of).c_str(), static_cast<char*>(m) + 4096, 72 * kMiB, 4);
        OK(host_unregister(m));
        munmap(m, 80 * kMiB);
    }

    // ---- a large registration spread over the cards (a layer split's experts): each copies its own part directly --------
    {
        constexpr size_t kAll = size_t(1) << 30, kCut = size_t(600) << 20, kPart = size_t(96) << 20;   // cut inside a chunk
        void* m = mmap(nullptr, kAll, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        OK(set_device(0));
        vulkan::host_cards_next({{kCut, 0}, {kAll, 1}});
        OK(host_register(m, kAll, kHostRegisterPortable | kHostRegisterMapped));
        vulkan::host_cards_next({});
        char* b = static_cast<char*>(m);
        fill(b, kAll, 77u);
        const std::vector<char> want(b, b + kAll);
        for (int c = 0; c < 2; ++c) {
            OK(set_device(c));
            void* d = nullptr;
            Stream s = nullptr;
            OK(malloc_device_raw(&d, kPart)); OK(stream_create(&s, kStreamNonBlocking));
            for (size_t at : {size_t(0), size_t(200) << 20, kCut - kPart / 2, size_t(800) << 20, kAll - kPart}) {
                double best = 1e9;
                for (int i = 0; i < 3; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    OK(memcpy_async(d, b + at, kPart, kHostToDevice, s)); OK(stream_synchronize(s));
                    best = std::min(best, ms_since(t0));
                }
                std::vector<char> got(kPart);
                OK(memcpy_sync(got.data(), d, kPart, kDeviceToHost));
                CHECK(std::memcmp(got.data(), want.data() + at, kPart) == 0);
                std::printf("vk_multigpu_test: shared model memory: card %d reads at %4zu MiB: %.1f GB/s\n", c, at >> 20, double(kPart) / best / 1e6);
            }
            OK(stream_destroy(s)); OK(free_device(d));
        }
        OK(set_device(0));
        OK(host_unregister(m));
        CHECK(std::memcmp(m, want.data(), kAll) == 0);   // the bytes survive
        munmap(m, kAll);
    }

    // ---- waits across the cards: a word is raised by the card that owns it (or by the CPU) ---------------------
    {
        uint32_t* w[2] = {};
        Stream s[2] = {};
        for (int c = 0; c < 2; ++c) {
            OK(set_device(c));
            void* p = nullptr;
            OK(host_alloc_raw(&p, 4096, kHostAllocMapped));
            std::memset(p, 0, 4096);
            w[c] = static_cast<uint32_t*>(p);
            OK(stream_create(&s[c], kStreamNonBlocking));
        }
        for (int own = 0; own < 2; ++own)
            for (int c = 0; c < 2; ++c) {   // the CPU raises card own's word, card c waits for it and rings its own
                OK(set_device(c));
                CHECK(own == c || !vulkan::host_gpu_coherent(w[own]));
                volatile uint32_t* flag = w[own] + 32 + c;
                const auto t0 = std::chrono::steady_clock::now();
                std::thread up([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20)); *flag = 1u; });
                strata::kernels::wait_flag_ge(w[own] + 32 + c, 1u, s[c]);
                strata::kernels::doorbell_ring(w[c] + 64 + own, s[c]);
                OK(stream_synchronize(s[c]));
                const double ms = ms_since(t0);
                up.join();
                CHECK(ms > 15.0 && ms < 2000.0);
                CHECK(*(volatile uint32_t*) (w[c] + 64 + own) == 1u);
            }
        constexpr int kSteps = 200;   // a relay: each card waits for the other's ring, then rings
        const auto t0 = std::chrono::steady_clock::now();
        std::thread other([&] {
            OK(set_device(1));
            for (int i = 1; i <= kSteps; ++i) {
                strata::kernels::wait_flag_ge(w[0], uint32_t(i), s[1]);
                strata::kernels::doorbell_ring(w[1], s[1]);
                if (i % 20 == 0) OK(stream_synchronize(s[1]));
            }
            OK(stream_synchronize(s[1]));
        });
        OK(set_device(0));
        for (int i = 1; i <= kSteps; ++i) {
            strata::kernels::doorbell_ring(w[0], s[0]);
            strata::kernels::wait_flag_ge(w[1], uint32_t(i), s[0]);
        }
        OK(stream_synchronize(s[0]));
        other.join();
        std::printf("vk_multigpu_test: a relay between the cards: %d steps, %.0f us each\n", kSteps, ms_since(t0) * 1e3 / kSteps);
        CHECK(*(volatile uint32_t*) w[0] == uint32_t(kSteps) && *(volatile uint32_t*) w[1] == uint32_t(kSteps));
        for (int c = 0; c < 2; ++c) { OK(stream_destroy(s[c])); OK(free_host(w[c])); }
    }

    // ---- copies from card to card, whole and by rows (the drafter's prompt taps) ----------------------------
    for (int from = 0; from < 2; ++from)
        for (int to = 0; to < 2; ++to) {
            constexpr size_t kW = 5 * 10240, kP = 7 * 10240, kRows = 1500;   // 73 MiB: more than one part
            void *a = nullptr, *b = nullptr;
            Stream s = nullptr;
            OK(set_device(from)); OK(malloc_device_raw(&a, kW * kRows)); OK(stream_create(&s, kStreamNonBlocking));
            OK(set_device(to)); OK(malloc_device_raw(&b, kP * kRows));
            OK(memset_device(b, 0, kP * kRows));
            std::vector<uint32_t> src(kW * kRows / 4), got(kP * kRows / 4);
            fill(src.data(), kW * kRows, 31u);
            OK(memcpy_async(a, src.data(), kW * kRows, kHostToDevice, s));   // queued on s: the copy comes after it
            const auto t0 = std::chrono::steady_clock::now();
            OK(memcpy_2d_async(static_cast<char*>(b) + 10240, kP, a, kW, kW, kRows, kCopyDefault, s));
            OK(stream_synchronize(s));
            const double ms = ms_since(t0);
            OK(memcpy_sync(got.data(), b, kP * kRows, kDeviceToHost));
            size_t bad = 0;
            for (size_t r = 0; r < kRows; ++r)
                for (size_t i = 0; i < kP / 4; ++i) {
                    const bool in = i >= 2560 && i < 2560 + kW / 4;
                    bad += got[r * kP / 4 + i] != (in ? src[r * kW / 4 + i - 2560] : 0u);
                }
            CHECK(bad == 0);
            OK(memcpy_peer_async(b, to, a, from, kW * kRows, s));
            OK(stream_synchronize(s));
            OK(memcpy_sync(got.data(), b, kW * kRows, kDeviceToHost));
            CHECK(wrong(got.data(), kW * kRows, 31u) == 0);
            std::printf("vk_multigpu_test: rows from card %d to card %d: 73 MiB in %.1f ms (with the upload before it)\n", from, to, ms);
            OK(stream_destroy(s)); OK(free_device(a)); OK(free_device(b));
        }

    // ---- the overlapped split's hand-off: payload and flag from one card, the other waits for them ------------
    for (int from = 0; from < 2; ++from) {
        constexpr int64_t kN = 40000;
        void *hp = nullptr, *hf = nullptr, *d = nullptr, *cnt = nullptr, *o = nullptr;
        Stream w = nullptr, r = nullptr;
        OK(set_device(from));
        constexpr size_t kPay = (size_t(kN) * 4 + 4095) & ~size_t(4095);
        hp = mmap(nullptr, kPay, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);   // the payload: both cards map it
        OK(host_register(hp, kPay, kHostRegisterPortable | kHostRegisterMapped));
        OK(malloc_device_raw(&d, size_t(kN) * 4)); OK(malloc_device_raw(&cnt, 64)); OK(stream_create(&w, kStreamNonBlocking));
        OK(set_device(1 - from));
        OK(host_alloc_raw(&hf, 4096, kHostAllocMapped));              // the flag: the reading card's, which polls it
        std::memset(hf, 0, 4096);
        OK(malloc_device_raw(&o, size_t(kN) * 4)); OK(stream_create(&r, kStreamNonBlocking));
        auto* f = static_cast<uint32_t*>(hf);
        std::vector<uint32_t> v(static_cast<size_t>(kN));
        size_t bad = 0;
        for (int i = 0; i < 200; ++i) {
            fill(v.data(), size_t(kN) * 4, uint32_t(i) + 1u);
            for (auto& x : v) x &= 0x3fffffffu;   // plain floats
            *(volatile uint32_t*) f = 0u;
            OK(memcpy_sync(d, v.data(), size_t(kN) * 4, kHostToDevice));
            std::thread reader([&] {
                OK(set_device(1 - from));
                strata::kernels::wait_handoff(f, 1u, f + 16, 2000000000ull, r);
                strata::kernels::copy_from_mapped(static_cast<float*>(o), static_cast<const float*>(hp), kN, r);
                OK(stream_synchronize(r));
            });
            if (i % 2) std::this_thread::sleep_for(std::chrono::microseconds(300));   // the reader's submission waits already
            OK(set_device(from));
            auto* x = static_cast<const float*>(d);
            strata::kernels::handoff_publish(static_cast<float*>(hp), x, 30000, x + 30000, 8000, x + 38000, 2000,
                                             static_cast<uint32_t*>(cnt), f, w, nullptr);
            OK(stream_synchronize(w));
            CHECK(*(volatile uint32_t*) f == 0u);   // another card's word: the host's to raise, as Verifier::run does
            *(volatile uint32_t*) f = 1u;
            reader.join();
            std::vector<uint32_t> g(v.size());
            OK(memcpy_sync(g.data(), o, size_t(kN) * 4, kDeviceToHost));
            for (size_t j = 0; j < v.size(); ++j) bad += g[j] != v[j];
        }
        std::printf("vk_multigpu_test: overlapped hand-off from card %d (%s): %zu wrong words in 200\n", from,
                    (set_device(1 - from), vulkan::host_gpu_coherent(f)) ? "GPU waits" : "host waits", bad);
        CHECK(bad == 0 && f[16] == 0u);
        for (Stream s : {w, r}) OK(stream_destroy(s));
        OK(host_unregister(hp)); munmap(hp, kPay); OK(free_host(hf)); OK(free_device(d)); OK(free_device(cnt)); OK(free_device(o));
    }

    // ---- one card's long submission must not hold the other's back, whatever memory the two have shared -----------
    for (int spin = 0; spin < 2; ++spin) {
        void *w = nullptr, *d = nullptr;
        Stream s = nullptr, q = nullptr;
        Event e = nullptr;
        OK(set_device(1 - spin)); OK(malloc_device_raw(&d, kMiB)); OK(stream_create(&q, kStreamNonBlocking));
        OK(set_device(spin)); OK(host_alloc_raw(&w, 4096, kHostAllocMapped)); OK(stream_create(&s, kStreamNonBlocking));
        std::memset(w, 0, 4096);
        OK(set_device(1 - spin)); OK(memcpy_async(d, w, 4096, kHostToDevice, q)); OK(stream_synchronize(q));   // shared once
        OK(set_device(spin));
        if (vulkan::host_gpu_coherent(w)) {
            strata::kernels::wait_flag_ge(static_cast<uint32_t*>(w), 1u, s);
            OK(event_create(&e, kEventDisableTiming)); OK(event_record(e, s));
            std::thread up([&] { std::this_thread::sleep_for(std::chrono::milliseconds(60)); *static_cast<volatile uint32_t*>(w) = 1u; });
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            OK(set_device(1 - spin));
            const auto t0 = std::chrono::steady_clock::now();
            OK(memset_async(d, 1, kMiB, q)); OK(stream_synchronize(q));
            const double ms = ms_since(t0);
            up.join();
            OK(set_device(spin)); OK(stream_synchronize(s)); OK(event_destroy(e));
            std::printf("vk_multigpu_test: a fill on card %d while card %d spins: %.2f ms\n", 1 - spin, spin, ms);
            CHECK(ms < 25.0);
        }
        for (Stream x : {s, q}) OK(stream_destroy(x));
        OK(free_host(w)); OK(free_device(d));
    }

    // ---- both cards at once, a thread each, eager work and a graph ------------------------------------------
    {
        std::vector<std::thread> th;
        for (int c = 0; c < 2; ++c)
            th.emplace_back([c] {
                OK(set_device(c));
                constexpr size_t kB = 8 << 20;
                void *d = nullptr, *e = nullptr, *h = nullptr;
                Stream s = nullptr;
                OK(malloc_device_raw(&d, kB)); OK(malloc_device_raw(&e, kB));
                OK(host_alloc_raw(&h, kB, 0));
                OK(stream_create(&s, kStreamNonBlocking));
                Graph g = nullptr;
                GraphExec x = nullptr;
                OK(begin_capture(s));
                OK(memcpy_async(e, d, kB, kDeviceToDevice, s));
                OK(poison_fill(d, kB, s));
                OK(end_capture(s, &g));
                OK(graph_instantiate(&x, g));
                OK(graph_destroy(g));
                size_t bad = 0;
                for (int i = 0; i < 60; ++i) {
                    const uint32_t seed = uint32_t(i * 2 + c);
                    fill(h, kB, seed);
                    OK(memcpy_async(d, h, kB, kHostToDevice, s));
                    OK(graph_launch(x, s));
                    OK(memcpy_async(h, e, kB, kDeviceToHost, s));
                    OK(stream_synchronize(s));
                    bad += wrong(h, kB, seed);
                    void* t = nullptr;   // allocations come and go on both cards meanwhile
                    OK(host_alloc_raw(&t, 1 << 20, kHostAllocMapped)); OK(free_host(t));
                    OK(malloc_device_raw(&t, 1 << 20)); OK(free_device(t));
                }
                CHECK(bad == 0);
                OK(graph_exec_destroy(x)); OK(stream_destroy(s));
                OK(free_host(h)); OK(free_device(d)); OK(free_device(e));
            });
        for (auto& t : th) t.join();
    }
    for (int c = 0; c < 2; ++c) { OK(set_device(c)); OK(device_synchronize()); }
    std::printf("vk_multigpu_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
