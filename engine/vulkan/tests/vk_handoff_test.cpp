// vk_handoff_test - the verify window's CPU/GPU hand-off in one stream: the GPU rings a doorbell word, waits for a
// flag the CPU raises when it has seen the ring (kernels::wait_flag_ge), rings again, and so on - eagerly and as a
// captured graph, the way the engine replays its window.  With device-uncached pinned memory the waits are GPU spins
// (wait_spin.comp) and the whole exchange runs without a submit boundary; otherwise they are host callbacks.  Every
// wait is bounded on both sides, so a broken hand-off fails the test instead of hanging it.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

using namespace strata::gpu;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// the CPU side: for each step, wait (bounded) until the ring reaches step, then raise the flag to step
static void serve(volatile uint32_t* seq, volatile uint32_t* flag, int steps, std::atomic<int>* served) {
    for (int s = 1; s <= steps; ++s) {
        const auto t0 = std::chrono::steady_clock::now();
        while (*seq < uint32_t(s)) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                std::printf("serve: step %d never rang (seq %u)\n", s, *seq);
                return;
            }
        }
        *flag = uint32_t(s);
        served->store(s);
    }
}

static void exchange(Stream st, uint32_t* seq, uint32_t* flag, int steps) {
    for (int s = 1; s <= steps; ++s) {
        strata::kernels::doorbell_ring(seq, st);
        strata::kernels::wait_flag_ge(flag, uint32_t(s), st);
    }
    strata::kernels::doorbell_ring(seq, st);
}

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("vk_handoff_test: SKIP (no device)\n"); return 77; }
    void* hs = nullptr;
    void* hf = nullptr;
    CHECK(host_alloc_raw(&hs, 4096, kHostAllocMapped) == kSuccess);
    CHECK(host_alloc_raw(&hf, 4096, kHostAllocMapped) == kSuccess);
    auto* seq = static_cast<uint32_t*>(hs);
    auto* flag = static_cast<uint32_t*>(hf);
    std::printf("vk_handoff_test: the words are %s\n",
                vulkan::host_gpu_coherent(seq) ? "device-uncached (GPU waits)" : "cached (host-callback waits)");
    Stream st = nullptr;
    CHECK(stream_create(&st, kStreamNonBlocking) == kSuccess);
    constexpr int kSteps = 6;
    for (int pass = 0; pass < 2; ++pass) {   // 0: eager, 1: captured graph, launched twice
        GraphExec x = nullptr;
        if (pass == 1) {
            Graph g = nullptr;
            CHECK(begin_capture(st) == kSuccess);
            exchange(st, seq, flag, kSteps);
            CHECK(end_capture(st, &g) == kSuccess);
            CHECK(graph_instantiate(&x, g) == kSuccess);
            graph_destroy(g);
        }
        for (int launch = 0; launch < (pass == 1 ? 2 : 1); ++launch) {
            *(volatile uint32_t*) seq = 0;
            *(volatile uint32_t*) flag = 0;
            std::atomic<int> served{0};
            const auto t0 = std::chrono::steady_clock::now();
            std::thread cpu(serve, seq, flag, kSteps, &served);
            if (pass == 0) exchange(st, seq, flag, kSteps);
            else CHECK(graph_launch(x, st) == kSuccess);
            CHECK(stream_synchronize(st) == kSuccess);
            cpu.join();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("vk_handoff_test: %s%s: served %d of %d steps, final ring %u, %.2f ms\n",
                        pass == 0 ? "eager" : "graph", pass == 1 ? (launch == 0 ? " (1st)" : " (2nd)") : "",
                        served.load(), kSteps, *(volatile uint32_t*) seq, ms);
            CHECK(served.load() == kSteps);
            CHECK(*(volatile uint32_t*) seq == uint32_t(kSteps + 1));
        }
        if (x) graph_exec_destroy(x);
    }
    // A second stream on a queue of its own (the engine's DMA stream) copies while this one spins on a CPU flag: its
    // copy must land without waiting for the spin, or the engine's flag-B host function deadlocks against the window.
    if (vulkan::host_gpu_coherent(flag)) {
        Stream cs = nullptr;
        CHECK(stream_create(&cs, kStreamNonBlocking) == kSuccess);
        const bool own = vulkan::stream_own_queue(cs);
        constexpr size_t kBytes = 64u << 20;
        void* src = nullptr;
        void* dst = nullptr;
        CHECK(host_alloc_raw(&src, kBytes, kHostAllocMapped) == kSuccess);
        CHECK(malloc_device_raw(&dst, kBytes) == kSuccess);
        std::memset(src, 0x5a, kBytes);
        CHECK(stream_synchronize(st) == kSuccess);
        *(volatile uint32_t*) flag = 0;
        strata::kernels::wait_flag_ge(flag, 1u, st);   // the spin
        strata::kernels::doorbell_ring(seq, st);
        CHECK(stream_synchronize(cs) == kSuccess);     // nothing queued on cs: returns at once
        *(volatile uint32_t*) seq = 0;
        // the wait is recorded, not yet submitted: recording an event submits it (the spin starts on the card)
        Event ev = nullptr;
        CHECK(event_create(&ev, kEventDisableTiming) == kSuccess);
        CHECK(event_record(ev, st) == kSuccess);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(memcpy_async(dst, src, kBytes, kHostToDevice, cs) == kSuccess);
        CHECK(stream_synchronize(cs) == kSuccess);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const uint32_t rang = *(volatile uint32_t*) seq;   // 0: the spin was still running while the copy landed
        *(volatile uint32_t*) flag = 1;
        CHECK(stream_synchronize(st) == kSuccess);
        std::printf("vk_handoff_test: own queue %s; a 64 MiB upload beside a spinning window took %.2f ms (spin %s)\n",
                    own ? "yes" : "no", ms, rang == 0 ? "still waiting" : "already done");
        if (own) CHECK(ms < 1000.0 && rang == 0);
        // the same beside a spin, after one memory operation each: which of them makes the copy queue wait for it
        // a registered anonymous range, as the engine's expert arena: driver (GTT) memory placed under it
        constexpr size_t kReg = 512u << 20;
        void* reg = mmap(nullptr, kReg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(reg != MAP_FAILED);
        CHECK(host_register(reg, kReg, kHostRegisterPortable) == kSuccess);
        std::memset(reg, 0x33, kReg);
        // what 5: another stream's dispatch retires during the spin and its segment's descriptor pool is released -
        // destroyed, that made every later submit wait for the spin (the engine's window 3, 2026-12-05)
        Stream xs = nullptr;
        CHECK(stream_create(&xs, kStreamNonBlocking) == kSuccess);
        void* xw = nullptr;
        CHECK(malloc_device_raw(&xw, 4096) == kSuccess);
        // STRATA_TEST_SPIN_OPS=1,6: only those cases (a stalled case resets the GPU and every later case with it)
        const char* only = std::getenv("STRATA_TEST_SPIN_OPS");
        for (int what = 0; what < 7; ++what) {
            if (only && !std::strchr(only, char('0' + what))) continue;
            static const char* const names[] = {"nothing", "a device alloc", "a device free", "a mapped host alloc",
                                                "nothing, from the registered range", "a dispatch retired",
                                                "a dispatch recorded on a new stream (new command buffer and sets)"};
            Stream ns = nullptr;
            const void* from = what == 4 ? (const char*) reg + (300u << 20) : src;
            void* extra = nullptr;
            if (what == 2) CHECK(malloc_device_raw(&extra, 1u << 20) == kSuccess);
            CHECK(stream_synchronize(st) == kSuccess);
            *(volatile uint32_t*) flag = 0;
            *(volatile uint32_t*) seq = 0;
            if (what == 5) {   // queued ahead of the spin on the same queue: done by the time the spin runs
                strata::kernels::doorbell_ring(static_cast<uint32_t*>(xw), xs);
                Event xe = nullptr;
                CHECK(event_create(&xe, kEventDisableTiming) == kSuccess);
                CHECK(event_record(xe, xs) == kSuccess);   // submits it
                CHECK(event_synchronize(xe) == kSuccess);
                event_destroy(xe);
                // re-queue one that stays outstanding until the spin is running
                strata::kernels::doorbell_ring(static_cast<uint32_t*>(xw), xs);
                CHECK(event_create(&xe, kEventDisableTiming) == kSuccess);
                CHECK(event_record(xe, xs) == kSuccess);
                event_destroy(xe);
            }
            strata::kernels::wait_flag_ge(flag, 1u, st);
            strata::kernels::doorbell_ring(seq, st);
            CHECK(event_record(ev, st) == kSuccess);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const auto a0 = std::chrono::steady_clock::now();
            if (what == 5) (void) stream_query(xs);   // retires xs's segment: its descriptor pool is released now
            if (what == 1) CHECK(malloc_device_raw(&extra, 1u << 20) == kSuccess);
            if (what == 2) { CHECK(free_device(extra) == kSuccess); extra = nullptr; }
            if (what == 3) CHECK(host_alloc_raw(&extra, 4096, kHostAllocMapped) == kSuccess);
            if (what == 6) {   // recorded, not submitted: the driver memory is allocated beside the spin
                CHECK(stream_create(&ns, kStreamNonBlocking) == kSuccess);
                for (int k = 0; k < 300; ++k) strata::kernels::doorbell_ring(static_cast<uint32_t*>(xw), ns);
            }
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(memcpy_async(dst, from, 1u << 20, kHostToDevice, cs) == kSuccess);
            CHECK(stream_synchronize(cs) == kSuccess);
            const auto t2 = std::chrono::steady_clock::now();
            const uint32_t r2 = *(volatile uint32_t*) seq;
            *(volatile uint32_t*) flag = 1;
            CHECK(stream_synchronize(st) == kSuccess);
            std::printf("vk_handoff_test: beside a spin, after %s: op %.2f ms, then a 1 MiB upload %.2f ms (spin %s)\n",
                        names[what], std::chrono::duration<double, std::milli>(t1 - a0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count(), r2 == 0 ? "still waiting" : "done");
            if (what == 1 || what == 2) { if (extra) free_device(extra); }
            if (what == 3 && extra) free_host(extra);
            if (ns) { CHECK(stream_synchronize(ns) == kSuccess); stream_destroy(ns); }
            const double up_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            if (own) CHECK(up_ms < 1000.0 && r2 == 0);
        }
        // flag B's raise (Verifier::raise_flag_b_ordered): the copy queue writes the flag after its upload, and the
        // spin it releases sees the upload's bytes.  Refused for a stream on the runtime's queue and for device memory.
        if (own) {
            std::vector<uint32_t> pat(1u << 18);
            for (size_t i = 0; i < pat.size(); ++i) pat[i] = uint32_t(i * 2654435761u);
            std::memcpy(src, pat.data(), pat.size() * 4);
            CHECK(stream_synchronize(st) == kSuccess);
            *(volatile uint32_t*) flag = 0;
            *(volatile uint32_t*) seq = 0;
            strata::kernels::wait_flag_ge(flag, 7u, st);
            strata::kernels::doorbell_ring(seq, st);
            CHECK(event_record(ev, st) == kSuccess);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const uint32_t before = *(volatile uint32_t*) seq;
            CHECK(memcpy_async(dst, src, pat.size() * 4, kHostToDevice, cs) == kSuccess);
            const bool wrote = vulkan::stream_write_word(cs, flag, 7u);
            CHECK(wrote);
            if (!wrote) *(volatile uint32_t*) flag = 7;   // release the spin anyway
            CHECK(stream_synchronize(st) == kSuccess);     // the spin ended: the copy queue raised the flag
            CHECK(stream_synchronize(cs) == kSuccess);
            std::vector<uint32_t> back(pat.size());
            CHECK(memcpy_sync(back.data(), dst, back.size() * 4, kDeviceToHost) == kSuccess);
            const bool landed = std::memcmp(back.data(), pat.data(), pat.size() * 4) == 0;
            std::printf("vk_handoff_test: flag written by the copy queue: %s, spin %s before it, upload %s\n",
                        wrote ? "yes" : "NO", before == 0 ? "waiting" : "*** DONE ***", landed ? "landed" : "*** MISSING ***");
            CHECK(before == 0 && *(volatile uint32_t*) flag == 7u && *(volatile uint32_t*) seq != 0 && landed);
            CHECK(!vulkan::stream_write_word(nullptr, flag, 8u));                         // the runtime's queue
            CHECK(!vulkan::stream_write_word(cs, static_cast<uint32_t*>(xw), 8u));       // device memory
            CHECK(*(volatile uint32_t*) flag == 7u);
        }
        free_device(xw);
        stream_destroy(xs);
        CHECK(host_unregister(reg) == kSuccess);
        munmap(reg, kReg);
        free_device(dst);
        free_host(src);
        event_destroy(ev);
        stream_destroy(cs);
    }
    std::printf("vk_handoff_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
