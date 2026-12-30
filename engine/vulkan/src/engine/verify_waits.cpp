// src/engine/verify_waits.cpp - the verify window's hand-off waits on Vulkan: kernels::wait_flag_ge,
// wait_flag_ge_or, wait_handoff, wait_flag_ge_stamped and doorbell_wait.
//
// THE CUDA SPINS A KERNEL on a mapped host word.  On this backend that cannot work: the
// imported pages are host-CACHED, so a polling dispatch reads its own cached line, never sees the CPU's write, and
// is killed at the driver's limit.  A HOST CALLBACK is the shape that remains: `launch_host_func` records it, and
// the runtime's kHostFn arm submits and DRAINS before calling it - CUDA's own "a host function runs after the
// stream's preceding work" - then the callback spins on the same word, on the host, where the CPU's write is
// visible by construction.  The CPU pool works from its own threads, so the caller blocking here is the same
// blocking the CUDA's stream has.
//
// `wait_flag_ge` is the per-token call, so its argument is cached per (word, value); the rarer shapes own theirs.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;

struct WaitArg {
    const uint32_t* flag = nullptr;    // the word to wait on
    const uint32_t* seq = nullptr;     // doorbell_wait: hit when *flag == *seq (re-read every pass)
    const uint32_t* skip = nullptr;    // wait_flag_ge_or: return at once when *skip == value
    uint32_t value = 0;
    uint32_t* err = nullptr;           // wait_handoff's timeout word (mapped host)
    unsigned long long timeout_ns = 0;
    unsigned long long* t_in = nullptr;
    unsigned long long* t_out = nullptr;
};

unsigned long long now_ns() {
    return (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void spin_fn(void* a) {
    auto* w = static_cast<WaitArg*>(a);
    const unsigned long long t0 = now_ns();
    if (w->t_in != nullptr) *w->t_in = t0;
    if (w->skip != nullptr && *(volatile const uint32_t*) w->skip == w->value) {   // the stage was skipped
        if (w->t_out != nullptr) *w->t_out = now_ns();
        return;
    }
    // EVERY wait is bounded.  CUDA's waits are ASYNC kernels: the host keeps running while the GPU spins, so an
    // unbounded spin costs nothing but a busy SM.  Here the spin runs on the thread that is replaying the graph,
    // and the flag it waits for is raised by the engine's own service thread - so an unbounded spin that starts
    // before the raise DEADLOCKS until the engine's #267 timeout kills the window.  A bounded spin turns that
    // into a slow window, which is strictly better than a dead one; the bound is generous (30 s) and the
    // wait_handoff caller still gets its own, shorter timeout.
    constexpr unsigned long long kSpinBoundNs = 30ull * 1000ull * 1000ull * 1000ull;
    const unsigned long long bound = w->timeout_ns != 0 ? w->timeout_ns : kSpinBoundNs;
    for (;;) {
        const uint32_t f = *(volatile const uint32_t*) w->flag;
        if (w->seq != nullptr ? f == *(volatile const uint32_t*) w->seq : f >= w->value) break;
        if (now_ns() - t0 > bound) {
            if (w->err != nullptr) *(volatile uint32_t*) w->err = 1u;
            break;
        }
    }
    if (w->t_out != nullptr) *w->t_out = now_ns();
}

// THE GPU SPIN (wait_spin.comp), when every word the wait reads is in device-uncached pinned memory: the stream waits
// on the card, so the window's commands keep flowing in one submit.  The host callback drained the queue before every
// wait - ~300 drains a round on the flagship model, the GPU idle through each round trip.  STRATA_VK_GPU_WAITS=0
// keeps the callbacks.  The bound: ~1 us a poll over PCIe, so 20M polls is ~20 s, under the 30 s of spin_fn and the
// 60 s job timeout of the compute ring the runtime picks (the graphics ring's is 10 s: a CPU stalled that long - a
// debugger attached - reset the card with the window's wait still spinning, 2026-12-05).
bool gpu_wait(const char* what, WaitArg* w, void* stream) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_GPU_WAITS"); return !(e && e[0] == '0'); }();
    static const bool log = std::getenv("STRATA_VK_WAIT_LOG") != nullptr;
    if (log)
        std::fprintf(stderr, "vk wait %s flag %p value %u seq %p skip %p err %p: coherent %d%d%d%d\n", what,
                     (const void*) w->flag, w->value, (const void*) w->seq, (const void*) w->skip, (const void*) w->err,
                     int(strata::gpu::vulkan::host_gpu_coherent(w->flag)), int(!w->seq || strata::gpu::vulkan::host_gpu_coherent(w->seq)),
                     int(!w->skip || strata::gpu::vulkan::host_gpu_coherent(w->skip)), int(!w->err || strata::gpu::vulkan::host_gpu_coherent(w->err)));
    if (!on || w->t_in != nullptr || w->t_out != nullptr) return false;
    using strata::gpu::vulkan::host_gpu_coherent;
    if (strata::gpu::vulkan::is_host_wait_only(w->flag)) return false;
    if (!host_gpu_coherent(w->flag) || (w->seq && !host_gpu_coherent(w->seq)) ||
        (w->skip && !host_gpu_coherent(w->skip)) || (w->err && !host_gpu_coherent(w->err)))
        return false;
    static strata::gpu::vulkan::PerCardOnce<strata::gpu::vulkan::Pipeline> per_card;
    const strata::gpu::vulkan::Pipeline pipe = per_card.get([] {
        for (int i = 0; i < strata::gpu::vulkan::shader_count(); ++i)
            if (std::strcmp(strata::gpu::vulkan::shader_info(i).name,
                            strata::gpu::vulkan::cached_waits() ? "wait_spin_atomic" : "wait_spin") == 0) {
                std::string err;
                return strata::gpu::vulkan::pipeline_module(i, err);
            }
        return strata::gpu::vulkan::Pipeline(nullptr);
    });
    if (pipe == nullptr) return false;
    static std::mutex mu;   // two stages' windows may be recorded at once
    std::lock_guard<std::mutex> lk(mu);
    // A wait that gives up (its poll bound, ~5 s on the RX 7900 XTX) lets the stream go on as if the flag had come: the
    // window then finishes on stale words and the host only sees a ring that never came.  The wait writes which one it
    // was to these mapped words (wait_spin.comp), and the process says so at exit.
    struct Dbg {
        uint32_t* words[strata::gpu::vulkan::kCardSlots] = {};   // each card's own memory
        std::vector<std::string> tags;
        ~Dbg() {
            for (const uint32_t* w : words) {
                if (w == nullptr || w[3] == 0) continue;
                const uint32_t t = w[0];
                std::fprintf(stderr, "strata vulkan: %u GPU wait(s) gave up; the last: %s, waited for %u, read %u\n", w[3],
                             t >= 1 && t <= tags.size() ? tags[t - 1].c_str() : "a wait recorded after the first 65536", w[1], w[2]);
            }
        }
    };
    static Dbg dbg;
    uint32_t*& words = dbg.words[strata::gpu::vulkan::card()];
    if (words == nullptr) {
        void* p = nullptr;
        if (strata::gpu::host_alloc_raw(&p, 64, 0) == kSuccess && p != nullptr) {
            words = static_cast<uint32_t*>(p);
            std::memset(words, 0, 64);
        }
    }
    // the waits a captured window records are tagged once; eager waits keep coming in a long session, so past the
    // first 65536 the tag says only "later"
    uint32_t tag_no = 0xFFFFFFFEu;
    if (dbg.tags.size() < 65536) {
        char tag[160];
        std::snprintf(tag, sizeof tag, "#%zu %s flag %p value %u skip %p", dbg.tags.size(), what, (const void*) w->flag,
                      w->value, (const void*) w->skip);
        dbg.tags.emplace_back(tag);
        tag_no = uint32_t(dbg.tags.size() - 1);
    }
    struct { uint32_t mode, value, has_skip, has_err, max_iter, tag; } pc{
        w->seq != nullptr ? 1u : 0u, w->value, w->skip != nullptr ? 1u : 0u, w->err != nullptr ? 1u : 0u,
        w->timeout_ns != 0 ? uint32_t(std::min<unsigned long long>(w->timeout_ns / 1000ull + 1ull, 20000000ull)) : 20000000u,
        tag_no};
    const void* dbg_bind = words != nullptr ? static_cast<const void*>(words) : static_cast<const void*>(w->flag);
    const void* binds[5] = {w->flag, w->seq ? w->seq : w->flag, w->skip ? w->skip : w->flag, w->err ? (const void*) w->err : w->flag,
                            dbg_bind};
    strata::gpu::vulkan::Grid g, l;
    g.x = 1; l.x = 1;
    const Error e = strata::gpu::vulkan::dispatch((Stream) stream, pipe, &pc, sizeof pc, binds, 5, g, l);
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: recording the GPU wait failed (%d)\n", what, int(e));
        std::exit(1);
    }
    return true;
}

void record(const char* what, WaitArg* w, void* stream) {
    if (gpu_wait(what, w, stream)) return;
    const Error e = strata::gpu::launch_host_func((Stream) stream, spin_fn, w);
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: recording the wait failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

}  // namespace

// verify_kernels.cu:1331
void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    if (flag == nullptr) return;
    static std::mutex mu;
    static std::map<std::pair<const uint32_t*, uint32_t>, WaitArg*> cache;
    const auto key = std::make_pair(flag, value);
    std::unique_lock<std::mutex> lk(mu);
    auto it = cache.find(key);
    WaitArg* w = it != cache.end() ? it->second : nullptr;
    if (w == nullptr) {
        w = new WaitArg();
        w->flag = flag;
        w->value = value;
        cache.emplace(key, w);
    }
    lk.unlock();
    record("wait_flag_ge", w, stream);
}

// verify_kernels.cu:1638 - returns at once when *skip == value (the stage was skipped)
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    if (flag == nullptr) return;
    auto* w = new WaitArg();
    w->flag = flag;
    w->value = value;
    w->skip = skip;
    record("wait_flag_ge_or", w, stream);
}

// verify_kernels.cu:1352 - bounded: after timeout_ns, *err = 1 and the wait gives up (0: no bound)
void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    if (flag == nullptr) return;
    auto* w = new WaitArg();
    w->flag = flag;
    w->value = value;
    w->err = err;
    w->timeout_ns = timeout_ns;
    record("wait_handoff", w, stream);
}

// verify_kernels.cu:1389 - the same wait, with a clock as it starts and as it returns (the HOST's clock: the
// waiting is the host's here, where the CUDA reads the device's %globaltimer)
void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    if (flag == nullptr) return;
    auto* w = new WaitArg();
    w->flag = flag;
    w->value = value;
    w->t_in = t_in;
    w->t_out = t_out;
    record("wait_flag_ge_stamped", w, stream);
}

// elementwise.cu:217 - spin until *flag == *seq, the sequence re-read every pass
void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    auto* w = new WaitArg();
    w->flag = d_flag;
    w->seq = d_seq;
    record("doorbell_wait", w, stream);
}

}  // namespace strata::kernels
