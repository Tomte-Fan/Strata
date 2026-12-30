// ncvk_dma.cpp - see ncvk_dma.hpp.
#include "ncvk_dma.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <stdexcept>

#include "strata/gpu/vulkan.hpp"

namespace ncvk {

namespace gpu = strata::gpu;

DmaPlanner::DmaPlanner(gpu::Stream copy, uint32_t* word, uint32_t* err, CopyEnt* rows, int layers, int per_row, std::vector<Block> blocks,
                       std::unordered_map<uint64_t, const uint8_t*> src, std::unordered_map<uint64_t, uint32_t> cut, bool split)
    : copy_(copy), word_(word), err_(err), rows_(rows), per_row_(per_row), atomic_(!gpu::vulkan::host_gpu_coherent(word)), split_(split), cut_(std::move(cut)), blocks_(std::move(blocks)), src_(std::move(src)) {
    std::sort(blocks_.begin(), blocks_.end(), [](const Block& a, const Block& b) { return a.addr < b.addr; });
    *word_ = 0;
    *err_ = 0;
    std::fill(rows_, rows_ + static_cast<size_t>(layers) * per_row, CopyEnt{0, 0, 0, 0});  // (tag 0 is never a step's)
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (std::getenv("NCVK_DMA_TRACE")) std::fprintf(stderr, "[ncvk] dma: the wait polls with %s\n", atomic_ ? "atomics" : "loads");
    th_ = std::thread([this] { run(); });
}

DmaPlanner::~DmaPlanner() {
    stop_.store(true);
    { std::lock_guard<std::mutex> lk(mu_); }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void DmaPlanner::post(int layer, int n, uint32_t seq) {
    const uint32_t h = head_.load(std::memory_order_relaxed);
    while (h - tail_.load(std::memory_order_acquire) >= kJobs) _mm_pause();
    jobs_[h % kJobs] = Job{layer, n, seq};
    head_.store(h + 1, std::memory_order_seq_cst);
    if (asleep_.load(std::memory_order_seq_cst)) {
        { std::lock_guard<std::mutex> lk(mu_); }
        cv_.notify_one();
    }
}

void DmaPlanner::wait_on(Stream q, uint32_t seq, bool all) const { wait_word(q, word_, 2 * seq - (all ? 0u : 1u), err_, atomic_); }

void DmaPlanner::check() const {
    if (failed_.load() || *static_cast<volatile uint32_t*>(err_) != 0) throw std::runtime_error("the copies of a decode step's experts did not arrive (NCVK_DMA=0 copies them with shaders)");
}

void DmaPlanner::step_done() {
    while (tail_.load(std::memory_order_acquire) != head_.load(std::memory_order_relaxed)) _mm_pause();  // (the thread's last bookkeeping)
    if (gpu::stream_synchronize(copy_) != gpu::kSuccess) throw std::runtime_error("the copy queue failed");
}

void DmaPlanner::run() {
    using clk = std::chrono::steady_clock;
    auto idle = clk::now();
    for (uint32_t k = 0;; ++k) {
        const uint32_t t = tail_.load(std::memory_order_relaxed);
        if (t != head_.load(std::memory_order_acquire)) {
            plan(jobs_[t % kJobs]);
            tail_.store(t + 1, std::memory_order_release);
            idle = clk::now();
            continue;
        }
        if (stop_.load(std::memory_order_relaxed)) return;
        _mm_pause();
        // awake between the steps of an answer (a wake costs 20-40 us under load), asleep after 5 ms without one
        if ((k & 63) == 0 && clk::now() - idle > std::chrono::milliseconds(5)) {
            std::unique_lock<std::mutex> lk(mu_);
            asleep_.store(true, std::memory_order_seq_cst);
            cv_.wait(lk, [&] { return stop_.load() || head_.load(std::memory_order_seq_cst) != t; });
            asleep_.store(false);
            idle = clk::now();
        }
    }
}

// `bytes` of the entry's slab from `off` on, on the copy queue
bool DmaPlanner::copy(const CopyEnt& e, uint64_t off, uint32_t bytes) {
    const auto s = src_.find(e.src);
    auto b = std::upper_bound(blocks_.begin(), blocks_.end(), e.dst, [](uint64_t a, const Block& x) { return a < x.addr; });
    if (s == src_.end() || b == blocks_.begin() || e.dst + e.bytes > (b - 1)->addr + (b - 1)->bytes) {
        std::fprintf(stderr, "[ncvk] a missed expert's copy names memory that is not ours\n");
        return false;
    }
    --b;
    if (gpu::memcpy_async(b->ptr + (e.dst - b->addr) + off, s->second + off, bytes, gpu::kHostToDevice, copy_) == gpu::kSuccess) return true;
    std::fprintf(stderr, "[ncvk] a missed expert's copy was refused\n");
    return false;
}

// the word reaches v: from the copy queue behind the copies queued so far, or from here when there are none (the layer before has been
// waited for: no older write of the word is on its way)
bool DmaPlanner::word(uint32_t v, bool copied) {
    if (copied) {
        if (gpu::vulkan::stream_write_word(copy_, word_, v)) return true;
        std::fprintf(stderr, "[ncvk] the copy queue cannot write the word\n");
        return false;
    }
    *static_cast<volatile uint32_t*>(word_) = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

void DmaPlanner::plan(const Job& j) {
    if (failed_.load(std::memory_order_relaxed)) return;
    const uint32_t mix = tag(j.seq) * 2654435761u;
    const CopyEnt* r = row(j.layer);
    int copied = 0;
    later_.clear();
    const auto t0 = std::chrono::steady_clock::now();
    auto t1 = t0;
    uint32_t w1 = 0;
    for (int i = 0; i < j.n; ++i) {
        CopyEnt e;
        for (uint32_t k = 1;; ++k) {  // until entry i is a whole entry of this step (dma_ent in the shaders)
            const volatile CopyEnt& v = r[i];
            e.src = v.src; e.dst = v.dst; e.bytes = v.bytes; e.pad = v.pad;
            const uint32_t sl = static_cast<uint32_t>(e.src), sh = static_cast<uint32_t>(e.src >> 32), dl = static_cast<uint32_t>(e.dst), dh = static_cast<uint32_t>(e.dst >> 32);
            if (e.pad == (mix ^ sl ^ (sh * 3u) ^ (dl * 5u) ^ (dh * 7u) ^ (e.bytes * 11u))) break;
            _mm_pause();
            if (i == 0 && k == 400000 && std::getenv("NCVK_DMA_TRACE")) std::fprintf(stderr, "[ncvk] dma waits: step number %u, layer %d, the word is at %u after %.1f ms\n", j.seq, j.layer, *static_cast<volatile uint32_t*>(word_), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if ((k & 4095) == 0 && (stop_.load(std::memory_order_relaxed) || std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5))) {
                std::fprintf(stderr, "[ncvk] the list of a layer's missed experts did not come (layer %d, entry %d of %d, step number %u, the word is at %u)\n", j.layer, i, j.n, j.seq,
                             *static_cast<volatile uint32_t*>(word_));
                failed_.store(true);
                return;
            }
        }
        if (i == 0) { t1 = std::chrono::steady_clock::now(); w1 = *static_cast<volatile uint32_t*>(word_); }
        if (e.bytes == 0) continue;
        const auto c = split_ ? cut_.find(e.src) : cut_.end();
        const uint32_t cut = c != cut_.end() ? std::min(c->second, e.bytes) : e.bytes;
        if (!copy(e, 0, cut)) { failed_.store(true); return; }
        if (cut < e.bytes) { e.pad = cut; later_.push_back(e); }
        ++copied;
    }
    if (split_ && copied > 0 && !word(2 * j.seq - 1, true)) { failed_.store(true); return; }
    for (const CopyEnt& e : later_) if (!copy(e, e.pad, e.bytes - e.pad)) { failed_.store(true); return; }
    if (!word(2 * j.seq, copied > 0)) { failed_.store(true); return; }
    n_copies_.fetch_add(copied, std::memory_order_relaxed);
    static const bool trace = std::getenv("NCVK_DMA_TRACE") != nullptr;
    if (trace && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(60)) {
        static const auto t00 = t0;
        const auto t2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[ncvk] dma slow at %.1f ms: step number %u, layer %d, %d copies, the list came after %.0f us (the word was at %u then, now at %u), queued in %.0f us\n", std::chrono::duration<double, std::milli>(t0 - t00).count(), j.seq, j.layer, copied,
                     std::chrono::duration<double, std::micro>(t1 - t0).count(), w1, *static_cast<volatile uint32_t*>(word_), std::chrono::duration<double, std::micro>(t2 - t1).count());
    }
}

}  // namespace ncvk
