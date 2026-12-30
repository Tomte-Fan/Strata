// ncvk_dma.hpp - a decode step's missed experts over the copy queue, beside the products.
//
// nc_copy.comp copies missed slabs with shaders inside the MoE stage: it shares the cores with the products and it can only start once the
// layer is routed.  But a layer's routed experts read the state BEFORE its mixer, so the engine routes first (Engine::dma_route), and the
// copies have the time of the mixer, the shared expert and the resident experts' products:
//   compute queue   route, list the missed slabs in pinned memory | mixer | shared expert, resident experts | wait for the word | missed experts
//   this thread     reads the list, queues one copy a slab on the copy (SDMA) queue, then the word the compute queue waits for
// Which expert goes to which slot is decided as before (nc_moe_prep.comp, nc_moe_vdedup.comp), so the replies do not change.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ncvk_kernels.hpp"

namespace ncvk {

class DmaPlanner {
public:
    struct Block { uint64_t addr; uint8_t* ptr; size_t bytes; };  // a device allocation the slabs go to
    // `word`, `err`: pinned words; `rows`: pinned [layers][per_row] entries
    DmaPlanner(strata::gpu::Stream copy, uint32_t* word, uint32_t* err, CopyEnt* rows, int layers, int per_row, std::vector<Block> blocks,
               std::unordered_map<uint64_t, const uint8_t*> src, std::unordered_map<uint64_t, uint32_t> cut, bool split);
    ~DmaPlanner();
    // a layer about to be routed: its number (the value its word reaches; the low 24 bits are its entries' tag) and its entries.  post() hands
    // it to the thread, after the commands that write the entries were submitted
    uint32_t next() { return ++seq_; }
    static uint32_t tag(uint32_t seq) { return (seq & 0xFFFFFFu) | 0x800000u; }
    CopyEnt* row(int layer) const { return rows_ + static_cast<size_t>(layer) * per_row_; }
    void post(int layer, int n, uint32_t seq);
    // nc_wait.comp on the compute stream: until the layer's w1 parts are there (all false; only with split()), or all of its slabs
    void wait_on(Stream q, uint32_t seq, bool all) const;
    bool split() const { return split_; }
    bool uncached() const { return !atomic_; }  // the host sees the card's writes at once: no submit needed behind the list
    void check() const;                          // throws when a wait gave up or the thread failed
    // after a step (the compute stream is idle, so every copy has landed): the copy stream's finished submits are retired and their command
    // buffers used again.  Without it they pile up, and allocating the next one in the middle of a step can take a second
    void step_done();
    long copies() const { return n_copies_.load(); }

private:
    struct Job { int layer = 0, n = 0; uint32_t seq = 0; };
    void run();
    void plan(const Job& j);
    static constexpr uint32_t kJobs = 256;
    strata::gpu::Stream copy_;
    uint32_t *word_, *err_;
    CopyEnt* rows_;
    int per_row_;
    bool atomic_, split_;
    std::vector<CopyEnt> later_;                       // the layer's second parts
    bool copy(const CopyEnt& e, uint64_t off, uint32_t bytes);
    bool word(uint32_t v, bool copied);
    std::unordered_map<uint64_t, uint32_t> cut_;       // source slab -> where its w2 starts (16-byte aligned)
    std::vector<Block> blocks_;  // by address
    std::unordered_map<uint64_t, const uint8_t*> src_;
    uint32_t seq_ = 0;
    Job jobs_[kJobs];
    std::atomic<uint32_t> head_{0}, tail_{0};
    std::atomic<bool> stop_{false}, asleep_{false}, failed_{false};
    std::atomic<long> n_copies_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
};

}  // namespace ncvk
