#pragma once
// =============================================================================
// ncvk_engine.hpp - NemoChonk-Nano-95B-A7B forward pass on Vulkan (AMD Radeon, Mesa RADV), from .strata v3.1 packs.
// A port of the Intel SYCL engine ncsy (engine/src/nemochonk/sycl/ncsy): same structure, same kernels (as GLSL, nemochonk/shaders), the
// device runtime of the Vulkan engine (strata::gpu) in place of the SYCL queues.
// Trunk weights live in VRAM; routed experts are VRAM-resident when they fit (hottest first by the pack's p_hit), the rest sit in a pinned
// RAM tier (read by the decode kernels in place, copied to scratch slots for a prompt chunk) or are read from the mapped pack on a miss.
// =============================================================================
#include "ncvk_dma.hpp"
#include "ncvk_kernels.hpp"

#include <memory>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ncvk {

namespace gpu = strata::gpu;

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline int code_of(const std::string& f) {
    if (f == "S8_K") return C_S8K;
    if (f == "S6_K") return C_S6K;
    if (f == "S5_K") return C_S5K;
    if (f == "S4_K") return C_S4K;
    if (f == "S3_K") return C_S3K;
    if (f == "S2_K") return C_S2K;
    if (f == "S2_E8P") return C_E8P;
    if (f == "MXFP4") return C_MXFP4;
    if (f == "BF16") return C_BF16;
    if (f == "F32") return C_F32;
    if (f == "U8") return 21;
    return -1;
}

// the SYCL queue calls the engine and the serve loop make, on a gpu::Stream: q.memcpy(d, s, n)[.wait()], q.memset(p, v, n), q.wait()
struct DevQueue {
    gpu::Stream s = nullptr;
    DevQueue& memcpy(void* d, const void* src, size_t n) {
        if (n && gpu::memcpy_async(d, src, n, gpu::kCopyDefault, s) != gpu::kSuccess) throw std::runtime_error("copy failed");
        return *this;
    }
    DevQueue& memset(void* p, int v, size_t n) {
        if (n && gpu::memset_async(p, v, n, s) != gpu::kSuccess) throw std::runtime_error("memset failed");
        return *this;
    }
    void wait() {
        if (gpu::stream_synchronize(s) != gpu::kSuccess) throw std::runtime_error(std::string("device error: ") + gpu::error_string(gpu::get_last_error()));
    }
    operator gpu::Stream() const { return s; }
};

struct Tensor {
    std::string name;
    int code = -1, rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;  // off: relative to section 1 start
    bool fwht = false;
    bool repack = false;  // S8_K repacked at load into C_S8R (t.code / t.bytes already describe the device layout)
    const uint8_t* host = nullptr;
    uint8_t* dev = nullptr;
};

struct ExpertEntry {  // 32 B, same as StrataExpertEntryV11
    uint16_t expert_id;
    uint8_t w1_code, w2_code;
    uint16_t cluster, flags;
    uint64_t body_off;
    uint32_t body_bytes, w2_off, aux0, aux1;
};
static_assert(sizeof(ExpertEntry) == 32);

struct MappedFile {
    const uint8_t* p = nullptr;
    uint64_t size = 0;
    bool open(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st;
        fstat(fd, &st);
        size = static_cast<uint64_t>(st.st_size);
        void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        p = static_cast<const uint8_t*>(m);
        return true;
    }
};

// Ask the kernel for the pages of [p, p + n) of a mapped file now, before they are copied: the experts are copied hottest first, scattered
// over the file, where a page fault reads at most its own 64-128 KiB.  Pages already in memory are only looked up.  NCVK_WILLNEED=0: off.
// The model file out of every cache, RX 7900 XTX, up to "load done": 22.2 and 21.7 s -> 19.4 and 19.1 s (2026-12-29).
inline void map_willneed(const uint8_t* p, size_t n) {
    static const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    static const bool off = [] { const char* e = std::getenv("NCVK_WILLNEED"); return e && e[0] == '0'; }();
    if (off || n == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(pg - 1);
    (void)madvise(reinterpret_cast<void*>(a), reinterpret_cast<uintptr_t>(p) + n - a, MADV_WILLNEED);
}

struct Opts {
    std::string pack, idx;
    int max_ctx = 32768;
    int chunk = 0;                // prompt chunk (rows per pass); 0: chosen at load (Engine::load, after the trunk is on the card)
    double ram_gib = -1;          // pinned RAM tier for non-resident experts (-1: available RAM - 8 GiB)
    // VRAM kept free beside the pool (activations and KV are allocated before it): runtime + driver headroom.  0.6 GiB: through the server
    // (four prompts, 256 tokens) the 6900 XT 49.2-49.3 -> 49.8 tok/s, the 7900 XTX 91.5-92.5 -> 92.2-92.8, the 9070 XT --speed decode
    // 55.5 -> 56.3; at 0.4 the 6900 XT fell to 48.3 (the driver then places buffers outside VRAM).  --reserve-gib X sets it.
    int logit_rows = 64;         // the most rows of logits a call asks for (the server: a verify window's)
    double reserve_gib = -1;      // (-1: 0.6, or 0.2 on a card nothing else uses; Engine::load)
    double pool_gib = -1;         // expert pool cap (-1: all that fits)
    double vram_gib = 0;          // total VRAM budget cap (0: the whole card): the expert pool gets what is left of it after the trunk and state
    bool prof = false;
    bool spec_sampled = false;    // a drafting server drafts sampled requests too (NCVK_SPEC_SAMPLED=1): the same tokens as without, for the same seed
    bool spec = false;            // speculative decoding: the GDP history (kHistSlots states a layer) and the verify window's buffers
    std::string dmtp5;            // the DMTP-5 drafter's shard (ncvk_mtp.cpp; turns spec on); loaded before the expert pool is sized
    int mtp_depth = 0;            // drafts a cycle at most (0: the drafter's default, 3)
    float dcut = -1.f;            // a chained draft only after one with at least this probability (< 0: the drafter's default, 0.35)
    // LOSSY verify windows (--dmtp5-lossy or NCVK_WIN_LOSSY=1; off by default): a window's S8R trunk products take its rows in one pass
    // with int8 activations (gemv_rows_q8) instead of each row in the decode step's order, so a window costs less but its rows are not
    // the plain decode's bits: the drafted answer is no longer the plain answer.  Plain decode steps do not change.
    bool lossy = false;
};

struct Prof {
    std::map<std::string, double> t;
    std::map<std::string, long> n;
};

// small persistent thread pool: run(n, f) calls f(0..n-1) on the workers and the caller, returns when all are done
struct Pool {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, cv_done;
    std::function<void(int)> fn;
    std::atomic<int> next{0};
    int n = 0, active = 0;
    uint64_t gen = 0;
    bool stop = false;
    explicit Pool(int nthreads) {
        for (int i = 0; i < nthreads; ++i) th.emplace_back([this] { loop(); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; ++gen; }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    void work() {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n) break;
            fn(i);
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
            }
            work();
            {
                std::lock_guard<std::mutex> lk(mu);
                --active;
            }
            cv_done.notify_all();
        }
    }
    void run(int count, std::function<void(int)> f) {
        if (count <= 0) return;
        if (count == 1) { f(0); return; }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(f);
            n = count;
            next.store(0);
            active = static_cast<int>(th.size());  // every worker acknowledges every run
            ++gen;
        }
        cv.notify_all();
        work();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return active == 0; });
    }
};

bool promo_pipe_wanted(double free_gib_after_fixed);  // ncvk_engine.cpp: the pipelined admissions are wanted (Engine::promo_pipe)
// S8_K superblocks [N][K] -> the engine's S8R (int8 [N][K], then fp16 group scales [N][K/64]); ncvk_engine.cpp
void repack_s8k(const uint8_t* src, int N, int K, uint8_t* dst);
struct MtpState;                                       // ncvk_mtp.hpp

class Engine {
public:
    DevQueue q;   // compute stream (in order)
    DevQueue qc;  // copy stream (host -> VRAM expert streaming)
    Opts o;
    MappedFile mf;
    uint64_t sec[6][2]{};
    std::vector<int> lids, moe_lids;
    std::unordered_map<std::string, Tensor> tens;
    std::vector<ExpertEntry> ents;  // [28*512]
    std::vector<float> prior;       // residency prior per expert (STRP prior, Section 2)
    // the VRAM pool's first experts: by prior per byte (1, the default: more slots of the small slabs, more expected hits a GiB) or by
    // prior (NCVK_SEED=0, the order before 2026-12-23).  seed_rank[g]: the expert's place in that order (-1: none)
    int seed_mode = 1;
    std::vector<int> seed_rank;
    std::string manifest_text;      // Section 0 JSON (manifest path only)
    const uint8_t* sec4 = nullptr;
    uint8_t* e8p = nullptr;
    int D = 3072, V = 262144;
    Prof prof;

    // expert residency
    std::vector<uint8_t*> exp_dev;  // per (slot*512+e): device pointer or null
    static constexpr int kScratch = 64;  // two banks of 32 expert slots (prefill rounds) / the first 10 slots (decode)
    uint8_t* scratch[kScratch] = {};
    int nring = kScratch;                // slots of the scratch block (>= kScratch): a prompt chunk's streamed experts take all of them
    int nstep = kScratch;                // the decode step's miss ring: its first nstep slots (kScratch <= nstep <= nring; the rest: kLoanRing)
    uint8_t* pin[kScratch] = {};         // pinned host staging, one slot per scratch slot
    Tile* tiles_d = nullptr;
    Tile* tiles_h = nullptr;
    float *y1 = nullptr, *xall = nullptr;
    // matrix product Y[M][N] = X[M][K] . W[N][K]^T
    void mm(int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
        if (vexact && M >= 2 && M <= kHistSlots) {  // a verify window: every row as the decode step computes it
            if (vlossy && gemv_rows_q8(q, code, W, N, K, X, Y, M, lq_x, lq_s)) return;  // (a lossy window: its rows in one pass, int8 activations)
            if (gemv_rows(q, code, W, N, K, X, Y, M)) return;
            for (int m = 0; m < M; ++m) gemv(q, code, W, N, K, X + static_cast<size_t>(m) * K, Y + static_cast<size_t>(m) * N, 1);
            return;
        }
        if (M >= 16 && mm_dense(q, code, W, N, K, X, Y, M)) return;
        gemv(q, code, W, N, K, X, Y, M);
    }
    uint8_t *rf1_d = nullptr, *rf2_d = nullptr;
    size_t tiles_cap = 0;
    struct Pool* pool = nullptr;
    // dst (not null): slab i goes to dst[i] when that is not null (a decode cache slot: Engine::pp_admit), else to its scratch slot
    void stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, gpu::Event done, const std::vector<uint8_t*>* dst = nullptr);
    std::vector<gpu::Event> ev_round, ev_copy_round;  // prefill MoE: per round, its kernels done / its expert copies done
    gpu::Event ev_dec = nullptr;                      // decode MoE: the staged misses landed
    size_t scratch_bytes = 0;
    int scratch_next = 0;
    bool uniform_flags = false;
    MultiItem *items_d = nullptr, *items_h = nullptr;
    float *xin10 = nullptr, *h10 = nullptr;
    long n_hit = 0, n_miss = 0, n_ram_hit = 0, n_disk_hit = 0;
    // no-sync decode (every non-resident expert is in pinned host RAM): device table, flags and hit counters
    ExpDev* ed_d = nullptr;
    uint8_t *f1_d = nullptr, *f2_d = nullptr;
    uint8_t* ones_d = nullptr;  // 32 flags of 1 (rotate): the routed input rotated once before nc_moe_prep (hits-first order)
    uint32_t* cnt_d = nullptr;
    bool async_ok = false;
    void fold_counters();
    // decode expert cache (promote_step in ncvk_engine.cpp)
    struct Slot { uint8_t* ptr; uint32_t bytes; int expert; uint64_t last; uint64_t used = 0; };  // last: its key in `lru`; used: the last step that read it
    std::vector<Slot> slots;
    std::vector<int> exp_slot;                                       // per expert: its slot, or -1
    std::map<uint32_t, std::set<std::pair<uint64_t, int>>> lru;      // per slot size: (cache_key, slot)
    ExpDev* ed_h = nullptr;                                          // the directory in pinned host memory (null: device copy, no cache)
    int32_t *hist_d = nullptr, *hist_h = nullptr;                    // the decode step's routed ids [moe layer][10], then their scratch slots
    CopyEnt* ring_ents = nullptr;                                    // the miss ring (MissRing): the layer's copy entries and the step's counter
    uint32_t* ring_cnt = nullptr;
    bool hist_ready = false;
    // PIPELINED ADMISSIONS (hits-first decode, NCVK_PROMO_PIPE=0: off): a step's misses take one half of the miss ring, alternating, and the
    // copies that admit the last step's misses into the cache (from the other half) run in the step itself: MoE layer i's beside layer
    // i - 1's PCIe copy (promo_h[i]), layer 0's before the step, instead of all of them before the step
    bool pipe_wanted = false;           // promo_pipe_wanted() at the ring's setup
    bool promo_pipe = false;
    int ring_half = 0;                  // the half the current (or last) decode step took
    CopyEnt* promo_h = nullptr;         // [moe layer][promo_w] admission copies of the step (pinned; bytes 0: none)
    int promo_w = 10;                   // admissions a layer and step: 10, or 80 with Opts::spec (a verify window misses up to 80 a layer)
    int promo_fill = 10;                // with Opts::spec: the entries the fullest row of the step holds (the copy launches take that many)
    int promo_n() const { return o.spec ? promo_fill : 10; }
    int ring_base() const { return promo_pipe ? ring_half * (nstep / 2) : 0; }
    int ring_slots() const { return promo_pipe ? nstep / 2 : nstep; }
    uint64_t tick_no = 0;
    double cache_heat = 0, heat_now = 0;  // NCVK_CACHE_HEAT=H (tokens; 0: LRU); the tokens decoded so far
    std::vector<double> heat;             // per expert (heat_add)
    void heat_add(int g);
    uint64_t cache_key(int g) const;
    int max_promote = 32;
    long n_promoted = 0;
    gpu::Event ev_hist = nullptr;
    static constexpr int kFlushEv = 48;
    gpu::Event ev_flush[kFlushEv] = {};  // the decode step's mid-step submits (one event per submit point of the step)
    void init_cache();
    void promote_step();
    // PROMPT-END ADMISSIONS (NCVK_PP_ADMIT=K, 0: off; 80 by default): the last chunk of a prompt admits up to K of each MoE layer's missed
    // experts into the decode cache: the last row's experts first, then the ones more of the chunk's last pp_admit_rows rows used.  Their
    // slabs are copied over PCIe into a cache slot instead of a scratch slot (the copy the prompt makes anyway), the prompt's products read
    // them there.  The answer's first decode steps route much as the prompt's last rows did; without it they miss and copy those experts
    // over PCIe again
    int pp_admit = 80;
    int pp_admit_rows = 32;             // (NCVK_PP_ADMIT_ROWS) the candidates: the experts of the chunk's last rows
    int pp_admit_pct = 50;              // (NCVK_PP_ADMIT_PCT) the victims: among the oldest this percent of the layer's slots
    bool pp_last = false;               // (the server) this chunk is the prompt's last but for the few tokens after its checkpoint: it admits
    bool pp_admit_now = false;          // this prompt chunk is the last one: its MoE layers admit
    // only a prompt read from position 0 (reset sets it; the server clears it when it resumes from a checkpoint): a resumed conversation's
    // answer runs on the experts its last answer left in the cache.  RX 9070 XT, --spec 1, admitting on resumed prompts too: a 4-turn
    // conversation 109.0-109.2 -> 108.4-108.9 tok/s, regenerate 98.6-99.1 -> 97.5-98.5 (2026-12-23)
    bool pp_fresh = true;
    long n_pp_admitted = 0;
    // a cache slot for expert g (layer slot * 512 + id): the next LRU slot of its size that the current tick has not used and that is free
    // or holds an expert of g's own layer not in `busy` (the experts of that layer the running chunk reads); its old expert goes back to RAM.
    // Null: none
    uint8_t* take_slot(int g, const std::vector<std::vector<int32_t>>* busy);
    int adm_layer = -1;  // take_slot's victim list: for this layer, tick and slot size
    uint64_t adm_tick = 0;
    uint32_t adm_bytes = 0;
    std::vector<int> adm_victims;
    size_t adm_vi = 0;
    size_t pool_bytes = 0, trunk_bytes = 0, ram_bytes = 0;
    int n_ram = 0;
    std::vector<uint8_t*> exp_host;  // per expert: pinned RAM copy (RAM tier) or null
    int n_resident = 0;

    // SPECULATIVE DECODING (Opts::spec).  A verify window runs T = 2..kHistSlots tokens (the last fed token, then the drafts) through the
    // trunk at once with every product and reduction done as the decode step does it for one token (vexact: nc_gemv1m.comp, the hist GDP
    // conv, per-row decode attention, nc_moe_vprep.comp + the decode expert products, the fused state norm), so row t's logits equal the
    // decode step's bit for bit and the greedy answer does not change.  The GDP layers store their state after every token (record_hist);
    // a partial accept copies the state after the last accepted token back in one launch (rollback); the DSA caches only need `past`.
    static constexpr int kHistSlots = 8;
    bool vexact = false;
    bool vlossy = false;                                // (Opts::lossy) the window in progress is a lossy one (Engine::mm)
    uint8_t* lq_x = nullptr;                            // (Opts::lossy) a window product's int8 activation rows [kHistSlots][K max]
    float* lq_s = nullptr;                              // and their scales, one a run of 16
    bool record_hist = false;
    bool win_rows_moe = false;                          // the last window's MoE took the rows path (it fills the expert cache's history)
    // the window's experts grouped by expert (nc_moe_vdedup.comp, nc_multi2t.comp; NCVK_WIN_NODEDUP=1: one item a token and expert)
    VItem* vitems_d = nullptr;                          // [2][80]
    int32_t *whist_d = nullptr, *whist_h = nullptr;     // [moe layer][160]: the window's routed ids [80], then their ring slots [80]
    bool hist_win = false;
    bool win_dedup = true;                              // the last window's MoE took the grouped path                              // the cache's history to read is the window's (whist_h), not a step's (hist_h)
    // ring_cnt[8] (Opts::spec): [0] the step's ring slots taken, [1] the layer's item count, [2] layer-ring slots, [3] misses read from pinned
    // RAM, [4..5] the layer ring's address, [6] layer-ring copies, [7] items (the last three: statistics).  The LAYER RING is the prompt's
    // expert scratch (y1), free during a window: a miss past the step's ring is copied there and computed, and the next layer reuses it.
    int n_lring = 0;
    // window statistics (NCVK_WIN_STATS=1; a read after every window): windows, routed pairs, items, misses, layer-ring copies, RAM reads
    bool win_stat = false;
    double ws[7] = {};
    uint32_t ws_prev[16] = {};
    // LENT SLOTS (NCVK_WIN_LEND=0: off; lend_init).  A window's misses beyond the step's ring went to the layer ring, and the expert cache
    // never admitted them: a drafting answer kept a colder cache than plain decode (RX 9070 XT, a conversation of file copies: 662 misses a
    // window of 7.7 rows, 96 admitted).  Before a window the host lends each MoE layer and size class about as many least recently used
    // slots of the cache as it missed lately (slots the last step used are not lent); their experts leave the directory; a missed slab of that layer and size is copied over PCIe
    // straight into a lent slot and computed from there (nc_moe_vdedup.comp).  After the window a used slot keeps its new expert (admitted
    // without a copy), an unused one gets its old expert back.  The experts' bits do not change, only where the window reads them.
    int lend_k = 0, lend_c = 0, lend_stride = 0;
    std::vector<uint32_t> lend_bytes;  // [C] the classes' slab sizes
    std::vector<int> lend_kc;          // [C] a table row's length
    uint8_t* lend_tab = nullptr;       // pinned: the table nc_moe_vdedup.comp reads (header, then addr[layer][C][K])
    uint32_t *lend_cnt_d = nullptr, *lend_cnt_h = nullptr;  // [layer][C] takes
    int32_t *lend_rec_d = nullptr, *lend_rec_h = nullptr;   // [layer][C][K] the expert that took a slot
    struct Lent { int slot, expert; uint64_t last; };
    std::vector<Lent> lent;            // [layer][C][K] (slot -1: none)
    bool lend_live = false;
    double ls_lent = 0, ls_used = 0, ls_win = 0, ls_want = 0, ls_demand = 0;  // statistics
    void lend_init();
    std::vector<double> lend_rate;     // [layer][C] misses a window row brought lately
    double lend_margin = 1.25, lend_add = 1.0;  // lent = rate * T * margin + add (NCVK_WIN_LEND_MARGIN, NCVK_WIN_LEND_ADD)
    void lend_begin(int T);
    void lend_end();
    // (a test) NCVK_CACHE_CHECK=1: the expert cache's books against the card: every cached slot holds its expert's bytes (read back and
    // compared with the RAM copy), the directory points where the books say.  Throws on the first bad slot.  slots_only: only these slots.
    // The server checks every slot at a request's start and end; promote_step the miss ring before an admission and the admitted slots a
    // step later; lend_end the slots a window took.  2: also the admitted slots after every MoE layer of the next step (with
    // NCVK_PROMO_PIPE=0, whose admissions are done before the step).  Slow: a test of the books, not of speed
    int cache_check_on = -1;
    std::vector<int> ck_taken, ck_admitted;
    bool cache_check_wanted() { if (cache_check_on < 0) cache_check_on = std::getenv("NCVK_CACHE_CHECK") ? std::atoi(std::getenv("NCVK_CACHE_CHECK")) : 0; return cache_check_on > 0; }
    void cache_check(const char* where, const std::vector<int>* slots_only = nullptr);
    // MEMORY ON LOAN TO THE EXPERT CACHE.  Some buffers are idle for long stretches; while they are, the decode expert cache carves slots
    // of its size classes over them, and takes them back (their experts go back to RAM, the buffer's contents are copied back from pinned
    // RAM where it has some) before the buffer is used again.  A group that is lent rarely is filled at once with the most used experts
    // the cache does not hold (by the residency prior, from the RAM tier); the others start empty and fill with the step's admissions.
    //  kLoanHist (NCVK_SPEC_LOAN=0: off): the GDP history of the verify windows (241.5 MiB), lent by a request that does not draft and,
    //    with NCVK_HIST_LOAN=1, after hist_idle cycles without a window (taken back before the next one: ncvk_spec.cpp).
    //  kLoanDraftWin (the same switch): the DMTP-5 drafter's weights for its context window (lin_e, lin_h, wk, wv), lent by a request that
    //    does not draft.
    //  kLoanDraftStep (the same switch): its weights for a draft step, its hot experts and its head (0.35 GiB): lent by a request that
    //    does not draft, and while the DMTP-5 gain gate is closed (an exploring cycle takes them back: mtp_draft).
    //    RX 9070 XT, 2026-12-22, 8 sampled chats x 200: the drafter's VRAM took 3394 -> 3108 resident experts and 67.7 -> 65.6 tok/s (a
    //    plain server with 0.65 GiB more reserve: 65.5).  Lent: a --dmtp5 server against the plain one, sampled 66.2 / 68.5 -> 69.3 /
    //    70.3 (with the KV bands and prompt rows lent in both), greedy chat 66.5 / 68.6 -> 69.1 / 70.3.  The rest of the gap stays: a
    //    sampled-only server 68.6 / 69.6 with 58 slots fewer, where a plain server with 70 fewer gave 69.1; filling the lent slots at once
    //    changed nothing.
    //  kLoanPrompt (NCVK_PROMPT_LOAN=0 / 1: off / on; on by default on the RX 9070 XT): a prompt chunk's activation rows past the first 16 (about 0.7 MiB a row, 0.64 GiB with
    //    1024-row chunks), used only by a prompt chunk (each takes them back); decode steps and verify windows read 8 rows at most.
    //  kLoanKv0.. (NCVK_KV_LOAN=0 / 1: off / on, on by default on the RX 9070 XT; NCVK_KV_BAND=N positions a band, 2048): the attention layers' KV cache in bands (band 0 is never
    //    lent): the bands past the conversation's end (kv_lend_from: reset, a resumed request), taken back as it grows into them (kv_need,
    //    before a step's admissions).  20 KiB a position over the 8 attention layers: 160 MiB a band, 0.47 GiB of --ctx 32768.
    //    kLoanPrompt and the KV bands: RX 9070 XT, 2026-12-22, plain server, every phase identical, decode tok/s off -> on: --ctx 32768
    //    chat 68.5 -> 70.3, sampled 68.4 -> 70.3, conversation 65.8 -> 67.9, regenerate 67.2 -> 69.2, a 8599-token prompt 66.5 -> 68.2;
    //    --ctx 65536 chat 66.1 -> 69.3, sampled 65.9 -> 69.2, conversation 63.3 -> 66.8, 8599-token prompt 64.0 -> 67.4.
    static constexpr int kLoanHist = 0, kLoanPrompt = 1, kLoanDraftStep = 2, kLoanDraftWin = 3, kLoanPromptB = 4, kLoanPromptC = 5, kLoanRing = 6, kLoanWide = 7, kLoanKv0 = 8;
    //  kLoanWide: the GDP history past the states of a window of kWideFrom tokens; a longer window (a looked-up one) takes it back for 16 steps
    static constexpr int kWideFrom = 4;
    int wide_hold = 0;                  // steps the long windows' history stays with the engine after one
    static int lring_slots();           // the layer ring's slots (NCVK_WIN_LRING)
    //  kLoanRing (NCVK_RING_STEP=N: a decode step's misses land in N slots): the scratch slots past nstep, which only a prompt chunk uses
    //  kLoanPromptB / C: the prompt rows past kPromptB / kPromptC, taken back only by a chunk that long, so a short turn leaves them lent
    static constexpr int kPromptB = 512, kPromptC = 2048;
    void prompt_take(int rows);         // the prompt rows a chunk of `rows` uses, back from the cache
    struct Loan { uint8_t* ptr; size_t bytes; uint8_t* host; };   // host: the contents to copy back (pinned), or null (none to keep)
    struct LoanGroup { std::vector<Loan> loans; std::vector<int> slots; bool on = false, cache = false, fill = false; const char* name = ""; };
    std::vector<LoanGroup> lg = std::vector<LoanGroup>(kLoanKv0);
    int kv_band = 0;                    // positions a KV band (0: no KV bands); band b is group kLoanKv0 - 1 + b
    bool hist_loan = false;             // NCVK_HIST_LOAN=1: the history is lent between windows too (SpecRun::cycle)
    int hist_idle = 16;                 // (NCVK_HIST_IDLE) cycles without a window before it is lent
    void kv_need(int upto);             // the bands below position upto back from the cache (waits for the device when one is lent)
    void kv_lend_from(int pos);         // the bands from pos on lent to the cache
    double loan_ms = 0;                 // the last take back with a copy
    uint64_t loan_takes = 0, loan_gives = 0;
    std::vector<int> prior_order;       // the experts by residency prior, most used first (the fill of a lent group)
    uint8_t* dalloc_loan(size_t n, const void* src, int group);  // a buffer of a group (src: its contents, n bytes; null: none to keep)
    float* dalloc_rows(size_t rows, size_t per_row, size_t keep = 16);  // a prompt buffer of rows x per_row floats, its rows past `keep` in kLoanPrompt, B and C
    bool loan_ok() const;
    void loan_give(int g);              // the group's slots into the cache
    void loan_take(int g);              // and out of it (waits for the device)
    float* hfin_raw = nullptr;                          // [kHistSlots][D] the window's final hidden rows, before the lm_head's rotation
    std::vector<float*> gdp_S_hist, gdp_prev_hist;      // per GDP layer [kHistSlots][state]
    CopyEnt* rb_ents = nullptr;                         // [slot][n_rb]: the copies that put the state after token `slot` back
    int n_rb = 0;
    uint32_t rb_max = 0;
    uint8_t* vones = nullptr;                           // 128 flags of 1
    int32_t* am_h = nullptr;                            // pinned [16]: the window's argmax per row
    int win_pos0 = 0, win_T = 0;
    void alloc_spec();
    // one window: vt[0..T) at the current position; am_h[t] = argmax of row t's logits.  Then rollback(n_acc): keep vt[0..n_acc]
    void verify(const int32_t* vt, int T);
    void rollback(int n_acc);
    void step_begin();                                  // the decode expert cache's work before a step or a window
    // a window's expert layer gives the decode step's bits only on the no-sync path (every expert in VRAM or pinned RAM, the miss ring).
    // Otherwise (some experts in pageable RAM, NCVK_NO_ASYNC, NCVK_SIMPLE_MOE) its rows differ from the decode step's from the first MoE
    // layer on (RX 9070 XT, 2026-12-22, --ram-gib 16: ident T=4 11780/12288 final hidden floats differ), so drafting is turned off there.
    bool window_moe_rows_ok() const { return uniform_flags && async_ok && ring_ents && ring_cnt && hist_d && ones_d; }
    bool window_exact() const { return window_moe_rows_ok() && !std::getenv("NCVK_SIMPLE_MOE") && !gdp_S_hist.empty() && am_h; }
    MtpState* mtp = nullptr;                            // the DMTP-5 drafter (Opts::dmtp5), or null
    std::function<void(int pos0, int n)> chunk_cb;      // (the drafter's prompt catch-up) after a prompt chunk's blocks, the state flushed
    std::function<void(int bi, int n)> tap_cb;          // (ident) after every block, the state flushed
    std::function<void(const char* name, const float* p, size_t n)> sub_cb;  // (ident) named buffers inside a block (cur_block)
    int cur_block = -1;
    void sub(const char* name, const float* p, size_t n) { if (sub_cb) sub_cb(name, p, n); }

    // PICTURES: while img_on, every [IMG] (id 10) row of a prompt chunk takes the next row of img_rows (the encoder's output, [n][D]) for its embedding
    static constexpr int32_t kImgToken = 10;
    std::vector<float> img_rows;
    size_t img_next = 0;
    bool img_on = false;

    // state
    int past = 0;
    std::vector<float*> gdp_S, gdp_prev;
    std::vector<float*> kc, vc, ikc;  // per DSA layer (index by order of appearance)
    std::unordered_map<int, int> gdp_idx, dsa_idx;

    // activation buffers
    int CH = 1024;
    // THE PROMPT IN SLICES.  A chunk of CH rows goes through the experts whole (each missed expert is copied once a chunk), but the mixers, the
    // dense and the shared expert take SL rows at a time through scratch buffers of SL rows, and the experts' hidden rows (y1) go in rounds of
    // at most Y1R * 10.  The results are the same bits; the buffers of a 4096-row chunk take about what a 2048-row chunk's took.  NCVK_PP_SLICE
    int SL = 1024, HB = 1024, Y1R = 1024;
    float *qin, *qi, *wi, *scores, *dpart, *dsc;
    float *dpart_r = nullptr, *dsc_r = nullptr;  // (Opts::spec) a verify window's attention scratch, kHistSlots rows
    float *st_a, *st_b, *st_m, *xa, *xb, *xt, *proj, *co, *qn, *kn, *beta, *decay, *gout, *gu, *qd, *ikr, *ato, *glog, *wts, *zin, *eo, *zr, *zn, *ur, *us, *um, *uf, *hbuf, *xin, *obuf, *emb, *hfin, *logits;
    int32_t *ids_d, *idx_d, *rows_d, *pos_d, *am_d, *sel_d;

    Engine();

    template <class T>
    T* dalloc(size_t n) {
        T* p = nullptr;
        if (gpu::malloc_device(&p, n * sizeof(T)) != gpu::kSuccess || !p)
            throw std::runtime_error("device allocation failed (" + std::to_string(n * sizeof(T) / 1048576) + " MiB)");
        tracked_bytes += n * sizeof(T);
        dev_blocks.push_back({reinterpret_cast<uint8_t*>(p), n * sizeof(T)});
        return p;
    }
    template <class T>
    T* halloc(size_t n) {  // pinned host memory the kernels can address
        T* p = nullptr;
        if (gpu::host_alloc(&p, n * sizeof(T), gpu::kHostAllocMapped) != gpu::kSuccess || !p) return nullptr;
        return p;
    }

    std::vector<std::pair<uint8_t*, size_t>> dev_blocks;  // every dalloc
    size_t tracked_bytes = 0;  // device bytes allocated through dalloc
    double others_gib = -1;       // VRAM other programs used when the load began (-1: not known)
    double free_gib() {
        size_t fb = 0, tb = 0;
        gpu::mem_get_info(&fb, &tb);
        const double by_count = tb / 1073741824.0 - tracked_bytes / 1073741824.0 - 0.3;
        const double d = fb / 1073741824.0;
        return d > 0.5 ? std::min(d, by_count) : by_count;
    }

    const Tensor& T(const std::string& n) const {
        auto it = tens.find(n);
        if (it == tens.end()) throw std::runtime_error("missing tensor " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return tens.count(n) != 0; }

    float hostf(const std::string& n, int i) const { return reinterpret_cast<const float*>(T(n).host)[i]; }

    void load(const Opts& op);
    void alloc_state();
    void reset();
    // returns logits of the last `nlog` positions (host, [nlog][V]) when out != nullptr
    void forward(const int32_t* ids, int n, std::vector<float>* out, int nlog);
    int32_t next_token_greedy();  // argmax of the last logits row (device)
    int32_t next_token_greedy_from(const float* l) const {
        int b = 0;
        for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i;
        return b;
    }
    void prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog);
    std::function<void(const float* logits, int pos0, int nrows)> all_cb;  // when set, forward() returns the logits of every position through it

    uint8_t* expert_slab(int slot, int e, const ExpertEntry*& en, int scratch_slot = -1);
    void sync() { q.wait(); }

    void run_block(int bi, int T, int pos0);
    // a decode step's state update (wide_write) waits for the norm that reads the new state and runs inside it (nc_norm mode 4)
    struct PendWrite { const float* pre = nullptr; const float* upd = nullptr; float* out = nullptr; float w[3] = {}, g[3] = {}; bool on = false; int T = 1; } pw;
    void state_write(const float* pre, const float* upd, float* out, const float w[3], const float g[3], int T);
    void state_read_rms(const float* st, const float a[3], const float* nw, float* out, int T);
    void state_flush();
    void gdp_layer(int lid, int T);
    void gdp_rows(int lid, int T, float* xa, float* um);
    // A PROMPT CHUNK ROUTED EARLY.  The routed experts' input is the block's state before the mixer, so a chunk is routed before the mixer
    // too: the host reads the experts' ids, groups the rows and starts the copies of the missed experts while the card runs the mixer and the
    // shared expert (HIP's run_moe_pool phases 1 and 3).  The copies take the whole miss ring
    // (NCVK_PP_BANKS, banks of 32 slots).  NCVK_PP_EARLY=0 / 1: off / on; by default on the cards it was measured on (pp_fast)
    bool pp_fast = false;
    bool pp_early(int T) const;
    void pp_route(int lid, int T);
    bool pp_routed = false;              // this layer's chunk is routed (pp_route), its ids on the way to idx_h
    gpu::Event ev_route = nullptr;
    int32_t *idx_h = nullptr, *rows_h = nullptr, *pos_h = nullptr;  // pinned: the chunk's ids, and the lists of the layer's experts' rows
    uint8_t *rf1_h = nullptr, *rf2_h = nullptr;
    void dsa_rows(int lid, int T, int past, float* xa, float* um);
    void dsa_layer(int lid, int T);
    void moe_layer(int lid, int T);
    void moe_layer_simple(int lid, int T);
    void moe_layer_rows(int lid, int T);   // a verify window's routed experts (ncvk_moe.cpp)
    void dense_ffn(int lid, int T);
    // the missed experts over the copy queue (ncvk_dma.hpp; NCVK_DMA: 0 off, 1 verify windows, 2 single steps, 3 both)
    int dma_mode = 0;
    std::unique_ptr<DmaPlanner> dma;
    float* xr = nullptr;                // [kHistSlots][D] the routed experts' input, read before the mixer (xa is the mixer's then)
    gpu::Event ev_dma[32] = {};
    bool dma_submit = true;             // a submit behind every layer's list
    size_t dma_n = 0;                   // layers routed so far
    uint32_t dma_seq = 0;               // the current layer was routed before its mixer: the value its copies' word reaches (0: it was not)
    void dma_init();
    bool dma_ready(int T) const;        // this step's MoE layers route before the mixer
    void dma_route(int lid, int T);     // xr -> the layer's routing, its items and its copies
    int moe_slot(int lid) const { for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) return static_cast<int>(i); return 0; }

    float* cur;  // state buffer currently holding the residual streams
    float* alt;
    void tick(const char* name, double t0) {
        if (!o.prof) return;
        q.wait();
        const double dt = now_s() - t0;
        prof.t[name] += dt;
        prof.n[name] += 1;
    }
};

}  // namespace ncvk
