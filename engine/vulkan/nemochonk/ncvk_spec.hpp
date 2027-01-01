#pragma once
// ncvk_spec.hpp - speculative greedy decoding on the Vulkan NemoChonk engine: the drafters and the cycle around Engine::verify.
// Two drafters, as the SYCL engine's mtp_spec_cycle (ncsy_mtp.cpp): LOOK, the lookup (when the answer's last tokens appeared before in the
// prompt or the answer, the tokens that followed them there are the drafts; it pays where the answer copies text, an agent turn that
// repeats a file), tried first; else the DMTP-5 drafter (ncvk_mtp.hpp, the .strata shard) when it is loaded.  LOOK takes the longest earlier
// match and as many of its tokens as the time model (LookModel) finds worth a window (NCVK_LOOK=1: the 4/5-gram lookup of the SYCL engine).
#include "ncvk_engine.hpp"

#include <cstdint>
#include <functional>
#include <vector>

namespace ncvk {

// LOOK's time and acceptance model (version 2): it lives as long as the program, so the requests of a server share what it learned.
//   - the time of a plain step (cw[1], a moving average) and of a window of T rows: a line A + B (T - 1) fitted to the windows' times
//     (decayed sums; two points of the card's start table cw0, scaled by the plain step, weigh as one window each).  A line, not a table
//     a size: a window's time is mostly its expert misses, which grow with its rows, and one size's few noisy times made the model pick
//     5-row windows in a long copied run where 8 rows paid more (RX 9070 XT, long2);
//   - the chance that LOOK draft j is accepted when drafts 0..j-1 were, by the length of the match it came from (bins of match length) and j:
//     decayed counts with a prior (a long run of copied text goes on: the later drafts of a window are accepted more often than the first).
// A LOOK window takes the number of drafts k that gives the most tokens a millisecond, (1 + q0 + q0 q1 + .. + q0 .. q(k-1)) / cw[k + 1],
// and only when that beats a plain step (1 / cw[1]) by `margin`.
struct LookModel {
    static constexpr int kBins = 5;
    bool init = false;
    double cw[Engine::kHistSlots + 1] = {}, cw0[Engine::kHistSlots + 1] = {};
    int seen[Engine::kHistSlots + 1] = {};
    double sw = 0, sx = 0, sxx = 0, sy = 0, sxy = 0;  // decayed sums of the windows' (T - 1, ms)
    int mode = 0;                                     // 0: greedy requests, 1: sampled ones (their drafts are accepted less often: counted apart)
    double acc2[2][kBins][Engine::kHistSlots] = {}, dr2[2][kBins][Engine::kHistSlots] = {};
    double margin = 0.03;
    mutable uint32_t n_choose = 0;
    const char* card = "default";
    void start(const char* dev_name);
    double t_of(int T) const;
    void note_window(int T, double ms);
    static int bin(int L) { return L < 5 ? 0 : L < 8 ? 1 : L < 14 ? 2 : L < 32 ? 3 : 4; }
    double q(int b, int j = 0) const;
    void note(int b, int k, int n_acc);
    // the best k of 1..avail for a draft of the bin b (0: a plain step pays more)
    int choose(int b, int avail) const;
};
LookModel& look_model();

struct Look {
    static constexpr uint32_t kMask = 65535;  // 64K hash slots
    bool on = true;
    // version 1 (NCVK_LOOK=1): the 4/5-gram drafter of the SYCL engine
    std::vector<int32_t> htab;                 // hash of 4 tokens -> the last position p (the 4-gram ends at p and token p + 1 exists)
    std::vector<int32_t> toks;                 // the prompt and the answer so far
    // version 2 (the default): the longest earlier match of the answer's tail.  Three tables (the tail's last 3, 5 and 8 tokens), each slot
    // keeps the 4 latest positions p where such an n-gram ended (token p + 1 exists); the match of a candidate is how many tokens before p
    // equal the tokens before the tail's end (up to 64); the longest wins (of matches of 24 tokens or more: the one with more tokens after
    // it, up to the drafts wanted), the latest of equal ones.  The match of the last window
    // (cur_end, moved by the tokens committed since) is a candidate too.  At least min_match tokens (NCVK_LOOK_MIN, 3).
    static constexpr int kWays = 4, kTabs = 3, kMaxMatch = 64;
    static constexpr int kGram[kTabs] = {3, 5, 8};
    int version = 2, min_match = 3;
    std::vector<int32_t> tab[kTabs];           // [(kMask + 1) * kWays] positions, -1 empty; the next way to write: the slot's head
    std::vector<uint8_t> head[kTabs];
    int cur_end = -1;
    size_t cur_sz = 0;
    int last_len = 0;                          // the match length of the last propose (version 2), for the model's bin
    void reset(const int32_t* prompt, int n);
    void append(const int32_t* t, int n);
    // up to max_k drafts after y_cur (the last token of toks), stops before EOS.  Version 1: up to 3 on a 4-gram match, up to 7 when the
    // 5-gram matches too.  Version 2: the continuation of the longest match, as many as LookModel::choose pays for (all of them, up to
    // max_k, when model is null)
    int propose(int32_t y_cur, int max_k, int32_t* out, const LookModel* model = nullptr);
    int propose1(int32_t y_cur, int max_k, int32_t* out) const;
    int match(int& len, int want) const;       // version 2: the end p of the best match (-1: none), its length (want: drafts wanted)

private:
    void index2(size_t p);                     // version 2: the n-grams that end at p
};

struct SpecStats {
    uint64_t cycles = 0, windows = 0, plain_steps = 0, drafted = 0, accepted = 0, emitted = 0;
    uint64_t mtp_cycles = 0, mtp_drafted = 0, mtp_accepted = 0, look_cycles = 0, look_drafted = 0, look_accepted = 0, mtp_steps = 0;
    uint64_t mtp_gated = 0;                      // plain steps without a draft (the gate: drafting cost more than it saved lately)
    uint64_t mtp_plain = 0;                      // DMTP-5 drafted, then a plain step (the policy found no draft worth a window)
    uint64_t d_tried[8] = {}, d_acc[8] = {};     // DMTP-5 draft d: checked (the ones before it accepted), accepted
    uint64_t p_tried[10] = {}, p_acc[10] = {};   // by the draft's probability (tenths), the same
    double t_draft = 0, t_verify = 0, t_post = 0;
    double win_ms[Engine::kHistSlots + 1] = {};  // time of a window by its rows (verify + argmax readback), summed
    uint64_t win_n[Engine::kHistSlots + 1] = {};
    void clear() { *this = SpecStats{}; }
};

struct SpecOpts {
    int look_min = 1;      // fewest LOOK drafts that make a window (else a plain decode step)
    int max_window = Engine::kHistSlots;
    bool mtp = true;       // draft with DMTP-5 when the engine has the drafter (Engine::mtp) and LOOK has nothing
    int32_t eos = 2;       // the token that ends the answer (-1: none, max_new tokens always, as the dev program's plain loop)
};

// one request's speculative greedy decoding, a cycle at a time (spec_generate, the server): begin() after the prompt, with y0 its greedy
// token (emitted, not fed); then cycle() until the answer ends.  A cycle is a plain step or a window: it feeds y and the accepted drafts
// and emits n_acc + 1 tokens (the accepted drafts, then the window's next token), at most `budget` and at most max_rows (the most tokens
// it may feed: the context's room).  The drafter (mtp: E.mtp, its window filled by the prompt) is dropped when a step leaves no unrotated
// hidden row (then m is null: LOOK only)
struct SpecRun {
    Engine& E;
    Look& lk;
    SpecStats& st;
    const SpecOpts& so;
    MtpState* m = nullptr;
    bool hfin_raw1 = false;
    int32_t y = 0;  // the last emitted token (not fed yet)
    // a sampled request (Opts::spec_sampled): the host's sampler for one logits row [V], called once a token and in the answer's order, so it
    // draws the random numbers a plain decode loop draws.  Empty: greedy
    std::function<int32_t(int row)> pick;   // the sampled token of a row of Engine::logits
    std::function<void(int n)> fetch;       // (with pick) called first: n rows of logits are there
    int since_win = 0;  // cycles since the last window (Engine::hist_loan)
    SpecRun(Engine& e, Look& l, SpecStats& s, const SpecOpts& o) : E(e), lk(l), st(s), so(o) {}
    void begin(const int32_t* prompt, int n, int32_t y0, bool mtp);
    int cycle(int budget, int max_rows, int32_t* em);
};

// greedy generation of up to max_new tokens after the prompt (EOS ends it); use_spec = false is the plain decode loop (the same entry
// point, so the two can be compared).  t_prefill: the prompt's time (seconds).
int spec_generate(Engine& E, const std::vector<int32_t>& prompt, int max_new, std::vector<int32_t>& out, bool use_spec, Look& lk, SpecStats& st,
                  const SpecOpts& so, double* t_prefill);

// the dev program's commands spec / ident / ident2 / bench-window (ncvk_spec_cmd.cpp); argv[1] is the command
int spec_main(int argc, char** argv);

}  // namespace ncvk
