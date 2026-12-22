#pragma once
// ncvk_spec.hpp - speculative greedy decoding on the Vulkan NemoChonk engine: the drafters and the cycle around Engine::verify.
// Two drafters, as the SYCL engine's mtp_spec_cycle (ncsy_mtp.cpp): LOOK, the 4/5-gram lookup (when the last 4 tokens appeared before in the
// prompt or the answer, the tokens that followed them there are the drafts; it pays where the answer copies text, an agent turn that
// repeats a file), tried first; else the DMTP-5 drafter (ncvk_mtp.hpp, the .strata shard) when it is loaded.
#include "ncvk_engine.hpp"

#include <cstdint>
#include <vector>

namespace ncvk {

struct Look {
    static constexpr uint32_t kMask = 65535;  // 64K hash slots
    bool on = true;
    std::vector<int32_t> htab;                 // hash of 4 tokens -> the last position p (the 4-gram ends at p and token p + 1 exists)
    std::vector<int32_t> toks;                 // the prompt and the answer so far
    void reset(const int32_t* prompt, int n);
    void append(const int32_t* t, int n);
    // up to max_k drafts after y_cur (the last token of toks): up to 3 on a 4-gram match, up to 7 when the 5-gram matches too; stops before EOS
    int propose(int32_t y_cur, int max_k, int32_t* out) const;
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
