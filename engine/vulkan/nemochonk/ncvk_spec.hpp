#pragma once
// ncvk_spec.hpp - speculative greedy decoding on the Vulkan NemoChonk engine: the drafters and the cycle around Engine::verify.
// Today's drafter is LOOK, the 4/5-gram lookup of the SYCL engine (ncsy_mtp.cpp look_*): when the last 4 tokens appeared before in the
// prompt or the answer, the tokens that followed them there are the drafts.  It needs no drafter model, and it pays where the answer copies
// text (an agent turn that repeats a file).  The DMTP-5 drafter (the .strata shard) comes next and uses the same cycle.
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
    double t_draft = 0, t_verify = 0, t_post = 0;
    double win_ms[Engine::kHistSlots + 1] = {};  // time of a window by its rows (verify + argmax readback), summed
    uint64_t win_n[Engine::kHistSlots + 1] = {};
    void clear() { *this = SpecStats{}; }
};

struct SpecOpts {
    int look_min = 1;      // fewest LOOK drafts that make a window (else a plain decode step)
    int max_window = Engine::kHistSlots;
};

// greedy generation of up to max_new tokens after the prompt (EOS ends it); use_spec = false is the plain decode loop (the same entry
// point, so the two can be compared).  t_prefill: the prompt's time (seconds).
int spec_generate(Engine& E, const std::vector<int32_t>& prompt, int max_new, std::vector<int32_t>& out, bool use_spec, Look& lk, SpecStats& st,
                  const SpecOpts& so, double* t_prefill);

// the dev program's commands spec / ident / ident2 / bench-window (ncvk_spec_cmd.cpp); argv[1] is the command
int spec_main(int argc, char** argv);

}  // namespace ncvk
