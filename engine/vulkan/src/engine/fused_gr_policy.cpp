// src/engine/fused_gr_policy.cpp - the hyper-connection probe's answers: kernels::fused_gr_check and
// kernels::fused_gr_persist_init.
//
// kernels/cuda/fused_gr.cu:3272 runs a self-test of the fused read variants against the plain read on the current
// card and stores the first bitwise-equal one; the consumers (`layer.cpp:1491`) only take that path when the
// layer-level switch `g_fused_gr` is on, which it is not by default.  This backend has no fused read at all (its
// kernels are CUDA-only, and the plain `gr_read` / `gr_write` pair is what gr.cpp ports and tests), so the honest
// answer is the CUDA's own default: the plain read, no variant chosen, nothing to persist.
//
// The verifier asks once per card (core/verify.cpp:943) whether or not the switch is on, which is why these two
// are on the token loop's path at all.
#include "strata/kernels/fused_gr.hpp"

namespace strata::kernels {

// no fused variant here: the choice stays the plain read (the probe's own default, `kHcPlain`)
void fused_gr_check() {}

// opt-in STRATA_HC_PERSIST=1 (a HIP staging of the fused read): nothing to initialise without the fused kernels
void fused_gr_persist_init() {}

}  // namespace strata::kernels
