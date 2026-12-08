// src/engine/shared_expert_host.cpp - the shared expert's workspace size (shared_expert.cu:271), which the caller has
// to own because the block is captured and may not allocate inside a stream capture (the same P2.T10 rule as
// ple_block_scratch_bytes).
//
// Five regions, carved in this order by shared_expert itself: gate (n_ff f32) | up (n_ff f32) | q8_0
// (n_ff/32 * 34 B) | q8k (n_ff/256 * 292 B) | g (1 f32), each 16-byte aligned, plus 32 bytes of slack.  Nothing here
// touches the device, so it is compiled rather than stubbed and answers the CUDA build's byte count; the projections
// themselves (shared_expert / shared_expert_multi) stay named aborts until their kernels are ported.
#include "strata/kernels/shared_expert.hpp"

#include <cstdint>

namespace strata::kernels {

// shared_expert.cu:271, arithmetic verbatim.
uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

}  // namespace strata::kernels
