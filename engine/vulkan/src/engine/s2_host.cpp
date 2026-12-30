// engine/vulkan/src/engine/s2_host.cpp - the host-only arithmetic of the speculative (s2) expert path.
//
// `moe_hit_grouped_scratch_bytes` sizes a caller-owned scratch arena; it launches nothing and touches no
// device, so the Vulkan build compiles the CUDA build's own body unchanged (same layout, same rounding of
// each region up to 16 bytes) rather than refusing a call that only computes a number.  The launchers that
// carve that arena - moe_hit_grouped_s2 and its siblings - stay named aborts until they are ported.
//
// Source of the body: engine/src/kernels/cuda/s2_expert_grouped.cu (keep the two in step; the grouped
// s2 test compares the size the two builds ask for).
#include <cstdint>

#include "strata/kernels/s2_expert_grouped.hpp"

namespace strata::kernels {

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    if (n_hits <= 0) return 0;
    const uint64_t gu = (uint64_t) n_hits * (uint64_t) (2 * n_ff) * 4;
    const uint64_t q8 = (uint64_t) n_hits * (uint64_t) (n_ff / 32) * 34;
    // R4.2h: the fp32 scales for the INTERMEDIATE's own quantization, one per 32-element chunk per hit.
    const uint64_t hs = (uint64_t) n_hits * (uint64_t) (n_ff / 32) * 4;
    const uint64_t xh = (uint64_t) (n_embd / 32) * 4;
    return ((gu + 15) & ~15ull) + ((q8 + 15) & ~15ull) + 2 * ((hs + 15) & ~15ull) + ((xh + 15) & ~15ull);
}

}  // namespace strata::kernels
