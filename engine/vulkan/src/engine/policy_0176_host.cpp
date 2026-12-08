// src/engine/policy_0176_host.cpp - the host answers of the seams engine 0.1.76 added that select a kernel rather
// than run one.  Each answers what its CUDA file answers where that kernel cannot run, so the caller takes the path
// this build already ran before the seam existed; none of them stands in for a kernel.
//
//  - native_mmvq_pair (native_mmvq.cu): the MTP's K and V projections in one launch.  false: mtp.cpp then runs the
//    two native_mmvq launches.
//  - shared_expert_w64_tc_enabled (shared_expert.cu): a tensor-core shared expert for windows of 9+ rows.  false:
//    verify.cpp keeps the per-row path, as on HIP and Metal.
//  - pf_fuse_combine_write_on, bf16_dot_rows and the three fused gr_* writes (prefill kernels.hpp, "CUDA ... returns
//    false elsewhere"): prefill.cpp falls back to moe_combine, gr_write_norm_rs and the BF16 GEMM on false.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/prefill/kernels.hpp"

#include <cstdint>

namespace strata::kernels {

bool native_mmvq_pair(int, const void*, const void*, const void*, float*, float*, int, int, int, void*) { return false; }

bool shared_expert_w64_tc_enabled() { return false; }

}  // namespace strata::kernels

namespace strata::prefill {

bool pf_fuse_combine_write_on() { return false; }

bool bf16_dot_rows(const uint16_t*, const uint16_t*, float*, int64_t, void*) { return false; }

bool gr_write_norm_rs_inject(float*, const float*, const float*, int64_t, const float*, const uint16_t*, float, float*,
                             uint16_t*, float*, int64_t, void*, uint16_t*, int64_t, bool) {
    return false;
}

bool gr_combine_f32_write_norm_rs(float*, const float*, const int32_t*, const float*, const float*, const float*,
                                  const float*, int64_t, const float*, float, float*, uint16_t*, int64_t, void*, uint16_t*,
                                  int64_t, bool) {
    return false;
}

bool gr_combine_f32_write_norm_rs_inject(float*, const float*, const int32_t*, const float*, const float*, const float*,
                                         const float*, int64_t, const float*, const uint16_t*, float, float*, uint16_t*,
                                         float*, int64_t, void*, uint16_t*, int64_t, bool) {
    return false;
}

}  // namespace strata::prefill
