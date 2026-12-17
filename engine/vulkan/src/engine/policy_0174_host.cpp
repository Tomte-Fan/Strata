// src/engine/policy_0174_host.cpp - the host answers of the seams engine 0.1.74 added that select a kernel rather
// than run one.  Each answers what the CUDA/HIP file answers on a device without that kernel, so the program takes
// the route it already takes on HIP; none of them stands in for a kernel.
//
//  - vhead_bitplane_* (vhead_bitplane.cu): `enabled` is "STRATA_VHEAD_BITPLANE=1 AND supported", and supported is a
//    CUDA cc >= 80 test.  This backend has no bitplane head kernel, so supported is false and `create` returns null,
//    exactly the CUDA answer on an unsupported card.  NativeHead::load asks `enabled` for every Q8_0 / Q6_K output
//    head: left as a stub it aborted the load before the first token.  `argmax` stays a stub (unreachable: no handle).
//  - native_q8_0_inplace_* (native_mmvq.cu:2997): the HIP build answers false for both; so does this one.
//  - fp4_tc::set_model_has_input_scale (moe_fp4_tc_absent.cpp): a no-op wherever the sm_120a kernels are absent.
//    prefill.cpp keeps this port's other fp4_tc answers.
//  - fp8_mxf_tc::wanted (moe_fp8_mxf_tc_absent.cpp): false wherever the sm_120a kernels are absent.  quantize_act and
//    experts stay named-abort stubs: a false `wanted` never reaches them.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/prefill/moe_fp8_mxf_tc.hpp"

#include <cstddef>

namespace strata::kernels {

bool vhead_bitplane_enabled() { return false; }
BitplaneHeadHandle* vhead_bitplane_create(int, const void*, int, int) { return nullptr; }
void vhead_bitplane_destroy(BitplaneHeadHandle*) {}   // never handed a handle: create never makes one
size_t vhead_bitplane_bytes(const BitplaneHeadHandle*) { return 0; }

bool native_q8_0_inplace_enabled() { return false; }
bool native_q8_0_inplace_eligible(int, int) { return false; }

}  // namespace strata::kernels

namespace strata::prefill::fp4_tc {
void set_model_has_input_scale(bool) {}
}  // namespace strata::prefill::fp4_tc

namespace strata::prefill::fp8_mxf_tc {
bool wanted(int, int) { return false; }
// engine 0.1.81: the FP16 expert-down image the mxf8f6f4 path asks for (moe_fp8_mxf_tc_absent.cpp's answers; that
// file also defines quantize_act/experts, which this build's named-abort stubs already cover)
void want_dm_f16(bool) {}
bool dm_f16_used() { return false; }
}  // namespace strata::prefill::fp8_mxf_tc
