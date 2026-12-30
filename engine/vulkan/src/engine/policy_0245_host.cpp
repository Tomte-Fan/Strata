// src/engine/policy_0245_host.cpp - the host answers of the seams engine 0.2.45 added that select a kernel rather than
// run one.  Each is CUDA's own answer where that kernel cannot run, so the caller takes the path this build already ran on
// 0.2.44; none of them stands in for a kernel.
//
//  - The sm_120 one-launch Q8_0 products, the exact tensor-core DFlash2 head (STRATA_DF2_HEAD_TC_V2, opt-in), the FP4
//    up/mix of a prompt layer and the fused gate + quantize of a QSA window (STRATA_QSA_GATE_Q8_FUSE, opt-in): false.
//  - The sm_6x prompt attention with the gate in its epilogue: false (qsa_pattn.cu's own answer where it is not built).
//  - The fused GDN conv + recurrence with an auxiliary stream: this build's fused pass on the one stream, which is what
//    the call means when nothing was prepared on the auxiliary stream.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

#include <cstdint>
#include <stdexcept>

namespace strata::kernels {

bool native_q8_0_soa_sm120_enabled() noexcept { return false; }
bool native_q8_0_soa_sm120_eligible(int, int) noexcept { return false; }
bool native_q8_0_soa_sm120_multi(const void*, int, int, const void*, float*, int, const void*, float*, int, const void*, float*,
                                 int, void*) { return false; }

void native_q8_0_tc_exact_v2_prepare(void*) {}
bool native_q8_0_tc_exact_v2_head(const void*, const void*, float*, int, int, int, void*) { return false; }

bool qsa_gate_quantize_q8_1_fused(const float*, const float*, void*, int, int, int, void*) { return false; }

bool qsa_pattn_batch_gated(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
                           uint64_t, const float*, bool, uint16_t*, int64_t, int64_t, void*) { return false; }

// STRATA_DF2_FORK_2ND=1 (opt-in) is off in this build (core/dflash2.cpp df2_fork_2nd_on): never called
void df2_select_fork(const float*, const float*, const int32_t*, const uint16_t*, const uint16_t*, int, int, const int32_t*,
                     int32_t*, float*, void*, bool, float*, int32_t*) {
    throw std::runtime_error("df2_select_fork: not on the Vulkan engine (STRATA_DF2_FORK_2ND)");
}

}  // namespace strata::kernels

namespace strata::prefill {

void Gemm::invalidate_x_cache() {}   // no activation is kept between two products here

bool gr_upmix_fp4(const uint16_t*, const uint16_t*, const void*, const float*, const float*, float*, uint16_t*, uint16_t*,
                  uint8_t*, int, int64_t, void*, bool) { return false; }

bool gdn_double_stage_prep0_aux(const float*, const float*, const float*, float*, const float*, const float*, const float*,
                                int64_t, float, float, void*) { return false; }

bool gdn_conv_recurrence_fused_aux(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state,
                                   const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                                   float l2eps, float* y, uint16_t* y16, int64_t T, void* stream, void*, bool prep0_on_aux,
                                   void*, int64_t ld16, bool* out_bf16, int64_t qkv_ld, int64_t z_ld, bool qkv_bf16,
                                   bool z_bf16) {
    if (prep0_on_aux) return false;
    return gdn_conv_recurrence_fused(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T, stream, ld16,
                                     out_bf16, qkv_ld, z_ld, qkv_bf16, z_bf16);
}

}  // namespace strata::prefill
