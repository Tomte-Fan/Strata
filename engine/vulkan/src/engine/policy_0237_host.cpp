// src/engine/policy_0237_host.cpp - the host answers of the seams engine 0.2.37 added that select a kernel rather than
// run one.  Each answers what its HIP file answers (or CUDA's answer where the kernel cannot run), so the caller takes
// the path this build already ran on 0.2.36; none of them stands in for a kernel.
//
//  - The E12 decode scratch and its pooled-key shadows (qsa_select.cu, native_qsa_indexer.cu): HIP's bodies, "nothing
//    to prepare" and empty registries.  e12_decode_contract.hpp keeps E12 off on this backend, so no shadow is made.
//  - The paged, slot-group, slot and two-pass scorers, and the cascade, indirect and slot attentions: false, "not
//    launched"; each caller then runs the per-query kernels this backend has.  The paged scorer forwards to the plain
//    one: shared_idx_pool_contract.hpp keeps the paged pool off here, so its page table is always null.
//  - The packed Q4_K/Q5_K/IQ4_XS GEMV (STRATA_Q45_PACKED) is not ported: the weights stay in GGUF layout, which
//    native_mmvq reads.  The unregister calls are CUDA's not-found path.
//  - The fused GDN prompt recurrence, the exact INT8 multi-GEMV, the hit-adding combine, DFlash2's INT8 head and the
//    wide shared expert's start: false or 0, CUDA's own answers where those kernels do not run.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/prefill/kernels.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

bool qsa_e12_decode_prepare_scratch(int, void*, int64_t, int64_t) { return true; }
void qsa_e12_decode_release_scratch(int, void*) {}
void* qsa_e12_decode_set_capture_key(void*) { return nullptr; }

void e12_decode_register_pooled(const float*, int8_t*, uint32_t*, int64_t, bool) {}
void e12_decode_unregister_pooled(const float*) {}
void e12_decode_zero_pooled(float*, int8_t*, uint32_t*, int64_t, void*) {}
void e12_decode_quantize_pooled_rows(const float*, int8_t*, uint32_t*, int64_t, int64_t, void*) {}

void qsa_block_scores_paged(const operations::SelectorOp& op, const float* pooled, const float* dead,
                            const int32_t* page_table, const float* q_idx, const int32_t* steps, int64_t nq,
                            int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (page_table != nullptr) {
        std::fprintf(stderr, "qsa_block_scores_paged: the paged index pool (STRATA_SHARED_IDX_POOL) is not on the Vulkan engine\n");
        std::exit(1);
    }
    qsa_block_scores(op, pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}
void qsa_block_scores_paged(const float* pooled, const float* dead, const int32_t* page_table, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, int64_t active_blocks) {
    qsa_block_scores_paged(operations::SelectorOp{}, pooled, dead, page_table, q_idx, steps, nq, max_blocks, s, scores,
                           stream, active_blocks);
}
bool qsa_block_scores_slot_groups_paged(const operations::SelectorOp&, const QsaScoreGroups&, const QsaScorePageTables&,
                                        const float*, const int32_t*, int64_t, const QsaShapes&, float*, void*) {
    return false;
}
bool qsa_block_scores_slot_groups(const operations::SelectorOp&, const QsaScoreGroups&, const float*, const int32_t*,
                                  int64_t, const QsaShapes&, float*, void*) {
    return false;
}
bool qsa_block_scores_slots_paged(const float* const*, const float* const*, const int32_t* const*, const float*,
                                  const int32_t*, int64_t, int64_t, const QsaShapes&, float*, void*) {
    return false;
}
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t, const operations::SelectorOp&) {
    return false;
}
bool qsa_block_topk_two_pass(const float*, const int32_t*, int64_t, int64_t, int64_t, int64_t, const QsaShapes&,
                             int32_t*, void*, uint64_t, void*) {
    return false;
}

// "Unsupported combinations return false for caller fallback" (qsa_decode_attn.hpp): verify.cpp then runs
// qsa_decode_attn_batch per row, and the cascade falls back to the slots call and so to the same rows.
bool qsa_decode_attn_slots(const float*, const QsaAttnSlotPools&, const int32_t*, const int32_t*, int64_t,
                           const QsaShapes&, float*, float*, int64_t, void*) {
    return false;
}
bool qsa_decode_attn_slots_cascade(const float*, const QsaAttnSlotPools&, const int32_t*, const int32_t*, int64_t,
                                   const QsaShapes&, float*, int, float*, int64_t, const QsaCascadeDesc*, void*) {
    return false;
}
bool qsa_decode_attn_slots_indirect(const float*, const QsaAttnPools*, int, bool, const int32_t*, const int32_t*, int64_t,
                                    const QsaShapes&, float*, float*, int64_t, void*) {
    return false;
}

bool native_q45_k_packed_enabled() {
    static const bool asked = [] {
        const char* v = std::getenv("STRATA_Q45_PACKED");
        const bool on = v != nullptr && v[0] == '1';
        if (on) std::fprintf(stderr, "STRATA_Q45_PACKED=1 asks for the packed Q4_K/Q5_K/IQ4_XS GEMV, which the Vulkan engine does not have; the weights stay as they are\n");
        return on;
    }();
    (void) asked;
    return false;
}
void native_q45_k_packed_unregister(const void*) {}
void native_q6_k_packed_unregister(const void*) {}

bool native_q8_0_tc_exact_v2_multi(const void*, int, int, const void*, float*, int, const void*, float*, int, const void*,
                                   float*, int, void*) {
    return false;
}
bool native_moe_combine_hits_supported(const float*, const float*, const float*, int64_t, int64_t, int) { return false; }
int shared_expert_w64_tc_min_tok() { return 0; }

bool df2_head_i8_mma_topk(const int8_t*, const float*, const int32_t*, int, const int32_t*, const float*, int, int,
                          uint32_t*, float*, int32_t*, void*) {
    return false;
}
bool df2_head_repack_i8(int, const void*, const int32_t*, int, int, int8_t*, float*, void*) { return false; }

}  // namespace strata::kernels

namespace strata::prefill {

// The fused conv + recurrence prompt kernel (HIP and CUDA): false, so prefill.cpp runs gdn_conv and gdn_recurrence.
bool gdn_conv_recurrence_fused(float*, const float*, const float*, float*, float*, const float*, const float*,
                               const float*, const float*, float, float, float*, uint16_t*, int64_t, void*, int64_t, bool*,
                               int64_t, int64_t, bool, bool) {
    return false;
}

}  // namespace strata::prefill
