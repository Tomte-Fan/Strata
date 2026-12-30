// vulkan_forms.hpp - Vulkan-only entry points of the batched prompt kernels (src/engine/prefill_gr.cpp) that the shared contract (include/strata/prefill/kernels.hpp) does not carry: the FIRST
// forms of kernels that were rewritten for speed with the same bits.  The engine falls back to them where the new form
// does not apply (an unaligned buffer, an index past 32 bits); the tests compare the two forms bit for bit through
// them, and the benches time them.
#pragma once
#include <cstdint>

namespace strata::prefill {

// gr_mix_r in its first, grid-stride form (pf_gr.comp mode 8).  gr_mix_r runs mode 6 where the buffers are aligned.
void gr_mix_r_first_form(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed,
                         uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h = nullptr,
                         uint16_t* mixed16_lo = nullptr);

// gr_write_norm_rs in its first form (pf_gr.comp mode 7, the scalar loop).  gr_write_norm_rs runs pf_gr_w4 where
// the rows are 16-byte aligned.
void gr_write_norm_rs_first_form(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                 float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo,
                                 int64_t ldx);

// prefill.cpp's hc_upmix() where STRATA_HC_UPMIX is not set: whether gr_upmix (prefill_gr.cpp) has a form on this
// card, unless STRATA_VK_UPMIX=0 (=1 asks for it on any card that has one).
bool vk_upmix_default();

// prefill.cpp's pf_hcdown() where STRATA_PF_HCDOWN is not set: whether strata_pf_hcdown_bf16 (prefill_hcd.cpp) runs
// the fused down + inject product on this card, unless STRATA_VK_HCDOWN=0 (=1 asks for it on any card).
bool vk_hcdown_default();

// moe_combine on 16-byte rows (prefill_moe.cpp, pf_comb4.comp; the bits of pf_moe's combine).  False, nothing
// launched, where a buffer is not aligned or pf_comb4 is off on this card (STRATA_VK_COMB4; any_card: run it wherever
// it applies, for the tests): the caller then runs pf_moe.  h16: Dm's rows are FP16 (moe_combine16; pf_moe's mode 5 bits).
bool vk_combine4(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, bool any_card = false, bool h16 = false);

// prefill.cpp's pf_dm16() where STRATA_PF_DM16 is not set: whether the fused prompt experts write their down rows as
// FP16 for moe_combine16: off (opt-in; prefill_moe.cpp says why).
bool vk_dm16_default();
bool vk_dm16_allowed();   // where STRATA_PF_DM16=1 is taken: the Flash-Next build on gfx11 / gfx12 (prefill_moe.cpp)

// moe_combine16 in its first form (pf_moe.comp mode 5, a thread an element; prefill_moe.cpp)
void moe_combine16_first_form(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared,
                              const float* sg, float* bo, int64_t T, void* stream);

// moe_combine in its first form (pf_moe.comp mode 4, a thread an element), as moe_combine runs it where pf_comb4 does
// not apply (prefill_moe.cpp)
void moe_combine_first_form(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                            float* bo, int64_t T, void* stream, const float* row_sd = nullptr);

// the prompt GEMMs' modules with the loads overlapping the matrix steps (pf_gemm_cmg, pf_hcd_cmg, pf_upmix_cmg): on unless
// STRATA_VK_GEMM_CMG=0, on RX 7000 / 9000 (prefill_gemm.cpp)
bool vk_cm_g_on();

// the split-k partials' scratch of a stream (prefill_gemm.cpp): its address, and its size in *bytes
void* vk_split_scratch(void* stream, size_t* bytes);

}  // namespace strata::prefill
