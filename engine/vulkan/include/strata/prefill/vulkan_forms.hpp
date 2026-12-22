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

// the split-k partials' scratch of a stream (prefill_gemm.cpp): its address, and its size in *bytes
void* vk_split_scratch(void* stream, size_t* bytes);

}  // namespace strata::prefill
