// src/engine/iq_policy.cpp - the host-side half of the i-quant expert policy (iq_kernels.cu's pure
// functions, ported verbatim).  These answer "what are the bytes of this format" and "how big is the
// scratch", from the GGML block layouts in strata-quant-common.h alone - no device is touched, so the
// answers are the CUDA build's to the byte.
//
// Two honest deviations from the CUDA file, both of them "this build has no kernel for it":
//   * the APR trellis types (144-149) have no block structs in the shared header and no Vulkan kernel:
//     iq_row_bytes returns 0 for them, so native_expert_supported (and every caller that tests the row
//     size) refuses them instead of guessing - a pack that uses them will say so at load, not mid-run.
//   * the OWN-I8 route (the fused int8 expert kernels) is not part of the Vulkan port at all, so the
//     four policy questions answer as a build without the int8 kernels does: never taken, no route.
//     native_expert_i8 / native_expert_i8_quantize / native_expert_i8_put_record stay named stubs;
//     with the policy answering false no host path reaches them.

#include "strata/core/geometry.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"   // kNativeTypeQ4s
#endif

#include <cstdlib>
#include <string_view>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

namespace strata::kernels {

// prefill.cpp re-declares this one outside the header (its only caller); match it.
bool native_expert_i8_floor_gated() noexcept;

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 40: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        default: return 0;                // the trellis types (144-149) included: no Vulkan kernel for them
    }
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
#if defined(STRATA_HAVE_Q4S)
    // Qwen4 .strata (Q4S) experts: per-expert codecs, their layout and sizes in each blob's Q4sBlobHeader (iq_kernels.cu)
    if (gu_type == strata::core::kNativeTypeQ4s && d_type == strata::core::kNativeTypeQ4s) return L;
#endif
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    // NVFP4: {s_gate, s_up, s_down, 0} after down (tools/iq_pack.py) whenever any projection is NVFP4
    if (gu_type == 40 || d_type == 40) {
        L.tail_off = L.bytes;
        L.bytes += 16;
    }
    return L;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    // + 256: native_expert_grouped's indirect dispatch arguments (exp_args.comp) after the q8_1 image
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255) +
           256;
}

size_t native_expert_i8_scratch_bytes(int64_t cap_entries, int64_t cap_groups, int64_t n_ff) {
    const size_t hqb = ((size_t) cap_entries * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;
    return hqb + (size_t) (cap_groups + 1) * sizeof(int32_t);
}

// The OWN-I8 policy questions.  This backend's native_expert_i8 is the grouped kernels (experts.cpp), so the
// prompt's expert groups take it whenever the grouped kernels have the layer's pair, at any group size (there is
// no int8 tile kernel whose size floor would apply); the few-rows route is HIP's (i8_expert_rule.hpp: 7 rows an
// expert unless STRATA_I8_FEWROWS says otherwise), and both routes give the same numbers.  STRATA_EXPERT_I8=0
// keeps the old route (each expert dequantized to FP16 and multiplied by pf_gemm).  The floor rule is the P100's.
namespace {
int i8_switch() {
    static const int v = i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
    return v;
}
}  // namespace

bool native_expert_i8_prompt(const NativeExpertLayout& L, int64_t group_entries) noexcept {
    (void) group_entries;
    if (i8_switch() == 0) return false;
#if defined(STRATA_HAVE_Q4S)
    if (L.gu_type == strata::core::kNativeTypeQ4s) return false;   // Q4S: q4s_prefill_grouped_host (q4s.cpp), not the GGUF int8 kernels
#endif
    return native_expert_supported(L.gu_type, L.d_type, (int64_t) L.n_embd, (int64_t) L.n_ff) && !L.gu_nib &&
           L.tail_off == 0 && L.had_block == 0;
}

bool native_expert_i8_by_default() noexcept { return i8_switch() != 0; }

bool native_expert_i8_floor_gated() noexcept { return false; }

// The Qwen4-35B-A3B build (q4_lite) takes no few-rows route by default: its experts' int8 path is the matrix-core tile
// (iq_mmq_h11.comp, a card with float16 matrices), which is as fast as the grouped kernels from ~2 rows an expert, and a short prompt's layers below the
// CUDA crossing (7) lost to it.  UD-Q4_K_XL, prompt ms, STRATA_I8_FEWROWS 7 -> 0: RX 9070 XT 16 tokens 102-103 -> 97,
// 64 182 -> 150, 128 198-210 -> 179-183, 256 220-222 (unchanged); RX 7900 XTX 16 tokens 97-101 -> 86 (from 64 tokens it
// streams: unchanged).  STRATA_I8_FEWROWS=<n> sets a limit by hand.
int native_expert_i8_few_rows_limit() noexcept {
    if (i8_switch() == 0) return 0;
    static const int dflt =
        std::string_view(strata::core::kGeometryName) == "q4_lite" && strata::gpu::vulkan::device_has_coopmat(false, true) ? 0 : kI8FewRowsDefault;
    return i8_fewrows_limit(std::getenv("STRATA_I8_FEWROWS"), dflt);
}

}  // namespace strata::kernels
