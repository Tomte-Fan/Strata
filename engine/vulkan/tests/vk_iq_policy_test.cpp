// tests/vk_iq_policy_test.cpp - host-only (no device, no render node) check of iq_policy.cpp: the row
// sizes, the expert-blob geometry and the scratch formulas, against expectations written from the GGUF
// format definitions (block bytes and block sizes transcribed from engine/include/strata/quant/
// strata-quant-common.h's own struct definitions, so a case-table slip in iq_policy.cpp shows up as a
// wrong row size while the struct sizes come from the same headers the pack loader uses).
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/i8_expert_rule.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace {

int g_checks = 0, g_fails = 0;
void eq(size_t got, size_t want, const char* what) {
    ++g_checks;
    if (got != want) {
        ++g_fails;
        std::printf("FAIL %s: got %zu want %zu\n", what, got, want);
    }
}

using strata::kernels::iq_row_bytes;
using strata::kernels::NativeExpertLayout;

}  // namespace

namespace strata::kernels {

// prefill.cpp re-declares this one outside the header; the policy file defines it, the test asks it.
bool native_expert_i8_floor_gated() noexcept;

}  // namespace strata::kernels

int main() {
    using strata::kernels::native_expert_layout;
    using strata::kernels::native_expert_scratch_bytes;
    using strata::kernels::native_expert_i8_scratch_bytes;

    // Row bytes: one block of each type first (n = its block size), then n = 2560 / 640 multiples.
    // Expected block bytes are the GGUF definitions: q4_0 18 (d + 16 codes), q4_1 20, q5_0 22, q5_1 24,
    // q8_0 34, q2_0 18 per 64 values (2 bpv), iq4_nl 18 (same shape as q4_0).
    eq(iq_row_bytes(2, 32), 18, "q4_0/32");
    eq(iq_row_bytes(2, 2560), 80 * 18, "q4_0/2560");
    eq(iq_row_bytes(3, 32), 20, "q4_1/32");
    eq(iq_row_bytes(6, 32), 22, "q5_0/32");
    eq(iq_row_bytes(7, 32), 24, "q5_1/32");
    eq(iq_row_bytes(8, 32), 34, "q8_0/32");
    eq(iq_row_bytes(42, 64), 18, "q2_0/64");
    eq(iq_row_bytes(42, 640), 10 * 18, "q2_0/640");
    eq(iq_row_bytes(20, 32), 18, "iq4_nl/32");
    eq(iq_row_bytes(20, 640), 20 * 18, "iq4_nl/640");

    // The i-quants and k-quants: block bytes per the GGUF layouts (iq2_xxs 66, iq2_xs 74, iq2_s 82,
    // iq3_xxs 98, iq3_s 110, iq1_m 56, iq4_xs 136, q3_K 110, q4_K 144, q5_K 176, q6_K 210, nvfp4 36).
    eq(iq_row_bytes(16, 256), 66, "iq2_xxs/256");
    eq(iq_row_bytes(17, 256), 74, "iq2_xs/256");
    eq(iq_row_bytes(22, 256), 82, "iq2_s/256");
    eq(iq_row_bytes(18, 256), 98, "iq3_xxs/256");
    eq(iq_row_bytes(21, 256), 110, "iq3_s/256");
    eq(iq_row_bytes(29, 256), 56, "iq1_m/256");
    eq(iq_row_bytes(23, 256), 136, "iq4_xs/256");
    eq(iq_row_bytes(11, 256), 110, "q3_K/256");
    eq(iq_row_bytes(12, 256), 144, "q4_K/256");
    eq(iq_row_bytes(13, 256), 176, "q5_K/256");
    eq(iq_row_bytes(14, 256), 210, "q6_K/256");
    eq(iq_row_bytes(40, 64), 36, "nvfp4/64");
    eq(iq_row_bytes(30, 100), 200, "bf16/100");

    // A type outside the table (and the trellis types, which the Vulkan port has no kernels for): 0.
    eq(iq_row_bytes(0, 32), 0, "f32");
    eq(iq_row_bytes(1, 32), 0, "f16");
    eq(iq_row_bytes(144, 128), 0, "tq2_t refused");
    eq(iq_row_bytes(149, 128), 0, "tqp7 refused");

    // The blob geometry for the flagship shape (n_embd 2560, n_ff 640): gate/up IQ2_S rows of 10 x 82,
    // down IQ4_NL rows of 20 x 18, gate and up n_ff rows each, down n_embd rows.  The 1971200 here is
    // the per-expert blob_bytes the flagship pack's native_experts.txt lists for its IQ2_S/IQ4_NL
    // layers, and the IQ2_S/Q2_0 pair below its 1510400 - the port's geometry against a real pack.
    const NativeExpertLayout L = native_expert_layout(22, 20, 2560, 640);
    eq(L.gu_row, 10 * 82, "layout gu_row");
    eq(L.d_row, 20 * 18, "layout d_row");
    eq(L.up_off, 640 * 820, "layout up_off");
    eq(L.down_off, 2 * 640 * 820, "layout down_off");
    eq(L.bytes, 1971200, "layout bytes = flagship IQ2_S/IQ4_NL blob");
    eq(native_expert_layout(22, 42, 2560, 640).bytes, 1510400, "layout bytes = flagship IQ2_S/Q2_0 blob");
    eq(L.tail_off, 0, "layout no tail");
    eq(L.had_block, 0, "layout no hadamard");
    eq(L.d_signs == nullptr, true, "layout no signs");

    // NVFP4 on either side adds the {s_gate, s_up, s_down, 0} tail and nothing else changes.
    const NativeExpertLayout T = native_expert_layout(40, 20, 2560, 640);
    eq(T.gu_row, 40 * 36, "nvfp4 gu_row");
    eq(T.tail_off, T.bytes - 16, "nvfp4 tail at the end");
    const NativeExpertLayout T2 = native_expert_layout(22, 40, 2560, 640);
    eq(T2.tail_off, T2.bytes - 16, "nvfp4 down tail");
    const NativeExpertLayout B = native_expert_layout(0, 0, 2560, 640);   // unsupported pair: rows 0, bytes 0
    eq(B.bytes, 0, "unsupported pair has no bytes");

    // Scratch formulas (iq_kernels.cu's arithmetic): three 256-rounded n_ff-float buffers plus the
    // 256-rounded q8_1 activation buffer, and 256 bytes for native_expert_grouped's indirect dispatch arguments
    // (exp_args.comp); the i8 one is the q8_1 buffer plus one group index word.
    eq(native_expert_scratch_bytes(64, 640), 3 * (((64ull * 640 * 4) + 255) & ~255ull) + (((64ull * 20 * 36) + 255) & ~255ull) + 256, "scratch 64x640");
    eq(native_expert_scratch_bytes(1, 32), 3 * 256 + 256 + 256, "scratch 1x32");
    eq(native_expert_i8_scratch_bytes(64, 3, 640), (((64ull * 20 * 36) + 255) & ~255ull) + 4 * 4, "i8 scratch 64x3x640");

    // The OWN-I8 route (the prompt's experts on our own int8 kernels: iq_mmq / iq_mmq_cm) is this backend's default for
    // every pair native_expert_supported covers, with no floor rule and CUDA's few-rows default; STRATA_EXPERT_I8=0
    // turns the whole route off (read once per process, so this test checks the defaults).
    if (std::getenv("STRATA_EXPERT_I8") == nullptr && std::getenv("STRATA_I8_FEWROWS") == nullptr) {
        eq(strata::kernels::native_expert_i8_prompt(L, 1024), true, "i8_prompt on a supported pair");
        eq(strata::kernels::native_expert_i8_prompt(B, 1024), false, "i8_prompt off an unsupported pair");
        eq(strata::kernels::native_expert_i8_by_default(), true, "i8_by_default");
        eq(strata::kernels::native_expert_i8_few_rows_limit(), strata::kernels::kI8FewRowsDefault, "i8 few-rows route at its default");
    }
    eq(strata::kernels::native_expert_i8_floor_gated(), false, "i8_floor_gated false");

    std::printf("vk_iq_policy_test: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
