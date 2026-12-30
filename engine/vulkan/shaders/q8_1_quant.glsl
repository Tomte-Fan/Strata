// q8_1_quant.glsl - the q8_1 activation block writer, one transcription shared by every producer of a q8_1
// image (include/strata/kernels/q8_1_finite.hpp + iq_kernels.cu:2830 q8_1_store).
//
// The includer must declare `#version 450`, GL_ARB_gpu_shader_int64 and GL_KHR_shader_subgroup_shuffle, and pin
// a 32-lane subgroup: the amax and sum butterflies are CUDA's 32-lane xor trees, so a wave64 subgroup would
// reduce a different tree (the same reason swiglu_q8_1 / iq_gu / iq_down pin).
//
// One call writes one 32-value block: the {d, s} fp16 pair at words[0] and the 32 int8 codes packed four to a
// word from words[1].  The 32 lanes holding the block's elements are one warp, so the four-code gather is a
// subgroup shuffle and one lane (iqs % 4 == 0) writes each word - a byte-wise store would be a read-modify-write
// race between lanes of the same word.
//
// The helpers below are the surprises of the CUDA source and of this driver, kept:
//   * q8_1_finite is a comparison, not the sign-bit XOR bit trick (that one measured as -0 on both cards).
//   * roundf is written out, because GLSL's round() is SPIR-V Round, whose tie direction the driver chooses
//     (AMD's v_cvt_rpi sends ties toward +inf), while q8_1_quant is C's roundf (ties away from zero).
//   * the f16 store is written out, because RADV lowers packHalf2x16 to v_cvt_pkrtz_f16_f32 (round toward zero):
//     measured on gfx1030 and gfx1100, vk_mmvq_test's first Q8_0 block got d = 0x2ce8 for 0.0767166838 where
//     CUDA's __float2half_rn (and the host reference) give 0x2ce9, and 0.231029674 got 0x3364 instead of 0x3365 -
//     one half ulp low, on most blocks.  f16_rtne_ below is the round-to-nearest-even conversion the pack's q8_1
//     blocks are defined by, so no driver's pack instruction can move a scale.
// The division is `precise` (IEEE div.rn): native_mmvq.cu is built with --use_fast_math and its div.full.f32 is
// up to 2 ulp off, which no Vulkan driver reproduces; q8_1_finite.hpp records the same choice for the fused
// producers, and the two differ in about one code in 10^6 (the header's measurement).

layout(buffer_reference, std430, buffer_reference_align = 4) buffer FQ81 { uint w[]; };

// q8_1_finite.hpp: copysignf(the largest finite half, v) beyond the half range.
float q8_1_finite_(float v) { return abs(v) > 65504.0f ? (sign(v) < 0.0f ? -65504.0f : 65504.0f) : v; }

// roundf: nearest, ties away from zero.  x - trunc(x) is exact in f32, so this is C's roundf for every input.
float q8_1_roundf_(float x) {
    const float t = trunc(x), f = x - t;
    return f >= 0.5f ? t + 1.0f : (f <= -0.5f ? t - 1.0f : t);
}

// f32 -> f16 bits: CUDA's __float2half_rn, shared with kv_q8.comp's scales (f16_rne.glsl).
#include "f16_rne.glsl"

// the block's quantised value of xi for the (finite) scale d; amax == 0 is an all-zero block (q8_1_quant)
int q8_1_quant_(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const precise float q = q8_1_roundf_(xi / d);
    return int(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// __expf (native_mmvq.cu's fast-math expf): ex2.approx.f32(x * M_L2E).  The multiplier is a float literal (the
// `f` suffix): a bare double literal would make glslang compute the product in f64 and round once, a different
// f32 input for about half of all x, which is exactly the ulp difference the ds words then carry.  Shared here
// because the two producers of a SwiGLU q8_1 image (swiglu_q8_1.comp and mmvq.comp's mode 2) must agree.
float iq_expf(float x) { return exp2(x * 1.4426950408889634f); }

// q8_1_store (iq_kernels.cu:2830): the warp holds block i / 32, lane = i % 32
void q8_1_store(float xi, FQ81 y, int i) {
    float amax = abs(xi), sum = xi;
    for (int o = 16; o > 0; o >>= 1) {
        amax = max(amax, subgroupShuffleXor(amax, uint(o)));
        sum += subgroupShuffleXor(sum, uint(o));
    }
    // `precise`: CUDA divides (iq_kernels.cu has no --use_fast_math), so the reciprocal multiply a driver
    // substitutes for amax / 127 changes the low bit of d on some blocks
    const precise float d = q8_1_finite_(amax / 127.0f);
    const uint q = uint(q8_1_quant_(xi, d, amax)) & 0xFFu;
    const int iqs = i & 31;
    // four codes of one word come from four lanes: gather them so that one lane writes the whole word
    const uint q1 = subgroupShuffleXor(q, 1u), q2 = subgroupShuffleXor(q, 2u), q3 = subgroupShuffleXor(q, 3u);
    const uint ib = uint(i >> 5);
    if ((iqs & 3) == 0) y.w[ib * 9u + 1u + uint(iqs >> 2)] = q | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    if (iqs == 0) y.w[ib * 9u] = f16_rtne_(d) | (f16_rtne_(q8_1_finite_(sum)) << 16u);
}
