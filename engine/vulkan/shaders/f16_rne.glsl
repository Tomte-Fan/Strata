// f16_rne.glsl - f32 -> f16 bits, IEEE round-to-nearest-even, the one converter every Vulkan shader that
// stores an fp16 scale uses (q8_1_quant.glsl and kv_q8.comp).
//
// Written out rather than `packHalf2x16`: RADV lowers that to v_cvt_pkrtz_f16_f32 (round toward zero), and the
// measured cost was one half-ulp-low scales on most blocks (q8_1_quant.glsl's header carries the numbers from
// gfx1030 and gfx1100).  This is CUDA's `__float2half_rn` and, bit for bit, the reference's own conversion in
// tests/iq_host_dots.hpp; the engine's host/CUDA converter is include/strata/kernels/f16_bits.hpp.
//
// A quiet NaN (the top mantissa bit set) stays a NaN; a finite overflow becomes an infinity; anything below
// half the smallest subnormal becomes a zero of its sign.  Bit for bit this is tests/iq_host_dots.hpp's
// f32_to_f16, which is the reference the q8_1 gates compare against.

uint f16_rtne_(float v) {
    const uint x = floatBitsToUint(v);
    const uint sign = (x >> 16u) & 0x8000u;
    const uint F = x & 0x7FFFFFFFu;
    uint h;
    if (F >= 0x38800000u) {                          // a normal half, an infinity or a NaN
        // a FINITE value beyond half's range rounds to INFINITY (CUDA's __float2half_rn); only a NaN keeps its
        // mantissa and becomes the quiet NaN 0x7E00.  The first version tested bit 23 here and turned every
        // finite overflow into a NaN - invisible wherever the caller clamps to 65504 first (every q8_1 scale
        // does), and wrong for to_f16, which does not.
        if (F > 0x7F800000u) h = 0x7C00u | 0x200u;
        else if (F >= 0x47800000u) h = 0x7C00u;
        else {
            const uint t = F - 0x38000000u, m = t >> 13u, rem = t & 0x1FFFu;
            h = m + ((rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) ? 1u : 0u);
        }
    } else if (F >= 0x33000000u) {                   // a subnormal half (|v| >= 2^-25)
        const uint shift = 126u - (F >> 23u);
        const uint m = (F & 0x7FFFFFu) | 0x800000u;
        const uint hm = m >> shift, rem = m & ((1u << shift) - 1u), tie = 1u << (shift - 1u);
        h = hm + ((rem > tie || (rem == tie && (hm & 1u) != 0u)) ? 1u : 0u);
    } else {
        h = 0u;                                      // below half the smallest subnormal
    }
    return h | sign;
}
