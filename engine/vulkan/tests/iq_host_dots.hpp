// engine/vulkan/tests/iq_host_dots.hpp - the host-side reference for the i-quant dots and the values that
// surround them, transcribed from engine/src/split/src/qdot.cuh (the golden gate's source of truth) and
// iq_kernels.cu's q8_1 helpers.
//
// vk_qdot_test.cpp uses dot() for Strata's Q2_0 (the one format with no stored CUDA digest) and the f16 /
// digest helpers; vk_grouped_test.cpp uses dot() for every format's row_dot, plus warp_sum, swiglu and
// q8_1_store for the native_expert_grouped reference.  The dots here are the CUDA text: get_int_b2/b4 reads of
// little-endian memory, __byte_perm as PTX's prmt default mode, __vcmpne4 / __vsub4 as byte lanes, and qd_dp4a
// as four signed byte products.  The five formats with stored digests are proved equal to CUDA on the device by
// vk_qdot_test; this file is the same reference those digests came from, so a grouped-pipeline mismatch is
// attributable to the wiring, not to the dot.
//
// Header-only and single-TU per test binary: it defines the quant header's tables (GGML_COMMON_IMPL_CPP).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"
#include "dense_host_dots.hpp"   // Q4_K / Q5_K / Q8_0, the Unsloth UD packs' expert formats

namespace iqhost {

// ---- half <-> float, exact both ways (CUDA's __float2half / __half2float) ----------------------------------

// f32 -> f16 bits, IEEE round-to-nearest-even with subnormals
inline uint32_t f32_to_f16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t F = x & 0x7FFFFFFFu;
    uint32_t h;
    if (F >= 0x38800000u) {                     // normal half, inf or nan
        if (F >= 0x47800000u) h = 0x7C00u | ((F & 0x800000u) ? 0x200u : 0u);
        else {
            const uint32_t t = F - 0x38000000u, m = t >> 13, rem = t & 0x1FFFu;
            h = m + ((rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ? 1u : 0u);
        }
    } else if (F >= 0x33000000u) {              // subnormal half (|v| >= 2^-25)
        const uint32_t shift = 126u - (F >> 23);
        const uint32_t m = (F & 0x7FFFFFu) | 0x800000u;
        const uint32_t hm = m >> shift, rem = m & ((1u << shift) - 1u), tie = 1u << (shift - 1u);
        h = hm + ((rem > tie || (rem == tie && (hm & 1u))) ? 1u : 0u);
    } else {
        h = 0;                                  // below half the smallest subnormal
    }
    return h | sign;
}

inline float f16_to_f32(uint16_t hh) {
    uint32_t x = (uint32_t(hh) & 0x8000u) << 16u;
    const uint32_t e = (hh >> 10) & 0x1Fu, m = hh & 0x3FFu;
    if (e == 0u) {
        if (m != 0u) {
            uint32_t ee = 127u - 15u + 1u, mm = m;
            while ((mm & 0x400u) == 0u) { mm <<= 1u; --ee; }
            x |= (ee << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        x |= 0x7F800000u | (m << 13);
    } else {
        x |= ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline uint16_t f32_to_f16_bits(float v) { return (uint16_t) f32_to_f16(v); }

// ---- the integer primitives (qdot.cuh 113-170) ------------------------------------------------------------

// __byte_perm(a, b, s): PTX prmt default mode - bits 2:0 pick the source byte, bit 3 replicates its sign
inline uint32_t byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t nib = (s >> (4u * i)) & 0xFu, idx = nib & 7u;
        uint32_t src = idx < 4u ? ((a >> (8u * idx)) & 0xFFu) : ((b >> (8u * (idx - 4u))) & 0xFFu);
        if ((nib & 8u) != 0u && (src & 0x80u) != 0u) src = 0xFFu;
        r |= src << (8u * i);
    }
    return r;
}

inline int byteat_s(uint32_t v, uint32_t i) { return int(v << (24u - 8u * i)) >> 24; }

inline int dp4a(int a, int b, int c) {   // qd_dp4a
    for (int i = 0; i < 4; ++i) c += byteat_s((uint32_t) a, (uint32_t) i) * byteat_s((uint32_t) b, (uint32_t) i);
    return c;
}

inline int vcmpne4(uint32_t a) {         // __vcmpne4(a, 0)
    uint32_t r = 0u;
    for (int i = 0; i < 4; ++i)
        if (((a >> (8 * i)) & 0xFFu) != 0u) r |= 0xFFu << (8 * i);
    return int(r);
}

inline int vsub4(int a, int b) {         // __vsub4
    uint32_t r = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t d = (((uint32_t) a >> (8 * i)) - ((uint32_t) b >> (8 * i))) & 0xFFu;
        r |= d << (8 * i);
    }
    return int(r);
}

// CUDA's get_int_b2 reads the word at byte 4*i32 as two u16 halves (the cast to uint16_t*, indexing
// 2*i32 and 2*i32+1): a 4-byte little-endian load, just split for alignment.
inline uint16_t h16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline int get_int_b2(const uint8_t* x, int i32) {
    return (int) ((uint32_t) h16(x + 4 * (size_t) i32) | ((uint32_t) h16(x + 4 * (size_t) i32 + 2) << 16));
}

inline int get_int_b4(const uint8_t* x, int i32) {
    int v;
    std::memcpy(&v, x + 4 * (size_t) i32, 4);
    return v;
}

inline uint32_t unpack_ksigns(uint8_t v) {   // the 8th sign is the parity; broadcast over the four bytes
    uint32_t p = 0u;
    for (int i = 0; i < 8; ++i) p ^= (v >> i) & 1u;
    const uint32_t s = (uint32_t) v ^ (p << 7);
    return s * 0x01010101u;
}

// get_int_from_table_16's CUDA branch: the even nibbles into x, the odd into y
inline void table16(uint32_t q4, int* x, int* y) {
    const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t low = byte_perm(t[0], t[1], q4 >> sh);
        const uint32_t high = byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = byte_perm(low, high, sel >> sh);
    }
    *x = (int) byte_perm(tmp[0], tmp[1], 0x6420u);
    *y = (int) byte_perm(tmp[0], tmp[1], 0x7531u);
}

// ---- Fmt<T> (iq_kernels.cu 804-816): qk, ipb (dot calls a block), step (iqs of call 0), vdr -----------------
struct FmtC {
    int qk, ipb, step, vdr;
};

inline bool fmt_of(int t, FmtC* f) {
    switch (t) {
        case 18: *f = {256, 8, 2, 2}; return true;   // IQ3_XXS
        case 20: *f = {32, 2, 2, 2}; return true;    // IQ4_NL
        case 21: *f = {256, 8, 2, 2}; return true;   // IQ3_S
        case 22: *f = {256, 8, 2, 2}; return true;   // IQ2_S
        case 23: *f = {256, 8, 4, 4}; return true;   // IQ4_XS
        case 42: *f = {64, 2, 1, 1}; return true;    // Q2_0
        case 12: *f = {256, 16, 2, 2}; return true;  // Q4_K
        case 13: *f = {256, 16, 2, 2}; return true;  // Q5_K
        case 14: *f = {256, 32, 1, 1}; return true;  // Q6_K
        case 10: *f = {256, 8, 1, 1}; return true;   // Q2_K
        case 11: *f = {256, 8, 1, 1}; return true;   // Q3_K
        case 16: *f = {256, 8, 2, 2}; return true;   // IQ2_XXS
        case 17: *f = {256, 8, 2, 2}; return true;   // IQ2_XS
        case 19: *f = {256, 8, 1, 1}; return true;   // IQ1_S
        case 29: *f = {256, 8, 1, 1}; return true;   // IQ1_M
        case 8: *f = {32, 4, 2, 2}; return true;     // Q8_0
        case 7: *f = {32, 2, 2, 2}; return true;     // Q5_1
        default: return false;
    }
}

inline int block_bytes(int t) {
    switch (t) {
        case 18: return 98;   // block_iq3_xxs
        case 20: return 18;   // block_iq4_nl
        case 21: return 110;  // block_iq3_s
        case 22: return 82;   // block_iq2_s
        case 23: return 136;  // block_iq4_xs
        case 12: return 144;  // block_q4_K
        case 13: return 176;  // block_q5_K
        case 14: return 210;  // block_q6_K
        case 10: return 84;   // block_q2_K
        case 11: return 110;  // block_q3_K
        case 16: return 66;   // block_iq2_xxs
        case 17: return 74;   // block_iq2_xs
        case 19: return 50;   // block_iq1_s
        case 29: return 56;   // block_iq1_m
        case 8: return 34;    // block_q8_0
        case 7: return 24;    // block_q5_1
        default: return 18;   // block_q2_0
    }
}

// ---- the six dots (qdot.cuh 495-663; q2_0 from iq_kernels.cu:90) ------------------------------------------
// w points at the row's block 0, y at the activation row's block_q8_1[0]; kbx/iqs are row_dot's call indices.

inline float dot_iq4_nl(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* bq4 = w + (size_t) kbx * 18;
    const uint8_t* bq8 = y + (size_t) kbx * 36;             // one q8_1 block per weight block
    int sumi = 0;
    for (int l = 0; l < 2; ++l) {                           // VDR_Q4_0
        int vx, vy;
        table16((uint32_t) get_int_b2(bq4 + 2, iqs + l), &vx, &vy);
        sumi = dp4a(vx, get_int_b4(bq8 + 4, iqs + l + 0), sumi);
        sumi = dp4a(vy, get_int_b4(bq8 + 4, iqs + l + 4), sumi);
    }
    const float d = f16_to_f32(h16(bq4)) * f16_to_f32(h16(bq8));
    return d * (float) sumi;
}

inline float dot_iq4_xs(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* bq4 = w + (size_t) kbx * 136;
    const uint8_t* bq8 = y + (size_t) kbx * 288 + (size_t) (iqs / 4) * 36;
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        int vx, vy;
        table16((uint32_t) get_int_b4(bq4 + 8, iqs + j), &vx, &vy);
        sumi = dp4a(vx, get_int_b4(bq8 + 4, j + 0), sumi);
        sumi = dp4a(vy, get_int_b4(bq8 + 4, j + 4), sumi);
    }
    const int ls = ((bq4[4 + iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((h16(bq4 + 2) >> (iqs / 2))) & 0x03) << 4;
    sumi *= ls - 32;
    const float d = f16_to_f32(h16(bq4)) * f16_to_f32(h16(bq8));
    return d * (float) sumi;
}

inline float dot_iq3_s(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* bq3 = w + (size_t) kbx * 110;
    const uint8_t* bq8 = y + (size_t) kbx * 288 + (size_t) (iqs / 2) * 36;
    // qs_packed: get_int_b2(qs, iqs+0) then iqs+1, as one little-endian int2
    uint8_t qs[8];
    const int q0 = get_int_b2(bq3 + 2, iqs + 0), q1 = get_int_b2(bq3 + 2, iqs + 1);
    std::memcpy(qs + 0, &q0, 4);
    std::memcpy(qs + 4, &q1, 4);
    const int qh = bq3[66 + iqs / 2];
    const int sp32 = get_int_b2(bq3 + 74, iqs / 2);
    uint8_t sp[4];
    std::memcpy(sp, &sp32, 4);
    int sumi = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t gx = iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)];
        const uint32_t gy = iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)];
        const int s0 = vcmpne4((uint32_t) (((sp[l0 / 2] & 0x03) << 7) | ((sp[l0 / 2] & 0x0C) << 21)));
        const int s1 = vcmpne4((uint32_t) (((sp[l0 / 2] & 0x30) << 3) | ((sp[l0 / 2] & 0xC0) << 17)));
        sumi = dp4a(vsub4((int) gx ^ s0, s0), get_int_b4(bq8 + 4, l0 + 0), sumi);
        sumi = dp4a(vsub4((int) gy ^ s1, s1), get_int_b4(bq8 + 4, l0 + 1), sumi);
    }
    sumi *= 1 + 2 * ((bq3[106 + iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = f16_to_f32(h16(bq3)) * f16_to_f32(h16(bq8));
    return d * (float) sumi;
}

inline float dot_iq3_xxs(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* bq3 = w + (size_t) kbx * 98;
    const uint8_t* bq8 = y + (size_t) kbx * 288 + (size_t) (iqs / 2) * 36;
    const int q0 = get_int_b2(bq3 + 2, iqs), q1 = get_int_b2(bq3 + 2, iqs + 1);
    uint8_t q3[8];
    std::memcpy(q3 + 0, &q0, 4);
    std::memcpy(q3 + 4, &q1, 4);
    const uint32_t aux32 = (uint32_t) get_int_b2(bq3 + 2, QK_K / 16 + iqs / 2);
    int sumi = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t signs = unpack_ksigns((uint8_t) (aux32 >> (7 * l0 / 2)));
        const int s0 = vcmpne4(signs & 0x08040201u);
        const int s1 = vcmpne4(signs & 0x80402010u);
        sumi = dp4a(vsub4((int) iq3xxs_grid[q3[l0 + 0]] ^ s0, s0), get_int_b4(bq8 + 4, l0 + 0), sumi);
        sumi = dp4a(vsub4((int) iq3xxs_grid[q3[l0 + 1]] ^ s1, s1), get_int_b4(bq8 + 4, l0 + 1), sumi);
    }
    const int ls = (int) (aux32 >> 28);
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = f16_to_f32(h16(bq3)) * f16_to_f32(h16(bq8));
    return d * (float) sumi;
}

inline float dot_iq2_s(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* bq2 = w + (size_t) kbx * 82;
    const uint8_t* bq8 = y + (size_t) kbx * 288 + (size_t) (iqs / 2) * 36;
    uint8_t qs[4];
    const int qs_packed = get_int_b2(bq2 + 2, iqs / 2);
    std::memcpy(qs, &qs_packed, 4);
    const int qh = bq2[66 + iqs / 2];
    uint8_t sp[4];
    const int sp32 = get_int_b2(bq2 + 2, QK_K / 32 + iqs / 2);
    std::memcpy(sp, &sp32, 4);
    const int ls0 = bq2[74 + iqs / 2] & 0x0F;
    const int ls1 = bq2[74 + iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint32_t gi = (uint32_t) qs[l0 / 2] | (((uint32_t) qh << (8 - l0)) & 0x300u);
        const int32_t* gp = (const int32_t*) (iq2s_grid + gi);   // the pair of grid words
        const int s0 = vcmpne4((uint32_t) (((sp[l0 / 2] & 0x03) << 7) | ((sp[l0 / 2] & 0x0C) << 21)));
        const int s1 = vcmpne4((uint32_t) (((sp[l0 / 2] & 0x30) << 3) | ((sp[l0 / 2] & 0xC0) << 17)));
        const int gl = vsub4(gp[0] ^ s0, s0);
        const int gh = vsub4(gp[1] ^ s1, s1);
        const int u0 = get_int_b4(bq8 + 4, l0 + 0);
        const int u1 = get_int_b4(bq8 + 4, l0 + 1);
        if (l0 < 4) {
            sumi0 = dp4a(gl, u0, sumi0);
            sumi0 = dp4a(gh, u1, sumi0);
        } else {
            sumi1 = dp4a(gl, u0, sumi1);
            sumi1 = dp4a(gh, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = f16_to_f32(h16(bq2)) * f16_to_f32(h16(bq8));
    return d * (float) sumi;
}

// vec_dot_q2_0_q8_1 (iq_kernels.cu:90): K = 64, two q8_1 blocks a weight block
inline float dot_q2_0(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* bq2 = w + (size_t) kbx * 18;
    const float d2 = f16_to_f32(h16(bq2));
    const uint8_t* bq8 = y + (size_t) kbx * 72 + (size_t) iqs * 36;
    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        int16_t q16;
        std::memcpy(&q16, bq2 + 2 + 2 * (size_t) (iqs * 4 + j), 2);
        const int q = q16;
        const uint32_t u = (uint32_t) get_int_b4(bq8 + 4, j * 2 + 0);
        const uint32_t v = (uint32_t) get_int_b4(bq8 + 4, j * 2 + 1);
        const uint32_t qe = byte_perm(0x020100FFu, 0x020100FFu, (uint32_t) q);
        const uint32_t qo = byte_perm(0x020100FFu, 0x020100FFu, (uint32_t) (q >> 2));
        const uint32_t qx = byte_perm(qe, qo, 0x5140u);
        const uint32_t qy = byte_perm(qe, qo, 0x7362u);
        sumi = dp4a((int) u, (int) qx, sumi);
        sumi = dp4a((int) v, (int) qy, sumi);
    }
    const float d8 = f16_to_f32(h16(bq8));
    return (d2 * d8) * (float) sumi;
}

// vec_dot_q5_1_q8_1 of iq_kernels.cu:521 (the experts' Fmt<7>; qdot.cuh's differs): the min term from a dp4a of the
// activations, the tail fused as LLVM and nvcc contract sumi * (d * d8) + sumu * (m * d8)
inline float dot_q5_1(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 24;
    const uint8_t* q8 = y + (size_t) kbx * 36;
    const int qh = get_int_b4(b + 4, 0);
    int sumi = 0, sumu = 0;
    for (int i = 0; i < 2; ++i) {
        const int vl = get_int_b4(b + 8, iqs + i);
        const int vh = qh >> (4 * (iqs + i));
        const int u0 = get_int_b4(q8 + 4, iqs + i), u1 = get_int_b4(q8 + 4, iqs + i + 4);
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (int) (((uint32_t) vh << 4) & 0x00000010u);
        vi0 |= (int) (((uint32_t) vh << 11) & 0x00001000u);
        vi0 |= (int) (((uint32_t) vh << 18) & 0x00100000u);
        vi0 |= (int) (((uint32_t) vh << 25) & 0x10000000u);
        sumi = dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (int) (((uint32_t) vh << 2) & 0x00100000u);
        vi1 |= (int) (((uint32_t) vh << 9) & 0x10000000u);
        sumi = dp4a(vi1, u1, sumi);
        sumu = dp4a(0x01010101, u1, dp4a(0x01010101, u0, sumu));
    }
    const float d8 = f16_to_f32(h16(q8));
    const float a = f16_to_f32(h16(b)) * d8, bm = f16_to_f32(h16(b + 2)) * d8;
    return std::fma((float) sumi, a, (float) sumu * bm);
}

// vec_dot_q2_K_q8_1 / vec_dot_q3_K_q8_1 (iq_kernels.cu:704 / 735), transcribed: ISTA-DASLab's K-quant GGUFs.  Q2_K's tail
// d8 * (d * sumi - dmin * sumu) with the first product fused into the subtraction, as hipcc and nvcc contract it.
inline float dot_q2_k(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 84;
    const uint8_t* q8 = y + (size_t) kbx * 288 + (size_t) iqs * 36;
    const uint8_t* q = b + 16 + 32 * (iqs >> 2);
    const int shift = 2 * (iqs & 3);
    int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
    for (int k = 0; k < 4; ++k) {
        const int q0 = (get_int_b2(q, k) >> shift) & 0x03030303;
        const int q1 = (get_int_b2(q, k + 4) >> shift) & 0x03030303;
        const int u0 = get_int_b4(q8 + 4, k), u1 = get_int_b4(q8 + 4, k + 4);
        sumi0 = dp4a(q0, u0, sumi0);
        sumu0 = dp4a(0x01010101, u0, sumu0);
        sumi1 = dp4a(q1, u1, sumi1);
        sumu1 = dp4a(0x01010101, u1, sumu1);
    }
    const uint8_t sc0 = b[2 * iqs], sc1 = b[2 * iqs + 1];
    const int sumi = sumi0 * (sc0 & 0x0F) + sumi1 * (sc1 & 0x0F);
    const int sumu = sumu0 * (sc0 >> 4) + sumu1 * (sc1 >> 4);
    const float d = f16_to_f32(h16(b + 80)), dmin = f16_to_f32(h16(b + 82)), d8 = f16_to_f32(h16(q8));
    return d8 * std::fma(d, (float) sumi, -(dmin * (float) sumu));
}
inline int q3_k_scale_at(const uint8_t* s, int is) {
    const int us = is < 4  ? ((s[is] & 0xF) | (((s[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((s[is] & 0xF) | (((s[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((s[is - 8] >> 4) | (((s[is] >> 4) & 3) << 4)) :
                             ((s[is - 8] >> 4) | (((s[is - 4] >> 6) & 3) << 4));
    return us - 32;
}
inline float dot_q3_k(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 110;
    const uint8_t* q8 = y + (size_t) kbx * 288 + (size_t) iqs * 36;
    const uint8_t* q = b + 32 + 32 * (iqs >> 2);
    const int shift = 2 * (iqs & 3);
    int sumi0 = 0, sumi1 = 0;
    for (int k = 0; k < 4; ++k) {
        const uint32_t ql0 = ((uint32_t) get_int_b2(q, k) >> shift) & 0x03030303u;
        const uint32_t hm0 = ((uint32_t) get_int_b2(b, k) >> iqs) & 0x01010101u;
        sumi0 = dp4a(vsub4((int) (ql0 | (hm0 << 2)), 0x04040404), get_int_b4(q8 + 4, k), sumi0);
        const uint32_t ql1 = ((uint32_t) get_int_b2(q, k + 4) >> shift) & 0x03030303u;
        const uint32_t hm1 = ((uint32_t) get_int_b2(b, k + 4) >> iqs) & 0x01010101u;
        sumi1 = dp4a(vsub4((int) (ql1 | (hm1 << 2)), 0x04040404), get_int_b4(q8 + 4, k + 4), sumi1);
    }
    const int s0 = q3_k_scale_at(b + 96, 2 * iqs), s1 = q3_k_scale_at(b + 96, 2 * iqs + 1);
    return f16_to_f32(h16(b + 108)) * f16_to_f32(h16(q8)) * (float) (sumi0 * s0 + sumi1 * s1);
}

// iq1s_grid_gpu (the GPU table; the C++ side of the quant header has only iq1s_grid): a point's 8 values + 1 in 4-bit fields,
// values 0..3 the bytes' low nibbles, 4..7 the high ones
inline const uint32_t* iq1s_gpu() {
    static const std::vector<uint32_t> t = [] {
        std::vector<uint32_t> g(NGRID_IQ1S);
        for (int i = 0; i < NGRID_IQ1S; ++i) {
            uint32_t w = 0;
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = (uint32_t) ((int8_t) (iq1s_grid[i] >> (8 * j)) + 1);
                w |= v << (j < 4 ? 8 * j : 8 * (j - 4) + 4);
            }
            g[i] = w;
        }
        return g;
    }();
    return t.data();
}

// vec_dot_iq2_xxs_q8_1 / iq2_xs / iq1_s / iq1_m (iq_kernels.cu:164 / 200 / 341 / 367), transcribed: ISTA-DASLab's GSQ-RCO
// files.  The float tails as hipcc contracts them: IQ1_S's sumi + delta * sumy and IQ1_M's sumf += delta * sumy fused, IQ1_M's
// (a * sc0 + b * sc1) with the first product fused into the sum.
inline float dot_iq2_xxs(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 66;
    const uint8_t* q8 = y + (size_t) kbx * 288 + (size_t) (iqs / 2) * 36;
    const uint32_t q2 = (uint32_t) get_int_b2(b + 2, iqs), aux32 = (uint32_t) get_int_b2(b + 2, iqs + 1);
    int sumi = 0;
    for (int k = 0; k < 4; ++k) {
        const uint64_t gp = iq2xxs_grid[(q2 >> (8 * k)) & 0xFF];
        const uint32_t signs = unpack_ksigns((uint8_t) (aux32 >> (7 * k)));
        const int s0 = vcmpne4(signs & 0x08040201u), s1 = vcmpne4(signs & 0x80402010u);
        sumi = dp4a(vsub4((int) (uint32_t) gp ^ s0, s0), get_int_b4(q8 + 4, 2 * k), sumi);
        sumi = dp4a(vsub4((int) (uint32_t) (gp >> 32) ^ s1, s1), get_int_b4(q8 + 4, 2 * k + 1), sumi);
    }
    const int ls = (int) (aux32 >> 27 | 1);
    sumi = sumi * ls / 8;
    const float d = f16_to_f32(h16(b)) * f16_to_f32(h16(q8));
    return d * (float) sumi;
}
inline float dot_iq2_xs(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 74;
    const uint8_t* q8 = y + (size_t) kbx * 288 + (size_t) (iqs / 2) * 36;
    const int ls0 = b[66 + iqs / 2] & 0x0F, ls1 = b[66 + iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
    for (int k = 0; k < 4; ++k) {
        const uint16_t q = (uint16_t) (b[2 + 4 * iqs + 2 * k] | (b[3 + 4 * iqs + 2 * k] << 8));
        const uint64_t gp = iq2xs_grid[q & 0x1FF];
        const uint32_t signs = unpack_ksigns((uint8_t) (q >> 9));
        const int s0 = vcmpne4(signs & 0x08040201u), s1 = vcmpne4(signs & 0x80402010u);
        const int gl = vsub4((int) (uint32_t) gp ^ s0, s0), gh = vsub4((int) (uint32_t) (gp >> 32) ^ s1, s1);
        const int u0 = get_int_b4(q8 + 4, 2 * k), u1 = get_int_b4(q8 + 4, 2 * k + 1);
        if (k < 2) sumi0 = dp4a(gh, u1, dp4a(gl, u0, sumi0));
        else sumi1 = dp4a(gh, u1, dp4a(gl, u0, sumi1));
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = f16_to_f32(h16(b)) * f16_to_f32(h16(q8));
    return d * (float) sumi;
}
inline float dot_iq1_s(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 50;
    const uint8_t* q8 = y + (size_t) kbx * 288 + (size_t) iqs * 36;
    const uint16_t qh = (uint16_t) (b[34 + 2 * iqs] | (b[35 + 2 * iqs] << 8));
    int sumi = 0, sumy = 0;
    for (int k = 0; k < 4; ++k) {
        const uint32_t g = iq1s_gpu()[b[2 + 4 * iqs + k] | (((qh >> (3 * k)) & 7) << 8)];
        const int u0 = get_int_b4(q8 + 4, 2 * k), u1 = get_int_b4(q8 + 4, 2 * k + 1);
        sumi = dp4a((int) (g & 0x0F0F0F0Fu), u0, sumi);
        sumi = dp4a((int) ((g >> 4) & 0x0F0F0F0Fu), u1, sumi);
        sumy = dp4a(u0, 0x01010101, sumy);
        sumy = dp4a(u1, 0x01010101, sumy);
    }
    const float delta = (qh & 0x8000) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const int sc = 2 * ((qh >> 12) & 0x07) + 1;
    const float d = f16_to_f32(h16(b)) * f16_to_f32(h16(q8));
    return d * (float) sc * std::fma(delta, (float) sumy, (float) sumi);
}
inline float dot_iq1_m(const uint8_t* w, const uint8_t* y, int kbx, int iqs) {
    const uint8_t* b = w + (size_t) kbx * 56;
    const uint8_t* q8 = y + (size_t) kbx * 288 + (size_t) iqs * 36;
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
    for (int k = 0; k < 4; ++k) {
        const int qhl = b[32 + 2 * iqs + k / 2] >> (4 * (k % 2));
        const uint32_t g = iq1s_gpu()[b[4 * iqs + k] | ((qhl & 0x07) << 8)];
        const int u0 = get_int_b4(q8 + 4, 2 * k), u1 = get_int_b4(q8 + 4, 2 * k + 1);
        sumi[k / 2] = dp4a((int) (g & 0x0F0F0F0Fu), u0, sumi[k / 2]);
        sumi[k / 2] = dp4a((int) ((g >> 4) & 0x0F0F0F0Fu), u1, sumi[k / 2]);
        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f * IQ1M_DELTA / 0x08);
        int sumy = 0;
        sumy = dp4a(u0, 0x01010101, sumy);
        sumy = dp4a(u1, 0x01010101, sumy);
        sumf[k / 2] = std::fma(delta, (float) sumy, sumf[k / 2]);
    }
    uint16_t sc[4];
    for (int i = 0; i < 4; ++i) sc[i] = (uint16_t) (b[48 + 2 * i] | (b[49 + 2 * i] << 8));
    const uint16_t sbits = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    const float d = f16_to_f32(sbits) * f16_to_f32(h16(q8));
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1, sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * std::fma((float) sumi[0] + sumf[0], (float) sc0, ((float) sumi[1] + sumf[1]) * (float) sc1);
}

inline float dot(int fmt, const uint8_t* wrow, const uint8_t* y, int kbx, int iqs) {
    switch (fmt) {
        case 12: return dense_host::dot_q4_k(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 13: return dense_host::dot_q5_k(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 14: return dense_host::dot_q6_k(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 8: return dense_host::dot_q8_0(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 7: return dot_q5_1(wrow, y, kbx, iqs);
        case 10: return dot_q2_k(wrow, y, kbx, iqs);
        case 11: return dot_q3_k(wrow, y, kbx, iqs);
        case 16: return dot_iq2_xxs(wrow, y, kbx, iqs);
        case 17: return dot_iq2_xs(wrow, y, kbx, iqs);
        case 19: return dot_iq1_s(wrow, y, kbx, iqs);
        case 29: return dot_iq1_m(wrow, y, kbx, iqs);
        case 18: return dot_iq3_xxs(wrow, y, kbx, iqs);
        case 20: return dot_iq4_nl(wrow, y, kbx, iqs);
        case 21: return dot_iq3_s(wrow, y, kbx, iqs);
        case 22: return dot_iq2_s(wrow, y, kbx, iqs);
        case 23: return dot_iq4_xs(wrow, y, kbx, iqs);
        default: return dot_q2_0(wrow, y, kbx, iqs);
    }
}

// ---- row_dot / warp_sum / SwiGLU / q8_1 (iq_kernels.cu 865, 875, 2830, 2857) ------------------------------
// The 32-lane xor tree, offsets 16..1, each lane ending with the full sum.
inline void warp_sum_32(float* s) {
    float t[32];
    for (int o = 16; o > 0; o >>= 1) {
        for (int l = 0; l < 32; ++l) t[l] = s[l] + s[l ^ o];
        std::memcpy(s, t, sizeof t);
    }
}

inline float row_dot(int fmt, const uint8_t* wrow, const uint8_t* y, int nb) {
    const FmtC f = [&] { FmtC c{}; fmt_of(fmt, &c); return c; }();
    float s[32] = {};
    for (int k = 0; k < nb * f.ipb; ++k) s[k & 31] += dot(fmt, wrow, y, k / f.ipb, f.step * (k % f.ipb));
    warp_sum_32(s);
    return s[0];
}

// __expf: ex2.approx.f32(x * log2 e), the two operations the shader's iq_expf writes
inline float expf_(float x) { return std::exp2f(x * 1.4426950408889634f); }

inline float q8_1_finite_(float v) {
    return std::fabs(v) > 65504.0f ? std::copysign(65504.0f, v) : v;
}

inline int q8_1_quant_(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = std::round(xi / d);
    return (int) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// q8_1_store for one 32-value block: writes d, s (fp16) and 32 int8 codes into a 36-byte block
inline void q8_1_store_block(const float* x, uint8_t* blk) {
    float amax[32], sum[32];
    for (int i = 0; i < 32; ++i) { amax[i] = std::fabs(x[i]); sum[i] = x[i]; }
    for (int o = 16; o > 0; o >>= 1) {
        float ta[32], ts[32];
        for (int i = 0; i < 32; ++i) { ta[i] = std::max(amax[i], amax[i ^ o]); ts[i] = sum[i] + sum[i ^ o]; }
        std::memcpy(amax, ta, sizeof ta);
        std::memcpy(sum, ts, sizeof ts);
    }
    const float d = q8_1_finite_(amax[0] / 127.0f);
    const uint16_t hd = f32_to_f16_bits(d), hs = f32_to_f16_bits(q8_1_finite_(sum[0]));
    std::memcpy(blk + 0, &hd, 2);
    std::memcpy(blk + 2, &hs, 2);
    for (int i = 0; i < 32; ++i) blk[4 + i] = (uint8_t) (int8_t) q8_1_quant_(x[i], d, amax[0]);
}

// the SwiGLU value of swiglu_q8_1_entries_kernel: h = (g / (1 + __expf(-g))) * up
inline float swiglu(float g, float up) {
    const float h = (g / (1.0f + expf_(-g))) * up;
    return h;
}

}  // namespace iqhost
