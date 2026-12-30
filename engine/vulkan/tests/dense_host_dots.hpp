// dense_host_dots.hpp - host transcription of the dense (non-i-quant) dots of engine/src/split/src/qdot.cuh,
// written in the same call shape the shaders use: one dot per (weight block kbx, activation step iqs).
//
// The formats are the pack's dense four: Q8_0, Q4_K, Q5_K, Q6_K.  qdot.cuh's Q4_0 and Q5_1 are left out - the pack
// has neither, and their f32 tails do not reproduce the CUDA build's contraction (Q5_1 rounds its two products
// through fp16 as well; qdot.cuh defines FNX_QD_FAST_FP16 at line 38).
//
// Purpose: a reference the device tests can hold the shaders to.  The golden file's digests come from CUDA code
// compiled with nvcc, whose fp32 multiply-add chains may be contracted into FMA; the integer work is exact and
// unambiguous (dp4a), so the only freedom is the final float combination.  Every dot here therefore takes a
// Combine: kPlain is the source expression with each multiply and add rounded separately, kFma is the same
// expression with the multiply-add(s) fused.  Whichever reproduces the stored digests is the CUDA build's
// structure, and it is what the shader must reproduce (tests/vk_qdot_test.cpp --host reports both).
//
// Weight bytes and q8_1 blocks are raw host buffers; reads are little-endian at arbitrary byte addresses, the
// same contract as the shader's iq_rd (buffers are padded so a 4-byte read at the last byte stays in bounds).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace dense_host {

// kPlain: every multiply and add rounded separately, as the source expression reads.
// kFma:   the multiply-adds fused, which is how nvcc compiled the golden file (qdot_golden.txt is family "cuda",
//         written with nvcc --use_fast_math, whose default is -fmad=true).  Measured: q4_K, q5_K and q6_K match
//         only with kFma, so the shaders write fma() explicitly - a driver's discretion to contract is not enough
//         (RADV contracted q6_K's accumulation on its own but not the others').
enum Combine { kPlain = 0, kFma = 1 };

// a 4-byte little-endian load at any byte address (iq_rd)
inline uint32_t rd(const uint8_t* b, size_t a) {
    uint32_t w;
    std::memcpy(&w, b + a, 4);
    return w;
}

inline uint32_t byteat(uint32_t v, uint32_t i) { return (v >> (8 * i)) & 0xFFu; }
inline int byteat_s(uint32_t v, uint32_t i) { return int(v << (24 - 8 * i)) >> 24; }

// IEEE half -> float, the exact bit algorithm of the shaders' unpack_f16
inline float f16(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) return sign ? -0.0f : 0.0f;
        // subnormal: normalise
        uint32_t e = 0, m = man;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            ++e;
        }
        bits = sign | ((113u - e) << 23) | ((m & 0x3FFu) << 13);
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// __dp4a: four signed byte products accumulated
inline int dp4a(uint32_t a, uint32_t b, int c) {
    for (int i = 0; i < 4; ++i) c += byteat_s(a, uint32_t(i)) * byteat_s(b, uint32_t(i));
    return c;
}
inline int dp4a_const(int c) { return c; }  // 0x01010101 lane: four times the byte

// vec_dot_q8_0_q8_1 (qdot.cuh 359): 34 B blocks (d@0, qs@2), VDR 2
inline float dot_q8_0(const uint8_t* w, uint32_t wrow, const uint8_t* y, uint32_t ybase, int kbx, int iqs,
                      Combine) {
    const uint32_t wb = wrow + uint32_t(kbx) * 34u;
    const uint32_t yb = ybase + uint32_t(kbx) * 36u;
    int sumi = 0;
    for (int i = 0; i < 2; ++i)
        sumi = dp4a(rd(w, wb + 2u + 4u * uint32_t(iqs + i)), rd(y, yb + 4u + 4u * uint32_t(iqs + i)), sumi);
    return f16(rd(w, wb) & 0xFFFFu) * f16(rd(y, yb) & 0xFFFFu) * float(sumi);
}

// the 6-bit scale/min pair of sub-block j (qdot.cuh 391-405)
struct K4Aux {
    uint32_t a0, a1;
};
inline K4Aux k4_aux(const uint8_t* w, uint32_t wb, int bq8_offset) {
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t s0 = rd(w, wb + 4u + 2u * uint32_t(jm + 0)) & 0xFFFFu;
    const uint32_t s2 = rd(w, wb + 4u + 2u * uint32_t(jm + 2)) & 0xFFFFu;
    const uint32_t s4 = rd(w, wb + 4u + 2u * uint32_t(jm + 4)) & 0xFFFFu;
    const uint32_t hi = (j >= 2) ? 0xFFFFFFFFu : 0u;
    K4Aux r;
    r.a0 = ((s0 & 0x3F3Fu) & ~hi) | ((((s4 >> 0u) & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2u)) & hi);
    r.a1 = ((s2 & 0x3F3Fu) & ~hi) | ((((s4 >> 4u) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2u)) & hi);
    return r;
}

// vec_dot_q4_K_q8_1 (qdot.cuh 369): 144 B (d@0, dmin@2, scales@4, qs@16), 8 q8_1 blocks per block, VDR 2
inline float dot_q4_k(const uint8_t* w, uint32_t wrow, const uint8_t* y, uint32_t ybase, int kbx, int iqs,
                      Combine comb) {
    const uint32_t wb = wrow + uint32_t(kbx) * 144u;
    const uint32_t yb = ybase + uint32_t(kbx) * 288u;
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const uint32_t q4 = wb + 16u + 16u * uint32_t(bq8_offset) + 4u * uint32_t((iqs / 2) % 4);
    const uint32_t v0 = rd(w, q4), v1 = rd(w, q4 + 16u);
    const K4Aux aux = k4_aux(w, wb, bq8_offset);
    const uint32_t scs[2] = {aux.a0, aux.a1};
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const uint32_t b8 = yb + uint32_t(bq8_offset + i) * 36u;
        const float d8 = f16(rd(y, b8) & 0xFFFFu);
        const uint32_t q8 = b8 + 4u + 4u * uint32_t((iqs / 2) % 4);
        const uint32_t u0 = rd(y, q8), u1 = rd(y, q8 + 16u);
        const int dot1 = dp4a((v1 >> (4 * i)) & 0x0F0F0F0Fu, u1, dp4a((v0 >> (4 * i)) & 0x0F0F0F0Fu, u0, 0));
        const int dot2 = dp4a(0x01010101u, u1, dp4a(0x01010101u, u0, 0));
        const int sc = int(byteat(scs[0], uint32_t(i)));   // sc[i] = aux[0..1]
        const int m = int(byteat(scs[1], uint32_t(i)));    // m[i]  = aux[2..3]
        if (comb == kFma) {
            sumf_d = std::fma(d8, float(dot1 * sc), sumf_d);
            sumf_m = std::fma(d8, float(dot2 * m), sumf_m);
        } else {
            sumf_d += d8 * float(dot1 * sc);
            sumf_m += d8 * float(dot2 * m);
        }
    }
    const float d = f16(rd(w, wb) & 0xFFFFu);
    const float dmin = f16((rd(w, wb) >> 16) & 0xFFFFu);
    return comb == kFma ? std::fma(d, sumf_d, -(dmin * sumf_m)) : d * sumf_d - dmin * sumf_m;
}

// vec_dot_q5_K_q8_1 (qdot.cuh 427): 176 B (d@0, dmin@2, scales@4, qh@16, qs@48), VDR 2
inline float dot_q5_k(const uint8_t* w, uint32_t wrow, const uint8_t* y, uint32_t ybase, int kbx, int iqs,
                      Combine comb) {
    const uint32_t wb = wrow + uint32_t(kbx) * 176u;
    const uint32_t yb = ybase + uint32_t(kbx) * 288u;
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const uint32_t ql = wb + 48u + 16u * uint32_t(bq8_offset) + 4u * uint32_t((iqs / 2) % 4);
    const uint32_t qh = wb + 16u + 4u * uint32_t((iqs / 2) % 4);
    const uint32_t vl0 = rd(w, ql), vl1 = rd(w, ql + 16u);
    const int vh0 = int(rd(w, qh)) >> bq8_offset, vh1 = int(rd(w, qh + 16u)) >> bq8_offset;
    const K4Aux aux = k4_aux(w, wb, bq8_offset);
    const uint32_t scs[2] = {aux.a0, aux.a1};
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const uint32_t b8 = yb + uint32_t(bq8_offset + i) * 36u;
        const float d8 = f16(rd(y, b8) & 0xFFFFu);
        const uint32_t q8 = b8 + 4u + 4u * uint32_t((iqs / 2) % 4);
        const uint32_t u0 = rd(y, q8), u1 = rd(y, q8 + 16u);
        const uint32_t v0i = ((vl0 >> (4 * i)) & 0x0F0F0F0Fu) | uint32_t(((vh0 >> i) << 4) & 0x10101010);
        const uint32_t v1i = ((vl1 >> (4 * i)) & 0x0F0F0F0Fu) | uint32_t(((vh1 >> i) << 4) & 0x10101010);
        const int dot1 = dp4a(v0i, u0, dp4a(v1i, u1, 0));
        const int dot2 = dp4a(0x01010101u, u0, dp4a(0x01010101u, u1, 0));
        const int sc = int(byteat(scs[0], uint32_t(i)));
        const int m = int(byteat(scs[1], uint32_t(i)));
        if (comb == kFma) {
            sumf_d = std::fma(d8, float(dot1 * sc), sumf_d);
            sumf_m = std::fma(d8, float(dot2 * m), sumf_m);
        } else {
            sumf_d += d8 * float(dot1 * sc);
            sumf_m += d8 * float(dot2 * m);
        }
    }
    const float d = f16(rd(w, wb) & 0xFFFFu);
    const float dmin = f16((rd(w, wb) >> 16) & 0xFFFFu);
    return comb == kFma ? std::fma(d, sumf_d, -(dmin * sumf_m)) : d * sumf_d - dmin * sumf_m;
}

// __vsub4: per-byte a - b, mod 256
inline uint32_t vsub4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (uint32_t i = 0; i < 4; ++i)
        r |= ((byteat(a, i) - byteat(b, i)) & 0xFFu) << (8 * i);
    return r;
}

// vec_dot_q6_K_q8_1 (qdot.cuh 477): 210 B (ql@0, qh@128, scales int8 @192, d@208), VDR 1
inline float dot_q6_k(const uint8_t* w, uint32_t wrow, const uint8_t* y, uint32_t ybase, int kbx, int iqs,
                      Combine comb) {
    const uint32_t wb = wrow + uint32_t(kbx) * 210u;
    const uint32_t yb = ybase + uint32_t(kbx) * 288u;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const uint32_t vl = rd(w, wb + 4u * uint32_t(iqs));
    const int vh = int(rd(w, wb + 128u + 4u * uint32_t(8 * (iqs / 16) + iqs % 8))) >> vh_shift;
    float sumf = 0.0f;
    for (int i = 0; i < 2; ++i) {
        const uint32_t b8 = yb + uint32_t(bq8_offset + 2 * i) * 36u;
        const float d8 = f16(rd(y, b8) & 0xFFFFu);
        const uint32_t u = rd(y, b8 + 4u + 4u * uint32_t(iqs % 8));
        const int sc = byteat_s(rd(w, wb + 192u + uint32_t(scale_offset + 4 * i)), 0);
        const uint32_t vil = (vl >> (4 * i)) & 0x0F0F0F0Fu;
        const uint32_t vih = uint32_t(((vh >> (4 * i)) << 4) & 0x30303030);
        const uint32_t vi = vsub4(vil | vih, 0x20202020u);
        if (comb == kFma) sumf = std::fma(d8, float(dp4a(vi, u, 0) * sc), sumf);
        else sumf += d8 * float(dp4a(vi, u, 0) * sc);
    }
    return f16(rd(w, wb + 208u) & 0xFFFFu) * sumf;
}

}  // namespace dense_host
