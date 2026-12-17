// iq_mmq_decode.glsl - the int8 expert tiles' weight decode (iq_mmq.comp, iq_mmq_cm.comp): one 32-value block of a
// weight row as 32 int8 in natural order and its scales.  The includer declares `pc.fmt` (the weight format) and
// includes iq_dots_impl.glsl first.
// one 32-value block `sb` of the weight row at byte `wrow`: 32 int8 in natural order (8 ints), and its scales
int pack4(uint a, uint b, uint c, uint d) { return int(a | (b << 8u) | (c << 16u) | (d << 24u)); }
uint k4_sc(IQ w, uint s, uint j, bool want_m) {   // get_scale_min_k4 over the 12 scale bytes at s
    if (j < 4u) return iq_u8(w, s + j + (want_m ? 4u : 0u)) & 63u;
    if (!want_m) return (iq_u8(w, s + j + 4u) & 0xFu) | ((iq_u8(w, s + j - 4u) >> 6u) << 4u);
    return (iq_u8(w, s + j + 4u) >> 4u) | ((iq_u8(w, s + j) >> 6u) << 4u);
}

// `mn2`: Q2_K's second min (values 16..31; mn is values 0..15's); 0 for every other format
void decode_block2(IQ w, uint wrow, uint sb, out int v[8], out vec2 sc, out float mn, out float mn2) {
    float scale = 0.0;
    mn = 0.0;
    mn2 = 0.0;
    if (pc.fmt == 10) {   // Q2_K (84 B: scales[16]@0, qs[64]@16, d@80, dmin@82): sub-block j's values 32 j' + l of half n
        // (j = 4 n + j') are bits 2 j' of qs[32 n + l]; scales[2 j] for l < 16 (low nibble scale, high nibble min), the next above
        const uint kbx = sb >> 3u, j = sb & 7u;
        const uint wb = wrow + kbx * 84u, q = wb + 16u + 32u * (j >> 2u), sh = 2u * (j & 3u);
        for (uint t = 0u; t < 8u; ++t) v[t] = int((iq_rd(w, q + 4u * t) >> sh) & 0x03030303u);
        const uint s2 = iq_rd(w, wb + 2u * j) & 0xFFFFu, dm = iq_rd(w, wb + 80u);
        const float d = unpack_f16(dm & 0xFFFFu), dmin = unpack_f16(dm >> 16u);
        sc = vec2(d * float(s2 & 0xFu), d * float((s2 >> 8u) & 0xFu));
        mn = -(dmin * float((s2 >> 4u) & 0xFu));
        mn2 = -(dmin * float(s2 >> 12u));
        return;
    }
    if (pc.fmt == 16 || pc.fmt == 17) {   // IQ2_XXS (66 B) / IQ2_XS (74 B): 4 grid points of 8 a sub-block, 7 sign bits each
        // (dequantize_row_iq2_xxs / _xs): IQ2_XXS's d (2 ls + 1) / 8 with ls the top 4 bits of word 2 j + 1; IQ2_XS's 9-bit indices
        // and a 4-bit scale per 16 values, d (2 ls + 1) / 8
        const bool xs = pc.fmt == 17;
        const uint kbx = sb >> 3u, j = sb & 7u;
        const uint wb = wrow + kbx * (xs ? 74u : 66u);
        const uint qa = iq_rd(w, wb + 2u + 8u * j), qb = iq_rd(w, wb + 6u + 8u * j);
        for (uint k = 0u; k < 4u; ++k) {
            uint gi, s7;
            if (xs) {
                const uint q = ((k < 2u ? qa : qb) >> (16u * (k & 1u))) & 0xFFFFu;
                gi = 2u * (q & 0x1FFu);
                s7 = q >> 9u;
            } else {
                gi = 2u * byteat(qa, k);
                s7 = (qb >> (7u * k)) & 0x7Fu;
            }
            const uint signs = unpack_ksigns(s7);
            const int s0 = vcmpne4(signs & 0x08040201u), s1 = vcmpne4(signs & 0x80402010u);
            const uint g0 = xs ? IQ_IQ2XS_GRID[gi] : IQ_IQ2XXS_GRID[gi], g1 = xs ? IQ_IQ2XS_GRID[gi + 1u] : IQ_IQ2XXS_GRID[gi + 1u];
            v[2u * k] = vsub4(int(g0) ^ s0, s0);
            v[2u * k + 1u] = vsub4(int(g1) ^ s1, s1);
        }
        const float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * 0.125;
        if (xs) {
            const uint s = iq_u8(w, wb + 66u + j);
            sc = vec2(d * float(2u * (s & 0xFu) + 1u), d * float(2u * (s >> 4u) + 1u));
        } else {
            sc = vec2(d * float((qb >> 27u) | 1u));
        }
        return;
    }
    if (pc.fmt == 19 || pc.fmt == 29) {   // IQ1_S (50 B) / IQ1_M (56 B): 4 points of 8, value = grid - 1 + delta, delta = +-1/8;
        // 8 (value) = 8 (code + delta) is an integer in -9..9 (code = grid + 1 = the GPU grid's nibble), so the block is int8
        // codes with the scale d sc / 8 (IQ1_S: one scale and one delta a sub-block; IQ1_M: a scale per 16 values, a delta a point)
        const bool m = pc.fmt == 29;
        const uint kbx = sb >> 3u, j = sb & 7u;
        const uint wb = wrow + kbx * (m ? 56u : 50u);
        const uint qs = iq_rd(w, wb + (m ? 0u : 2u) + 4u * j), qh = iq_rd(w, wb + (m ? 32u : 34u) + 2u * j) & 0xFFFFu;
        for (uint k = 0u; k < 4u; ++k) {
            const uint ix = m ? ((qh >> (4u * k)) & 7u) : ((qh >> (3u * k)) & 7u);
            const bool neg = m ? ((qh >> (4u * k)) & 8u) != 0u : (qh & 0x8000u) != 0u;
            const uint g = IQ_IQ1S_GRID_GPU[byteat(qs, k) | (ix << 8u)];
            const int off = neg ? 0x09090909 : 0x07070707;
            v[2u * k] = vsub4(int((g & 0x0F0F0F0Fu) << 3u), off);
            v[2u * k + 1u] = vsub4(int(((g >> 4u) & 0x0F0F0F0Fu) << 3u), off);
        }
        if (m) {
            const uint s01 = iq_rd(w, wb + 48u), s23 = iq_rd(w, wb + 52u);
            const uint dbits = ((s01 & 0xFFFFu) >> 12u) | ((s01 >> 24u) & 0x00F0u) | (((s23 & 0xFFFFu) >> 4u) & 0x0F00u) | ((s23 >> 16u) & 0xF000u);
            const uint tmp = (j < 4u ? s01 : s23) >> (16u * ((j >> 1u) & 1u) + 6u * (j & 1u));
            const float d = unpack_f16(dbits) * 0.125;
            sc = vec2(d * float(2u * (tmp & 7u) + 1u), d * float(2u * ((tmp >> 3u) & 7u) + 1u));
        } else {
            sc = vec2(unpack_f16(iq_rd(w, wb) & 0xFFFFu) * 0.125 * float(2u * ((qh >> 12u) & 7u) + 1u));
        }
        return;
    }
    if (pc.fmt == 11) {   // Q3_K (110 B: hmask[32]@0, qs[64]@32, scales[12]@96, d@108): (2 bits | hmask bit j << 2) - 4
        const uint kbx = sb >> 3u, j = sb & 7u;
        const uint wb = wrow + kbx * 110u, q = wb + 32u + 32u * (j >> 2u), sh = 2u * (j & 3u);
        for (uint t = 0u; t < 8u; ++t) {
            const uint ql = (iq_rd(w, q + 4u * t) >> sh) & 0x03030303u, hm = (iq_rd(w, wb + 4u * t) >> j) & 0x01010101u;
            v[t] = vsub4(int(ql | (hm << 2u)), 0x04040404);
        }
        const float d = unpack_f16(iq_rd(w, wb + 108u) & 0xFFFFu);
        sc = vec2(d * float(q3k_scale(w, wb + 96u, 2u * j)), d * float(q3k_scale(w, wb + 96u, 2u * j + 1u)));
        return;
    }
    if (pc.fmt == 8) {   // Q8_0: 32-value blocks of 34 bytes (d, 32 int8)
        const uint wb = wrow + sb * 34u;
        for (uint j = 0u; j < 8u; ++j)
            v[j] = pack4(iq_u8(w, wb + 2u + 4u * j), iq_u8(w, wb + 3u + 4u * j), iq_u8(w, wb + 4u + 4u * j), iq_u8(w, wb + 5u + 4u * j));
        sc = vec2(unpack_f16(iq_rd(w, wb) & 0xFFFFu));
        return;
    }
    if (pc.fmt == 7) {   // Q5_1: 32-value blocks of 24 bytes (d, m, qh, qs); value i < 16: low nibble + qh bit i, else high + bit i
        const uint wb = wrow + sb * 24u;
        const uint qh = iq_rd(w, wb + 4u);
        for (uint j = 0u; j < 4u; ++j) {
            uint lo[4], hi[4];
            for (uint k = 0u; k < 4u; ++k) {
                const uint i = 4u * j + k, q = iq_u8(w, wb + 8u + i);
                lo[k] = (q & 0xFu) | (((qh >> i) & 1u) << 4u);
                hi[k] = (q >> 4u) | (((qh >> (i + 16u)) & 1u) << 4u);
            }
            v[j] = pack4(lo[0], lo[1], lo[2], lo[3]);
            v[4u + j] = pack4(hi[0], hi[1], hi[2], hi[3]);
        }
        const uint dm = iq_rd(w, wb);
        sc = vec2(unpack_f16(dm & 0xFFFFu));
        mn = unpack_f16(dm >> 16u);
        return;
    }
    if (pc.fmt == 12 || pc.fmt == 13) {   // Q4_K (144 B) / Q5_K (176 B): 256-value blocks, sub-block j of 32 values
        const bool q5 = pc.fmt == 13;
        const uint kbx = sb >> 3u, j = sb & 7u, il = j >> 1u, hi = j & 1u;
        const uint wb = wrow + kbx * (q5 ? 176u : 144u);
        const uint qs = wb + (q5 ? 48u : 16u) + 32u * il;
        // four values a word (bytes 4t .. 4t + 3: the byte loop's pack4 order); the same integers as one byte a read
        for (uint t = 0u; t < 8u; ++t) {
            uint q = (iq_rd(w, qs + 4u * t) >> (4u * hi)) & 0x0F0F0F0Fu;
            if (q5) q |= ((iq_rd(w, wb + 16u + 4u * t) >> j) & 0x01010101u) << 4u;
            v[t] = int(q);
        }
        const uint dd = iq_rd(w, wb);
        sc = vec2(unpack_f16(dd & 0xFFFFu) * float(k4_sc(w, wb + 4u, j, false)));
        mn = -(unpack_f16(dd >> 16u) * float(k4_sc(w, wb + 4u, j, true)));
        return;
    }
    if (pc.fmt == 14) {   // Q6_K (210 B: ql[128], qh[64], int8 scales[16], d @208): sub-block j of 32 values, a scale per 16
        // dequantize_row_q6_K: values 32p + l (l < 32) of half n = j / 4, p = j % 4, take ql[64n + 32(p & 1) + l]'s low
        // (p < 2) or high nibble, bits 2p of qh[32n + l] above it, minus 32; scales[8n + 2p] for l < 16, the next above
        const uint kbx = sb >> 3u, j = sb & 7u, n = j >> 2u, p = j & 3u;
        const uint wb = wrow + kbx * 210u;
        const uint ql = wb + 64u * n + 32u * (p & 1u), qh = wb + 128u + 32u * n;
        // four values a word (iq_rd: a 210-byte block's words can sit at any byte); the byte loop's integers
        for (uint t = 0u; t < 8u; ++t) {
            const uint q = ((iq_rd(w, ql + 4u * t) >> (p < 2u ? 0u : 4u)) & 0x0F0F0F0Fu) |
                           (((iq_rd(w, qh + 4u * t) >> (2u * p)) & 0x03030303u) << 4u);
            v[t] = vsub4(int(q), 0x20202020);
        }
        const float d = unpack_f16(iq_rd(w, wb + 208u) & 0xFFFFu);
        const uint s2 = iq_u8(w, wb + 192u + 8u * n + 2u * p) | (iq_u8(w, wb + 193u + 8u * n + 2u * p) << 8u);
        sc = vec2(d * float(int(s2 << 24u) >> 24), d * float(int(s2 << 16u) >> 24));
        return;
    }
    if (pc.fmt == 18) {   // IQ3_XXS: 256-value blocks of 98 bytes (dot_iq3_xxs's decode)
        const uint kbx = sb >> 3u, io = sb & 7u, iqs = 2u * io;
        const uint wb = wrow + kbx * 98u;
        const uint q0 = iq_rd(w, wb + 2u + 4u * iqs);
        const uint q1 = iq_rd(w, wb + 2u + 4u * (iqs + 1u));
        const uint aux32 = iq_rd(w, wb + 2u + 4u * (16u + io));
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint q_l0 = l0 < 4 ? byteat(q0, uint(l0)) : byteat(q1, uint(l0 - 4));
            const uint q_l1 = (l0 + 1) < 4 ? byteat(q0, uint(l0 + 1)) : byteat(q1, uint(l0 + 1 - 4));
            const int gx = int(IQ_IQ3XXS_GRID[q_l0]);
            const int gy = int(IQ_IQ3XXS_GRID[q_l1]);
            const uint signs = unpack_ksigns((aux32 >> (7u * uint(l0 / 2))) & 0xFFu);
            const int s0 = vcmpne4(signs & 0x08040201u);
            const int s1 = vcmpne4(signs & 0x80402010u);
            v[l0] = vsub4(gx ^ s0, s0);
            v[l0 + 1] = vsub4(gy ^ s1, s1);
        }
        const uint ls = aux32 >> 28u;
        scale = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * (float(2u * ls + 1u) * 0.25);
        sc = vec2(scale);
        return;
    }
    if (pc.fmt == 22) {   // IQ2_S: 256-value blocks of 82 bytes (dot_iq2_s's decode), a scale per 16 values
        const uint kbx = sb >> 3u, io = sb & 7u;
        const uint wb = wrow + kbx * 82u;
        const uint qwp = iq_rd(w, wb + 2u + 4u * io);
        const uint qh = iq_u8(w, wb + 66u + io);
        const uint sp = iq_rd(w, wb + 2u + 4u * (8u + io));
        const uint s8 = iq_u8(w, wb + 74u + io);
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint qsb = byteat(qwp, uint(l0 / 2));
            const uint gi = qsb | ((qh << uint(8 - l0)) & 0x300u);
            const int gp0 = int(IQ_IQ2S_GRID[2u * gi]);
            const int gp1 = int(IQ_IQ2S_GRID[2u * gi + 1u]);
            const uint sbt = byteat(sp, uint(l0 / 2));
            const int signs0 = vcmpne4(((sbt & 3u) << 7u) | ((sbt & 0x0Cu) << 21u));
            const int signs1 = vcmpne4(((sbt & 0x30u) << 3u) | ((sbt & 0xC0u) << 17u));
            v[l0] = vsub4(gp0 ^ signs0, signs0);
            v[l0 + 1] = vsub4(gp1 ^ signs1, signs1);
        }
        const float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
        sc = vec2(d * (float(2u * (s8 & 0xFu) + 1u) * 0.125), d * (float(2u * (s8 >> 4u) + 1u) * 0.125));
        return;
    }
    if (pc.fmt == 42) {   // Q2_0: 64-value blocks of 18 bytes, codes 0..3 = -1, 0, 1, 2 (dot_q2_0's byte_perm)
        const uint kbx = sb >> 1u, iqs = sb & 1u;
        const uint wb = wrow + kbx * 18u;
        const uint q01 = iq_rd(w, wb + 2u + 8u * iqs), q23 = iq_rd(w, wb + 6u + 8u * iqs);
        for (uint j = 0u; j < 4u; ++j) {
            // dot_q2_0's mapping: code k of the 16 bits into byte k of v[2j] (k < 4) or v[2j + 1], as code - 1 (the
            // byte_perm chain's integers)
            const uint qu = (j < 2u ? q01 : q23) >> (16u * (j & 1u));
            const uint cx = (qu & 3u) | ((qu << 6u) & 0x300u) | ((qu << 12u) & 0x30000u) | ((qu << 18u) & 0x3000000u);
            const uint qh8 = (qu >> 8u) & 0xFFu;
            const uint cy = (qh8 & 3u) | ((qh8 << 6u) & 0x300u) | ((qh8 << 12u) & 0x30000u) | ((qh8 << 18u) & 0x3000000u);
            v[2u * j] = vsub4(int(cx), 0x01010101);
            v[2u * j + 1u] = vsub4(int(cy), 0x01010101);
        }
        sc = vec2(unpack_f16(iq_rd(w, wb) & 0xFFFFu));
        return;
    }
    if (pc.fmt == 21) {   // IQ3_S: 256-value blocks of 110 bytes (dot_iq3_s_multi's decode)
        const uint kbx = sb >> 3u, io = sb & 7u, iqs = 2u * io;
        const uint wb = wrow + kbx * 110u;
        const uint q0 = iq_rd(w, wb + 2u + 4u * iqs);
        const uint q1 = iq_rd(w, wb + 2u + 4u * (iqs + 1u));
        const uint qh = iq_u8(w, wb + 66u + io);
        const uint sp = iq_rd(w, wb + 74u + 4u * io);
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint qs_l0 = l0 < 4 ? byteat(q0, uint(l0)) : byteat(q1, uint(l0 - 4));
            const uint qs_l1 = (l0 + 1) < 4 ? byteat(q0, uint(l0 + 1)) : byteat(q1, uint(l0 + 1 - 4));
            const uint g0 = IQ_IQ3S_GRID[qs_l0 | ((qh << uint(8 - l0)) & 0x100u)];
            const uint g1 = IQ_IQ3S_GRID[qs_l1 | ((qh << uint(7 - l0)) & 0x100u)];
            const uint sbt = byteat(sp, uint(l0 / 2));
            const int signs0 = vcmpne4(((sbt & 3u) << 7u) | ((sbt & 0x0Cu) << 21u));
            const int signs1 = vcmpne4(((sbt & 0x30u) << 3u) | ((sbt & 0xC0u) << 17u));
            v[l0] = vsub4(int(g0) ^ signs0, signs0);
            v[l0 + 1] = vsub4(int(g1) ^ signs1, signs1);
        }
        const uint sbyte = iq_u8(w, wb + 106u + iqs / 4u);
        const int scl = 1 + 2 * int((sbyte >> ((iqs << 1u) & 4u)) & 0xFu);
        scale = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * float(scl);
    } else if (pc.fmt == 20) {   // IQ4_NL: 32-value blocks of 18 bytes; low nibbles are values 0..15, high 16..31
        const uint wb = wrow + sb * 18u;
        for (uint j = 0u; j < 4u; ++j) {
            const ivec2 t = table16(iq_rd(w, wb + 2u + 4u * j));
            v[j] = t.x;
            v[4u + j] = t.y;
        }
        scale = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
    } else {   // IQ4_XS (23): 256-value blocks of 136 bytes, sub-block ib's 16 bytes at 8 + 16 * ib
        const uint kbx = sb >> 3u, ib = sb & 7u, iqs = 4u * ib;
        const uint wb = wrow + kbx * 136u;
        for (uint j = 0u; j < 4u; ++j) {
            const ivec2 t = table16(iq_rd(w, wb + 8u + 4u * (iqs + j)));
            v[j] = t.x;
            v[4u + j] = t.y;
        }
        const uint sl = iq_u8(w, wb + 4u + iqs / 8u);
        const uint sh = iq_rd(w, wb + 2u) & 0xFFFFu;
        const uint ls = ((sl >> (iqs & 4u)) & 0xFu) | (((sh >> (iqs / 2u)) & 3u) << 4u);
        scale = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * float(int(ls) - 32);
    }
    sc = vec2(scale);
}

void decode_block(IQ w, uint wrow, uint sb, out int v[8], out vec2 sc, out float mn) {
    float mn2;
    decode_block2(w, wrow, sb, v, sc, mn, mn2);
}
