// q4s_mm_fetch.glsl - the tiles' loads of q4s_mm.comp and q4s_mm_d2.comp: the push block, the Q4S weight decode (8 weights of a row as FP16)
// and the activation gather.  The includer defines BM and BN and the tile globals' use (g_w, g_code, g_sbb, g_row0, g_nrows).
layout(push_constant) uniform Pc {
    uint64_t x, y, tiles, ent, e8p, trit;
    int N, K, ntiles, flags;   // flags 2: ent is live (gate/up: ent_tok; down: ent_dst), else the entry itself
} pc;

layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2 { uvec2 v; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer V1 { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer H1 { uint16_t v; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer B1 { uint8_t v; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4 { vec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32s { float f; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32s { int v; };
struct Tile { uint64_t blob; int row0, nrows; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Tiles { Tile t[]; };

uvec4 pack8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    return uvec4(packHalf2x16(vec2(a0, a1)), packHalf2x16(vec2(a2, a3)), packHalf2x16(vec2(a4, a5)), packHalf2x16(vec2(a6, a7)));
}
uint u8_at(uint64_t a) { return uint(B1(a).v); }
uint u16_at(uint64_t a) { return uint(H1(a).v); }
int sb_bytes(int code) {
    return code == 1 ? 58 : code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 :
           code == 8 ? 262 : 0;
}

// the tile: its weights, codec and entries
uint64_t g_w;
int g_code;
uint g_sbb, g_row0, g_nrows;

// 8 weights of row n at k (k % 8 == 0) as FP16
uvec4 wfetch(uint n, uint k, uint K) {
    const uint t0 = k & 255u, l = t0 >> 3u;
    const uint64_t bp = g_w + uint64_t(n * (K >> 8u) + (k >> 8u)) * uint64_t(g_sbb);
    const float eff = unpackHalf2x16(u16_at(bp)).x * (float(u8_at(bp + uint64_t(2u + (t0 >> 6u)))) / 255.0);
    const uint64_t pl = bp + 6ul;
    float v[8];
    const int code = g_code;
    if (code == 7) {   // E8P: an (index, signs) byte pair; the 8 magnitudes from the table
        const uint w = u16_at(pl + uint64_t(2u * l));
        const uint idx8 = w & 255u, sgn8 = w >> 8u;
        const uvec2 mg = V2(pc.e8p + uint64_t(idx8 * 8u)).v;
        [[unroll]] for (int j = 0; j < 8; ++j) {
            const float m = float(((j < 4 ? mg.x : mg.y) >> (8 * (j & 3))) & 255u);
            v[j] = eff * (((sgn8 >> j) & 1u) != 0u ? -m : m);
        }
    } else if (code == 3 || code == 2) {
        const uint lo = u16_at(pl + uint64_t(2u * l));
        const uint hi = code == 3 ? u8_at(pl + uint64_t(64u + l)) : 0u;
        const float h = code == 3 ? 3.5 : 1.5;
        [[unroll]] for (int j = 0; j < 8; ++j) v[j] = eff * (float(((lo >> (2 * j)) & 3u) | (((hi >> j) & 1u) << 2)) - h);
    } else if (code == 4 || code == 5 || code == 6) {
        const uint w = u16_at(pl + uint64_t(4u * l)) | (u16_at(pl + uint64_t(4u * l + 2u)) << 16u);
        if (code == 4) {
            [[unroll]] for (int j = 0; j < 8; ++j) v[j] = eff * (float((w >> (4 * j)) & 15u) - 7.5);
        } else if (code == 5) {
            const uint hb = u8_at(pl + uint64_t(128u + l));
            [[unroll]] for (int j = 0; j < 8; ++j) v[j] = eff * (float(((w >> (4 * j)) & 15u) | (((hb >> j) & 1u) << 4)) - 15.5);
        } else {
            const uint hb = u16_at(pl + uint64_t(128u + 2u * l));
            [[unroll]] for (int j = 0; j < 8; ++j) v[j] = eff * (float(((w >> (4 * j)) & 15u) | (((hb >> (2 * j)) & 3u) << 4)) - 31.5);
        }
    } else if (code == 8) {
        [[unroll]] for (int j = 0; j < 8; ++j) v[j] = eff * float(int(int8_t(B1(pl + uint64_t(8u * l + uint(j))).v)));
    } else if (code == 1) {   // S1.5: five trits a byte, the table words hold each byte's five as signed bytes
        const uint pp = 8u * l, k0 = pp / 5u, o = pp - 5u * k0;
        [[unroll]] for (int j = 0; j < 8; ++j) {
            const uint t = o + uint(j), b = u8_at(pl + uint64_t(k0 + t / 5u)), jj = t % 5u;
            const uint word = V1(pc.trit + uint64_t((2u * b + (jj >> 2u)) * 4u)).v;
            v[j] = eff * float(int(int8_t(uint8_t((word >> (8u * (jj & 3u))) & 255u))));
        }
    } else {
        [[unroll]] for (int j = 0; j < 8; ++j) v[j] = 0.0;
    }
    return pack8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

uvec4 xfetch(uint e, uint k, uint K) {
#if Q4S_DN
    const uint row = e;
#else
    const uint row = (pc.flags & 2) != 0 ? uint(I32s(pc.ent + uint64_t(e) * 4ul).v) : e;
#endif
    const uint64_t a = pc.x + (uint64_t(row) * uint64_t(K) + uint64_t(k)) * 4ul;
    const vec4 p = F4(a).v, q = F4(a + 16ul).v;
    return pack8(p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w);
}

uvec4 fetch(uint r, uint c, uint k0) {
    const uint k = k0 + c * 8u;
    const uint K = uint(pc.K);
    if (k >= K) return uvec4(0u);
    if (r < BM) {
        if (r >= g_nrows) return uvec4(0u);
        return xfetch(g_row0 + r, k, K);
    }
    const uint n = gl_WorkGroupID.x * BN + (r - BM);
    if (n >= uint(pc.N)) return uvec4(0u);
    return wfetch(n, k, K);
}
