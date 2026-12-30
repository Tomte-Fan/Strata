// nc_mm_fetch.glsl - what the prompt GEMMs (nc_mm.comp on matrix cores, nc_mm_d2.comp with FP16 dot2) share: the push block, the
// tile table, and the loads that decode a weight from its storage codec (and X from FP32) into 8 FP16 values.  The including shader
// defines WCODE, GROUPED, BM, BN and BK first.
layout(push_constant) uniform Pc {
    uint64_t x, w, y, tiles, ymap, e8p, d255;
    int T, N, K, ntiles;
} pc;

layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { uvec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2 { uvec2 v; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer V1 { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer H1 { uint16_t v; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer B1 { uint8_t v; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4 { vec4 v; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float f[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32s { float f; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32s { int v; };
struct Tile { uint64_t W; int code, row0, nrows, pad; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Tiles { Tile t[]; };

uint bf2h(uint w) { return packHalf2x16(vec2(uintBitsToFloat(w << 16u), uintBitsToFloat(w & 0xFFFF0000u))); }
uvec4 pack8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    return uvec4(packHalf2x16(vec2(a0, a1)), packHalf2x16(vec2(a2, a3)), packHalf2x16(vec2(a4, a5)), packHalf2x16(vec2(a6, a7)));
}
float h2f(uint h) { return unpackHalf2x16(h).x; }

// 8 weights of row n at k (k % 8 == 0) as FP16; W = the matrix base, N its rows
uvec4 wfetch(uint64_t W, uint N, uint K, uint n, uint k) {
#if WCODE == 16
    const uvec4 q = V4(W + uint64_t((n * K + k) * 2u)).v;
    return uvec4(bf2h(q.x), bf2h(q.y), bf2h(q.z), bf2h(q.w));
#elif WCODE == 30
    // S8R: int8 [N][K], then fp16 scales [N][K/64]
    const uvec2 q = V2(W + uint64_t(n) * uint64_t(K) + uint64_t(k)).v;
    const float s = h2f(uint(H1(W + uint64_t(N) * uint64_t(K) + uint64_t((n * (K >> 6u) + (k >> 6u)) * 2u)).v));
    const ivec4 a = ivec4(bitfieldExtract(int(q.x), 0, 8), bitfieldExtract(int(q.x), 8, 8), bitfieldExtract(int(q.x), 16, 8), bitfieldExtract(int(q.x), 24, 8));
    const ivec4 b = ivec4(bitfieldExtract(int(q.y), 0, 8), bitfieldExtract(int(q.y), 8, 8), bitfieldExtract(int(q.y), 16, 8), bitfieldExtract(int(q.y), 24, 8));
    return pack8(float(a.x) * s, float(a.y) * s, float(a.z) * s, float(a.w) * s, float(b.x) * s, float(b.y) * s, float(b.z) * s, float(b.w) * s);
#elif WCODE == 9
    // MXFP4: nibbles [N][K/2], then e8m0 scales [N][K/32]
    const uint q = V1(W + uint64_t(n) * uint64_t(K >> 1u) + uint64_t(k >> 1u)).v;
    const uint e = uint(B1(W + uint64_t(N) * uint64_t(K >> 1u) + uint64_t(n * (K >> 5u) + (k >> 5u))).v);
    // E2M1 codes as FP16 bit patterns times 2^-14 (mx_half), the scale 2^(e-127) times 2^14 folded into one multiply
    const float s = ldexp(1.0, int(e) - 113);
    float v[8];
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uint nb = (q >> (4 * j)) & 15u;
        v[j] = float(uint16BitsToFloat16(uint16_t(((nb & 7u) << 9) | ((nb & 8u) << 12)))) * s;
    }
    return pack8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
#else
    // superblock codecs: [N][K/256] blocks of sb bytes: fp16 D, u8 scales of the four 64-groups, payload at byte 6
#if WCODE == 7
    const uint SB = 70u;
#else
    const uint SB = 102u;
#endif
    const uint t0 = k & 255u;
    const uint64_t bp = W + uint64_t(n * (K >> 8u) + (k >> 8u)) * uint64_t(SB);
    const float eff = h2f(uint(H1(bp).v)) * (float(uint(B1(bp + uint64_t(2u + (t0 >> 6u))).v)) / 255.0);
    const uint64_t pl = bp + 6u;
    float v[8];
#if WCODE == 7
    // E2P lattice: per 8 weights an index byte (8 magnitudes in the table) and a sign byte
    const uint w = uint(H1(pl + uint64_t(t0 >> 2u)).v);
    const uint idx8 = w & 255u, sgn8 = w >> 8u;
    const uvec2 mg = V2(pc.e8p + uint64_t(idx8 * 8u)).v;
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uint mag = ((j < 4 ? mg.x : mg.y) >> (8 * (j & 3))) & 255u;
        v[j] = eff * (((sgn8 >> j) & 1u) != 0u ? -float(mag) : float(mag));
    }
#else
    // S3_K: 2-bit lows (4 a byte), then the high bits (8 a byte) at payload + 64
    const uint lo = uint(H1(pl + uint64_t(t0 >> 2u)).v);
    const uint hi = uint(B1(pl + 64u + uint64_t(t0 >> 3u)).v);
    [[unroll]] for (int j = 0; j < 8; ++j) {
        const uint q = ((lo >> (2 * j)) & 3u) | (((hi >> j) & 1u) << 2);
        v[j] = eff * (float(q) - 3.5);
    }
#endif
    return pack8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
#endif
}

uvec4 xfetch(uint row, uint k, uint K) {
#if GROUPED
    // (pc.T = 1: nc_fwht left the rows as FP16, 128 halves at the head of every 512 bytes)
    if (pc.T != 0) return V4(pc.x + (uint64_t(row) * uint64_t(K) + uint64_t(k & ~127u)) * 4u + uint64_t(k & 127u) * 2u).v;
#endif
    const uint64_t a = pc.x + uint64_t(row) * uint64_t(K) * 4u + uint64_t(k) * 4u;
    const vec4 p = F4(a).v, q = F4(a + 16u).v;
    return pack8(p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w);
}

// tile state (grouped) or the dense block
uint g_row0, g_nrows;
uint64_t g_W;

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
    return wfetch(g_W, uint(pc.N), K, n, k);
}

