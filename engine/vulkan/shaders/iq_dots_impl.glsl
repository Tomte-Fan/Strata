// iq_dots_impl.glsl - the i-quant vec_dot_*_q8_1 family, one transcription shared by every module that needs it
// iq_dots.comp (the golden-digest gate), iq_gu.comp (gate/up rows) and iq_down.comp (down rows).
//
// The dots are bit-exact ports of engine/src/split/src/qdot.cuh 500-663 and iq_kernels.cu 90-114 (vec_dot_q2_0);
// the golden gate that proves it is tests/vk_qdot_test.cpp against the stored CUDA digests of
// src/split/tools/qdot_golden.txt.  Each dot is integer-accumulated (dp4a) with a single f32 multiply chain at
// the end, so its float bits are fully determined by the integer work: what must match is the integer contract -
// __dp4a signed byte products, __vcmpne4 / __vsub4 byte lanes (per-byte emulation), __byte_perm with PTX's bit-3
// sign replicate, and C's truncate-toward-zero int division (SPIR-V OpSDiv).  The CUDA get_int_from_table_16
// byte_perm chain picks the even nibbles into x and the odd into y, with each destination byte exactly one table
// byte: the OR-shift chain masks every entry to 8 bits for the same reason (a negative int8 must not
// sign-extend into its neighbour).  unpack_ksigns is the engine's 7-bit-sign-plus-parity broadcast, not
// llama.cpp's expansion.
//
// Weight and activation storage arrive as raw u64 VkDeviceAddresses (the includer puts them in its push
// constants) and are read through GL_EXT_buffer_reference: the host port translates the engine's hole-token
// pointers with gpu::vulkan::device_address() first, as fetch_blobs does for its blob tables.  Every read is a
// 4-byte word at a computed byte address; CUDA's get_int_b2 reads through u16 halves (2-byte alignment), so
// every unaligned case lands at byte offset 2 mod 4, which the fold below handles.  Buffers are padded 16 B.
//
// The includer must declare its push constants and bindings BEFORE including this file (the `pc` name is not
// used here; the dots take everything they need as arguments), and must set `#version 450` with
// GL_ARB_gpu_shader_int64 and GL_EXT_buffer_reference required.

// one type for both streams: glslang treats structurally identical buffer references as the same type, so a
// W/Y pair of types would be one type anyway; the call sites say which stream an offset belongs to.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly restrict buffer IQ { uint v[]; };   // never written   // weight blob | q8_1 blocks

#include "iq_tables.glsl"

// The codebooks' reads.  An includer that stages its format's codebook in shared memory defines IQ_GRID_SHARED (the
// array's size in uints) and copies the table of the format it runs to iq_gsh[0..]; the dots then read it there (the
// same words, so the same bits).  Each macro names one table, and only the running format's dot reads it.
#ifdef IQ_GRID_SHARED
shared uint iq_gsh[IQ_GRID_SHARED];
#define IQG_2S(i) iq_gsh[(i)]
#define IQG_3XXS(i) iq_gsh[(i)]
#define IQG_3S(i) iq_gsh[(i)]
#define IQG_2XXS(i) iq_gsh[(i)]
#define IQG_2XS(i) iq_gsh[(i)]
#define IQG_1S(i) iq_gsh[(i)]
// iq_stage_grid: the running format's codebook into iq_gsh[0..] (IQ3_S also its sign-byte masks), a staging loop of the
// includer calls it with its thread id and count, then a barrier; any other format stages nothing
void iq_stage_iq3s_masks(uint tid, uint nthreads);
void iq_stage_grid(int fmt, uint tid, uint nthreads) {
    if (fmt == 22) for (uint i = tid; i < 2048u; i += nthreads) iq_gsh[i] = IQ_IQ2S_GRID[i];
    else if (fmt == 21) { for (uint i = tid; i < 512u; i += nthreads) iq_gsh[i] = IQ_IQ3S_GRID[i]; iq_stage_iq3s_masks(tid, nthreads); }
    else if (fmt == 18) for (uint i = tid; i < 256u; i += nthreads) iq_gsh[i] = IQ_IQ3XXS_GRID[i];
    else if (fmt == 16) for (uint i = tid; i < 512u; i += nthreads) iq_gsh[i] = IQ_IQ2XXS_GRID[i];
    else if (fmt == 17) for (uint i = tid; i < 1024u; i += nthreads) iq_gsh[i] = IQ_IQ2XS_GRID[i];
    else if (fmt == 19 || fmt == 29) for (uint i = tid; i < 2048u; i += nthreads) iq_gsh[i] = IQ_IQ1S_GRID_GPU[i];
}
// stage_iq3s_masks: after the IQ3_S codebook (words 0..511), the byte masks of a sign byte's bits 0-3 (512 + u) and
// 4-7 (768 + u) - a staging loop of the includer calls it with its thread id and count
void iq_stage_iq3s_masks(uint tid, uint nthreads) {
    for (uint u = tid; u < 256u; u += nthreads) {
        uint ml = 0u, mh = 0u;
        for (uint i = 0u; i < 4u; ++i) {
            ml |= ((u >> i) & 1u) * (0xFFu << (8u * i));
            mh |= ((u >> (4u + i)) & 1u) * (0xFFu << (8u * i));
        }
        iq_gsh[512u + u] = ml;
        iq_gsh[768u + u] = mh;
    }
}
#else
#define IQG_2S(i) IQ_IQ2S_GRID[(i)]
#define IQG_3XXS(i) IQ_IQ3XXS_GRID[(i)]
#define IQG_3S(i) IQ_IQ3S_GRID[(i)]
#define IQG_2XXS(i) IQ_IQ2XXS_GRID[(i)]
#define IQG_2XS(i) IQ_IQ2XS_GRID[(i)]
#define IQG_1S(i) IQ_IQ1S_GRID_GPU[(i)]
#endif


// a 4-byte little-endian load at an arbitrary byte address (buffers are padded, so the second word always reads).
// THE SECOND WORD IS WHY EVERY DEVICE BUFFER CARRIES A PAGE OF SLACK (gpu/runtime.cpp's alloc_device_buffer):
// an unaligned call reads up to 3 bytes past the last byte of the tensor.  CUDA's cudaMalloc slack covered that
// silently; a VkBuffer ends exactly where its size says, and the window's first replay VM-faulted on it
// (Q6_K's block is 210 bytes, its `d` sits at 208, and output.weight is a whole number of 256-byte grana).
// Branch-free: both words are read and the aligned case selected.  With the early return each read was a branch of its
// own, which split the dots into one basic block per read, and the compiler then waited for every load before the next
// (RADV/ACO: as many s_waitcnt as loads in iq_gu).  The second word is the same cache line or the next.
// Both words in ONE 8-byte load at 4-byte alignment (legal SPIR-V: VUID 06314 asks the Aligned operand to cover the
// largest scalar, 4), addressed as base + u2u64(32-bit byte offset): RADV turns that shape into a uniform base and a
// VGPR offset, where an array index (base + u2u64(i) * 4) kept a 64-bit address per lane and two adds per load.
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer IQ1 { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer IQ2 { uvec2 v; };
uint iq_w1(IQ b, uint a) { return IQ1(uint64_t(b) + uint64_t(a & ~3u)).v; }      // the aligned word holding byte a
uint iq_rd(IQ b, uint a) {
    const uint sh = 8u * (a & 3u);
    const uvec2 t = IQ2(uint64_t(b) + uint64_t(a & ~3u)).v;
    return sh == 0u ? t.x : (t.x >> sh) | (t.y << (32u - sh));
}



// byte a (unsigned) and a signed 2-byte load (the q2_0 dot reads qs through (const int16_t *))
// The q8_1 activations' reads: a shader that stages the image in shared memory defines IQ_Y_SHARED (the array's size
// in uints) and sets iq_y_lds; the offsets are then relative to the staged image (pass ybase 0).  Every y offset is
// 4-byte aligned (36-byte blocks), so a read from global memory is one aligned word, not iq_rd's two (the same bits:
// for an aligned address iq_rd returns its first word; the second load was half of the activation traffic).
// iq_ry2 / iq_ry4: 2 / 4 consecutive words in ONE 8- / 16-byte load (a dot's q8_1 words: separate word reads each took
// their own 64-bit address and load, which RADV does not merge; hipcc does).
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer IQ4V { uvec4 v; };
uvec2 iq_g2(IQ b, uint a) { return IQ2(uint64_t(b) + uint64_t(a)).v; }
uvec4 iq_g4(IQ b, uint a) { return IQ4V(uint64_t(b) + uint64_t(a)).v; }
#ifdef IQ_Y_SHARED
shared uint iq_ysh[IQ_Y_SHARED];
uvec2 iq_s2(uint a) { const uint i = a >> 2u; return uvec2(iq_ysh[i], iq_ysh[i + 1u]); }
uvec4 iq_s4(uint a) { const uint i = a >> 2u; return uvec4(iq_ysh[i], iq_ysh[i + 1u], iq_ysh[i + 2u], iq_ysh[i + 3u]); }
#ifdef IQ_Y_LDS_ONLY   // the includer always stages the image (mmvq_lds): no branch per read
uint iq_ry(IQ b, uint a) { return iq_ysh[a >> 2u]; }
uvec2 iq_ry2(IQ b, uint a) { return iq_s2(a); }
uvec4 iq_ry4(IQ b, uint a) { return iq_s4(a); }
#else
bool iq_y_lds = false;
uint iq_ry(IQ b, uint a) { return iq_y_lds ? iq_ysh[a >> 2u] : iq_w1(b, a); }
uvec2 iq_ry2(IQ b, uint a) { return iq_y_lds ? iq_s2(a) : iq_g2(b, a); }
uvec4 iq_ry4(IQ b, uint a) { return iq_y_lds ? iq_s4(a) : iq_g4(b, a); }
#endif
#else
uint iq_ry(IQ b, uint a) { return iq_w1(b, a); }
uvec2 iq_ry2(IQ b, uint a) { return iq_g2(b, a); }
uvec4 iq_ry4(IQ b, uint a) { return iq_g4(b, a); }
#endif
// the 8 q8_1 code words of the block at byte yb (yb + 4 .. yb + 35) in two 16-byte reads
void iq_ry8(IQ y, uint yb, out uint u[8]) {
    const uvec4 a = iq_ry4(y, yb + 4u), b = iq_ry4(y, yb + 20u);
    u[0] = a.x; u[1] = a.y; u[2] = a.z; u[3] = a.w; u[4] = b.x; u[5] = b.y; u[6] = b.z; u[7] = b.w;
}

uint iq_u8(IQ b, uint a) { return (iq_w1(b, a) >> (8u * (a & 3u))) & 0xFFu; }
int iq_s16(IQ b, uint a) {
    const uint v = iq_u8(b, a) | (iq_u8(b, a + 1u) << 8u);
    return v < 0x8000u ? int(v) : int(v) - 0x10000;
}

// byte i of a word, unsigned / sign-extended.  GLSL's bitfieldExtract takes constant offsets; the CUDA byte reads
// here land on loop-dependent bytes, so these variable shifts are the port (and RADV lowers them to the same
// BFE/shift class the CUDA loads do - the digests are the gate).
uint byteat(uint v, uint i) { return (v >> (8u * i)) & 0xFFu; }
int byteat_s(uint v, uint i) { return int(v << (24u - 8u * i)) >> 24; }

float unpack_f16(uint h) {   // exact IEEE half -> float (same helper as gemv_q8_0.comp)
#ifndef STRATA_F16_SOFT
    // the hardware conversion (v_cvt_f32_f16): every half is exact in float, subnormals included (RADV keeps fp16
    // denormals); the loop below cost the i-quant dots three times a call.  -DSTRATA_F16_SOFT keeps it.
    return unpackHalf2x16(h & 0xFFFFu).x;
#endif
    uint sign = (h & 0x8000u) << 16u;
    uint exp  = (h >> 10u) & 0x1Fu;
    uint man  = h & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return uintBitsToFloat(sign);
        uint e = 127u - 15u + 1u;
        while ((man & 0x400u) == 0u) { man <<= 1u; --e; }
        man &= 0x3FFu;
        return uintBitsToFloat(sign | (e << 23u) | (man << 13u));
    }
    if (exp == 31u) return uintBitsToFloat(sign | 0x7F800000u | (man << 13u));
    return uintBitsToFloat(sign | ((exp + 112u) << 23u) | (man << 13u));
}

// __dp4a: four signed 8-bit products accumulated into c.  The _dot4 twins (-DSTRATA_DOT4_HW=1, chosen by the runtime
// when the device has VK_KHR_shader_integer_dot_product) use the hardware instruction (v_dot4_i32_i8 on RDNA): the
// same integer sum, so the same bits; the byte loop below is the portable form.
#ifdef STRATA_DOT4_HW
int dp4a(int a, int b, int c) { return dotPacked4x8EXT(a, b) + c; }
#else
int dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; ++i)
        c += byteat_s(uint(a), uint(i)) * byteat_s(uint(b), uint(i));
    return c;
}
#endif

// __vcmpne4(a, 0): per byte, 0xFF where the byte is nonzero
// (SWAR: the high bit of each byte is set iff the byte is nonzero; 1 -> 0xFF a byte without carries.  The same
// integer as the byte loop it replaced.)
int vcmpne4(uint a) {
    const uint t = ((((a & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | a) & 0x80808080u) >> 7u;
    return int(t * 0xFFu);
}

// __vsub4(a, b): per-byte a - b, mod 256, no cross-byte borrow
// (SWAR, Hacker's Delight 2-18: the low seven bits of each byte subtract with no borrow out, the high bit is fixed
// after.  The same integer as the byte loop it replaced.)
int vsub4(int a, int b) {
    const uint x = uint(a), y = uint(b);
    return int(((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u));
}

// __byte_perm(a, b, s): four destination bytes selected from a||b by 4-bit selectors -
// bits 2:0 pick the source byte, bit 3 replicates the selected byte's sign bit (PTX prmt).
uint byte_perm(uint a, uint b, uint s) {
    uint r = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        uint nib = (s >> (4u * i)) & 0xFu;
        uint idx = nib & 7u;
        uint src = idx < 4u ? ((a >> (8u * idx)) & 0xFFu) : ((b >> (8u * (idx - 4u))) & 0xFFu);
        if ((nib & 8u) != 0u && (src & 0x80u) != 0u) src = 0xFFu;
        r |= src << (8u * i);
    }
    return r;
}

// unpack_ksigns (qdot.cuh): a 7-bit sign group whose 8th sign is the parity, broadcast over the word
uint unpack_ksigns(uint v8) {
    uint p = uint(bitCount(v8)) & 1u;
    uint s = v8 ^ (p << 7u);
    return s * 0x01010101u;
}

// get_int_from_table_16 (qdot.cuh): the byte_perm chain picks the even nibbles into x, the odd into y
ivec2 table16(uint q4) {
    int v[8];
    for (int k = 0; k < 4; ++k) {
        uint nib0 = (q4 >> (8 * k)) & 0xFu;
        uint nib1 = (q4 >> (8 * k + 4)) & 0xFu;
        v[2 * k + 0] = IQ_KVALUES_IQ4NL[int(nib0)];
        v[2 * k + 1] = IQ_KVALUES_IQ4NL[int(nib1)];
    }
    // Each destination byte is exactly one table byte: mask before the OR-shift chain, the same way
    // __byte_perm picks bytes (a negative int8 must not sign-extend into the neighbouring lanes).
    ivec2 r;
    r.x = (v[0] & 0xFF) | ((v[2] & 0xFF) << 8) | ((v[4] & 0xFF) << 16) | ((v[6] & 0xFF) << 24);   // even nibbles
    r.y = (v[1] & 0xFF) | ((v[3] & 0xFF) << 8) | ((v[5] & 0xFF) << 16) | ((v[7] & 0xFF) << 24);   // odd nibbles
    return r;
}

// ---- the six dots ---------------------------------------------------------------------------------------
// The dots whose last expression is a product make it `precise`: it rounds before the caller's add however the caller
// inlines the call (no fma across it), so a caller's loop can be unrolled without changing a bit (mmvq.comp's
// MMVQ_LANE_LOOP).  Q4_K's and Q5_K's fma tails are left as they were: made precise, they missed vk_qdot_test's CUDA
// digests, and which of them did changed with the other code in the module (RX 7900 XTX, Mesa 26.2.8).
// wrow / ybase are byte offsets of the row's block 0 and the activation's block 0 (row_dot's `x + kbx*...`
// advance); kbx / iqs are the call indices the launchers compute (kbx = k / ipb, iqs = step * (k % ipb)).

// vec_dot_iq4_nl_q8_1: 32 values per 18 B block, y advances 1 q8_1 block per weight block (per 2, vdr 2)
float dot_iq4_nl(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 18u;
    uint yb = ybase + uint(kbx) * 36u;
    int sumi = 0;
    const uvec2 ya = iq_ry2(y, yb + 4u + 4u * uint(iqs)), yc = iq_ry2(y, yb + 20u + 4u * uint(iqs));   // words iqs.., iqs + 4..
    for (int l = 0; l < 2; ++l) {                           // VDR_Q4_0
        ivec2 v = table16(iq_rd(w, wb + 2u + 4u * uint(iqs + l)));
        sumi = dp4a(v.x, int(l == 0 ? ya.x : ya.y), sumi);
        sumi = dp4a(v.y, int(l == 0 ? yc.x : yc.y), sumi);
    }
    float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = d * float(sumi);
    return r;
}

// vec_dot_iq4_xs_q8_1: 256 values per 136 B block, y advances 8 q8_1 blocks per weight block (per 8, vdr 4)
float dot_iq4_xs(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 136u;
    uint yb = ybase + uint(kbx) * 288u + uint(iqs / 4) * 36u;
    int sumi = 0;
    uint yu[8];
    iq_ry8(y, yb, yu);
    for (int j = 0; j < 4; ++j) {
        ivec2 v = table16(iq_rd(w, wb + 8u + 4u * uint(iqs + j)));
        sumi = dp4a(v.x, int(yu[j]), sumi);
        sumi = dp4a(v.y, int(yu[j + 4]), sumi);
    }
    uint sl = iq_u8(w, wb + 4u + uint(iqs / 8));
    uint sh = iq_rd(w, wb + 2u) & 0xFFFFu;                  // scales_h (u16 @ 2)
    uint ls = ((sl >> (uint(iqs) & 4u)) & 0xFu) | (((sh >> (uint(iqs) / 2u)) & 3u) << 4u);
    sumi *= int(ls) - 32;
    float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = d * float(sumi);
    return r;
}

// vec_dot_iq3_s_q8_1: 110 B blocks (d@0, qs@2, qh@66, signs@74, scales@106), y advances 8 blocks (per 8, vdr 2)
float dot_iq3_s(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    int io = iqs / 2;
    uint wb = wrow + uint(kbx) * 110u;
    uint yb = ybase + uint(kbx) * 288u + uint(io) * 36u;
    uint q0 = iq_rd(w, wb + 2u + 4u * uint(iqs));           // get_int_b2(qs, iqs + 0)
    uint q1 = iq_rd(w, wb + 2u + 4u * uint(iqs + 1));       // get_int_b2(qs, iqs + 1)
    uint qh = iq_u8(w, wb + 66u + uint(io));
    uint sp = iq_rd(w, wb + 74u + 4u * uint(io));           // signs_packed_32
    uint yu[8];
    iq_ry8(y, yb, yu);
    int sumi = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        uint qs_l0 = l0 < 4 ? byteat(q0, uint(l0)) : byteat(q1, uint(l0 - 4));
        uint qs_l1 = (l0 + 1) < 4 ? byteat(q0, uint(l0 + 1)) : byteat(q1, uint(l0 + 1 - 4));
        uint g0 = IQG_3S(qs_l0 | ((qh << uint(8 - l0)) & 0x100u));
        uint g1 = IQG_3S(qs_l1 | ((qh << uint(7 - l0)) & 0x100u));
        uint sb = byteat(sp, uint(l0 / 2));
#ifdef IQ_GRID_SHARED
        // Split<21>::load<true>: the staged byte masks of the sign byte's bits 0-3 / 4-7 (iq_stage_iq3s_masks); every
        // codebook byte is odd, so (g ^ m) + (m & 0x01010101) negates the masked bytes with no carry - the same
        // integers as vsub4(g ^ s, s)
        const uint ml = iq_gsh[512u + sb], mh = iq_gsh[768u + sb];
        sumi = dp4a(int((g0 ^ ml) + (ml & 0x01010101u)), int(yu[l0]), sumi);
        sumi = dp4a(int((g1 ^ mh) + (mh & 0x01010101u)), int(yu[l0 + 1]), sumi);
#else
        int signs0 = vcmpne4(((sb & 3u) << 7u) | ((sb & 0x0Cu) << 21u));
        int signs1 = vcmpne4(((sb & 0x30u) << 3u) | ((sb & 0xC0u) << 17u));
        sumi = dp4a(vsub4(int(g0) ^ signs0, signs0), int(yu[l0]), sumi);
        sumi = dp4a(vsub4(int(g1) ^ signs1, signs1), int(yu[l0 + 1]), sumi);
#endif
    }
    uint sbyte = iq_u8(w, wb + 106u + uint(iqs / 4));
    sumi *= 1 + 2 * int((sbyte >> ((uint(iqs) << 1u) & 4u)) & 0xFu);
    float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = d * float(sumi);
    return r;
}

// dot_iq3_s for up to IQ_NC activation columns (the grouped expert kernels' entries, native_gu_multi_kernel's
// GRP_NC): the weight part is decoded once, then each column's integer dot and tail exactly as dot_iq3_s's.  The
// integer sum is exact in any order; `precise` keeps the products rounding before the caller's add, as the single
// call's returned value does.  Columns c >= n are not touched.
#ifndef IQ_NC
#define IQ_NC 4
#endif
void dot_iq3_s_multi(IQ w, IQ y, uint wrow, uint ycol[IQ_NC], int n, int kbx, int iqs, inout float s[IQ_NC]) {
    const int io = iqs / 2;
    const uint wb = wrow + uint(kbx) * 110u;
    const uint q0 = iq_rd(w, wb + 2u + 4u * uint(iqs));
    const uint q1 = iq_rd(w, wb + 2u + 4u * uint(iqs + 1));
    const uint qh = iq_u8(w, wb + 66u + uint(io));
    const uint sp = iq_rd(w, wb + 74u + 4u * uint(io));
    int wv[8];
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint qs_l0 = l0 < 4 ? byteat(q0, uint(l0)) : byteat(q1, uint(l0 - 4));
        const uint qs_l1 = (l0 + 1) < 4 ? byteat(q0, uint(l0 + 1)) : byteat(q1, uint(l0 + 1 - 4));
        const uint g0 = IQG_3S(qs_l0 | ((qh << uint(8 - l0)) & 0x100u));
        const uint g1 = IQG_3S(qs_l1 | ((qh << uint(7 - l0)) & 0x100u));
        const uint sb = byteat(sp, uint(l0 / 2));
#ifdef IQ_GRID_SHARED
        const uint ml = iq_gsh[512u + sb], mh = iq_gsh[768u + sb];   // see dot_iq3_s
        wv[l0] = int((g0 ^ ml) + (ml & 0x01010101u));
        wv[l0 + 1] = int((g1 ^ mh) + (mh & 0x01010101u));
#else
        const int signs0 = vcmpne4(((sb & 3u) << 7u) | ((sb & 0x0Cu) << 21u));
        const int signs1 = vcmpne4(((sb & 0x30u) << 3u) | ((sb & 0xC0u) << 17u));
        wv[l0] = vsub4(int(g0) ^ signs0, signs0);
        wv[l0 + 1] = vsub4(int(g1) ^ signs1, signs1);
#endif
    }
    const uint sbyte = iq_u8(w, wb + 106u + uint(iqs / 4));
    const int scl = 1 + 2 * int((sbyte >> ((uint(iqs) << 1u) & 4u)) & 0xFu);
    const float dw = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
    for (int c = 0; c < IQ_NC; ++c) {
        if (c >= n) break;
        const uint yb = ycol[c] + uint(kbx) * 288u + uint(io) * 36u;
        int sumi = 0;
        uint yu[8];
        iq_ry8(y, yb, yu);
        for (int l = 0; l < 8; ++l) sumi = dp4a(wv[l], int(yu[l]), sumi);
        sumi *= scl;
        precise const float d = dw * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
        precise const float r = d * float(sumi);
        s[c] += r;
    }
}

// vec_dot_iq3_xxs_q8_1: 98 B blocks (d@0, qs@2), y advances 8 blocks (per 8, vdr 2)
float dot_iq3_xxs(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    int io = iqs / 2;
    uint wb = wrow + uint(kbx) * 98u;
    uint yb = ybase + uint(kbx) * 288u + uint(io) * 36u;
    uint q0 = iq_rd(w, wb + 2u + 4u * uint(iqs));
    uint q1 = iq_rd(w, wb + 2u + 4u * uint(iqs + 1));
    uint aux32 = iq_rd(w, wb + 2u + 4u * (16u + uint(io)));  // get_int_b2(qs, QK_K/16 + iqs/2)
    uint yu[8];
    iq_ry8(y, yb, yu);
    int sumi = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        uint q_l0 = l0 < 4 ? byteat(q0, uint(l0)) : byteat(q1, uint(l0 - 4));
        uint q_l1 = (l0 + 1) < 4 ? byteat(q0, uint(l0 + 1)) : byteat(q1, uint(l0 + 1 - 4));
        int gx = int(IQG_3XXS(q_l0));
        int gy = int(IQG_3XXS(q_l1));
        uint signs = unpack_ksigns((aux32 >> (7u * uint(l0 / 2))) & 0xFFu);
        int s0 = vcmpne4(signs & 0x08040201u);
        sumi = dp4a(vsub4(gx ^ s0, s0), int(yu[l0]), sumi);
        int s1 = vcmpne4(signs & 0x80402010u);
        sumi = dp4a(vsub4(gy ^ s1, s1), int(yu[l0 + 1]), sumi);
    }
    uint ls = aux32 >> 28u;
    sumi = (int(ls) * sumi + sumi / 2) / 2;
    float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = d * float(sumi);
    return r;
}

// vec_dot_iq2_s_q8_1: 82 B blocks (d@0, qs@2, qh@66, scales@74), y advances 8 blocks (per 8, vdr 2)
float dot_iq2_s(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    int io = iqs / 2;                                        // 0..3
    uint wb = wrow + uint(kbx) * 82u;
    uint yb = ybase + uint(kbx) * 288u + uint(io) * 36u;
    uint qwp = iq_rd(w, wb + 2u + 4u * uint(io));            // qs_packed: qs[0..3] of this dot
    uint qh = iq_u8(w, wb + 66u + uint(io));
    uint sp = iq_rd(w, wb + 2u + 4u * (8u + uint(io)));      // signs_packed_32 (qs bytes 32..47)
    int s8 = int(iq_u8(w, wb + 74u + uint(io)));             // uint8 scales[io] (promotes unsigned, like CUDA int)
    int ls0 = s8 & 0xF;
    int ls1 = s8 >> 4;
    uint yu[8];
    iq_ry8(y, yb, yu);
    int sumi0 = 0, sumi1 = 0;
    for (int l0 = 0; l0 < 8; l0 += 2) {
        uint qsb = byteat(qwp, uint(l0 / 2));
        uint gi = qsb | ((qh << uint(8 - l0)) & 0x300u);     // 10-bit grid index
        int gp0 = int(IQG_2S(2u * gi));                // (const int *)(iq2s_grid + idx)[0]
        int gp1 = int(IQG_2S(2u * gi + 1u));
        uint sb = byteat(sp, uint(l0 / 2));
        int signs0 = vcmpne4(((sb & 3u) << 7u) | ((sb & 0x0Cu) << 21u));
        int signs1 = vcmpne4(((sb & 0x30u) << 3u) | ((sb & 0xC0u) << 17u));
        int gl = vsub4(gp0 ^ signs0, signs0);
        int gh = vsub4(gp1 ^ signs1, signs1);
        int u0 = int(yu[l0]);
        int u1 = int(yu[l0 + 1]);
        if (l0 < 4) {
            sumi0 = dp4a(gl, u0, sumi0);
            sumi0 = dp4a(gh, u1, sumi0);
        } else {
            sumi1 = dp4a(gl, u0, sumi1);
            sumi1 = dp4a(gh, u1, sumi1);
        }
    }
    int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = d * float(sumi);
    return r;
}

// vec_dot_q2_0_q8_1 (iq_kernels.cu 90): Strata's 2-bit type, 18 B blocks (d@0, qs@2), y advances 2 blocks (per 2,
// vdr 1).  No golden line exists (qdot.cuh does not carry q2_0), so the gates check it against transcriptions of
// this source.  (d2 * d8) * sumi keeps the CUDA multiplication order.
float dot_q2_0(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 18u;
    float d2 = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
    uint yb = ybase + uint(kbx) * 72u + uint(iqs) * 36u;
    int sumi = 0;
    // the four int16 of qs + iqs * 4 as two 8-byte reads (iq_rd: one load each) instead of eight byte reads
    const uint q01 = iq_rd(w, wb + 2u + 8u * uint(iqs)), q23 = iq_rd(w, wb + 6u + 8u * uint(iqs));
    uint yu[8];
    iq_ry8(y, yb, yu);
    for (int j = 0; j < 4; ++j) {
        const uint qw = j < 2 ? q01 : q23;
        int q = (j & 1) == 0 ? int(qw << 16u) >> 16 : int(qw) >> 16;   // (const int16_t *) qs + iqs * 4 + j
        int u = int(yu[j * 2 + 0]);
        int v = int(yu[j * 2 + 1]);
        // CUDA's byte_perm chain (qe = the codes at bits 0, 4, 8, 12 through the table {-1, 0, 1, 2}, qo those at 2, 6, 10,
        // 14, then interleaved) is code k of the 16 bits into byte k of qx (k < 4) or qy, as code - 1: spread four 2-bit
        // codes into bytes and subtract 1 from each, the same integers without the general byte_perm's 12 selects
        const uint qu = uint(q);
        const uint cx = (qu & 3u) | ((qu << 6u) & 0x300u) | ((qu << 12u) & 0x30000u) | ((qu << 18u) & 0x3000000u);
        const uint qh8 = qu >> 8u;
        const uint cy = (qh8 & 3u) | ((qh8 << 6u) & 0x300u) | ((qh8 << 12u) & 0x30000u) | ((qh8 << 18u) & 0x3000000u);
        int qx = vsub4(int(cx), 0x01010101);
        int qy = vsub4(int(cy), 0x01010101);
        sumi = dp4a(u, qx, sumi);
        sumi = dp4a(v, qy, sumi);
    }
    float d8 = unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = (d2 * d8) * float(sumi);
    return r;
}

// ---- the dense formats' dots (native_mmvq's weights): qdot.cuh 173-321, 359-495 --------------------------------
// The same call contract as the six above.  These are exactly the formats the flagship pack's dense and
// shared-expert projections are quantized in (Q4_K 12, Q5_K 13, Q6_K 14 and Q8_0 8; the i-quants are above), so
// the GEMV below and the golden gate exercise the same arithmetic the experts' dots already proved.  Q4_0 (2) and
// Q5_1 (7) are deliberately absent: the pack has neither, and their f32 tails do not reproduce the CUDA build's
// contraction bit for bit (tests/dense_host_dots.hpp records what was measured while finding that out).

// vec_dot_q8_0_q8_1: 32 values per 34 B block (d@0, qs@2), y advances 1 block (per 2, vdr 2)
float dot_q8_0(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 34u;
    uint yb = ybase + uint(kbx) * 36u;
    int sumi = 0;
    const uvec2 yq = iq_ry2(y, yb + 4u + 4u * uint(iqs));
    for (int i = 0; i < 2; ++i) {                            // VDR_Q8_0
        sumi = dp4a(int(iq_rd(w, wb + 2u + 4u * uint(iqs + i))), int(i == 0 ? yq.x : yq.y), sumi);
    }
    const float d0 = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
    const float d1 = unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = d0 * d1 * float(sumi);
    return r;
}

// The 6-bit scale and min pair of sub-block j (K_SCALE_SIZE = 12 B at +4), read the way the vmmq form does it:
// two u16 words out of the 12 bytes, with the top two bits of the first four bytes carrying the 6th and 5th bits of
// the upper four sub-blocks.  aux[0] holds sub-blocks (j, j+4)... the CUDA form's sc = aux[0..1], m = aux[2..3].
uint k4_aux(uint s0, uint s2, uint s4, bool hi) {
    // (((s & 0x3f3f) & ~hi) | ((((s4 >> shift) & 0x0f0f) | ((s & 0xc0c0) >> 2)) & hi))
    return (hi ? (((s4 >> 0u) & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2u)) : (s0 & 0x3F3Fu));
}

// vec_dot_q4_K_q8_1: 144 B blocks (d@0, dmin@2, scales@4, qs@16), y advances 8 blocks (per 16, vdr 2)
float dot_q4_k(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 144u;
    uint yb = ybase + uint(kbx) * 288u;
    // iqs is in 0,2..30: bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2)) = iqs / 2 (QI8_1/2 = 4, QR4_K = 2)
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const uint q4 = wb + 16u + 16u * uint(bq8_offset) + 4u * uint((iqs / 2) % 4);
    const int v0 = int(iq_rd(w, q4));
    const int v1 = int(iq_rd(w, q4 + 16u));                  // q4[4]
    const int j = bq8_offset / 2, jm = j & 1;
    const uint s0 = iq_rd(w, wb + 4u + 2u * uint(jm + 0)) & 0xFFFFu;
    const uint s2 = iq_rd(w, wb + 4u + 2u * uint(jm + 2)) & 0xFFFFu;
    const uint s4 = iq_rd(w, wb + 4u + 2u * uint(jm + 4)) & 0xFFFFu;
    const bool hi = j >= 2;
    const uint a0 = k4_aux(s0, s2, s4, hi);
    const uint a1 = (hi ? (((s4 >> 4u) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2u)) : (s2 & 0x3F3Fu));
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {                            // QR4_K
        const uint b8 = yb + uint(bq8_offset + i) * 36u;
        const float d8 = unpack_f16(iq_ry(y, b8) & 0xFFFFu);
        const uint q8 = b8 + 4u + 4u * uint((iqs / 2) % 4);
        const int u0 = int(iq_ry(y, q8));
        const int u1 = int(iq_ry(y, q8 + 16u));              // q8[4]
        const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = dp4a(v1i, u1, dp4a(v0i, u0, 0));
        const int dot2 = dp4a(0x01010101, u1, dp4a(0x01010101, u0, 0));
        const int sc = int(byteat(a0, uint(i)));             // sc[i] = aux bytes 0,1
        const int mn = int(byteat(a1, uint(i)));             // m[i]  = sc + 2 = aux bytes 2,3 (aux[1])
        sumf_d = fma(d8, float(dot1 * sc), sumf_d);
        sumf_m = fma(d8, float(dot2 * mn), sumf_m);
    }
    const float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
    const float dmin = unpack_f16((iq_rd(w, wb) >> 16) & 0xFFFFu);
    return fma(d, sumf_d, -(dmin * sumf_m));
}

// vec_dot_q5_K_q8_1: 176 B blocks (d@0, dmin@2, scales@4, qh@16, qs@48), y advances 8 blocks (per 16, vdr 2)
float dot_q5_k(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 176u;
    uint yb = ybase + uint(kbx) * 288u;
    const int bq8_offset = 2 * ((iqs / 2) / 4);              // as q4_K
    const uint ql = wb + 48u + 16u * uint(bq8_offset) + 4u * uint((iqs / 2) % 4);
    const uint qh = wb + 16u + 4u * uint((iqs / 2) % 4);
    const int vl0 = int(iq_rd(w, ql));
    const int vl1 = int(iq_rd(w, ql + 16u));
    const int vh0 = int(iq_rd(w, qh)) >> bq8_offset;
    const int vh1 = int(iq_rd(w, qh + 16u)) >> bq8_offset;
    const int j = bq8_offset / 2, jm = j & 1;
    const uint s0 = iq_rd(w, wb + 4u + 2u * uint(jm + 0)) & 0xFFFFu;
    const uint s2 = iq_rd(w, wb + 4u + 2u * uint(jm + 2)) & 0xFFFFu;
    const uint s4 = iq_rd(w, wb + 4u + 2u * uint(jm + 4)) & 0xFFFFu;
    const bool hi = j >= 2;
    const uint a0 = k4_aux(s0, s2, s4, hi);
    const uint a1 = (hi ? (((s4 >> 4u) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2u)) : (s2 & 0x3F3Fu));
    float sumf_d = 0.0f, sumf_m = 0.0f;
    for (int i = 0; i < 2; ++i) {                            // QR5_K
        const uint b8 = yb + uint(bq8_offset + i) * 36u;
        const float d8 = unpack_f16(iq_ry(y, b8) & 0xFFFFu);
        const uint q8 = b8 + 4u + 4u * uint((iqs / 2) % 4);
        const int u0 = int(iq_ry(y, q8));
        const int u1 = int(iq_ry(y, q8 + 16u));
        const int v0i = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
        const int v1i = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
        const int dot1 = dp4a(v0i, u0, dp4a(v1i, u1, 0));
        const int dot2 = dp4a(0x01010101, u0, dp4a(0x01010101, u1, 0));
        const int sc = int(byteat(a0, uint(i)));
        const int mn = int(byteat(a1, uint(i)));
        sumf_d = fma(d8, float(dot1 * sc), sumf_d);
        sumf_m = fma(d8, float(dot2 * mn), sumf_m);
    }
    const float d = unpack_f16(iq_rd(w, wb) & 0xFFFFu);
    const float dmin = unpack_f16((iq_rd(w, wb) >> 16) & 0xFFFFu);
    return fma(d, sumf_d, -(dmin * sumf_m));
}

// vec_dot_q6_K_q8_1: 210 B blocks (ql@0, qh@128, scales@192 int8[16], d@208), y advances 8 blocks (per 32, vdr 1)
float dot_q6_k(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 210u;
    uint yb = ybase + uint(kbx) * 288u;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = int(iq_rd(w, wb + 4u * uint(iqs)));                        // get_int_b2(ql, iqs)
    const int vh = int(iq_rd(w, wb + 128u + 4u * uint(8 * (iqs / 16) + iqs % 8))) >> vh_shift;
    float sumf = 0.0f;
    for (int i = 0; i < 2; ++i) {                            // QR6_K
        const uint b8 = yb + uint(bq8_offset + 2 * i) * 36u;
        const float d8 = unpack_f16(iq_ry(y, b8) & 0xFFFFu);
        const int u = int(iq_ry(y, b8 + 4u + 4u * uint(iqs % 8)));            // get_int_b4(qs, iqs % QI8_1)
        const int sc = int(iq_u8(w, wb + 192u + uint(scale_offset + 4 * i)));
        const int sc8 = int(sc << 24u) >> 24;                // scales is int8_t
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = vsub4(vil | vih, 0x20202020);         // vi = (vil | vih) - 32
        sumf = fma(d8, float(dp4a(vi, u, 0) * sc8), sumf);
    }
    precise const float r = unpack_f16(iq_rd(w, wb + 208u) & 0xFFFFu) * sumf;
    return r;
}

// ---- ISTA-DASLab's GSQ-RCO files: IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M (iq_kernels.cu:164 / 200 / 341 / 367) --------
// vec_dot_iq2_xxs_q8_1: 66 B blocks (d@0, qs[32] u16 @2), 8 calls of 32 values (iqs 0, 2, .. 14): 4 grid points of 8 from
// the bytes of word iqs, 7 sign bits a point and a 4-bit scale from word iqs + 1.  The integer tail (sumi * ls) / 8 truncates.
float dot_iq2_xxs(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    const uint wb = wrow + uint(kbx) * 66u;
    const uint yb = ybase + uint(kbx) * 288u + uint(iqs / 2) * 36u;
    const uint q2 = iq_rd(w, wb + 2u + 4u * uint(iqs)), aux32 = iq_rd(w, wb + 2u + 4u * uint(iqs + 1));
    uint yu[8];
    iq_ry8(y, yb, yu);
    int sumi = 0;
    for (uint k = 0u; k < 4u; ++k) {
        const uint gi = byteat(q2, k);
        const uint signs = unpack_ksigns((aux32 >> (7u * k)) & 0x7Fu);
        const int s0 = vcmpne4(signs & 0x08040201u), s1 = vcmpne4(signs & 0x80402010u);
        sumi = dp4a(vsub4(int(IQG_2XXS(2u * gi)) ^ s0, s0), int(yu[2u * k]), sumi);
        sumi = dp4a(vsub4(int(IQG_2XXS(2u * gi + 1u)) ^ s1, s1), int(yu[2u * k + 1u]), sumi);
    }
    const int ls = int((aux32 >> 27u) | 1u);
    sumi = (sumi * ls) / 8;
    const float dd = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = dd * float(sumi);
    return r;
}

// vec_dot_iq2_xs_q8_1: 74 B blocks (d@0, qs[32] u16 @2, scales[8] @66), 8 calls of 32 values: 4 u16s, 9-bit grid index and
// 7 sign bits each; a 4-bit scale per 16 values, the tail (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4.
float dot_iq2_xs(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    const uint wb = wrow + uint(kbx) * 74u;
    const uint yb = ybase + uint(kbx) * 288u + uint(iqs / 2) * 36u;
    const uint qa = iq_rd(w, wb + 2u + 4u * uint(iqs)), qb = iq_rd(w, wb + 6u + 4u * uint(iqs));
    const uint sc = iq_u8(w, wb + 66u + uint(iqs / 2));
    uint yu[8];
    iq_ry8(y, yb, yu);
    int sumi0 = 0, sumi1 = 0;
    for (uint k = 0u; k < 4u; ++k) {
        const uint q = ((k < 2u ? qa : qb) >> (16u * (k & 1u))) & 0xFFFFu;
        const uint gi = q & 0x1FFu;
        const uint signs = unpack_ksigns(q >> 9u);
        const int s0 = vcmpne4(signs & 0x08040201u), s1 = vcmpne4(signs & 0x80402010u);
        const int gl = vsub4(int(IQG_2XS(2u * gi)) ^ s0, s0), gh = vsub4(int(IQG_2XS(2u * gi + 1u)) ^ s1, s1);
        if (k < 2u) sumi0 = dp4a(gh, int(yu[2u * k + 1u]), dp4a(gl, int(yu[2u * k]), sumi0));
        else sumi1 = dp4a(gh, int(yu[2u * k + 1u]), dp4a(gl, int(yu[2u * k]), sumi1));
    }
    const int sumi = (sumi0 * int(sc & 0xFu) + sumi1 * int(sc >> 4u) + (sumi0 + sumi1) / 2) / 4;
    const float dd = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = dd * float(sumi);
    return r;
}

// iq1s_grid_gpu's point: value + 1 of its 8 values in 4-bit fields, values 0..3 the low nibbles of the bytes, 4..7 the high
// vec_dot_iq1_s_q8_1: 50 B blocks (d@0, qs[32] @2, qh[8] u16 @34), 8 calls of 32 values (iqs 0..7, y block iqs): 4 points,
// an 11-bit index each (qs byte + 3 bits of qh), qh's bits 12-14 the scale and bit 15 the delta's sign:
// d * d8 * sc * (sumi + delta * sumy), the sum contracted (fma), the products in source order.
float dot_iq1_s(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    const uint wb = wrow + uint(kbx) * 50u;
    const uint yb = ybase + uint(kbx) * 288u + uint(iqs) * 36u;
    const uint qs = iq_rd(w, wb + 2u + 4u * uint(iqs)), qh = iq_rd(w, wb + 34u + 2u * uint(iqs)) & 0xFFFFu;
    uint yu[8];
    iq_ry8(y, yb, yu);
    int sumi = 0, sumy = 0;
    for (uint k = 0u; k < 4u; ++k) {
        const uint g = IQG_1S(byteat(qs, k) | (((qh >> (3u * k)) & 7u) << 8u));
        sumi = dp4a(int(g & 0x0F0F0F0Fu), int(yu[2u * k]), sumi);
        sumi = dp4a(int((g >> 4u) & 0x0F0F0F0Fu), int(yu[2u * k + 1u]), sumi);
        sumy = dp4a(int(yu[2u * k]), 0x01010101, sumy);
        sumy = dp4a(int(yu[2u * k + 1u]), 0x01010101, sumy);
    }
    const float delta = (qh & 0x8000u) != 0u ? -1.125 : -0.875;   // -1 -+ IQ1S_DELTA (1/8): exact
    const int sc = 2 * int((qh >> 12u) & 7u) + 1;
    precise const float dd = unpack_f16(iq_rd(w, wb) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float ds = dd * float(sc);
    precise const float t = fma(delta, float(sumy), float(sumi));
    precise const float r = ds * t;
    return r;
}

// vec_dot_iq1_m_q8_1: 56 B blocks (qs[32] @0, qh[16] @32, scales[8] @48; d is the top nibbles of the 4 scale u16s),
// 8 calls of 32 values (y block iqs): a 3-bit scale per 16 values, a delta sign per 8 (point).  Per half
// sumf += delta * sumy contracted, then d * ((sumi0 + sumf0) * sc0 + (sumi1 + sumf1) * sc1), the first product fused
// into the sum.
float dot_iq1_m(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    const uint wb = wrow + uint(kbx) * 56u;
    const uint yb = ybase + uint(kbx) * 288u + uint(iqs) * 36u;
    const uint qs = iq_rd(w, wb + 4u * uint(iqs)), qh = iq_rd(w, wb + 32u + 2u * uint(iqs)) & 0xFFFFu;
    uint yu[8];
    iq_ry8(y, yb, yu);
    int si0 = 0, si1 = 0;
    float sf0 = 0.0, sf1 = 0.0;
    for (uint k = 0u; k < 4u; ++k) {
        const uint qhl = (qh >> (4u * k)) & 0xFu;   // qh[2 iqs + k / 2] >> 4 (k % 2)
        const uint g = IQG_1S(byteat(qs, k) | ((qhl & 7u) << 8u));
        int s = 0;
        s = dp4a(int(g & 0x0F0F0F0Fu), int(yu[2u * k]), s);
        s = dp4a(int((g >> 4u) & 0x0F0F0F0Fu), int(yu[2u * k + 1u]), s);
        int sy = 0;
        sy = dp4a(int(yu[2u * k]), 0x01010101, sy);
        sy = dp4a(int(yu[2u * k + 1u]), 0x01010101, sy);
        const float delta = (qhl & 8u) != 0u ? -1.125 : -0.875;   // -1 + IQ1M_DELTA - 2 IQ1M_DELTA bit: exact
        if (k < 2u) { si0 = si0 + s; precise const float f = fma(delta, float(sy), sf0); sf0 = f; }
        else { si1 = si1 + s; precise const float f = fma(delta, float(sy), sf1); sf1 = f; }
    }
    const uint s01 = iq_rd(w, wb + 48u), s23 = iq_rd(w, wb + 52u);   // sc[0] | sc[1] << 16, sc[2] | sc[3] << 16
    const uint sb = ((s01 & 0xFFFFu) >> 12u) | ((s01 >> 24u) & 0x00F0u) | (((s23 & 0xFFFFu) >> 4u) & 0x0F00u) | ((s23 >> 16u) & 0xF000u);
    const uint tmp = (iqs < 4 ? s01 : s23) >> (16u * (uint(iqs / 2) & 1u) + 6u * uint(iqs % 2));
    const int sc0 = 2 * int(tmp & 7u) + 1, sc1 = 2 * int((tmp >> 3u) & 7u) + 1;
    precise const float dd = unpack_f16(sb) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float a = float(si0) + sf0;
    precise const float b = float(si1) + sf1;
    precise const float t = fma(a, float(sc0), b * float(sc1));
    precise const float r = dd * t;
    return r;
}

// vec_dot_q2_K_q8_1 (iq_kernels.cu:704; ISTA-DASLab's K-quant GGUFs): 84 B blocks (scales[16]@0, qs[64]@16, d@80,
// dmin@82), 8 calls of 32 values, call iqs reading y block iqs.  Sub-block halves of 16 values carry a 4-bit scale and
// a 4-bit min.  The tail d8 * (d * sumi - dmin * sumu) written fused as hipcc / nvcc contract it (the first product into the fma).
float dot_q2_k(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    const uint wb = wrow + uint(kbx) * 84u;
    const uint yb = ybase + uint(kbx) * 288u + uint(iqs) * 36u;
    const uint q = wb + 16u + 32u * uint(iqs >> 2), shift = 2u * uint(iqs & 3);
    int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
    for (uint k = 0u; k < 4u; ++k) {
        const int q0 = int((iq_rd(w, q + 4u * k) >> shift) & 0x03030303u);
        const int q1 = int((iq_rd(w, q + 16u + 4u * k) >> shift) & 0x03030303u);
        const int u0 = int(iq_ry(y, yb + 4u + 4u * k)), u1 = int(iq_ry(y, yb + 20u + 4u * k));
        sumi0 = dp4a(q0, u0, sumi0);
        sumu0 = dp4a(0x01010101, u0, sumu0);
        sumi1 = dp4a(q1, u1, sumi1);
        sumu1 = dp4a(0x01010101, u1, sumu1);
    }
    const uint sc = iq_rd(w, wb + 2u * uint(iqs)) & 0xFFFFu;   // scales[2 iqs], scales[2 iqs + 1]
    const int sumi = sumi0 * int(sc & 0xFu) + sumi1 * int((sc >> 8u) & 0xFu);
    const int sumu = sumu0 * int((sc >> 4u) & 0xFu) + sumu1 * int(sc >> 12u);
    const uint dm = iq_rd(w, wb + 80u);
    // d8 * fma(d, sumi, -(dmin * sumu)) computed as (-d8) * fma(-d, sumi, dmin * sumu): the same bits (round to nearest is
    // symmetric), with -d and -d8 made by flipping the halves' sign bits before the conversion.  Written with the negated
    // addend, RADV split the fma into a product and a subtraction (glslang leaves GLSL fma() undecorated, so the driver
    // may): vk_grouped_test found 10 of 12 Q2_K checks off by up to 4096 ulp against the fused tail.
    const float nd8 = unpack_f16((iq_ry(y, yb) & 0xFFFFu) ^ 0x8000u);
    precise const float mu = unpack_f16(dm >> 16u) * float(sumu);
    precise const float nt = fma(unpack_f16((dm & 0xFFFFu) ^ 0x8000u), float(sumi), mu);
    precise const float r = nd8 * nt;
    return r;
}

// q3_k_scale_at (iq_kernels.cu): sub-block is's 6-bit scale of the 12 bytes at s, minus 32
int q3k_scale(IQ w, uint s, uint is) {
    const uint us = is < 4u  ? ((iq_u8(w, s + is) & 0xFu) | ((iq_u8(w, s + is + 8u) & 3u) << 4u)) :
                    is < 8u  ? ((iq_u8(w, s + is) & 0xFu) | (((iq_u8(w, s + is + 4u) >> 2u) & 3u) << 4u)) :
                    is < 12u ? ((iq_u8(w, s + is - 8u) >> 4u) | (((iq_u8(w, s + is) >> 4u) & 3u) << 4u)) :
                               ((iq_u8(w, s + is - 8u) >> 4u) | (((iq_u8(w, s + is - 4u) >> 6u) & 3u) << 4u));
    return int(us) - 32;
}
// vec_dot_q3_K_q8_1 (iq_kernels.cu:735): 110 B blocks (hmask[32]@0, qs[64]@32, scales[12]@96, d@108), 8 calls of 32
// values; value = (2 low bits | hmask bit iqs << 2) - 4, a signed 6-bit scale a 16 values.  d * d8 * float(...), no fma.
float dot_q3_k(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    const uint wb = wrow + uint(kbx) * 110u;
    const uint yb = ybase + uint(kbx) * 288u + uint(iqs) * 36u;
    const uint q = wb + 32u + 32u * uint(iqs >> 2), shift = 2u * uint(iqs & 3);
    int sumi0 = 0, sumi1 = 0;
    for (uint k = 0u; k < 4u; ++k) {
        const uint ql0 = (iq_rd(w, q + 4u * k) >> shift) & 0x03030303u;
        const uint hm0 = (iq_rd(w, wb + 4u * k) >> uint(iqs)) & 0x01010101u;
        sumi0 = dp4a(vsub4(int(ql0 | (hm0 << 2u)), 0x04040404), int(iq_ry(y, yb + 4u + 4u * k)), sumi0);
        const uint ql1 = (iq_rd(w, q + 16u + 4u * k) >> shift) & 0x03030303u;
        const uint hm1 = (iq_rd(w, wb + 16u + 4u * k) >> uint(iqs)) & 0x01010101u;
        sumi1 = dp4a(vsub4(int(ql1 | (hm1 << 2u)), 0x04040404), int(iq_ry(y, yb + 20u + 4u * k)), sumi1);
    }
    const int s0 = q3k_scale(w, wb + 96u, 2u * uint(iqs)), s1 = q3k_scale(w, wb + 96u, 2u * uint(iqs) + 1u);
    precise const float dd = unpack_f16(iq_rd(w, wb + 108u) & 0xFFFFu) * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float r = dd * float(sumi0 * s0 + sumi1 * s1);
    return r;
}

// vec_dot_q5_1_q8_1 (iq_kernels.cu:521, the experts' Fmt<7>; not qdot.cuh's, whose min term is the q8_1 block's stored
// sum rounded through fp16): 32 values per 24 B block (d,m@0, qh@4, qs@8), y advances 1 block (per 2, vdr 2).  The
// min term is the dp4a sum of the activations themselves.  The tail sumi*(d*d8) + sumu*(m*d8) is written fused the
// way LLVM and nvcc contract it (the first product into the fma, both having one use); no CUDA digest exists for this
// form, so that order is the transcription's, checked against the host copy (vk_qdot_test).
float dot_q5_1(IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    uint wb = wrow + uint(kbx) * 24u;
    uint yb = ybase + uint(kbx) * 36u;
    const int qh = int(iq_rd(w, wb + 4u));
    int sumi = 0, sumu = 0;
    const uvec2 ya = iq_ry2(y, yb + 4u + 4u * uint(iqs)), yc = iq_ry2(y, yb + 20u + 4u * uint(iqs));
    for (int i = 0; i < 2; ++i) {                            // VDR_Q5_1
        const int vl = int(iq_rd(w, wb + 8u + 4u * uint(iqs + i)));
        const int vh = qh >> (4 * (iqs + i));
        const int u0 = int(i == 0 ? ya.x : ya.y);
        const int u1 = int(i == 0 ? yc.x : yc.y);   // + QI5_1
        int vi0 = (vl >> 0) & 0x0F0F0F0F;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = dp4a(vi0, u0, sumi);
        int vi1 = (vl >> 4) & 0x0F0F0F0F;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = dp4a(vi1, u1, sumi);
        sumu = dp4a(0x01010101, u1, dp4a(0x01010101, u0, sumu));
    }
    const uint dm = iq_rd(w, wb);
    const float d8 = unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float a = unpack_f16(dm & 0xFFFFu) * d8;
    precise const float b = unpack_f16(dm >> 16u) * d8;
    precise const float r = fma(float(sumi), a, float(sumu) * b);
    return r;
}

// One call of row_dot<TG> (iq_kernels.cu 875): kbx = k / ipb, iqs = step * (k % ipb).  The switch is the
// compile-time Fmt<T>::dot table; `step` and `ipb` come in as the per-format constants of that table.
float iq_call(int fmt, IQ w, IQ y, uint wrow, uint ybase, int kbx, int iqs) {
    if (fmt == 8) return dot_q8_0(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 12) return dot_q4_k(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 13) return dot_q5_k(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 14) return dot_q6_k(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 10) return dot_q2_k(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 16) return dot_iq2_xxs(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 17) return dot_iq2_xs(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 19) return dot_iq1_s(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 29) return dot_iq1_m(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 11) return dot_q3_k(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 7) return dot_q5_1(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 20) return dot_iq4_nl(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 23) return dot_iq4_xs(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 21) return dot_iq3_s(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 18) return dot_iq3_xxs(w, y, wrow, ybase, kbx, iqs);
    if (fmt == 22) return dot_iq2_s(w, y, wrow, ybase, kbx, iqs);
    return dot_q2_0(w, y, wrow, ybase, kbx, iqs);
}
