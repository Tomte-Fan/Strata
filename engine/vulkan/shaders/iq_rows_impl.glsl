// iq_rows_impl.glsl - the grouped expert kernels' row dots (iq_gu.comp, iq_down.comp), after iq_dots_impl.glsl and
// warp_sum.  Up to IQ_NC activation columns per weight row (native_*_multi_kernel's GRP_NC); IQ3_S decodes the weight
// part once for all of them (dot_iq3_s_multi), every other format calls iq_call per column in the same order.
//
// Three lane shapes, one sum (iq_kernels.cu's row_dot_multi, row_dot_80_sub16, row_dot_40_sub8): with 32 lanes, lane L
// adds the calls L, L + 32, ... and the xor tree adds lane + 16, then 8, 4, 2, 1.  A row of exactly 80 calls (every
// split gate/up format at n_embd 2560) runs on 16 lanes: lane t keeps lane t's and lane t + 16's sums and adds them,
// which is the tree's first step.  A row of exactly 40 calls (IQ4_NL down at n_ff 640) runs on 8 lanes: lane t also
// takes lanes t + 8 and t + 24 and adds them as the tree's second step does.  Every lane then has work, and the bits
// are the 32-lane sum's.  Needs pc.fmt, pc.nb, pc.ipb, pc.step.

// IQ_FMT: the running format, pc.fmt unless a variant fixes it at compile time (then every other format's code folds away)
#ifndef IQ_FMT
#define IQ_FMT pc.fmt
#endif

void acc_call(IQ w, IQ x, uint wrow, uint ycol[IQ_NC], int n, int k, inout float s[IQ_NC]) {
    const int kbx = k / pc.ipb, iqs = pc.step * (k % pc.ipb);
    if (IQ_FMT == 21) {
        dot_iq3_s_multi(w, x, wrow, ycol, n, kbx, iqs, s);
    } else {
        for (int c = 0; c < IQ_NC; ++c)
            if (c < n) {
                if (IQ_FMT == 7) { precise const float t_ = s[c] + iq_call(7, w, x, wrow, ycol[c], kbx, iqs); s[c] = t_; }   // see IQ_ONE_P
                else s[c] += iq_call(IQ_FMT, w, x, wrow, ycol[c], kbx, iqs);
            }
    }
}

// 32 lanes (lane = 0..31)
void row_dot_multi(IQ w, IQ x, uint wrow, uint ycol[IQ_NC], int n, int lane, out float r[IQ_NC]) {
    float s[IQ_NC];
    for (int c = 0; c < IQ_NC; ++c) s[c] = 0.0f;
    const int total = pc.nb * pc.ipb;
    for (int k = lane; k < total; k += 32) acc_call(w, x, wrow, ycol, n, k, s);
    for (int c = 0; c < IQ_NC; ++c) r[c] = c < n ? warp_sum(s[c]) : 0.0f;
}

// One entry (n == 1, a one-token window's groups): the format chosen once, then the lane's calls with nothing between
// them, so their loads go out together; through the per-call switch and the column loop each call waited for the
// last.  CALL(k, acc) adds call k of the row into acc, in the order the loops below add them (the dots round their
// products before the add: iq_dots_impl.glsl), so the bits are the loops'.
#define IQ_ONE(DOT, IPB, STEP, k, acc) acc += DOT(w, x, wrow, ycol[0], (k) / (IPB), (STEP) * ((k) % (IPB)))
// Q5_1's tail is an fma, not a product: inlined, RADV re-associated the add of it into the accumulator (vk_grouped_test
// measured 1216 of 15360 down rows off by up to 72 ulp while every dot alone was exact), so its adds are precise
#define IQ_ONE_P(DOT, IPB, STEP, k, acc) { precise const float t_ = acc + DOT(w, x, wrow, ycol[0], (k) / (IPB), (STEP) * ((k) % (IPB))); acc = t_; }
#define IQ_ONE_FMT(BODY) \
    if (IQ_FMT == 21) { BODY(dot_iq3_s, 8, 2) } \
    else if (IQ_FMT == 20) { BODY(dot_iq4_nl, 2, 2) } \
    else if (IQ_FMT == 23) { BODY(dot_iq4_xs, 8, 4) } \
    else if (IQ_FMT == 18) { BODY(dot_iq3_xxs, 8, 2) } \
    else if (IQ_FMT == 22) { BODY(dot_iq2_s, 8, 2) } \
    else if (IQ_FMT == 12) { BODY(dot_q4_k, 16, 2) } \
    else if (IQ_FMT == 13) { BODY(dot_q5_k, 16, 2) } \
    else if (IQ_FMT == 10) { BODY(dot_q2_k, 8, 1) } \
    else if (IQ_FMT == 11) { BODY(dot_q3_k, 8, 1) } \
    else if (IQ_FMT == 16) { BODY(dot_iq2_xxs, 8, 2) } \
    else if (IQ_FMT == 17) { BODY(dot_iq2_xs, 8, 2) } \
    else if (IQ_FMT == 19) { BODY(dot_iq1_s, 8, 1) } \
    else if (IQ_FMT == 29) { BODY(dot_iq1_m, 8, 1) } \
    else if (IQ_FMT == 14) { BODY(dot_q6_k, 32, 1) } \
    else if (IQ_FMT == 8) { BODY(dot_q8_0, 4, 2) } \
    else if (IQ_FMT == 7) { BODY##P(dot_q5_1, 2, 2) } \
    else { BODY(dot_q2_0, 2, 1) }

// Two entries (n == 2): the same, both columns per call.  IQ3_S decodes the weight part once for the two
// (dot_iq3_s_multi's arithmetic, per column in its order); the other formats make the single call per column.
void dot_iq3_s_two(IQ w, IQ y, uint wrow, uint y0, uint y1, int kbx, int iqs, inout float a0, inout float a1) {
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
        const uint ml = iq_gsh[512u + sb], mh = iq_gsh[768u + sb];   // see dot_iq3_s (iq_dots_impl.glsl)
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
    const uint ya = y0 + uint(kbx) * 288u + uint(io) * 36u, yb = y1 + uint(kbx) * 288u + uint(io) * 36u;
    int sa = 0, sb2 = 0;
    uint ua[8], ub[8];
    iq_ry8(y, ya, ua);
    iq_ry8(y, yb, ub);
    for (int l = 0; l < 8; ++l) {
        sa = dp4a(wv[l], int(ua[l]), sa);
        sb2 = dp4a(wv[l], int(ub[l]), sb2);
    }
    sa *= scl;
    sb2 *= scl;
    precise const float da = dw * unpack_f16(iq_ry(y, ya) & 0xFFFFu);
    precise const float ra = da * float(sa);
    precise const float db = dw * unpack_f16(iq_ry(y, yb) & 0xFFFFu);
    precise const float rb = db * float(sb2);
    a0 += ra;
    a1 += rb;
}
#define IQ_TWO_PLAIN(DOT, IPB, STEP, k, a0, a1) { \
    const int kb_ = (k) / (IPB), is_ = (STEP) * ((k) % (IPB)); \
    a0 += DOT(w, x, wrow, ycol[0], kb_, is_); a1 += DOT(w, x, wrow, ycol[1], kb_, is_); }
#define IQ_TWO_PREC(DOT, IPB, STEP, k, a0, a1) { \
    const int kb_ = (k) / (IPB), is_ = (STEP) * ((k) % (IPB)); \
    { precise const float t0_ = a0 + DOT(w, x, wrow, ycol[0], kb_, is_); a0 = t0_; } \
    { precise const float t1_ = a1 + DOT(w, x, wrow, ycol[1], kb_, is_); a1 = t1_; } }
#define IQ_TWO_IQ3S(DOT, IPB, STEP, k, a0, a1) dot_iq3_s_two(w, x, wrow, ycol[0], ycol[1], (k) / (IPB), (STEP) * ((k) % (IPB)), a0, a1)
#define IQ_TWO_FMT(BODY) \
    if (IQ_FMT == 21) { BODY(IQ_TWO_IQ3S, dot_iq3_s, 8, 2) } \
    else if (IQ_FMT == 20) { BODY(IQ_TWO_PLAIN, dot_iq4_nl, 2, 2) } \
    else if (IQ_FMT == 23) { BODY(IQ_TWO_PLAIN, dot_iq4_xs, 8, 4) } \
    else if (IQ_FMT == 18) { BODY(IQ_TWO_PLAIN, dot_iq3_xxs, 8, 2) } \
    else if (IQ_FMT == 22) { BODY(IQ_TWO_PLAIN, dot_iq2_s, 8, 2) } \
    else if (IQ_FMT == 12) { BODY(IQ_TWO_PLAIN, dot_q4_k, 16, 2) } \
    else if (IQ_FMT == 13) { BODY(IQ_TWO_PLAIN, dot_q5_k, 16, 2) } \
    else if (IQ_FMT == 10) { BODY(IQ_TWO_PLAIN, dot_q2_k, 8, 1) } \
    else if (IQ_FMT == 11) { BODY(IQ_TWO_PLAIN, dot_q3_k, 8, 1) } \
    else if (IQ_FMT == 16) { BODY(IQ_TWO_PLAIN, dot_iq2_xxs, 8, 2) } \
    else if (IQ_FMT == 17) { BODY(IQ_TWO_PLAIN, dot_iq2_xs, 8, 2) } \
    else if (IQ_FMT == 19) { BODY(IQ_TWO_PLAIN, dot_iq1_s, 8, 1) } \
    else if (IQ_FMT == 29) { BODY(IQ_TWO_PLAIN, dot_iq1_m, 8, 1) } \
    else if (IQ_FMT == 8) { BODY(IQ_TWO_PLAIN, dot_q8_0, 4, 2) } \
    else if (IQ_FMT == 7) { BODY(IQ_TWO_PREC, dot_q5_1, 2, 2) } \
    else { BODY(IQ_TWO_PLAIN, dot_q2_0, 2, 1) }

// Three or four entries (n 3..4, IQ_NC 4): every call made for the four columns with nothing between them, a column past n
// reading the last entry (its sums are dropped), the same way IQ_TWO does two; acc_call's per-call format switch and its
// `c < n` tests put a branch between every load.  Each column adds its calls in acc_call's order, so the bits are its.
#define IQ_FOUR_PLAIN(DOT, IPB, STEP, k, A) { \
    const int kb_ = (k) / (IPB), is_ = (STEP) * ((k) % (IPB)); \
    A[0] += DOT(w, x, wrow, ycol[0], kb_, is_); A[1] += DOT(w, x, wrow, ycol[1], kb_, is_); \
    A[2] += DOT(w, x, wrow, ycol[2], kb_, is_); A[3] += DOT(w, x, wrow, ycol[3], kb_, is_); }
#define IQ_FOUR_PREC(DOT, IPB, STEP, k, A) { \
    const int kb_ = (k) / (IPB), is_ = (STEP) * ((k) % (IPB)); \
    for (int c_ = 0; c_ < 4; ++c_) { precise const float t_ = A[c_] + DOT(w, x, wrow, ycol[c_], kb_, is_); A[c_] = t_; } }
#define IQ_FOUR_IQ3S(DOT, IPB, STEP, k, A) dot_iq3_s_multi(w, x, wrow, ycol, 4, (k) / (IPB), (STEP) * ((k) % (IPB)), A)
#define IQ_FOUR_FMT(BODY) \
    if (IQ_FMT == 21) { BODY(IQ_FOUR_IQ3S, dot_iq3_s, 8, 2) } \
    else if (IQ_FMT == 20) { BODY(IQ_FOUR_PLAIN, dot_iq4_nl, 2, 2) } \
    else if (IQ_FMT == 23) { BODY(IQ_FOUR_PLAIN, dot_iq4_xs, 8, 4) } \
    else if (IQ_FMT == 18) { BODY(IQ_FOUR_PLAIN, dot_iq3_xxs, 8, 2) } \
    else if (IQ_FMT == 22) { BODY(IQ_FOUR_PLAIN, dot_iq2_s, 8, 2) } \
    else if (IQ_FMT == 12) { BODY(IQ_FOUR_PLAIN, dot_q4_k, 16, 2) } \
    else if (IQ_FMT == 13) { BODY(IQ_FOUR_PLAIN, dot_q5_k, 16, 2) } \
    else if (IQ_FMT == 10) { BODY(IQ_FOUR_PLAIN, dot_q2_k, 8, 1) } \
    else if (IQ_FMT == 11) { BODY(IQ_FOUR_PLAIN, dot_q3_k, 8, 1) } \
    else if (IQ_FMT == 16) { BODY(IQ_FOUR_PLAIN, dot_iq2_xxs, 8, 2) } \
    else if (IQ_FMT == 17) { BODY(IQ_FOUR_PLAIN, dot_iq2_xs, 8, 2) } \
    else if (IQ_FMT == 19) { BODY(IQ_FOUR_PLAIN, dot_iq1_s, 8, 1) } \
    else if (IQ_FMT == 29) { BODY(IQ_FOUR_PLAIN, dot_iq1_m, 8, 1) } \
    else if (IQ_FMT == 8) { BODY(IQ_FOUR_PLAIN, dot_q8_0, 4, 2) } \
    else if (IQ_FMT == 7) { BODY(IQ_FOUR_PREC, dot_q5_1, 2, 2) } \
    else { BODY(IQ_FOUR_PLAIN, dot_q2_0, 2, 1) }
#define IQ_FOUR_80(T4, DOT, IPB, STEP) \
    T4(DOT, IPB, STEP, t, a); T4(DOT, IPB, STEP, t + 32, a); T4(DOT, IPB, STEP, t + 64, a); \
    T4(DOT, IPB, STEP, t + 16, b); T4(DOT, IPB, STEP, t + 48, b);
#define IQ_FOUR_40(T4, DOT, IPB, STEP) \
    T4(DOT, IPB, STEP, t, a); T4(DOT, IPB, STEP, t + 32, a); T4(DOT, IPB, STEP, t + 16, b); \
    T4(DOT, IPB, STEP, t + 8, c8); T4(DOT, IPB, STEP, t + 24, c24);
#define IQ_FOUR_20(T4, DOT, IPB, STEP) T4(DOT, IPB, STEP, t, a); T4(DOT, IPB, STEP, min(t + 16, 19), b);

// 16 lanes (t = 0..15) for a row of exactly 80 calls
#define IQ_ONE_80(DOT, IPB, STEP) \
    IQ_ONE(DOT, IPB, STEP, t, a); IQ_ONE(DOT, IPB, STEP, t + 32, a); IQ_ONE(DOT, IPB, STEP, t + 64, a); \
    IQ_ONE(DOT, IPB, STEP, t + 16, b); IQ_ONE(DOT, IPB, STEP, t + 48, b);
#define IQ_ONE_80P(DOT, IPB, STEP) \
    IQ_ONE_P(DOT, IPB, STEP, t, a); IQ_ONE_P(DOT, IPB, STEP, t + 32, a); IQ_ONE_P(DOT, IPB, STEP, t + 64, a); \
    IQ_ONE_P(DOT, IPB, STEP, t + 16, b); IQ_ONE_P(DOT, IPB, STEP, t + 48, b);
#define IQ_TWO_80(T2, DOT, IPB, STEP) \
    T2(DOT, IPB, STEP, t, a0, a1); T2(DOT, IPB, STEP, t + 32, a0, a1); T2(DOT, IPB, STEP, t + 64, a0, a1); \
    T2(DOT, IPB, STEP, t + 16, b0, b1); T2(DOT, IPB, STEP, t + 48, b0, b1);
void row_dot_80_sub16(IQ w, IQ x, uint wrow, uint ycol[IQ_NC], int n, int t, out float r[IQ_NC]) {
    if (n == 1) {
        float a = 0.0f, b = 0.0f;
        IQ_ONE_FMT(IQ_ONE_80)
        float v = a + b;
        for (int o = 8; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[0] = v;
        for (int c = 1; c < IQ_NC; ++c) r[c] = 0.0f;
        return;
    }
    if (n == 2) {
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        IQ_TWO_FMT(IQ_TWO_80)
        float v0 = a0 + b0, v1 = a1 + b1;
        for (int o = 8; o > 0; o >>= 1) { v0 += subgroupShuffleXor(v0, uint(o)); v1 += subgroupShuffleXor(v1, uint(o)); }
        r[0] = v0;
        r[1] = v1;
        for (int c = 2; c < IQ_NC; ++c) r[c] = 0.0f;
        return;
    }
#if IQ_NC == 4
    float a[4], b[4];
    for (int c = 0; c < 4; ++c) { a[c] = 0.0f; b[c] = 0.0f; }
    IQ_FOUR_FMT(IQ_FOUR_80)
    for (int c = 0; c < 4; ++c) {
        float v = a[c] + b[c];
        for (int o = 8; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[c] = c < n ? v : 0.0f;
    }
#else
    float s[IQ_NC], s16[IQ_NC];
    for (int c = 0; c < IQ_NC; ++c) { s[c] = 0.0f; s16[c] = 0.0f; }
    for (int k = t; k < 80; k += 32) acc_call(w, x, wrow, ycol, n, k, s);          // lane t's calls
    for (int k = t + 16; k < 64; k += 32) acc_call(w, x, wrow, ycol, n, k, s16);   // lane t + 16's
    for (int c = 0; c < IQ_NC; ++c) {
        if (c >= n) { r[c] = 0.0f; continue; }
        float v = s[c] + s16[c];
        for (int o = 8; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[c] = v;
    }
#endif
}

// 16 lanes (t = 0..15) for a row of exactly 20 calls (Q2_0 down at n_ff 640: HIP's row_dot_20_sub16).  On 32 lanes, lane
// k < 20 adds call k and the rest add nothing; the tree's xor-16 step gives lane t (t < 16) call t plus lane t + 16's,
// which is call t + 16 for t < 4 and 0 otherwise.  Here lane t adds both itself (the second read clamped to call 19 and
// dropped for t >= 4: no branch between the loads), then the tree's steps 8..1: the same bits.
#define IQ_ONE_20(DOT, IPB, STEP) IQ_ONE(DOT, IPB, STEP, t, a); IQ_ONE(DOT, IPB, STEP, min(t + 16, 19), b);
#define IQ_ONE_20P(DOT, IPB, STEP) IQ_ONE_P(DOT, IPB, STEP, t, a); IQ_ONE_P(DOT, IPB, STEP, min(t + 16, 19), b);
#define IQ_TWO_20(T2, DOT, IPB, STEP) T2(DOT, IPB, STEP, t, a0, a1); T2(DOT, IPB, STEP, min(t + 16, 19), b0, b1);
void row_dot_20_sub16(IQ w, IQ x, uint wrow, uint ycol[IQ_NC], int n, int t, out float r[IQ_NC]) {
    const bool hi = t < 4;   // lane t + 16 has a call
    if (n == 1) {
        float a = 0.0f, b = 0.0f;
        IQ_ONE_FMT(IQ_ONE_20)
        float v = a + (hi ? b : 0.0f);
        for (int o = 8; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[0] = v;
        for (int c = 1; c < IQ_NC; ++c) r[c] = 0.0f;
        return;
    }
    if (n == 2) {
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
        IQ_TWO_FMT(IQ_TWO_20)
        float v0 = a0 + (hi ? b0 : 0.0f), v1 = a1 + (hi ? b1 : 0.0f);
        for (int o = 8; o > 0; o >>= 1) { v0 += subgroupShuffleXor(v0, uint(o)); v1 += subgroupShuffleXor(v1, uint(o)); }
        r[0] = v0;
        r[1] = v1;
        for (int c = 2; c < IQ_NC; ++c) r[c] = 0.0f;
        return;
    }
#if IQ_NC == 4
    float a[4], b[4];
    for (int c = 0; c < 4; ++c) { a[c] = 0.0f; b[c] = 0.0f; }
    IQ_FOUR_FMT(IQ_FOUR_20)
    for (int c = 0; c < 4; ++c) {
        float v = a[c] + (hi ? b[c] : 0.0f);
        for (int o = 8; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[c] = c < n ? v : 0.0f;
    }
#else
    float s[IQ_NC], s16[IQ_NC];
    for (int c = 0; c < IQ_NC; ++c) { s[c] = 0.0f; s16[c] = 0.0f; }
    acc_call(w, x, wrow, ycol, n, t, s);                       // lane t's call
    if (hi) acc_call(w, x, wrow, ycol, n, t + 16, s16);        // lane t + 16's
    for (int c = 0; c < IQ_NC; ++c) {
        if (c >= n) { r[c] = 0.0f; continue; }
        float v = s[c] + s16[c];
        for (int o = 8; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[c] = v;
    }
#endif
}

// 8 lanes (t = 0..7) for a row of exactly 40 calls
#define IQ_ONE_40(DOT, IPB, STEP) \
    IQ_ONE(DOT, IPB, STEP, t, a); IQ_ONE(DOT, IPB, STEP, t + 32, a); IQ_ONE(DOT, IPB, STEP, t + 16, b); \
    IQ_ONE(DOT, IPB, STEP, t + 8, c8); IQ_ONE(DOT, IPB, STEP, t + 24, c24);
#define IQ_ONE_40P(DOT, IPB, STEP) \
    IQ_ONE_P(DOT, IPB, STEP, t, a); IQ_ONE_P(DOT, IPB, STEP, t + 32, a); IQ_ONE_P(DOT, IPB, STEP, t + 16, b); \
    IQ_ONE_P(DOT, IPB, STEP, t + 8, c8); IQ_ONE_P(DOT, IPB, STEP, t + 24, c24);
#define IQ_TWO_40(T2, DOT, IPB, STEP) \
    T2(DOT, IPB, STEP, t, a0, a1); T2(DOT, IPB, STEP, t + 32, a0, a1); T2(DOT, IPB, STEP, t + 16, b0, b1); \
    T2(DOT, IPB, STEP, t + 8, c0, c1); T2(DOT, IPB, STEP, t + 24, e0, e1);
void row_dot_40_sub8(IQ w, IQ x, uint wrow, uint ycol[IQ_NC], int n, int t, out float r[IQ_NC]) {
    if (n == 1) {
        float a = 0.0f, b = 0.0f, c8 = 0.0f, c24 = 0.0f;
        IQ_ONE_FMT(IQ_ONE_40)
        float v = a + b;
        v = v + (c8 + c24);
        for (int o = 4; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[0] = v;
        for (int c = 1; c < IQ_NC; ++c) r[c] = 0.0f;
        return;
    }
    if (n == 2) {
        float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f, c0 = 0.0f, c1 = 0.0f, e0 = 0.0f, e1 = 0.0f;
        IQ_TWO_FMT(IQ_TWO_40)
        float v0 = a0 + b0, v1 = a1 + b1;
        v0 = v0 + (c0 + e0);
        v1 = v1 + (c1 + e1);
        for (int o = 4; o > 0; o >>= 1) { v0 += subgroupShuffleXor(v0, uint(o)); v1 += subgroupShuffleXor(v1, uint(o)); }
        r[0] = v0;
        r[1] = v1;
        for (int c = 2; c < IQ_NC; ++c) r[c] = 0.0f;
        return;
    }
#if IQ_NC == 4
    float a[4], b[4], c8[4], c24[4];
    for (int c = 0; c < 4; ++c) { a[c] = 0.0f; b[c] = 0.0f; c8[c] = 0.0f; c24[c] = 0.0f; }
    IQ_FOUR_FMT(IQ_FOUR_40)
    for (int c = 0; c < 4; ++c) {
        float v = a[c] + b[c];                       // the tree's xor-16 step on lane t
        v = v + (c8[c] + c24[c]);                    // its xor-8 step (lane t + 8 after its own xor-16 step)
        for (int o = 4; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[c] = c < n ? v : 0.0f;
    }
    return;
#endif
    float s[IQ_NC], s16[IQ_NC], s8[IQ_NC], s24[IQ_NC];
    for (int c = 0; c < IQ_NC; ++c) { s[c] = 0.0f; s16[c] = 0.0f; s8[c] = 0.0f; s24[c] = 0.0f; }
    acc_call(w, x, wrow, ycol, n, t, s);             // lane t: calls t and t + 32
    acc_call(w, x, wrow, ycol, n, t + 32, s);
    acc_call(w, x, wrow, ycol, n, t + 16, s16);      // lane t + 16: call t + 16
    acc_call(w, x, wrow, ycol, n, t + 8, s8);        // lane t + 8: call t + 8
    acc_call(w, x, wrow, ycol, n, t + 24, s24);      // lane t + 24: call t + 24
    for (int c = 0; c < IQ_NC; ++c) {
        if (c >= n) { r[c] = 0.0f; continue; }
        float v = s[c] + s16[c];                     // the tree's xor-16 step on lane t
        v = v + (s8[c] + s24[c]);                    // its xor-8 step (lane t + 8 after its own xor-16 step)
        for (int o = 4; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o));
        r[c] = v;
    }
}

// ---- Qwen4-35B-A3B's rows (n_embd 2048, n_ff 512): gate/up rows of 64 calls (the i-quants, IQ4_XS, Q2_K, Q3_K) or 128
// (Q4_K, Q5_K), down rows of 16 (the i-quants, IQ4_XS, Q2_K, Q3_K, Q2_0), 32 (Q4_K, Q5_K, IQ4_NL) or 64 (Q6_K, Q8_0) calls.
// IQ_SUB_ROW(NAME, LN, CALLS) defines a row dot on LN lanes (8 or 16) for a row of exactly CALLS calls: lane t (0..LN-1)
// plays the 32-lane warp's lanes v = t + j LN (j < 32 / LN), each adding its calls v, v + 32, ... in that lane's order (a
// lane with no call keeps its 0), then the xor tree's steps 16 .. LN as adds between those sums in the tree's order, and
// the rest (LN / 2 .. 1) as shuffles: every add the 32-lane row_dot_multi makes, so the same bits.  Every call of a lane
// goes out with nothing between them for one entry (the format chosen once, as IQ_ONE_FMT does for the 80-call rows);
// two to four entries take acc_call's per-call form (a full unroll per format for them made the modules 5-6 MB).
#define IQ_SUB_VL(LN) (32 / (LN))
#define IQ_SUB_NI(CALLS) ((CALLS) < 32 ? 1 : (CALLS) / 32)
#define IQ_SUB_ONE(DOT, IPB, STEP) \
    for (int j_ = 0; j_ < IQ_SUB_VL(IQ_SUB_LN); ++j_) \
        if (j_ * IQ_SUB_LN < IQ_SUB_CALLS) \
            for (int i_ = 0; i_ < IQ_SUB_NI(IQ_SUB_CALLS); ++i_) IQ_ONE(DOT, IPB, STEP, t + j_ * IQ_SUB_LN + 32 * i_, s1[j_]);
#define IQ_SUB_ONEP(DOT, IPB, STEP) \
    for (int j_ = 0; j_ < IQ_SUB_VL(IQ_SUB_LN); ++j_) \
        if (j_ * IQ_SUB_LN < IQ_SUB_CALLS) \
            for (int i_ = 0; i_ < IQ_SUB_NI(IQ_SUB_CALLS); ++i_) IQ_ONE_P(DOT, IPB, STEP, t + j_ * IQ_SUB_LN + 32 * i_, s1[j_]);
#define IQ_SUB_ROW(NAME) \
void NAME(IQ w, IQ x, uint wrow, uint ycol[IQ_NC], int n, int t, out float r[IQ_NC]) { \
    if (n == 1) { \
        float s1[IQ_SUB_VL(IQ_SUB_LN)]; \
        for (int j = 0; j < IQ_SUB_VL(IQ_SUB_LN); ++j) s1[j] = 0.0f; \
        IQ_ONE_FMT(IQ_SUB_ONE) \
        for (int o = 16; o >= IQ_SUB_LN; o >>= 1) \
            for (int j = 0; j < o / IQ_SUB_LN; ++j) s1[j] = s1[j] + s1[j + o / IQ_SUB_LN]; \
        float v = s1[0]; \
        for (int o = IQ_SUB_LN / 2; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o)); \
        r[0] = v; \
        for (int c = 1; c < IQ_NC; ++c) r[c] = 0.0f; \
        return; \
    } \
    float s4[IQ_SUB_VL(IQ_SUB_LN)][IQ_NC]; \
    for (int j = 0; j < IQ_SUB_VL(IQ_SUB_LN); ++j) { \
        for (int c = 0; c < IQ_NC; ++c) s4[j][c] = 0.0f; \
        if (j * IQ_SUB_LN < IQ_SUB_CALLS) \
            for (int i = 0; i < IQ_SUB_NI(IQ_SUB_CALLS); ++i) { \
                float a_[IQ_NC]; \
                for (int c = 0; c < IQ_NC; ++c) a_[c] = s4[j][c]; \
                acc_call(w, x, wrow, ycol, n, t + j * IQ_SUB_LN + 32 * i, a_); \
                for (int c = 0; c < IQ_NC; ++c) s4[j][c] = a_[c]; \
            } \
    } \
    for (int c = 0; c < IQ_NC; ++c) { \
        float u[IQ_SUB_VL(IQ_SUB_LN)]; \
        for (int j = 0; j < IQ_SUB_VL(IQ_SUB_LN); ++j) u[j] = s4[j][c]; \
        for (int o = 16; o >= IQ_SUB_LN; o >>= 1) \
            for (int j = 0; j < o / IQ_SUB_LN; ++j) u[j] = u[j] + u[j + o / IQ_SUB_LN]; \
        float v = u[0]; \
        for (int o = IQ_SUB_LN / 2; o > 0; o >>= 1) v += subgroupShuffleXor(v, uint(o)); \
        r[c] = c < n ? v : 0.0f; \
    } \
}
#define IQ_SUB_LN 16
#define IQ_SUB_CALLS 64
IQ_SUB_ROW(row_dot_64_sub16)
#undef IQ_SUB_CALLS
#define IQ_SUB_CALLS 128
IQ_SUB_ROW(row_dot_128_sub16)
#undef IQ_SUB_CALLS
#undef IQ_SUB_LN
#define IQ_SUB_LN 8
#define IQ_SUB_CALLS 16
IQ_SUB_ROW(row_dot_16_sub8)
#undef IQ_SUB_CALLS
#define IQ_SUB_CALLS 32
IQ_SUB_ROW(row_dot_32_sub8)
#undef IQ_SUB_CALLS
#undef IQ_SUB_LN
