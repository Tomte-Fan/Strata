// engine/vulkan/tests/vk_qsa_test.cpp - the QSA decode chain's selection, window, gates and indexer append:
// src/engine/qsa_chain.cpp (shaders/window_ids.comp, qsa_index.comp, qsa_gate.comp) and
// src/engine/native_qsa_indexer.cpp (shaders/indexer_append.comp) against host transcriptions of their CUDA
// kernels.
//
// The comparisons are chosen by the arithmetic:
//   window_ids            integer map, exact (ids and the width written back into the step)
//   qsa_index_step        DOUBLE dots and the 32-lane XOR reduction, compared bitwise; the incomplete-tail
//                         +1e9 and the capacity guard are checked too
//   qsa_gate_apply_f32    double sigmoid/multiply narrowed once, within 1 ulp of the host's libm double
//   native_qsa_gate_apply float sigmoid/multiply, a small ULP bound (expf vs the device's exp)
//   native_qsa_indexer_append  the whole 16-cell sequence: F16-rounded keys, the four-key sum, the RMS norm,
//                         the float64-table rotation (STRATA_ROPE_TABLE=1, so the angles are exact) and the
//                         pooled/spare writes; a few ULP bound because rsqrtf and the device's cos are not the
//                         host's libm, with pos_base = 100 (the case the CUDA test uses)
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <random>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/kernels.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::kernels;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                        \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)
#define CHECK_OK(expr)                                                                          \
    do {                                                                                        \
        ++g_checks;                                                                             \
        const Error e_ = (expr);                                                                \
        if (e_ != kSuccess) {                                                                   \
            std::printf("FAIL %s:%d  %s -> Error %d\n", __FILE__, __LINE__, #expr, int(e_));   \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

namespace {

std::vector<float> payload(size_t n, unsigned seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float unit = float(s >> 8) / float(1u << 24);
        v[i] = (unit * 2.0f - 1.0f) * (1.0f + float(i % 7));
    }
    return v;
}

uint32_t ulp_diff(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    const int32_t ia = (ua & 0x80000000u) ? int32_t(0x80000000u - ua) : int32_t(ua);
    const int32_t ib = (ub & 0x80000000u) ? int32_t(0x80000000u - ub) : int32_t(ub);
    const int64_t d = int64_t(ia) - int64_t(ib);
    return uint32_t(d < 0 ? -d : d);
}

bool within_ulps(const char* what, const std::vector<float>& out, const std::vector<float>& expect,
                 uint32_t allowed) {
    uint32_t worst = 0;
    size_t differing = 0, at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const uint32_t d = ulp_diff(out[i], expect[i]);
        if (d) {
            ++differing;
            if (d > worst) {
                worst = d;
                at = i;
            }
        }
    }
    ++g_checks;
    std::printf("vk_qsa_test: %s: %zu of %zu differ, worst %u ulp", what, differing, out.size(), worst);
    if (worst) std::printf(" (at %zu: device %.9g, reference %.9g)", at, double(out[at]), double(expect[at]));
    std::printf("\n");
    if (worst > allowed) {
        std::printf("FAIL %s: worst %u ulp exceeds the %u ulp bound\n", what, worst, allowed);
        ++g_fail;
        return false;
    }
    return true;
}

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}
bool upload(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kHostToDevice) == kSuccess;
}
bool download(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kDeviceToHost) == kSuccess;
}

// the XOR tree the CUDA kernels' warp_sum/warp_max implement: next[l] = a[l] + a[l ^ o]
void xor_sum_tree(float* a) {
    for (int o = 16; o > 0; o >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = a[l] + a[l ^ o];
        std::memcpy(a, next, sizeof next);
    }
}

// ---- window_ids ----------------------------------------------------------------------------------------

// verify_kernels.cu:1087 / 1108 / 2141, every form (per_query: floor_cell[q], window_ids_floors).
void ref_window(int32_t* steps, int n, int window, int32_t* ids, int64_t stride, const int32_t* floor_cell,
                bool per_query = false) {
    for (int q = 0; q < n; ++q) {
        const int n_kv = steps[q * 4 + 1];
        int start = n_kv > window ? n_kv - window : 0;
        if (floor_cell) {   // window_start.hpp
            const int32_t fl = floor_cell[per_query ? q : 0];
            if (fl > start) start = fl;
            if (start > n_kv - 1) start = n_kv > 0 ? n_kv - 1 : 0;
        }
        const int width = n_kv - start;
        for (int j = 0; j < width; ++j) ids[int64_t(q) * stride + j] = start + j;
        steps[q * 4 + 3] = width;
    }
}

void test_window() {
    const int n = 3;
    const int64_t stride = 4096;
    const int32_t kPoison = int32_t(0xAAAAAAAAu);
    std::vector<int32_t> steps(size_t(n) * 4, 0), ids(size_t(n) * stride, kPoison),
        want(size_t(n) * stride, kPoison);
    steps[0 * 4 + 1] = 5;
    steps[1 * 4 + 1] = 3000;
    steps[2 * 4 + 1] = 0;

    void* ds = dev_alloc(steps.size() * 4);
    void* di = dev_alloc(ids.size() * 4);
    CHECK(ds && di);
    if (ds && di) {
        CHECK(upload(ds, steps.data(), steps.size() * 4));
        CHECK_OK(memset_device(di, 0xAA, ids.size() * 4));
        window_ids(static_cast<int32_t*>(ds), n, 4, static_cast<int32_t*>(di), stride, nullptr);
        CHECK(download(ids.data(), di, ids.size() * 4));

        ref_window(steps.data(), n, 4, want.data(), stride, nullptr);
        // the device's step records are read back too
        std::vector<int32_t> got_steps(size_t(n) * 4, 0);
        CHECK(download(got_steps.data(), ds, got_steps.size() * 4));
        bool ids_same = true, steps_same = true;
        for (int q = 0; q < n; ++q) {
            for (int64_t j = 0; j < stride; ++j) {
                const bool live = j < got_steps[q * 4 + 3];
                if (ids[size_t(q) * stride + size_t(j)] != want[size_t(q) * stride + size_t(j)]) ids_same = false;
                (void) live;   // the full array is compared: untouched entries keep kPoison
            }
            steps_same = steps_same && got_steps[q * 4 + 3] == steps[q * 4 + 3];
        }
        CHECK(ids_same);
        CHECK(steps_same);
        CHECK(steps[3] == 4 && steps[7] == 4 && steps[11] == 0);

        // the floor form: start = max(window start, floor), capped so the width is at least one
        const int32_t floor_cell = 3;
        std::vector<int32_t> fsteps = {0, 5, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0};
        std::vector<int32_t> fids(size_t(n) * stride, kPoison), fwant(size_t(n) * stride, kPoison);
        CHECK(upload(ds, fsteps.data(), fsteps.size() * 4));
        void* df = dev_alloc(4);
        CHECK(df != nullptr);
        if (df) {
            CHECK(upload(df, &floor_cell, 4));
            CHECK_OK(memset_device(di, 0xAA, ids.size() * 4));
            window_ids_floor(static_cast<int32_t*>(ds), n, 10, static_cast<int32_t*>(di), stride,
                             static_cast<const int32_t*>(df), nullptr);
            CHECK(download(fids.data(), di, fids.size() * 4));
            ref_window(fsteps.data(), n, 10, fwant.data(), stride, &floor_cell);
            CHECK(std::memcmp(fids.data(), fwant.data(), fids.size() * 4) == 0);
            CHECK_OK(free_device(df));
        }

        // window_ids_floors (the MTP draft batch): each query its own floor - 0 (the plain window), inside the
        // window, and past the end (capped: one cell); n_kv 5, 3000 and 9 under a window of 10
        const int32_t floors[3] = {0, 2995, 40};
        std::vector<int32_t> psteps = {0, 5, 0, 0, 0, 3000, 0, 0, 0, 9, 0, 0};
        std::vector<int32_t> pids(size_t(n) * stride, kPoison), pwant(size_t(n) * stride, kPoison);
        CHECK(upload(ds, psteps.data(), psteps.size() * 4));
        void* dp = dev_alloc(sizeof floors);
        CHECK(dp != nullptr);
        if (dp) {
            CHECK(upload(dp, floors, sizeof floors));
            CHECK_OK(memset_device(di, 0xAA, ids.size() * 4));
            window_ids_floors(static_cast<int32_t*>(ds), n, 10, static_cast<int32_t*>(di), stride,
                              static_cast<const int32_t*>(dp), nullptr);
            CHECK(download(pids.data(), di, pids.size() * 4));
            std::vector<int32_t> got(psteps.size(), 0);
            CHECK(download(got.data(), ds, got.size() * 4));
            ref_window(psteps.data(), n, 10, pwant.data(), stride, floors, true);
            CHECK(std::memcmp(pids.data(), pwant.data(), pids.size() * 4) == 0);
            CHECK(got[3] == 5 && got[7] == 5 && got[11] == 1);
            CHECK(psteps[3] == 5 && psteps[7] == 5 && psteps[11] == 1);
            CHECK_OK(free_device(dp));
        }
    }
    if (ds) CHECK_OK(free_device(ds));
    if (di) CHECK_OK(free_device(di));
}

// ---- qsa_index_step ------------------------------------------------------------------------------------

// qsa.cu:249, in double: lane-strided products, the XOR tree, Relu per head, the optional bias and the tail.
void ref_index(const std::vector<float>& pooled, int n_bid, int n_kv, const std::vector<float>& q_idx,
               const float* bias, int n_head, int dim, int r, std::vector<float>& scores) {
    for (int b = 0; b <= n_bid; ++b) {
        double s_dot[32] = {};
        for (int h = 0; h < n_head; ++h) {
            double lanes[32] = {};
            for (int lane = 0; lane < 32; ++lane) {
                double acc = 0.0;
                for (int d = lane; d < dim; d += 32)
                    acc = acc + double(pooled[size_t(b) * dim + d]) * double(q_idx[size_t(h) * dim + d]);
                lanes[lane] = acc;
            }
            for (int o = 16; o > 0; o >>= 1) {
                double next[32];
                for (int l = 0; l < 32; ++l) next[l] = lanes[l] + lanes[l ^ o];
                std::memcpy(lanes, next, sizeof lanes);
            }
            s_dot[h] = lanes[0];
        }
        double score = 0.0;
        for (int h = 0; h < n_head; ++h) score += s_dot[h] > 0.0 ? s_dot[h] : 0.0;
        if (bias) score += double(bias[b]);
        int lo = b * r, hi = lo + r;
        if (b == n_bid) hi = n_kv;
        if (hi > n_kv) hi = n_kv;
        float sc = float(score);
        if (b == n_bid && (n_kv % r) != 0) sc += 1e9f;
        for (int j = lo; j < hi; ++j) scores[size_t(j)] = sc;
    }
}

void test_index() {
    const QsaShapes s = qsa_real_shapes();
    const int n_head = int(s.idx_n_head), dim = int(s.idx_dim), r = int(s.idx_block);
    const int max_blocks = 6, n_kv = 17, n_bid = n_kv / r;
    std::vector<float> pooled(size_t(max_blocks) * dim), q_idx(size_t(n_head) * dim);
    pooled = payload(pooled.size(), 11);
    q_idx = payload(q_idx.size(), 12);
    std::vector<float> bias = payload(size_t(max_blocks), 13);
    std::vector<float> got(size_t(n_kv), -123.0f), want(size_t(n_kv), -123.0f);
    ref_index(pooled, n_bid, n_kv, q_idx, bias.data(), n_head, dim, r, want);

    std::vector<int32_t> step(kStepCount, 0);
    qsa_step_fill(step.data(), n_kv - 1, s);
    CHECK(step[kStepNBid] == n_bid);

    void* dp = dev_alloc(pooled.size() * 4);
    void* dq = dev_alloc(q_idx.size() * 4);
    void* db = dev_alloc(bias.size() * 4);
    void* ds = dev_alloc(qsa_step_bytes());
    void* dc = dev_alloc(got.size() * 4);
    CHECK(dp && dq && db && ds && dc);
    if (dp && dq && db && ds && dc) {
        CHECK(upload(dp, pooled.data(), pooled.size() * 4));
        CHECK(upload(dq, q_idx.data(), q_idx.size() * 4));
        CHECK(upload(db, bias.data(), bias.size() * 4));
        CHECK(upload(ds, step.data(), qsa_step_bytes()));
        CHECK_OK(memset_device(dc, 0xAA, got.size() * 4));
        qsa_index_step(static_cast<const float*>(dp), static_cast<const float*>(dq), static_cast<const float*>(db),
                       s, static_cast<const int32_t*>(ds), max_blocks, static_cast<float*>(dc), nullptr);
        CHECK(download(got.data(), dc, got.size() * 4));
        uint32_t worst = 0;
        for (int j = 0; j < n_kv; ++j) worst = std::max(worst, ulp_diff(got[size_t(j)], want[size_t(j)]));
        ++g_checks;
        std::printf("vk_qsa_test: qsa_index_step: worst %u ulp over %d cells\n", worst, n_kv);
        if (worst != 0) { std::printf("FAIL qsa_index_step: expected the same doubles\n"); ++g_fail; }
        CHECK(want[16] >= 1e9f);   // cell 16 is the incomplete tail (17 % 4 = 1)

        // a block past n_bid must leave its cells alone
        CHECK_OK(memset_device(dc, 0xAA, got.size() * 4));
        qsa_step_fill(step.data(), 7, s);   // n_kv = 8, n_bid = 2
        CHECK(upload(ds, step.data(), qsa_step_bytes()));
        qsa_index_step(static_cast<const float*>(dp), static_cast<const float*>(dq), nullptr, s,
                       static_cast<const int32_t*>(ds), max_blocks, static_cast<float*>(dc), nullptr);
        std::vector<float> got2(size_t(n_kv), 0.0f);
        CHECK(download(got2.data(), dc, got2.size() * 4));
        std::vector<float> want2(size_t(n_kv), 0.0f);
        ref_index(pooled, 2, 8, q_idx, nullptr, n_head, dim, r, want2);
        CHECK(std::memcmp(got2.data(), want2.data(), 8 * 4) == 0);
        bool untouched = true;   // cells past n_kv = 8 keep the 0xAA fill
        for (int j = 8; j < n_kv; ++j) {
            uint32_t u = 0;
            std::memcpy(&u, &got2[size_t(j)], 4);
            untouched = untouched && u == 0xAAAAAAAAu;
        }
        CHECK(untouched);
    }
    for (void* p : {dp, dq, db, ds, dc})
        if (p) CHECK_OK(free_device(p));
}

// ---- topk_512_step ------------------------------------------------------------------------------------

uint32_t order_key(float x) {
    const float v = x + 0.0f;
    if (v != v) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// the selection the kernel implements: key descending, then index ascending; emitted ascending
std::vector<int32_t> ref_topk(const std::vector<float>& scores, int width) {
    std::vector<int32_t> idx(scores.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = int32_t(i);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const uint32_t ka = order_key(scores[size_t(a)]), kb = order_key(scores[size_t(b)]);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    idx.resize(size_t(width));
    std::sort(idx.begin(), idx.end());
    return idx;
}

void test_topk() {
    const QsaShapes s = qsa_real_shapes();
    const int n_kv = 100, width = 37;
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);   // the kernel's required capacity
    std::vector<float> scores(static_cast<size_t>(n_kv));
    for (int i = 0; i < n_kv; ++i) scores[size_t(i)] = float((i * 7) % 11) - 5.0f;   // many ties
    scores[3] = -0.0f;
    scores[5] = 0.0f;
    scores[9] = std::nanf("");
    const std::vector<int32_t> want = ref_topk(scores, width);

    void* ds = dev_alloc(scores.size() * 4);
    void* dstep = dev_alloc(qsa_step_bytes());
    void* dids = dev_alloc(size_t(cap) * 4);
    CHECK(ds && dstep && dids);
    if (ds && dstep && dids) {
        int32_t step[kStepCount] = {n_kv - 1, n_kv, n_kv / 4, width};
        CHECK(upload(ds, scores.data(), scores.size() * 4));
        CHECK(upload(dstep, step, qsa_step_bytes()));
        CHECK_OK(memset_device(dids, 0xAA, size_t(cap) * 4));
        topk_512_step(static_cast<const float*>(ds), s, cap, static_cast<const int32_t*>(dstep),
                      static_cast<int32_t*>(dids), nullptr);
        std::vector<int32_t> got(size_t(cap), 0);
        CHECK(download(got.data(), dids, got.size() * 4));
        CHECK(std::memcmp(got.data(), want.data(), want.size() * 4) == 0);
        bool tail = true;
        for (int64_t i = width; i < cap; ++i) tail = tail && uint32_t(got[size_t(i)]) == 0xAAAAAAAAu;
        CHECK(tail);
        std::printf("vk_qsa_test: topk %d of %d (with ties, -0/+0 and a NaN): %s\n", width, n_kv,
                    std::memcmp(got.data(), want.data(), want.size() * 4) == 0 ? "match" : "DIFFER");

        // the identity: width = n_kv, equal scores -> 0..n_kv-1 (stable by index)
        std::vector<float> flat(size_t(n_kv), 1.0f);
        step[kStepWidth] = n_kv;
        CHECK(upload(ds, flat.data(), flat.size() * 4));
        CHECK(upload(dstep, step, qsa_step_bytes()));
        CHECK_OK(memset_device(dids, 0xAA, size_t(cap) * 4));
        topk_512_step(static_cast<const float*>(ds), s, cap, static_cast<const int32_t*>(dstep),
                      static_cast<int32_t*>(dids), nullptr);
        CHECK(download(got.data(), dids, got.size() * 4));
        bool identity = true;
        for (int i = 0; i < n_kv; ++i) identity = identity && got[size_t(i)] == i;
        CHECK(identity);
    }
    for (void* p : {ds, dstep, dids})
        if (p) CHECK_OK(free_device(p));
}

// ---- the gates ------------------------------------------------------------------------------------------

void ref_gate_f32(const std::vector<float>& attn, const std::vector<float>& q_full, int n_head, int head_dim,
                  std::vector<float>& out) {
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t h = i / size_t(head_dim), d = i % size_t(head_dim);
        const double g = double(q_full[h * 2 * size_t(head_dim) + size_t(head_dim) + d]);
        const double sig = 1.0 / (1.0 + std::exp(-g));
        out[i] = float(double(attn[i]) * sig);
    }
}

void ref_gate_native(const std::vector<float>& attn, const std::vector<float>& q_full, int n_head, int head_dim,
                     std::vector<float>& out) {
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t h = i / size_t(head_dim), d = i % size_t(head_dim);
        const float raw = q_full[h * 2 * size_t(head_dim) + size_t(head_dim) + d];
        out[i] = attn[i] * (1.0f / (1.0f + std::exp(-raw)));
    }
}

void test_gates() {
    const QsaShapes s = qsa_real_shapes();
    const int nh = int(s.n_head), hd = int(s.head_dim);
    std::vector<float> attn = payload(size_t(nh) * hd, 21);
    std::vector<float> q_full = payload(size_t(nh) * 2 * hd, 22);
    std::vector<float> got(size_t(nh) * hd, 0.0f), want(size_t(nh) * hd, 0.0f);

    void* da = dev_alloc(attn.size() * 4);
    void* dq = dev_alloc(q_full.size() * 4);
    void* dout = dev_alloc(got.size() * 4);
    CHECK(da && dq && dout);
    if (da && dq && dout) {
        CHECK(upload(da, attn.data(), attn.size() * 4));
        CHECK(upload(dq, q_full.data(), q_full.size() * 4));

        ref_gate_f32(attn, q_full, nh, hd, want);
        qsa_gate_apply_f32(static_cast<const float*>(da), static_cast<const float*>(dq), s,
                           static_cast<float*>(dout), nullptr);
        CHECK_OK(device_synchronize());   // the default stream's result before the native pass reuses dout
        CHECK(download(got.data(), dout, got.size() * 4));
        within_ulps("qsa_gate_apply_f32", got, want, 1);

        ref_gate_native(attn, q_full, nh, hd, want);
        Stream st = nullptr;
        CHECK_OK(stream_create(&st, 0));
        native_qsa_gate_apply(static_cast<const float*>(da), static_cast<const float*>(dq),
                              static_cast<float*>(dout), nh, hd, st);   // CUDA's contract: an explicit stream
        CHECK_OK(stream_synchronize(st));
        CHECK(download(got.data(), dout, got.size() * 4));
        within_ulps("native_qsa_gate_apply", got, want, 8);   // RADV exp vs libm expf: measured 6 ulp
        CHECK_OK(stream_destroy(st));
    }
    for (void* p : {da, dq, dout})
        if (p) CHECK_OK(free_device(p));
}

// ---- native_qsa_indexer_append --------------------------------------------------------------------------

struct IndexerState {
    std::vector<float> tail, dead, pooled;   // (R-1)*D, D, (max_cells/R+1)*D
    int32_t block_pos = -1;
};

// native_qsa_indexer.cu's append body, one step, with the float64 table (the angles are exact).
void ref_indexer_append(IndexerState& st, const std::vector<float>& raw, int pos, int pos_base,
                        const std::vector<float>& gamma, float eps, const std::vector<float>& cos_tab,
                        const std::vector<float>& sin_tab, int tab_max) {
    constexpr int D = 128, R = 4, ROT = 64;
    std::vector<float> incoming(D, 0.0f);
    for (int d = 0; d < D; ++d) incoming[d] = f32_from_f16(f16_from_f32(raw[d]));
    const int slot = pos % R;
    if (slot < R - 1)
        for (int d = 0; d < D; ++d) st.tail[size_t(slot) * D + d] = incoming[d];
    if (pos != 0 && slot != R - 1) return;

    std::vector<float> values(D, 0.0f);
    float mean = 0.0f;
    for (int d = 0; d < D; ++d) {
        float sum = pos == 0 ? incoming[d] : st.tail[size_t(d)];
        for (int j = 1; j < R; ++j)
            sum = sum + ((pos == 0 || j == R - 1) ? incoming[d] : st.tail[size_t(j) * D + d]);
        mean = std::fmaf(0.25f, sum, 0.0f);
        values[d] = mean;   // square sum below
    }
    // the norm's two-stage XOR tree, warp by warp
    float partials[8] = {};
    for (int w = 0; w < 8; ++w) {
        float a[32];
        for (int l = 0; l < 32; ++l) {
            const int d = w * 32 + l;
            const float mean_d = values[d];
            a[l] = d < D ? mean_d * mean_d : 0.0f;
        }
        xor_sum_tree(a);
        partials[w] = a[0];
    }
    float a2[32];
    for (int l = 0; l < 32; ++l) a2[l] = l < 8 ? partials[l] : 0.0f;
    xor_sum_tree(a2);
    const float scale = 1.0f / std::sqrt(a2[0] / float(D) + eps);
    for (int d = 0; d < D; ++d) {
        float mean_d;
        {
            float sum = pos == 0 ? incoming[d] : st.tail[size_t(d)];
            for (int j = 1; j < R; ++j)
                sum = sum + ((pos == 0 || j == R - 1) ? incoming[d] : st.tail[size_t(j) * D + d]);
            mean_d = std::fmaf(0.25f, sum, 0.0f);
        }
        values[d] = scale * mean_d * gamma[d];
    }
    const int b = pos / R;
    const int rope_pos = pos == 0 ? 0 : pos_base + R * b;
    for (int d = 0; d < D; ++d) {
        float y = values[d];
        if (d < ROT) {
            const int pair = d % (ROT / 2);
            const int p = pos == 0 ? 0 : rope_pos;
            float c = 0.0f, s = 0.0f;
            if (p >= 0 && p < tab_max) {
                c = cos_tab[size_t(p) * 32 + size_t(pair)];
                s = sin_tab[size_t(p) * 32 + size_t(pair)];
            }
            const float a = values[pair], z = values[pair + ROT / 2];
            y = d < ROT / 2 ? std::fmaf(a, c, -(z * s)) : std::fmaf(a, s, z * c);
        }
        st.pooled[size_t(b) * D + d] = y;
        if (pos == 0) st.dead[d] = y;
        else {
            st.pooled[size_t(b + 1) * D + d] = st.dead[d];
            if (d == 0) st.block_pos = rope_pos;
        }
    }
}

void test_indexer() {
    constexpr int D = 128, R = 4, ROT = 64;
    const int max_cells = 16, pos_base = 100, tab_max = 128;
    const QsaShapes s = qsa_real_shapes();
    const float eps = 1e-6f;
    RopeScaling scaling{};   // none: freq_base 1e7
    std::vector<float> gamma = payload(D, 31);
    std::vector<float> hcos(size_t(tab_max) * 32), hsin(size_t(tab_max) * 32);
    build_rope_table(ROT, scaling, tab_max, hcos.data(), hsin.data());

    void* dcos = dev_alloc(hcos.size() * 4);
    void* dsin = dev_alloc(hsin.size() * 4);
    CHECK(dcos && dsin);
    if (dcos && dsin) {
        CHECK(upload(dcos, hcos.data(), hcos.size() * 4));
        CHECK(upload(dsin, hsin.data(), hsin.size() * 4));
        rope_table_set(static_cast<const float*>(dcos), static_cast<const float*>(dsin), tab_max, scaling);
        const RopeTab chk = rope_table_for(scaling);
        std::printf("vk_qsa_test: rope table registered: %s (max_pos %d), STRATA_ROPE_TABLE=%s\n",
                    chk.cos != nullptr ? "yes" : "NO", chk.max_pos, std::getenv("STRATA_ROPE_TABLE") ?: "unset");
        CHECK(chk.cos != nullptr && chk.sin != nullptr && chk.max_pos == tab_max);
    }

    IndexerState ref;
    ref.tail.assign(size_t(R - 1) * D, 0.0f);
    ref.dead.assign(D, 0.0f);
    ref.pooled.assign(size_t(max_cells / R + 1) * D, 0.0f);

    Stream st = nullptr;
    CHECK_OK(stream_create(&st, 0));
    void* draw = dev_alloc(D * 4);
    void* dpos = dev_alloc(4);
    void* dgamma = dev_alloc(D * 4);
    void* dtail = dev_alloc(size_t(R - 1) * D * 4);
    void* ddead = dev_alloc(D * 4);
    void* dpooled = dev_alloc(ref.pooled.size() * 4);
    void* dblock = dev_alloc(4);
    CHECK(draw && dpos && dgamma && dtail && ddead && dpooled && dblock);
    if (draw && dpos && dgamma && dtail && ddead && dpooled && dblock) {
        CHECK(upload(dgamma, gamma.data(), gamma.size() * 4));
        CHECK_OK(memset_device(dtail, 0, ref.tail.size() * 4));
        CHECK_OK(memset_device(ddead, 0, ref.dead.size() * 4));
        CHECK_OK(memset_device(dpooled, 0, ref.pooled.size() * 4));
        CHECK_OK(memset_device(dblock, 0xFF, 4));

        for (int pos = 0; pos < max_cells; ++pos) {
            std::vector<float> raw = payload(D, 100u + unsigned(pos));
            CHECK(upload(draw, raw.data(), raw.size() * 4));
            CHECK(upload(dpos, &pos, 4));
            const QsaIndexerBuffers b{static_cast<float*>(dtail), static_cast<float*>(ddead),
                                      static_cast<float*>(dpooled), static_cast<int32_t*>(dblock)};
            native_qsa_indexer_append(static_cast<const float*>(draw), static_cast<const int32_t*>(dpos), pos_base,
                                      static_cast<const float*>(dgamma), eps, b, s, max_cells, scaling, st);
            CHECK_OK(stream_synchronize(st));   // the next raw/pos upload must not overtake this kernel
            ref_indexer_append(ref, raw, pos, pos_base, gamma, eps, hcos, hsin, tab_max);
        }

        CHECK_OK(stream_synchronize(st));
        std::vector<float> got_tail(ref.tail.size()), got_dead(ref.dead.size()), got_pooled(ref.pooled.size());
        int32_t got_block = 0;
        CHECK(download(got_tail.data(), dtail, got_tail.size() * 4));
        CHECK(download(got_dead.data(), ddead, got_dead.size() * 4));
        CHECK(download(got_pooled.data(), dpooled, got_pooled.size() * 4));
        CHECK(download(&got_block, dblock, 4));
        // The pool keys are rotated: a*c - z*s cancels when the angle is near a quadrant boundary, so the
        // RELATIVE error (and its ULP count) is meaningless there.  The rotation's operands are O(1) and this
        // compares the absolute error, exactly as the rotation test (vk_rope_test) does; the dead key (angle 0) is exact.
        double worst_abs = 0.0;
        size_t worst_at = 0;
        for (size_t i = 0; i < got_pooled.size(); ++i) {
            const double e = std::fabs(double(got_pooled[i]) - double(ref.pooled[i]));
            if (e > worst_abs) { worst_abs = e; worst_at = i; }
        }
        ++g_checks;
        std::printf("vk_qsa_test: indexer pooled keys: worst |err| %.3g (at %zu: device %.9g, reference %.9g)\n",
                    worst_abs, worst_at, double(got_pooled[worst_at]), double(ref.pooled[worst_at]));
        if (worst_abs > 1e-6) {
            std::printf("FAIL indexer pooled keys: worst |err| %.3g exceeds 1e-6\n", worst_abs);
            ++g_fail;
        }
        within_ulps("indexer spare/dead", got_dead, ref.dead, 4);
        uint32_t tail_ulps = 0;
        for (size_t i = 0; i < got_tail.size(); ++i) tail_ulps = std::max(tail_ulps, ulp_diff(got_tail[i], ref.tail[i]));
        ++g_checks;
        std::printf("vk_qsa_test: indexer raw tail: worst %u ulp\n", tail_ulps);
        CHECK(tail_ulps <= 4);
        CHECK(got_block == ref.block_pos);
        CHECK(ref.block_pos == pos_base + R * (max_cells / R - 1));

        // a position at the capacity and one negative: nothing may change
        std::vector<float> before = got_pooled;
        int32_t bad = max_cells;
        CHECK(upload(dpos, &bad, 4));
        const QsaIndexerBuffers b{static_cast<float*>(dtail), static_cast<float*>(ddead),
                                  static_cast<float*>(dpooled), static_cast<int32_t*>(dblock)};
        native_qsa_indexer_append(static_cast<const float*>(draw), static_cast<const int32_t*>(dpos), pos_base,
                                  static_cast<const float*>(dgamma), eps, b, s, max_cells, scaling, st);
        bad = -1;
        CHECK(upload(dpos, &bad, 4));
        native_qsa_indexer_append(static_cast<const float*>(draw), static_cast<const int32_t*>(dpos), pos_base,
                                  static_cast<const float*>(dgamma), eps, b, s, max_cells, scaling, st);
        CHECK(download(got_pooled.data(), dpooled, got_pooled.size() * 4));
        CHECK(std::memcmp(got_pooled.data(), before.data(), before.size() * 4) == 0);
        CHECK_OK(stream_destroy(st));
    }
    for (void* p : {draw, dpos, dgamma, dtail, ddead, dpooled, dblock})
        if (p) CHECK_OK(free_device(p));
    if (dcos) CHECK_OK(free_device(dcos));
    if (dsin) CHECK_OK(free_device(dsin));
}


// ---- native_qsa_indexer_append_batch -----------------------------------------------------------------------
//
// The batch form's contract, in the CUDA's own words: "the chunk's appends in three launches instead of one per
// token (the same end state)".  The gate is exactly that: run the 16 cells through the per-token appends, run the
// same cells through the batch form in two chunks (7 + 9, so both a chunk that opens the sequence and one that
// does not), and require the whole state - tail, dead, every pooled key and block_pos - BITWISE equal.
void test_indexer_batch() {
    constexpr int D = 128, R = 4, ROT = 64;
    const int max_cells = 16, pos_base = 100, tab_max = 128;
    const QsaShapes s = qsa_real_shapes();
    const float eps = 1e-6f;
    RopeScaling scaling{};
    std::vector<float> gamma = payload(D, 31);
    std::vector<float> hcos(size_t(tab_max) * 32), hsin(size_t(tab_max) * 32);
    build_rope_table(ROT, scaling, tab_max, hcos.data(), hsin.data());

    std::vector<std::vector<float>> raws;
    for (int c = 0; c < max_cells; ++c) raws.push_back(payload(D, 100u + unsigned(c)));

    void* dcos = dev_alloc(hcos.size() * 4);
    void* dsin = dev_alloc(hsin.size() * 4);
    if (dcos && dsin) {
        CHECK(upload(dcos, hcos.data(), hcos.size() * 4));
        CHECK(upload(dsin, hsin.data(), hsin.size() * 4));
        rope_table_set(static_cast<const float*>(dcos), static_cast<const float*>(dsin), tab_max, scaling);
    }
    const size_t pooled_n = size_t(max_cells / R + 1) * D;

    Stream st = nullptr;
    CHECK_OK(stream_create(&st, 0));
    const size_t raw_bytes = size_t(max_cells) * D * 4;
    void* draw = dev_alloc(raw_bytes);
    void* dpos = dev_alloc(4);
    void* dgamma = dev_alloc(D * 4);
    void* dtail_a = dev_alloc(size_t(R - 1) * D * 4);
    void* ddead_a = dev_alloc(D * 4);
    void* dpooled_a = dev_alloc(pooled_n * 4);
    void* dblock_a = dev_alloc(4);
    void* dtail_b = dev_alloc(size_t(R - 1) * D * 4);
    void* ddead_b = dev_alloc(D * 4);
    void* dpooled_b = dev_alloc(pooled_n * 4);
    void* dblock_b = dev_alloc(4);
    CHECK(draw && dpos && dgamma && dtail_a && ddead_a && dpooled_a && dblock_a && dtail_b && ddead_b &&
          dpooled_b && dblock_b);
    if (draw && dpos && dgamma && dtail_a && ddead_a && dpooled_a && dblock_a && dtail_b && ddead_b && dpooled_b &&
        dblock_b) {
        // all 16 rows in one buffer: the batch form takes the chunk's base, the per-token form a row's address
        std::vector<float> all(raws[0]);
        for (int c = 1; c < max_cells; ++c) all.insert(all.end(), raws[size_t(c)].begin(), raws[size_t(c)].end());
        CHECK(upload(draw, all.data(), all.size() * 4));
        CHECK(upload(dgamma, gamma.data(), gamma.size() * 4));
        CHECK_OK(memset_device(dtail_a, 0, size_t(R - 1) * D * 4));
        CHECK_OK(memset_device(dtail_b, 0, size_t(R - 1) * D * 4));
        CHECK_OK(memset_device(ddead_a, 0, D * 4));
        CHECK_OK(memset_device(ddead_b, 0, D * 4));
        CHECK_OK(memset_device(dpooled_a, 0, pooled_n * 4));
        CHECK_OK(memset_device(dpooled_b, 0, pooled_n * 4));
        CHECK_OK(memset_device(dblock_a, 0xFF, 4));
        CHECK_OK(memset_device(dblock_b, 0xFF, 4));

        // A: the per-token appends
        const QsaIndexerBuffers ba{static_cast<float*>(dtail_a), static_cast<float*>(ddead_a),
                                   static_cast<float*>(dpooled_a), static_cast<int32_t*>(dblock_a)};
        for (int pos = 0; pos < max_cells; ++pos) {
            CHECK(upload(dpos, &pos, 4));
            native_qsa_indexer_append(static_cast<const float*>(draw) + size_t(pos) * D,
                                      static_cast<const int32_t*>(dpos), pos_base,
                                      static_cast<const float*>(dgamma), eps, ba, s, max_cells, scaling, st);
            CHECK_OK(stream_synchronize(st));
        }

        // B: the batch form, two chunks (7 cells from 0, then 9 from 7)
        const QsaIndexerBuffers bb{static_cast<float*>(dtail_b), static_cast<float*>(ddead_b),
                                   static_cast<float*>(dpooled_b), static_cast<int32_t*>(dblock_b)};
        native_qsa_indexer_append_batch(static_cast<const float*>(draw), 7, 0, pos_base,
                                        static_cast<const float*>(dgamma), eps, bb, s, max_cells, scaling, st);
        native_qsa_indexer_append_batch(static_cast<const float*>(draw) + size_t(7) * D, 9, 7, pos_base,
                                        static_cast<const float*>(dgamma), eps, bb, s, max_cells, scaling, st);
        CHECK_OK(stream_synchronize(st));

        std::vector<float> ta(size_t(R - 1) * D), tb(size_t(R - 1) * D), da(D), db(D), pa(pooled_n), pb(pooled_n);
        int32_t bka = 0, bkb = 0;
        CHECK(download(ta.data(), dtail_a, ta.size() * 4));
        CHECK(download(tb.data(), dtail_b, tb.size() * 4));
        CHECK(download(da.data(), ddead_a, da.size() * 4));
        CHECK(download(db.data(), ddead_b, db.size() * 4));
        CHECK(download(pa.data(), dpooled_a, pa.size() * 4));
        CHECK(download(pb.data(), dpooled_b, pb.size() * 4));
        CHECK(download(&bka, dblock_a, 4));
        CHECK(download(&bkb, dblock_b, 4));

        const bool tail_ok = std::memcmp(ta.data(), tb.data(), ta.size() * 4) == 0;
        const bool dead_ok = std::memcmp(da.data(), db.data(), da.size() * 4) == 0;
        const bool pooled_ok = std::memcmp(pa.data(), pb.data(), pa.size() * 4) == 0;
        size_t first = 0;
        bool first_found = false;
        for (size_t i = 0; i < pa.size() && !first_found; ++i)
            if (pa[i] != pb[i]) { first = i; first_found = true; }
        ++g_checks;
        std::printf("vk_qsa_test: indexer batch (16 cells, chunks 7+9): tail %s, dead %s, pooled %s, block_pos %d/%d\n",
                    tail_ok ? "bitwise" : "*** DIFFERS ***", dead_ok ? "bitwise" : "*** DIFFERS ***",
                    pooled_ok ? "bitwise" : "*** DIFFERS ***", bka, bkb);
        if (!tail_ok) std::printf("   first tail difference at %zu\n", size_t(0));
        if (!pooled_ok)
            std::printf("   first pooled difference at %zu (block %zu, d %zu): per-token %.9g, batch %.9g\n", first,
                        first / size_t(D), first % size_t(D), double(pa[first]), double(pb[first]));
        if (!tail_ok || !dead_ok || !pooled_ok || bka != bkb) ++g_fail;
    }
    CHECK_OK(stream_destroy(st));
    for (void* p : {draw, dpos, dgamma, dtail_a, ddead_a, dpooled_a, dblock_a, dtail_b, ddead_b, dpooled_b, dblock_b})
        if (p) CHECK_OK(free_device(p));
    if (dcos) CHECK_OK(free_device(dcos));
    if (dsin) CHECK_OK(free_device(dsin));
}

// ---- native_qsa_indexer_append_groups (--parallel) ---------------------------------------------------------
//
// Three slots with 5, 1 and 3 rows of one shared input, compared bitwise with native_qsa_indexer_append per row.
// Slot 2 brings its own positions (pos_ptr) and a tail to put back first (tail_src), as the batch commit does.
void test_indexer_groups() {
    constexpr int D = 128, kSlots = 3, T = 9, max_cells = 16, stride = 3;
    const int ntok[kSlots] = {5, 1, 3}, pos0[kSlots] = {0, 0, 2};
    const QsaShapes s = qsa_real_shapes();
    const size_t bytes[4] = {3 * D * 4, D * 4, size_t(max_cells / 4 + 1) * D * 4, 4};
    std::vector<float> raw;
    for (int t = 0; t < T; ++t) {
        const std::vector<float> row = payload(D, 240u + unsigned(t));
        raw.insert(raw.end(), row.begin(), row.end());
    }
    const std::vector<float> gamma = payload(D, 41), snap = payload(3 * D, 250);
    std::vector<int32_t> pos(size_t(T) * stride, -12345);
    for (int i = 0, row = 0; i < kSlots; ++i)
        for (int j = 0; j < ntok[i]; ++j, ++row) pos[size_t(row) * stride] = pos0[i] + j;
    const int32_t own[3] = {2, 3, 4};
    void* draw = dev_alloc(raw.size() * 4);
    void* dgamma = dev_alloc(D * 4);
    void* dsnap = dev_alloc(snap.size() * 4);
    void* dpos = dev_alloc(pos.size() * 4);
    void* down = dev_alloc(sizeof own);
    CHECK(draw && dgamma && dsnap && dpos && down);
    if (!(draw && dgamma && dsnap && dpos && down)) return;
    CHECK(upload(draw, raw.data(), raw.size() * 4));
    CHECK(upload(dgamma, gamma.data(), gamma.size() * 4));
    CHECK(upload(dsnap, snap.data(), snap.size() * 4));
    CHECK(upload(dpos, pos.data(), pos.size() * 4));
    CHECK(upload(down, own, sizeof own));
    rope_table_set(nullptr, nullptr, 0, RopeScaling{});   // the sections above freed the table they had set
    void* buf[2][kSlots][4] = {};   // [per row, groups][slot][tail, dead, pooled, block_pos]
    for (auto& set : buf)
        for (int i = 0; i < kSlots; ++i)
            for (int a = 0; a < 4; ++a) {
                set[i][a] = dev_alloc(bytes[a]);
                CHECK(set[i][a] != nullptr);
                if (!set[i][a]) return;
                CHECK_OK(memset_device(set[i][a], a == 3 ? 0xFF : 0, bytes[a]));
            }
    CHECK_OK(memcpy_sync(buf[0][2][0], dsnap, bytes[0], kDeviceToDevice));
    Stream st = nullptr;
    CHECK_OK(stream_create(&st, 0));
    QsaIndexerAppendGroups groups{};
    for (int i = 0, row = 0; i < kSlots; ++i) {
        auto bufs = [&](int k) {
            return QsaIndexerBuffers{static_cast<float*>(buf[k][i][0]), static_cast<float*>(buf[k][i][1]),
                                     static_cast<float*>(buf[k][i][2]), static_cast<int32_t*>(buf[k][i][3])};
        };
        auto& g = groups.group[groups.ng++];
        g.buffers = bufs(1);
        g.max_cells = max_cells;
        g.first = row;
        g.ntok = ntok[i];
        if (i == 2) {
            g.pos_ptr = static_cast<const int32_t*>(down);
            g.tail_src = static_cast<const float*>(dsnap);
        }
        for (int j = 0; j < ntok[i]; ++j, ++row)
            native_qsa_indexer_append(static_cast<const float*>(draw) + size_t(row) * D,
                                      static_cast<const int32_t*>(dpos) + size_t(row) * stride, 0,
                                      static_cast<const float*>(dgamma), 1e-6f, bufs(0), s, max_cells, RopeScaling{}, st);
    }
    native_qsa_indexer_append_groups(static_cast<const float*>(draw), static_cast<const int32_t*>(dpos), stride,
                                     static_cast<const float*>(dgamma), 1e-6f, groups, s, RopeScaling{}, st);
    CHECK_OK(stream_synchronize(st));
    bool same = true;
    for (int i = 0; i < kSlots; ++i)
        for (int a = 0; a < 4; ++a) {
            std::vector<uint8_t> x(bytes[a]), y(bytes[a]);
            CHECK(download(x.data(), buf[0][i][a], bytes[a]));
            CHECK(download(y.data(), buf[1][i][a], bytes[a]));
            same = same && std::memcmp(x.data(), y.data(), bytes[a]) == 0;
        }
    ++g_checks;
    if (!same) ++g_fail;
    std::printf("vk_qsa_test: indexer groups, 3 slots of 5 / 1 / 3 rows vs per-row: %s\n", same ? "bitwise" : "*** DIFFERS ***");
    CHECK_OK(stream_destroy(st));
    for (auto& set : buf)
        for (auto& slot : set)
            for (void* p : slot) CHECK_OK(free_device(p));
    for (void* p : {draw, dgamma, dsnap, dpos, down}) CHECK_OK(free_device(p));
}

// ---- native_qsa_indexer_append_steps -----------------------------------------------------------------------
//
// The window's multi-cell form, `append_body` in ONE launch: cells are sequential (the tail carries from cell to
// cell) and each reads pos_dev[i * pos_stride].  The gate is the same end-state rule the batch section uses, with
// three shapes that each fail differently:
//   * one launch of 16 cells with a PADDED position stride (3), against 16 per-token appends;
//   * the same 16 cells in two chunks (7 + 9), the second starting from the first's carried tail;
//   * a sequence with a -1 position in the middle, which both forms must skip (the capacity guard).
void test_indexer_steps() {
    constexpr int D = 128, R = 4, ROT = 64;
    const int max_cells = 16, pos_base = 100, tab_max = 128;
    const QsaShapes s = qsa_real_shapes();
    const float eps = 1e-6f;
    RopeScaling scaling{};
    std::vector<float> gamma = payload(D, 41);
    std::vector<float> hcos(size_t(tab_max) * 32), hsin(size_t(tab_max) * 32);
    build_rope_table(ROT, scaling, tab_max, hcos.data(), hsin.data());
    void* dcos = dev_alloc(hcos.size() * 4);
    void* dsin = dev_alloc(hsin.size() * 4);
    if (dcos && dsin) {
        CHECK(upload(dcos, hcos.data(), hcos.size() * 4));
        CHECK(upload(dsin, hsin.data(), hsin.size() * 4));
        rope_table_set(static_cast<const float*>(dcos), static_cast<const float*>(dsin), tab_max, scaling);
    }

    std::vector<float> all;
    for (int c = 0; c < max_cells; ++c) {
        const std::vector<float> row = payload(D, 140u + unsigned(c));
        all.insert(all.end(), row.begin(), row.end());
    }
    const size_t pooled_n = size_t(max_cells / R + 1) * D;
    Stream st = nullptr;
    CHECK_OK(stream_create(&st, 0));
    void* draw = dev_alloc(all.size() * 4);
    void* dgamma = dev_alloc(D * 4);
    CHECK(draw && dgamma);
    if (!(draw && dgamma)) return;
    CHECK(upload(draw, all.data(), all.size() * 4));
    CHECK(upload(dgamma, gamma.data(), gamma.size() * 4));

    struct State {
        std::vector<float> tail, dead, pooled;
        int32_t block_pos = 0;
    };
    const int stride = 3;   // padded on purpose: a kernel that read positions contiguously reads the wrong ones
    auto run = [&](bool per_token, bool gap, bool chunked) {
        State r;
        r.tail.assign(size_t(R - 1) * D, 0.0f);
        r.dead.assign(D, 0.0f);
        r.pooled.assign(pooled_n, 0.0f);
        std::vector<int32_t> pos_host(size_t(max_cells) * size_t(stride), -12345);
        for (int i = 0; i < max_cells; ++i) pos_host[size_t(i) * size_t(stride)] = (gap && i == 5) ? -1 : i;
        void* dtail = dev_alloc(size_t(R - 1) * D * 4);
        void* ddead = dev_alloc(D * 4);
        void* dpooled = dev_alloc(pooled_n * 4);
        void* dblock = dev_alloc(4);
        void* dpos = dev_alloc(pos_host.size() * 4);
        if (!(dtail && ddead && dpooled && dblock && dpos)) {
            for (void* p : {dtail, ddead, dpooled, dblock, dpos}) if (p) (void) free_device(p);
            return r;
        }
        CHECK_OK(memset_device(dtail, 0, size_t(R - 1) * D * 4));
        CHECK_OK(memset_device(ddead, 0, D * 4));
        CHECK_OK(memset_device(dpooled, 0, pooled_n * 4));
        CHECK_OK(memset_device(dblock, 0xFF, 4));
        CHECK(upload(dpos, pos_host.data(), pos_host.size() * 4));
        const QsaIndexerBuffers bufs{static_cast<float*>(dtail), static_cast<float*>(ddead),
                                     static_cast<float*>(dpooled), static_cast<int32_t*>(dblock)};
        if (per_token) {
            for (int i = 0; i < max_cells; ++i) {
                void* pone = dev_alloc(4);
                CHECK_OK(memcpy_sync(pone, &pos_host[size_t(i) * size_t(stride)], 4, kHostToDevice));
                native_qsa_indexer_append(static_cast<const float*>(draw) + size_t(i) * D,
                                          static_cast<const int32_t*>(pone), pos_base,
                                          static_cast<const float*>(dgamma), eps, bufs, s, max_cells, scaling, st);
                CHECK_OK(stream_synchronize(st));
                (void) free_device(pone);
            }
        } else if (!chunked) {
            native_qsa_indexer_append_steps(static_cast<const float*>(draw), static_cast<const int32_t*>(dpos),
                                            stride, max_cells, pos_base, static_cast<const float*>(dgamma), eps, bufs,
                                            s, max_cells, scaling, st);
        } else {
            native_qsa_indexer_append_steps(static_cast<const float*>(draw), static_cast<const int32_t*>(dpos),
                                            stride, 7, pos_base, static_cast<const float*>(dgamma), eps, bufs, s,
                                            max_cells, scaling, st);
            native_qsa_indexer_append_steps(static_cast<const float*>(draw) + size_t(7) * D,
                                            static_cast<const int32_t*>(dpos) + size_t(7) * size_t(stride), stride, 9,
                                            pos_base, static_cast<const float*>(dgamma), eps, bufs, s, max_cells,
                                            scaling, st);
        }
        CHECK_OK(stream_synchronize(st));
        CHECK(download(r.tail.data(), dtail, r.tail.size() * 4));
        CHECK(download(r.dead.data(), ddead, r.dead.size() * 4));
        CHECK(download(r.pooled.data(), dpooled, r.pooled.size() * 4));
        CHECK(download(&r.block_pos, dblock, 4));
        for (void* p : {dtail, ddead, dpooled, dblock, dpos}) if (p) CHECK_OK(free_device(p));
        return r;
    };
    auto compare = [&](const char* label, const State& a, const State& b) {
        const bool tail_ok = std::memcmp(a.tail.data(), b.tail.data(), a.tail.size() * 4) == 0;
        const bool dead_ok = std::memcmp(a.dead.data(), b.dead.data(), a.dead.size() * 4) == 0;
        const bool pooled_ok = std::memcmp(a.pooled.data(), b.pooled.data(), a.pooled.size() * 4) == 0;
        size_t first = 0;
        bool found = false;
        for (size_t i = 0; i < a.pooled.size() && !found; ++i)
            if (a.pooled[i] != b.pooled[i]) { first = i; found = true; }
        ++g_checks;
        std::printf("vk_qsa_test: indexer steps %s: tail %s, dead %s, pooled %s, block_pos %d/%d\n", label,
                    tail_ok ? "bitwise" : "*** DIFFERS ***", dead_ok ? "bitwise" : "*** DIFFERS ***",
                    pooled_ok ? "bitwise" : "*** DIFFERS ***", a.block_pos, b.block_pos);
        if (!pooled_ok)
            std::printf("   first pooled difference at %zu (block %zu, d %zu): per-token %.9g, steps %.9g\n", first,
                        first / size_t(D), first % size_t(D), double(a.pooled[first]), double(b.pooled[first]));
        if (!tail_ok || !dead_ok || !pooled_ok || a.block_pos != b.block_pos) ++g_fail;
    };

    const State per = run(true, false, false);
    const State one = run(false, false, false);
    const State two = run(false, false, true);
    compare("16 cells, padded stride 3 vs per-token", per, one);
    compare("16 cells, chunks 7+9 vs per-token", per, two);
    const State per_gap = run(true, true, false);
    const State one_gap = run(false, true, false);
    compare("a -1 position in the middle vs per-token", per_gap, one_gap);

    // ---- the layers form: two QSA layers in one call, layer 0 restoring its tail from the commit's snapshot and
    //      layer 1 running without one - compared with the per-layer sequences (restore + steps), bitwise.
    {
        const int L = 2, n_steps = 4, stride_l = 3;
        struct LSet {
            void* tail = nullptr;
            void* dead = nullptr;
            void* pooled = nullptr;
            void* block = nullptr;
            void* gamma = nullptr;
            void* snap = nullptr;
        };
        LSet a[L], b[L];
        auto alloc_set = [&](LSet& x) {
            x.tail = dev_alloc(size_t(R - 1) * D * 4);
            x.dead = dev_alloc(D * 4);
            x.pooled = dev_alloc(pooled_n * 4);
            x.block = dev_alloc(4);
            x.gamma = dev_alloc(D * 4);
            x.snap = dev_alloc(size_t(R - 1) * D * 4);
        };
        bool alloc_ok = true;
        for (int l = 0; l < L; ++l) {
            alloc_set(a[l]);
            alloc_set(b[l]);
            alloc_ok = alloc_ok && a[l].tail && a[l].dead && a[l].pooled && a[l].block && a[l].gamma && a[l].snap &&
                       b[l].tail && b[l].dead && b[l].pooled && b[l].block && b[l].gamma && b[l].snap;
        }
        CHECK(alloc_ok);
        void* dpos4 = dev_alloc(size_t(n_steps) * size_t(stride_l) * 4);
        std::vector<int32_t> pos4(size_t(n_steps) * size_t(stride_l), -9);
        for (int i = 0; i < n_steps; ++i) pos4[size_t(i) * size_t(stride_l)] = i;
        CHECK(upload(dpos4, pos4.data(), pos4.size() * 4));
        QsaIndexerLayers layers;
        for (int l = 0; l < L; ++l) {
            const std::vector<float> g = payload(D, 200u + unsigned(l));
            const std::vector<float> snap = payload(size_t(R - 1) * D, 210u + unsigned(l));
            for (LSet* x : {&a[l], &b[l]}) {
                CHECK(upload(x->gamma, g.data(), g.size() * 4));
                CHECK(upload(x->snap, snap.data(), snap.size() * 4));
                CHECK_OK(memset_device(x->tail, 0xCD, size_t(R - 1) * D * 4));
                CHECK_OK(memset_device(x->dead, 0xCD, D * 4));
                CHECK_OK(memset_device(x->pooled, 0xCD, pooled_n * 4));
                CHECK_OK(memset_device(x->block, 0xFF, 4));
            }
            layers.gamma[l] = static_cast<const float*>(a[l].gamma);
            layers.tail_src[l] = l == 0 ? static_cast<const float*>(a[0].snap) : nullptr;
            layers.tail[l] = static_cast<float*>(a[l].tail);
            layers.dead[l] = static_cast<float*>(a[l].dead);
            layers.pooled[l] = static_cast<float*>(a[l].pooled);
            layers.block_pos[l] = static_cast<int32_t*>(a[l].block);
        }
        native_qsa_indexer_append_steps_layers(static_cast<const float*>(draw), D,
                                               static_cast<const int32_t*>(dpos4), stride_l, n_steps, pos_base, eps,
                                               layers, L, s, max_cells, scaling, st);
        for (int l = 0; l < L; ++l) {
            if (l == 0)   // the reference restores the same snapshot first (the old copy_from_mapped path)
                CHECK_OK(memcpy_sync(b[0].tail, b[0].snap, size_t(R - 1) * D * 4, kDeviceToDevice));
            const QsaIndexerBuffers bufs{static_cast<float*>(b[l].tail), static_cast<float*>(b[l].dead),
                                         static_cast<float*>(b[l].pooled), static_cast<int32_t*>(b[l].block)};
            native_qsa_indexer_append_steps(static_cast<const float*>(draw) + size_t(l) * D,
                                            static_cast<const int32_t*>(dpos4), stride_l, n_steps, pos_base,
                                            static_cast<const float*>(b[l].gamma), eps, bufs, s, max_cells, scaling,
                                            st);
        }
        CHECK_OK(stream_synchronize(st));
        bool all_ok = true;
        for (int l = 0; l < L; ++l) {
            std::vector<float> ta(size_t(R - 1) * D), tb(size_t(R - 1) * D), da(D), db(D), pa(pooled_n), pb(pooled_n);
            int32_t ka = 0, kb = 0;
            CHECK(download(ta.data(), a[l].tail, ta.size() * 4));
            CHECK(download(tb.data(), b[l].tail, tb.size() * 4));
            CHECK(download(da.data(), a[l].dead, da.size() * 4));
            CHECK(download(db.data(), b[l].dead, db.size() * 4));
            CHECK(download(pa.data(), a[l].pooled, pa.size() * 4));
            CHECK(download(pb.data(), b[l].pooled, pb.size() * 4));
            CHECK(download(&ka, a[l].block, 4));
            CHECK(download(&kb, b[l].block, 4));
            const bool ok = std::memcmp(ta.data(), tb.data(), ta.size() * 4) == 0 &&
                            std::memcmp(da.data(), db.data(), da.size() * 4) == 0 &&
                            std::memcmp(pa.data(), pb.data(), pa.size() * 4) == 0 && ka == kb;
            all_ok = all_ok && ok;
            ++g_checks;
            std::printf("vk_qsa_test: indexer steps layers (layer %d, %s): tail/dead/pooled/block_pos %s the "
                        "per-layer calls\n",
                        l, l == 0 ? "snapshot restored" : "no snapshot", ok ? "bitwise" : "*** DIFFER FROM ***");
            if (!ok) ++g_fail;
        }
        for (int l = 0; l < L; ++l)
            for (void* p : {a[l].tail, a[l].dead, a[l].pooled, a[l].block, a[l].gamma, a[l].snap, b[l].tail,
                            b[l].dead, b[l].pooled, b[l].block, b[l].gamma, b[l].snap})
                if (p) CHECK_OK(free_device(p));
        if (dpos4) CHECK_OK(free_device(dpos4));
    }

    CHECK_OK(stream_destroy(st));
    for (void* p : {draw, dgamma}) if (p) CHECK_OK(free_device(p));
    if (dcos) CHECK_OK(free_device(dcos));
    if (dsin) CHECK_OK(free_device(dsin));
}

// ---- qsa_decode_attn_step ------------------------------------------------------------------------------

#if defined(STRATA_Q4_LITE)
// qsa_append_groups_parity.cpp's rewind check: a window of proposed tokens, the tail put back, the kept ones replayed and the
// spare key restored is a fresh append of the kept tokens alone, for three layers in one call.
void test_indexer_rewind() {
    constexpr int D = 128, R = 4, L = 3, cells = 16;
    const size_t pooled_n = size_t(cells / R + 1) * D;
    const QsaShapes s = qsa_real_shapes();
    const std::vector<float> gamma = payload(D, 41), raw = payload(size_t(cells) * D, 77);
    std::vector<int32_t> pos(cells);
    for (int i = 0; i < cells; ++i) pos[i] = i;
    Stream st = nullptr;
    CHECK_OK(stream_create(&st, 0));
    float* draw = static_cast<float*>(dev_alloc(raw.size() * 4));
    float* dgamma = static_cast<float*>(dev_alloc(D * 4));
    int32_t* dpos = static_cast<int32_t*>(dev_alloc(cells * 4));
    QsaIndexerBuffers b[L + 1]{};   // 0: the reference
    for (auto& x : b) {
        x.tail = static_cast<float*>(dev_alloc(size_t(R - 1) * D * 4));
        x.dead = static_cast<float*>(dev_alloc(D * 4));
        x.pooled = static_cast<float*>(dev_alloc(pooled_n * 4));
        x.block_pos = static_cast<int32_t*>(dev_alloc(4));
        CHECK(x.tail && x.dead && x.pooled && x.block_pos);
    }
    CHECK(draw && dgamma && dpos);
    CHECK(upload(draw, raw.data(), raw.size() * 4));
    CHECK(upload(dgamma, gamma.data(), D * 4));
    CHECK(upload(dpos, pos.data(), cells * 4));
    auto append = [&](const QsaIndexerBuffers& x, int first, int n) {
        if (n > 0) native_qsa_indexer_append_steps(draw + size_t(first) * D, dpos + first, 1, n, 0, dgamma, 1e-6f, x, s, cells, RopeScaling{}, st);
    };
    int windows = 0, bad = 0, stale = 0;
    for (int first = 1; first <= 8; first += 1) for (int proposed : {1, 3, 4, 8}) for (int kept = 0; kept <= proposed; ++kept) {
        for (auto& x : b) CHECK_OK(memset_async(x.block_pos, 0, 4, st));
        append(b[0], 0, first);
        for (int l = 1; l <= L; ++l) {
            append(b[l], 0, first + proposed);
            CHECK_OK(memcpy_async(b[l].tail, b[0].tail, size_t(R - 1) * D * 4, strata::gpu::kCopyDefault, st));
            append(b[l], first, kept);
        }
        append(b[0], first, kept);
        const int64_t row = qsa_rewind_row(first, proposed, kept, R);
        if (row >= 0) {
            QsaIndexerLayers g{};
            for (int l = 0; l < L; ++l) { g.dead[l] = b[l + 1].dead; g.pooled[l] = b[l + 1].pooled; g.block_pos[l] = b[l + 1].block_pos; }
            native_qsa_restore_spare(g, L, row, st);
            ++stale;
        }
        CHECK_OK(stream_synchronize(st));
        const size_t live = size_t((first + kept) / R + 1) * D;
        std::vector<float> want(live), got(live);
        int32_t wp = 0, gp = 0;
        CHECK(download(want.data(), b[0].pooled, live * 4));
        CHECK(download(&wp, b[0].block_pos, 4));
        for (int l = 1; l <= L; ++l) {
            CHECK(download(got.data(), b[l].pooled, live * 4));
            CHECK(download(&gp, b[l].block_pos, 4));
            bad += std::memcmp(want.data(), got.data(), live * 4) != 0 || wp != gp;
        }
        ++windows;
    }
    std::printf("vk_qsa_test: rewind: %d of %d windows needed the spare key, %d layers differ\n", stale, windows, bad);
    ++g_checks;
    if (bad || stale == 0) ++g_fail;
    for (auto& x : b) for (void* p : {(void*) x.tail, (void*) x.dead, (void*) x.pooled, (void*) x.block_pos}) (void) free_device(p);
    for (void* p : {(void*) draw, (void*) dgamma, (void*) dpos}) (void) free_device(p);
}
#endif

struct AttnPools {
    std::vector<uint16_t> k_pool, v_pool;    // mode 0
    std::vector<int8_t> k_q, v_q;            // mode 1
    std::vector<uint16_t> k_scale, v_scale;  // mode 1
    std::vector<uint8_t> k_q4, v_q4;         // modes 2/3
    size_t rows = 0;
};

size_t row_of(int cell, int kvh, const QsaShapes& s) {
    const size_t page = size_t(cell) / size_t(s.page_size);
    return (page * size_t(s.n_head_kv) + size_t(kvh)) * size_t(s.page_size) + size_t(cell) % size_t(s.page_size);
}

float f16v(uint16_t h) { return f32_from_f16(h); }

// qsa_decode_attn.cu's load8_q8 / load8_q4 / load8_f16, one element.
float attn_k(const AttnPools& p, const QsaShapes& s, int mode, int cell, int kvh, int d) {
    const size_t row = row_of(cell, kvh, s);
    if (mode == 0) return f16v(p.k_pool[row * 256 + size_t(d)]);
    if (mode == 1 || mode == 3)   // K8V4 keeps the int8 K
        return float(p.k_q[row * 256 + size_t(d)]) * f16v(p.k_scale[row * 4 + size_t(d / 64)]);
    const size_t block = row * 144 + size_t(d / 32) * 18;
    const int rem = d % 32;
    const uint8_t byte = p.k_q4[block + 2 + size_t(rem < 16 ? rem : rem - 16)];
    const int q = int(rem < 16 ? (byte & 0x0F) : (byte >> 4)) - 8;
    return float(q) * f16v(uint16_t(p.k_q4[block] | (p.k_q4[block + 1] << 8)));
}

float attn_v(const AttnPools& p, const QsaShapes& s, int mode, int cell, int kvh, int d) {
    const size_t row = row_of(cell, kvh, s);
    if (mode == 0) return f16v(p.v_pool[row * 256 + size_t(d)]);
    if (mode == 1) return float(p.v_q[row * 256 + size_t(d)]) * f16v(p.v_scale[row * 4 + size_t(d / 64)]);
    const size_t block = row * 144 + size_t(d / 32) * 18;
    const int rem = d % 32;
    const uint8_t byte = p.v_q4[block + 2 + size_t(rem < 16 ? rem : rem - 16)];
    const int q = int(rem < 16 ? (byte & 0x0F) : (byte >> 4)) - 8;
    return float(q) * f16v(uint16_t(p.v_q4[block] | (p.v_q4[block + 1] << 8)));
}

// A float64 CPU attention over the selected cells: scores/softmax/sum in double, the output narrowed at the end.
void ref_attention(const QsaShapes& s, const std::vector<float>& q, const AttnPools& p, int mode,
                   const std::vector<int32_t>& ids, int n_ids, std::vector<float>& attn) {
    const int nh = int(s.n_head), nhkv = int(s.n_head_kv), G = nh / nhkv;
    const double sc = 1.0 / std::sqrt(256.0);
    for (int h = 0; h < nh; ++h) {
        const int kvh = h / G;
        std::vector<double> scores(size_t(n_ids), 0.0), w(size_t(n_ids), 0.0);
        double m = -1e300;
        for (int j = 0; j < n_ids; ++j) {
            double dot = 0.0;
            for (int d = 0; d < 256; ++d)
                dot += double(attn_k(p, s, mode, ids[size_t(j)], kvh, d)) * double(q[size_t(h) * 256 + size_t(d)]);
            scores[size_t(j)] = dot * sc;
            m = std::max(m, scores[size_t(j)]);
        }
        double sum = 0.0;
        for (int j = 0; j < n_ids; ++j) {
            w[size_t(j)] = std::exp(scores[size_t(j)] - m);
            sum += w[size_t(j)];
        }
        for (int d = 0; d < 256; ++d) {
            double a = 0.0;
            for (int j = 0; j < n_ids; ++j) a += w[size_t(j)] * double(attn_v(p, s, mode, ids[size_t(j)], kvh, d));
            attn[size_t(h) * 256 + size_t(d)] = float(a / sum);
        }
    }
}

void run_attn_mode(const char* name, int mode, const QsaShapes& s, int cells, int cap,
                   const std::vector<int32_t>& table, const std::vector<int32_t>& ids,
                   const std::vector<float>& q, AttnPools& p) {
    const int nh = int(s.n_head), nhkv = int(s.n_head_kv), G = nh / nhkv;
    const int n_chunks = (cap + 63) / 64;
    const size_t scratch_n = size_t(qsa_decode_attn_scratch_floats(cap, s));
    std::vector<int32_t> step(kStepCount, 0);
    qsa_step_fill(step.data(), cells - 1, s);

    QsaAttnPools pools;
    std::vector<void*> owned;
    auto keep = [&](void* v) { if (v) owned.push_back(v); return v; };
    if (mode == 0) {
        pools.k_pool = static_cast<const uint16_t*>(keep(dev_alloc(p.k_pool.size() * 2)));
        pools.v_pool = static_cast<const uint16_t*>(keep(dev_alloc(p.v_pool.size() * 2)));
        if (pools.k_pool) CHECK(upload(const_cast<uint16_t*>(pools.k_pool), p.k_pool.data(), p.k_pool.size() * 2));
        if (pools.v_pool) CHECK(upload(const_cast<uint16_t*>(pools.v_pool), p.v_pool.data(), p.v_pool.size() * 2));
    } else if (mode == 1) {
        pools.k_q = static_cast<const int8_t*>(keep(dev_alloc(p.k_q.size())));
        pools.v_q = static_cast<const int8_t*>(keep(dev_alloc(p.v_q.size())));
        pools.k_scale = static_cast<const uint16_t*>(keep(dev_alloc(p.k_scale.size() * 2)));
        pools.v_scale = static_cast<const uint16_t*>(keep(dev_alloc(p.v_scale.size() * 2)));
        if (pools.k_q) CHECK(upload(const_cast<int8_t*>(pools.k_q), p.k_q.data(), p.k_q.size()));
        if (pools.v_q) CHECK(upload(const_cast<int8_t*>(pools.v_q), p.v_q.data(), p.v_q.size()));
        if (pools.k_scale) CHECK(upload(const_cast<uint16_t*>(pools.k_scale), p.k_scale.data(), p.k_scale.size() * 2));
        if (pools.v_scale) CHECK(upload(const_cast<uint16_t*>(pools.v_scale), p.v_scale.data(), p.v_scale.size() * 2));
    } else if (mode == 2) {
        pools.k_q4 = static_cast<const uint8_t*>(keep(dev_alloc(p.k_q4.size())));
        pools.v_q4 = static_cast<const uint8_t*>(keep(dev_alloc(p.v_q4.size())));
        if (pools.k_q4) CHECK(upload(const_cast<uint8_t*>(pools.k_q4), p.k_q4.data(), p.k_q4.size()));
        if (pools.v_q4) CHECK(upload(const_cast<uint8_t*>(pools.v_q4), p.v_q4.data(), p.v_q4.size()));
    } else {   // K8V4: K is int8 + scales, V is q4_0 (no k_q4: the mode is chosen by the pointers)
        pools.v_q4 = static_cast<const uint8_t*>(keep(dev_alloc(p.v_q4.size())));
        pools.k_q = static_cast<const int8_t*>(keep(dev_alloc(p.k_q.size())));
        pools.k_scale = static_cast<const uint16_t*>(keep(dev_alloc(p.k_scale.size() * 2)));
        if (pools.v_q4) CHECK(upload(const_cast<uint8_t*>(pools.v_q4), p.v_q4.data(), p.v_q4.size()));
        if (pools.k_q) CHECK(upload(const_cast<int8_t*>(pools.k_q), p.k_q.data(), p.k_q.size()));
        if (pools.k_scale) CHECK(upload(const_cast<uint16_t*>(pools.k_scale), p.k_scale.data(), p.k_scale.size() * 2));
    }
    void* dtable = keep(dev_alloc(table.size() * 4));
    void* dids = keep(dev_alloc(ids.size() * 4));
    void* dstep = keep(dev_alloc(qsa_step_bytes()));
    void* dq = keep(dev_alloc(q.size() * 4));
    void* dscratch = keep(dev_alloc(scratch_n * 4));
    void* dattn = keep(dev_alloc(size_t(nh) * 256 * 4));
    pools.page_table = static_cast<const int32_t*>(dtable);
    CHECK(dtable && dids && dstep && dq && dscratch && dattn);
    if (!(dtable && dids && dstep && dq && dscratch && dattn)) return;
    CHECK(upload(dtable, table.data(), table.size() * 4));
    CHECK(upload(dids, ids.data(), ids.size() * 4));
    CHECK(upload(dstep, step.data(), qsa_step_bytes()));
    CHECK(upload(dq, q.data(), q.size() * 4));
    CHECK_OK(memset_device(dscratch, 0, scratch_n * 4));

    qsa_decode_attn_step(static_cast<const float*>(dq), pools, static_cast<const int32_t*>(dids),
                         static_cast<const int32_t*>(dstep), cap, s, static_cast<float*>(dscratch),
                         static_cast<float*>(dattn), nullptr);
    std::vector<float> got(size_t(nh) * 256, 0.0f), want(size_t(nh) * 256, 0.0f);
    CHECK(download(got.data(), dattn, got.size() * 4));
    ref_attention(s, q, p, mode, ids, cells, want);

    double worst_abs = 0.0, worst_rel = 0.0, scale = 0.0;
    for (size_t i = 0; i < want.size(); ++i) scale = std::max(scale, std::fabs(double(want[i])));
    for (size_t i = 0; i < want.size(); ++i) {
        const double e = std::fabs(double(got[i]) - double(want[i]));
        worst_abs = std::max(worst_abs, e);
        worst_rel = std::max(worst_rel, e / std::max(1e-9, std::fabs(double(want[i]))));
    }
    ++g_checks;
    std::printf("vk_qsa_test: %s: worst |err| %.3g (scale %.3g), worst rel %.3g, %d chunks\n", name, worst_abs,
                scale, worst_rel, n_chunks);
    if (worst_abs > 2e-4 * std::max(1.0, scale)) {
        std::printf("FAIL %s: attention output differs from the float64 reference\n", name);
        ++g_fail;
    }
    for (void* v : owned)
        if (v) CHECK_OK(free_device(v));
}

void test_attention() {
    const QsaShapes s = qsa_real_shapes();
    const int nh = int(s.n_head), nhkv = int(s.n_head_kv), sd = int(s.head_dim);
    const int pages = 33, cells = 130, cap = 256;   // 4 chunks, the last one empty
    const int rows = pages * nhkv * int(s.page_size);
    std::vector<int32_t> table(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) table[size_t(i)] = i;
    std::vector<int32_t> ids(static_cast<size_t>(cells));
    for (int i = 0; i < cells; ++i) ids[size_t(i)] = i;
    std::vector<float> q = payload(size_t(nh) * sd, 41);

    // one set of pools for all four modes; each mode reads only its own arrays
    AttnPools p;
    p.rows = size_t(rows);
    p.k_q.assign(p.rows * size_t(sd), 0);
    p.v_q.assign(p.rows * size_t(sd), 0);
    p.k_scale.assign(p.rows * 4, 0);
    p.v_scale.assign(p.rows * 4, 0);
    p.k_pool.assign(p.rows * size_t(sd), 0);
    p.v_pool.assign(p.rows * size_t(sd), 0);
    p.k_q4.assign(p.rows * 144, 0);
    p.v_q4.assign(p.rows * 144, 0);
    std::vector<float> vals = payload(p.rows * size_t(sd), 42);
    std::vector<float> q4d = payload(p.rows * 9, 43);
    for (size_t r = 0; r < p.rows; ++r) {
        for (int d = 0; d < sd; ++d) {
            const float x = vals[r * size_t(sd) + size_t(d)];
            p.k_q[r * size_t(sd) + size_t(d)] = int8_t(std::max(-127.0f, std::min(127.0f, x * 30.0f)));
            p.v_q[r * size_t(sd) + size_t(d)] = int8_t(std::max(-127.0f, std::min(127.0f, -x * 25.0f)));
            p.k_pool[r * size_t(sd) + size_t(d)] = f16_from_f32(x * 0.01f);
            p.v_pool[r * size_t(sd) + size_t(d)] = f16_from_f32(-x * 0.02f);
        }
        for (int g = 0; g < 4; ++g) {
            p.k_scale[r * 4 + size_t(g)] = f16_from_f32(0.01f + 0.001f * float(g));
            p.v_scale[r * 4 + size_t(g)] = f16_from_f32(0.02f + 0.001f * float(g));
        }
        for (int b = 0; b < 8; ++b) {
            const size_t at = r * 144 + size_t(b) * 18;
            const uint16_t d = f16_from_f32(0.01f + 0.001f * float(b));
            p.k_q4[at] = uint8_t(d & 0xFFu);
            p.k_q4[at + 1] = uint8_t(d >> 8);
            p.v_q4[at] = uint8_t(d & 0xFFu);
            p.v_q4[at + 1] = uint8_t(d >> 8);
            for (int j = 0; j < 16; ++j) {
                const uint32_t u = uint32_t(q4d[r * 9 + size_t(b)] * 1000.0f) + uint32_t(j * 17);
                p.k_q4[at + 2 + size_t(j)] = uint8_t(u & 0xFFu);
                p.v_q4[at + 2 + size_t(j)] = uint8_t((u * 7u) & 0xFFu);
            }
        }
    }

    run_attn_mode("attention fp16", 0, s, cells, cap, table, ids, q, p);
    run_attn_mode("attention int8", 1, s, cells, cap, table, ids, q, p);
    run_attn_mode("attention q4_0", 2, s, cells, cap, table, ids, q, p);
    run_attn_mode("attention K8V4", 3, s, cells, cap, table, ids, q, p);
}


// ---- qsa_decode_attn_batch --------------------------------------------------------------------------------
//
// The batch is the same kernel pair with a query dimension: each query has its own q row, its own ids and step
// words and its own scratch slice.  The gate is therefore the strongest one available - the batch's output for
// every query, BITWISE the single-query qsa_decode_attn_step call on that query's own buffers.  The step itself
// is compared against a float64 attention (run_attn_mode), so an error in either the offsets or the arithmetic
// shows up here.
void test_attention_batch() {
    const QsaShapes s = qsa_real_shapes();
    const int nh = int(s.n_head), nhkv = int(s.n_head_kv), sd = int(s.head_dim);
    const int pages = 64, n_q = 3, cap = 192;   // capacity = 3 chunks; the third query fills it
    const int cells[n_q] = {70, 128, 192};
    const int rows = pages * nhkv * int(s.page_size);
    const size_t scratch_n = size_t(qsa_decode_attn_scratch_floats(cap, s));

    std::vector<int32_t> table(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) table[size_t(i)] = (i * 7) % pages;   // a permutation: the page table is real
    std::vector<int32_t> ids(static_cast<size_t>(n_q * cap), 0);
    std::vector<int32_t> steps(static_cast<size_t>(n_q * kStepCount), 0);
    for (int b = 0; b < n_q; ++b) {
        for (int j = 0; j < cells[b]; ++j) ids[size_t(b * cap + j)] = (j * 5 + b) % cells[b];
        qsa_step_fill(steps.data() + b * kStepCount, cells[b] - 1, s);
    }
    std::vector<float> q = payload(size_t(n_q * nh * sd), 71);

    std::vector<uint16_t> kp(static_cast<size_t>(rows * sd)), vp(static_cast<size_t>(rows * sd));
    std::vector<float> kv = payload(static_cast<size_t>(rows * sd), 72);
    for (size_t i = 0; i < kp.size(); ++i) {
        kp[i] = f16_from_f32(kv[i] * 0.01f);
        vp[i] = f16_from_f32(-kv[i] * 0.02f);
    }

    void* dkp = dev_alloc(kp.size() * 2);
    void* dvp = dev_alloc(vp.size() * 2);
    void* dtab = dev_alloc(table.size() * 4);
    void* dids = dev_alloc(ids.size() * 4);
    void* dsteps = dev_alloc(steps.size() * 4);
    void* dq = dev_alloc(q.size() * 4);
    void* dscratch = dev_alloc(size_t(n_q) * scratch_n * 4);
    void* dattn_batch = dev_alloc(size_t(n_q * nh * sd) * 4);
    void* dattn_step = dev_alloc(size_t(n_q * nh * sd) * 4);
    CHECK(dkp && dvp && dtab && dids && dsteps && dq && dscratch && dattn_batch && dattn_step);
    if (!(dkp && dvp && dtab && dids && dsteps && dq && dscratch && dattn_batch && dattn_step)) return;

    QsaAttnPools pools;
    pools.k_pool = static_cast<const uint16_t*>(dkp);
    pools.v_pool = static_cast<const uint16_t*>(dvp);
    pools.page_table = static_cast<const int32_t*>(dtab);
    CHECK(upload(dkp, kp.data(), kp.size() * 2));
    CHECK(upload(dvp, vp.data(), vp.size() * 2));
    CHECK(upload(dtab, table.data(), table.size() * 4));
    CHECK(upload(dids, ids.data(), ids.size() * 4));
    CHECK(upload(dsteps, steps.data(), steps.size() * 4));
    CHECK(upload(dq, q.data(), q.size() * 4));
    CHECK_OK(memset_device(dscratch, 0, size_t(n_q) * scratch_n * 4));

    qsa_decode_attn_batch(static_cast<const float*>(dq), pools, static_cast<const int32_t*>(dids),
                          static_cast<const int32_t*>(dsteps), cap, s, static_cast<float*>(dscratch),
                          static_cast<float*>(dattn_batch), n_q, nullptr);

    // the same three queries, one at a time, through the step entry point
    for (int b = 0; b < n_q; ++b) {
        qsa_decode_attn_step(static_cast<const float*>(dq) + size_t(b) * size_t(nh * sd), pools,
                             static_cast<const int32_t*>(dids) + size_t(b) * size_t(cap),
                             static_cast<const int32_t*>(dsteps) + size_t(b) * size_t(kStepCount), cap, s,
                             static_cast<float*>(dscratch) + size_t(b) * scratch_n,
                             static_cast<float*>(dattn_step) + size_t(b) * size_t(nh * sd), nullptr);
    }

    std::vector<float> got(static_cast<size_t>(n_q * nh * sd)), want(static_cast<size_t>(n_q * nh * sd));
    CHECK(download(got.data(), dattn_batch, got.size() * 4));
    CHECK(download(want.data(), dattn_step, want.size() * 4));
    bool same = true;
    size_t first = got.size();
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != want[i]) { same = false; if (first == got.size()) first = i; }
    // the sums are not trivially zero: the batch computed three different answers
    bool distinct = std::memcmp(got.data(), got.data() + size_t(nh * sd), size_t(nh * sd) * 4) != 0 &&
                    std::memcmp(got.data(), got.data() + size_t(2 * nh * sd), size_t(nh * sd) * 4) != 0;
    ++g_checks;
    std::printf("vk_qsa_test: attention batch (n_q %d, cells %d/%d/%d): %s the three step calls, queries %s\n", n_q,
                cells[0], cells[1], cells[2], same ? "bitwise" : "*** DIFFERS FROM ***", distinct ? "distinct" : "IDENTICAL?");
    if (!same) {
        std::printf("   first difference at %zu of %zu: batch %.9g step %.9g | batch[1] %.9g step[1] %.9g\n", first,
                    got.size(), double(got[first]), double(want[first]), double(got[1]), double(want[1]));
        // which side is right: both against the float64 attention of query 0
        std::vector<float> ref(size_t(nh * sd)), q0(q.begin(), q.begin() + size_t(nh * sd));
        // the reference maps a cell through row_of()'s LOGICAL page, so the permuted table is applied here first
        std::vector<int32_t> ids0(ids.begin(), ids.begin() + cap);
        for (int j = 0; j < cells[0]; ++j) {
            const int logical = ids0[size_t(j)];
            ids0[size_t(j)] = table[size_t(logical / int(s.page_size))] * int(s.page_size) + logical % int(s.page_size);
        }
        AttnPools hp;   // the host-side copy of the fp16 pools, for the reference
        hp.rows = static_cast<size_t>(rows);
        hp.k_pool = kp;
        hp.v_pool = vp;
        ref_attention(s, q0, hp, 0, ids0, cells[0], ref);
        double eb = 0.0, es = 0.0, scale0 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) scale0 = std::max(scale0, std::fabs(double(ref[i])));
        for (size_t i = 0; i < ref.size(); ++i) {
            eb = std::max(eb, std::fabs(double(got[i]) - double(ref[i])));
            es = std::max(es, std::fabs(double(want[i]) - double(ref[i])));
        }
        std::printf("   against the float64 reference: batch %.3g, step %.3g (scale %.3g)\n", eb, es, scale0);
    }
    if (!same || !distinct) ++g_fail;

    for (void* p : {dkp, dvp, dtab, dids, dsteps, dq, dscratch, dattn_batch, dattn_step})
        if (p) CHECK_OK(free_device(p));
}


// ---- qsa_prompt_attn_batch (the prompt's one-pass attention) ------------------------------------------------
//
// The prompt's attention runs shaders/qsa_prompt_attn.comp (one workgroup per query and KV head, an online softmax
// over the query's own cells) where the pools are fp16 or int8; the decode pair (chunks + merge) is the reference: the
// same scores and values, summed in another order, so the gate is a bound - every output within 1e-4 of the largest -
// on 40 queries whose widths cross the 64-cell chunks (1 .. 300 cells, cap 320), with ids past a resident page.
// `cm`: qsa_prompt_attn_cm.comp (the matrix cores) where the device has FLOAT16 cooperative matrices, else the vector
// kernel (STRATA_VK_PA_CM=0); the same bound.
void test_prompt_attention(bool i8, bool cm, bool rf = false) {
    const QsaShapes s = qsa_real_shapes();
    const int nh = int(s.n_head), nhkv = int(s.n_head_kv), sd = int(s.head_dim);
    const int pages = 64, n_q = 40, cap = 320;
    const int rows = pages * nhkv * int(s.page_size);
    const size_t scratch_n = size_t(qsa_decode_attn_scratch_floats(cap, s));
    std::vector<int32_t> table(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) table[size_t(i)] = i == 5 ? -1 : (i * 7) % pages;   // page 5 not resident
    std::vector<int32_t> ids(static_cast<size_t>(n_q * cap), 0), width(static_cast<size_t>(n_q));
    std::vector<int32_t> steps(static_cast<size_t>(n_q * kStepCount), 0);
    const int max_cell = pages * int(s.page_size);
    for (int b = 0; b < n_q; ++b) {
        width[size_t(b)] = b == 0 ? 1 : b == 1 ? 63 : b == 2 ? 64 : b == 3 ? 65 : 1 + (b * 37) % 300;
        for (int j = 0; j < width[size_t(b)]; ++j) ids[size_t(b * cap + j)] = (j * 13 + b * 7) % max_cell;
        qsa_step_fill(steps.data() + b * kStepCount, width[size_t(b)] - 1, s);
    }
    std::vector<float> q = payload(size_t(n_q * nh * sd), 81);
    std::vector<float> kv = payload(static_cast<size_t>(rows * sd), 82);
    std::vector<uint16_t> kp, vp, ksc, vsc;
    std::vector<int8_t> kq, vq;
    if (!i8) {
        kp.resize(size_t(rows * sd));
        vp.resize(size_t(rows * sd));
        for (size_t i = 0; i < kp.size(); ++i) { kp[i] = f16_from_f32(kv[i] * 0.05f); vp[i] = f16_from_f32(-kv[i] * 0.02f); }
    } else {
        kq.resize(size_t(rows * sd));
        vq.resize(size_t(rows * sd));
        for (size_t i = 0; i < kq.size(); ++i) { kq[i] = int8_t(int(kv[i] * 1000.0f) % 127); vq[i] = int8_t(int(kv[i] * 777.0f) % 127); }
        ksc.resize(size_t(rows * sd / 64));
        vsc.resize(size_t(rows * sd / 64));
        for (size_t i = 0; i < ksc.size(); ++i) { ksc[i] = f16_from_f32(0.001f + 0.0005f * float(i % 7)); vsc[i] = f16_from_f32(0.002f + 0.0003f * float(i % 5)); }
    }
    const size_t kb = i8 ? kq.size() : kp.size() * 2, vb = i8 ? vq.size() : vp.size() * 2;
    void* dk = dev_alloc(kb);
    void* dv = dev_alloc(vb);
    void* dks = i8 ? dev_alloc(ksc.size() * 2) : nullptr;
    void* dvs = i8 ? dev_alloc(vsc.size() * 2) : nullptr;
    void* dtab = dev_alloc(table.size() * 4);
    void* dids = dev_alloc(ids.size() * 4);
    void* dsteps = dev_alloc(steps.size() * 4);
    void* dq = dev_alloc(q.size() * 4);
    void* dscratch = dev_alloc(size_t(n_q) * scratch_n * 4);
    void* dref = dev_alloc(size_t(n_q * nh * sd) * 4);
    void* dgot = dev_alloc(size_t(n_q * nh * sd) * 4);
    const bool ok = dk && dv && (!i8 || (dks && dvs)) && dtab && dids && dsteps && dq && dscratch && dref && dgot;
    CHECK(ok);
    if (!ok) return;
    QsaAttnPools pools;
    if (i8) {
        pools.k_q = static_cast<const int8_t*>(dk);
        pools.v_q = static_cast<const int8_t*>(dv);
        pools.k_scale = static_cast<const uint16_t*>(dks);
        pools.v_scale = static_cast<const uint16_t*>(dvs);
        CHECK(upload(dk, kq.data(), kb));
        CHECK(upload(dv, vq.data(), vb));
        CHECK(upload(dks, ksc.data(), ksc.size() * 2));
        CHECK(upload(dvs, vsc.data(), vsc.size() * 2));
    } else {
        pools.k_pool = static_cast<const uint16_t*>(dk);
        pools.v_pool = static_cast<const uint16_t*>(dv);
        CHECK(upload(dk, kp.data(), kb));
        CHECK(upload(dv, vp.data(), vb));
    }
    pools.page_table = static_cast<const int32_t*>(dtab);
    CHECK(upload(dtab, table.data(), table.size() * 4));
    CHECK(upload(dids, ids.data(), ids.size() * 4));
    CHECK(upload(dsteps, steps.data(), steps.size() * 4));
    CHECK(upload(dq, q.data(), q.size() * 4));
    CHECK_OK(memset_device(dgot, 0xFF, size_t(n_q * nh * sd) * 4));
    qsa_decode_attn_batch(static_cast<const float*>(dq), pools, static_cast<const int32_t*>(dids),
                          static_cast<const int32_t*>(dsteps), cap, s, static_cast<float*>(dscratch),
                          static_cast<float*>(dref), n_q, nullptr);
    setenv("STRATA_VK_PA_CM", cm ? "1" : "0", 1);
    setenv("STRATA_VK_PA_RF", rf ? "1" : "0", 1);
    const bool ran = qsa_prompt_attn_batch(static_cast<const float*>(dq), pools, static_cast<const int32_t*>(dids),
                                           static_cast<const int32_t*>(dsteps), cap, s, static_cast<float*>(dgot), n_q, nullptr);
    unsetenv("STRATA_VK_PA_CM");
    unsetenv("STRATA_VK_PA_RF");
    CHECK(ran);
    CHECK_OK(device_synchronize());
    std::vector<float> got(size_t(n_q * nh * sd)), ref(got.size());
    CHECK(download(got.data(), dgot, got.size() * 4));
    CHECK(download(ref.data(), dref, ref.size() * 4));
    double mag = 0.0, worst = 0.0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
        mag = std::max(mag, std::fabs(double(ref[i])));
        finite = finite && std::isfinite(got[i]);
        worst = std::max(worst, std::fabs(double(got[i]) - double(ref[i])));
    }
    ++g_checks;
    const bool pass = ran && finite && mag > 0.0 && worst <= (rf ? 4e-3 : 1e-4) * mag;
    std::printf("vk_qsa_test: prompt attention%s%s (%s pools, %d queries of 1..300 cells): worst %.3g of max |out| %.3g against the decode pair: %s\n",
                cm ? " (matrix cores where the device has them)" : "", rf ? " (one FLOAT16 image: qsa_prompt_attn_rf, bound 4e-3)" : "", i8 ? "int8" : "fp16", n_q, worst, mag, pass ? "ok" : "*** OUT OF BOUND ***");
    if (!pass) ++g_fail;
    if (rf || !cm || i8) {   // the gated epilogue: the same bits as the kernel's attn followed by the prefill's gate_attn
                              // (qsa_prompt_attn_rf, qsa_prompt_attn_r where it takes the call: 8 or fewer heads a KV head, or the vector kernels)
        const int64_t ld = int64_t(nh) * sd + 32;
        std::vector<float> qf = payload(size_t(n_q) * nh * 2 * sd, 83);
        void* dqf = dev_alloc(qf.size() * 4);
        void* d16a = dev_alloc(size_t(n_q * ld) * 2);
        void* d16b = dev_alloc(size_t(n_q * ld) * 2);
        CHECK(dqf && d16a && d16b);
        CHECK(upload(dqf, qf.data(), qf.size() * 4));
        CHECK_OK(memset_device(d16a, 0xAB, size_t(n_q * ld) * 2));
        CHECK_OK(memset_device(d16b, 0xAB, size_t(n_q * ld) * 2));
        strata::prefill::gate_attn(static_cast<const float*>(dgot), static_cast<const float*>(dqf), static_cast<uint16_t*>(d16a), n_q,
                                   nullptr, ld);
        setenv("STRATA_VK_PA_RF", rf ? "1" : "0", 1);
        setenv("STRATA_VK_PA_CM", cm || rf ? "1" : "0", 1);
        bool bf = true;
        const bool gran = qsa_prompt_attn_batch_gated(static_cast<const float*>(dq), pools, static_cast<const int32_t*>(dids),
                                                      static_cast<const int32_t*>(dsteps), cap, s, static_cast<const float*>(dqf),
                                                      static_cast<uint16_t*>(d16b), ld, n_q, nullptr, &bf);
        unsetenv("STRATA_VK_PA_RF");
        unsetenv("STRATA_VK_PA_CM");
        if (cm && !rf && !gran) {   // no gated kernel takes this call (no matrix cores, or more than 8 heads a KV head)
            std::printf("vk_qsa_test: prompt attention, gate in the epilogue (qsa_prompt_attn_r): not taken here, skipped\n");
            for (void* p : {dqf, d16a, d16b})
                if (p) CHECK_OK(free_device(p));
        } else {
        CHECK(gran && !bf);
        CHECK_OK(device_synchronize());
        std::vector<uint16_t> a(size_t(n_q * ld)), b(a.size());
        CHECK(download(a.data(), d16a, a.size() * 2));
        CHECK(download(b.data(), d16b, b.size() * 2));
        size_t diff = 0;
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
        ++g_checks;
        std::printf("vk_qsa_test: prompt attention, gate in the epilogue (%s): %zu of %zu halves differ from attn + gate_attn: %s\n",
                    rf ? "qsa_prompt_attn_rf" : cm ? "qsa_prompt_attn_r" : i8 ? "vector kernel, int8" : "vector kernel, fp16", diff, a.size(), gran && diff == 0 ? "ok (bitwise)" : "*** DIFFERS ***");
        if (!gran || diff != 0) ++g_fail;
        for (void* p : {dqf, d16a, d16b})
            if (p) CHECK_OK(free_device(p));
        }
    }
    for (void* p : {dk, dv, dks, dvs, dtab, dids, dsteps, dq, dscratch, dref, dgot})
        if (p) CHECK_OK(free_device(p));
}
// VK_QSA_BENCH=1: the prompt attention at a 3,965-token prompt's shape (widths min(i + 1, 2048), int8 pools), the
// vector and the matrix-core kernel, 5 timed calls each after a warm-up.  A measurement, not a check.
// VK_QSA_BENCH_NQ=n (queries), VK_QSA_BENCH_POS0=p (the first query's position: a later chunk), VK_QSA_BENCH_CAP=c
// (widths up to c) and VK_QSA_BENCH_FP16=1 (fp16 pools, the engine's default --kv) set the shape; STRATA_VK_PA_F16=0 / 1
// picks the vector kernel for fp16 pools (qsa_prompt_attn.comp / qsa_prompt_attn_f16.comp).
void bench_prompt_attention() {
    const QsaShapes s = qsa_real_shapes();
    const int nh = int(s.n_head), nhkv = int(s.head_dim) > 0 ? int(s.n_head_kv) : 0, sd = int(s.head_dim);
    auto env_int = [](const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; };
    const int n_q = env_int("VK_QSA_BENCH_NQ", 3965), cap = env_int("VK_QSA_BENCH_CAP", 2048);
    const int pos0 = env_int("VK_QSA_BENCH_POS0", 0);
    const bool fp16 = env_int("VK_QSA_BENCH_FP16", 0) != 0;
    const int pages = (pos0 + n_q + int(s.page_size) - 1) / int(s.page_size);
    const int rows = pages * nhkv * int(s.page_size);
    std::vector<int32_t> table(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) table[size_t(i)] = i;
    std::vector<int32_t> ids(static_cast<size_t>(n_q) * cap, 0), steps(static_cast<size_t>(n_q * kStepCount), 0);
    std::mt19937 rng(5);
    for (int b = 0; b < n_q; ++b) {
        const int pos = pos0 + b;
        const int w = std::min(pos + 1, cap);
        for (int j = 0; j < w; ++j) ids[size_t(b) * cap + j] = w == pos + 1 ? j : int(rng() % uint32_t(pos + 1));
        qsa_step_fill(steps.data() + b * kStepCount, w - 1, s);
    }
    std::vector<float> q = payload(size_t(n_q) * nh * sd, 81);
    std::vector<int8_t> kq(size_t(rows) * sd), vq(kq.size());
    for (size_t i = 0; i < kq.size(); ++i) { kq[i] = int8_t(int(rng() % 255u) - 127); vq[i] = int8_t(int(rng() % 255u) - 127); }
    std::vector<uint16_t> ksc(size_t(rows) * sd / 64), vsc(ksc.size());   // scales varied 1 : 8 (the V factor's rescaling)
    for (size_t i = 0; i < ksc.size(); ++i) {
        ksc[i] = f16_from_f32(0.0025f * float(1 + rng() % 8u));
        vsc[i] = f16_from_f32(0.005f * float(1 + rng() % 8u));
    }
    void* dk = dev_alloc(kq.size());
    void* dv = dev_alloc(vq.size());
    void* dks = dev_alloc(ksc.size() * 2);
    void* dvs = dev_alloc(vsc.size() * 2);
    void* dtab = dev_alloc(table.size() * 4);
    void* dids = dev_alloc(ids.size() * 4);
    void* dsteps = dev_alloc(steps.size() * 4);
    void* dq = dev_alloc(q.size() * 4);
    void* dout = dev_alloc(q.size() * 4);
    upload(dk, kq.data(), kq.size());
    upload(dv, vq.data(), vq.size());
    upload(dks, ksc.data(), ksc.size() * 2);
    upload(dvs, vsc.data(), vsc.size() * 2);
    upload(dtab, table.data(), table.size() * 4);
    upload(dids, ids.data(), ids.size() * 4);
    upload(dsteps, steps.data(), steps.size() * 4);
    upload(dq, q.data(), q.size() * 4);
    QsaAttnPools pools;
    void* dk16 = nullptr;
    void* dv16 = nullptr;
    if (fp16) {   // the same codes times their scales, as fp16 values
        std::vector<uint16_t> k16(kq.size()), v16(vq.size());
        for (size_t i = 0; i < kq.size(); ++i) {
            k16[i] = f16_from_f32(float(kq[i]) * 0.0025f * float(1 + i % 8u));
            v16[i] = f16_from_f32(float(vq[i]) * 0.005f * float(1 + (i / 64u) % 8u));
        }
        dk16 = dev_alloc(k16.size() * 2);
        dv16 = dev_alloc(v16.size() * 2);
        upload(dk16, k16.data(), k16.size() * 2);
        upload(dv16, v16.data(), v16.size() * 2);
        pools.k_pool = static_cast<const uint16_t*>(dk16);
        pools.v_pool = static_cast<const uint16_t*>(dv16);
    } else {
        pools.k_q = static_cast<const int8_t*>(dk);
        pools.v_q = static_cast<const int8_t*>(dv);
        pools.k_scale = static_cast<const uint16_t*>(dks);
        pools.v_scale = static_cast<const uint16_t*>(dvs);
    }
    pools.page_table = static_cast<const int32_t*>(dtab);
    std::vector<float> ref;   // the vector kernel's output: the matrix-core kernel against it (information)
    for (const char* mode : {"0", "1"}) {
        setenv("STRATA_VK_PA_CM", mode, 1);
        auto call = [&] {
            qsa_prompt_attn_batch(static_cast<const float*>(dq), pools, static_cast<const int32_t*>(dids),
                                  static_cast<const int32_t*>(dsteps), cap, s, static_cast<float*>(dout), n_q, nullptr);
        };
        call();
        device_synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) call();
        device_synchronize();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        std::printf("vk_qsa_test: bench: %s kernel %.2f ms a call (%d queries from position %d, widths up to %d, %s pools)\n",
                    mode[0] == '1' ? "matrix-core" : "vector", ms, n_q, pos0, cap, fp16 ? "fp16" : "int8");
        std::vector<float> got(q.size());
        download(got.data(), dout, got.size() * 4);
        if (mode[0] == '0') {
            ref = got;
        } else {
            double worst = 0, mx = 0;
            size_t at = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                mx = std::max(mx, double(std::fabs(ref[i])));
                const double d = std::fabs(double(got[i]) - double(ref[i]));
                if (!(d <= worst)) { worst = d; at = i; }
            }
            std::printf("vk_qsa_test: bench: matrix-core against vector: worst %.3e (max |out| %.3e) at query %zu head %zu\n",
                        worst, mx, at / size_t(nh * sd), (at / size_t(sd)) % size_t(nh));
        }
    }
    unsetenv("STRATA_VK_PA_CM");
    for (void* p : {dk, dv, dks, dvs, dtab, dids, dsteps, dq, dout}) free_device(p);
    if (dk16) free_device(dk16);
    if (dv16) free_device(dv16);
}
}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_qsa_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_qsa_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());
    setenv("STRATA_ROPE_TABLE", "1", 1);   // exact angles for the indexer's pooled keys
    if (std::getenv("VK_QSA_BENCH")) {
        bench_prompt_attention();
        return 0;
    }

    test_window();
    test_index();
    test_topk();
    test_gates();
    test_indexer();
    test_indexer_batch();
    test_indexer_steps();
    test_indexer_groups();
#if defined(STRATA_Q4_LITE)
    test_indexer_rewind();
#endif
    test_attention();
    test_attention_batch();
    test_prompt_attention(false, false);
    test_prompt_attention(true, false);
    test_prompt_attention(false, true);
    test_prompt_attention(true, true);
    if (device_has_coopmat(false, true)) test_prompt_attention(true, true, true);   // qsa_prompt_attn_rf (rounding-level)
    for (const char* f16 : {"0", "1"}) {   // fp16 pools on qsa_prompt_attn.comp (the way back) and on qsa_prompt_attn_f16.comp
        setenv("STRATA_VK_PA_F16", f16, 1);
        std::printf("vk_qsa_test: STRATA_VK_PA_F16=%s\n", f16);
        test_prompt_attention(false, false);
    }
    unsetenv("STRATA_VK_PA_F16");

    std::printf("vk_qsa_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
