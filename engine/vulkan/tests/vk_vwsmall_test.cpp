// engine/vulkan/tests/vk_vwsmall_test.cpp - the test for the verify window's small kernels (src/engine/
// verify_small.cpp over shaders/vw_small.comp).  Every one is a copy or a gather, so every check is BITWISE.
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"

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

uint32_t g_seed = 5;
float unit() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return float(g_seed >> 8) / float(1u << 24) - 0.5f;
}
std::vector<float> payload(size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) x = unit() * 100.0f;
    return v;
}
void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_vwsmall_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_vwsmall_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());
    Stream st = nullptr;
    CHECK_OK(stream_create(&st));

    // ---- 0. broadcast_streams: R[t][i] = x[t][i % n], 3 tokens, 4 streams, 96 wide
    {
        const int64_t n = 96, hc = 4, tok = 3;
        std::vector<float> x = payload(size_t(n * tok)), want(size_t(n * hc * tok), 0.0f);
        for (int64_t t = 0; t < tok; ++t)
            for (int64_t i = 0; i < n * hc; ++i) want[size_t(t * n * hc + i)] = x[size_t(t * n + i % n)];
        void* dx = dev_alloc(x.size() * 4);
        void* dr = dev_alloc(want.size() * 4);
        CHECK(dx && dr);
        if (dx && dr) {
            CHECK_OK(memcpy_sync(dx, x.data(), x.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dr, 0xCD, want.size() * 4));
            broadcast_streams(static_cast<const float*>(dx), static_cast<float*>(dr), n, int(hc), int(tok), st);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> got(want.size());
            CHECK_OK(memcpy_sync(got.data(), dr, got.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool ok = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
            std::printf("vk_vwsmall_test: broadcast_streams (3 x 4 x 96): %s\n", ok ? "bitwise" : "*** DIFFERS ***");
            if (!ok) ++g_fail;
        }
        for (void* p : {dx, dr}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 1. copy_row_to_first: row 2 of three rows of different widths
    {
        const int64_t an = 40, bn = 24, cn = 8;
        std::vector<float> a = payload(size_t(3 * an)), b = payload(size_t(3 * bn)), c = payload(size_t(3 * cn));
        std::vector<float> wa = a, wb = b, wc = c;
        for (int64_t i = 0; i < an; ++i) wa[size_t(i)] = a[size_t(2 * an + i)];
        for (int64_t i = 0; i < bn; ++i) wb[size_t(i)] = b[size_t(2 * bn + i)];
        for (int64_t i = 0; i < cn; ++i) wc[size_t(i)] = c[size_t(2 * cn + i)];
        void* drow = dev_alloc(4);
        void* da = dev_alloc(a.size() * 4);
        void* db = dev_alloc(b.size() * 4);
        void* dc = dev_alloc(c.size() * 4);
        CHECK(drow && da && db && dc);
        if (drow && da && db && dc) {
            const int32_t row = 2;
            CHECK_OK(memcpy_sync(drow, &row, 4, kHostToDevice));
            CHECK_OK(memcpy_sync(da, a.data(), a.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(db, b.data(), b.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dc, c.data(), c.size() * 4, kHostToDevice));
            copy_row_to_first(static_cast<const int32_t*>(drow), static_cast<float*>(da), an, static_cast<float*>(db), bn,
                              static_cast<float*>(dc), cn, st);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> ga(a.size()), gb(b.size()), gc(c.size());
            CHECK_OK(memcpy_sync(ga.data(), da, ga.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(gb.data(), db, gb.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(gc.data(), dc, gc.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool ok = std::memcmp(ga.data(), wa.data(), ga.size() * 4) == 0 &&
                            std::memcmp(gb.data(), wb.data(), gb.size() * 4) == 0 &&
                            std::memcmp(gc.data(), wc.data(), gc.size() * 4) == 0;
            std::printf("vk_vwsmall_test: copy_row_to_first (widths 40/24/8): %s\n", ok ? "bitwise" : "*** DIFFERS ***");
            if (!ok) ++g_fail;
        }
        for (void* p : {drow, da, db, dc}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 2. copy_rows_strided: 5 rows of 16 floats out of a 28-wide source
    {
        const int64_t rows = 5, w = 16, src_w = 28;
        std::vector<float> src = payload(size_t(rows * src_w)), want(size_t(rows * w));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < w; ++c) want[size_t(r * w + c)] = src[size_t(r * src_w + c)];
        void* ds = dev_alloc(src.size() * 4);
        void* dd = dev_alloc(want.size() * 4);
        CHECK(ds && dd);
        if (ds && dd) {
            CHECK_OK(memcpy_sync(ds, src.data(), src.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dd, 0xCD, want.size() * 4));
            copy_rows_strided(static_cast<float*>(dd), static_cast<const float*>(ds), rows, w, src_w, st);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> got(want.size());
            CHECK_OK(memcpy_sync(got.data(), dd, got.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool ok = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
            std::printf("vk_vwsmall_test: copy_rows_strided (5 x 16 from 28): %s\n", ok ? "bitwise" : "*** DIFFERS ***");
            if (!ok) ++g_fail;
        }
        for (void* p : {ds, dd}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 3. map_ids, 4. res_patch, 5. force_token: the little index ops
    {
        std::vector<int32_t> ids = {3, 0, 2, 1, 4}, table = {10, 11, 12, 13, 14}, wids = ids;
        for (auto& v : wids) v = table[size_t(v)];
        void* di = dev_alloc(ids.size() * 4);
        void* dt = dev_alloc(table.size() * 4);
        CHECK(di && dt);
        if (di && dt) {
            CHECK_OK(memcpy_sync(di, ids.data(), ids.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dt, table.data(), table.size() * 4, kHostToDevice));
            map_ids(static_cast<int32_t*>(di), static_cast<const int32_t*>(dt), int(ids.size()), st);
            CHECK_OK(stream_synchronize(st));
            std::vector<int32_t> got(ids.size());
            CHECK_OK(memcpy_sync(got.data(), di, got.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool ok = got == wids;
            std::printf("vk_vwsmall_test: map_ids: %s\n", ok ? "bitwise" : "*** DIFFERS ***");
            if (!ok) ++g_fail;
        }

        std::vector<int32_t> patch = {100, 101, 102, 103}, pairs = {2, 77, 0, 55}, wpatch = patch;
        wpatch[2] = 77;
        wpatch[0] = 55;
        void* dp = dev_alloc(patch.size() * 4);
        void* dpr = dev_alloc(pairs.size() * 4);
        CHECK(dp && dpr);
        if (dp && dpr) {
            CHECK_OK(memcpy_sync(dp, patch.data(), patch.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dpr, pairs.data(), pairs.size() * 4, kHostToDevice));
            res_patch(static_cast<int32_t*>(dp), static_cast<const int32_t*>(dpr), 2, st);
            CHECK_OK(stream_synchronize(st));
            std::vector<int32_t> got(patch.size());
            CHECK_OK(memcpy_sync(got.data(), dp, got.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool ok = got == wpatch;
            std::printf("vk_vwsmall_test: res_patch: %s\n", ok ? "bitwise" : "*** DIFFERS ***");
            if (!ok) ++g_fail;
        }

        std::vector<int32_t> force = {-1, 42}, tokneg = {7}, tokpos = {7};
        void* dfo = dev_alloc(force.size() * 4);
        void* dtn = dev_alloc(4);
        void* dtp = dev_alloc(4);
        CHECK(dfo && dtn && dtp);
        if (dfo && dtn && dtp) {
            CHECK_OK(memcpy_sync(dfo, force.data(), force.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dtn, tokneg.data(), 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dtp, tokpos.data(), 4, kHostToDevice));
            force_token(static_cast<int32_t*>(dtn), static_cast<const int32_t*>(dfo), 0, st);   // -1: no write
            force_token(static_cast<int32_t*>(dtp), static_cast<const int32_t*>(dfo), 1, st);   // 42: forced
            CHECK_OK(stream_synchronize(st));
            int32_t gn = 0, gp = 0;
            CHECK_OK(memcpy_sync(&gn, dtn, 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(&gp, dtp, 4, kDeviceToHost));
            ++g_checks;
            const bool ok = gn == 7 && gp == 42;
            std::printf("vk_vwsmall_test: force_token (-1 keeps 7, 42 forces): %d/%d %s\n", gn, gp,
                        ok ? "ok" : "*** WRONG ***");
            if (!ok) ++g_fail;
        }
        for (void* p : {di, dt, dp, dpr, dfo, dtn, dtp}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 6. scatter_rows_f32: 3 rows of 12 floats to rows 2, 0, 1
    {
        const int64_t rows = 3, width = 12;
        std::vector<float> src = payload(size_t(rows * width)), dst = payload(size_t(4 * width)), want = dst;
        std::vector<int32_t> map = {2, 0, 1};
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < width; ++c) want[size_t(map[size_t(r)] * width + c)] = src[size_t(r * width + c)];
        void* ds = dev_alloc(src.size() * 4);
        void* dd = dev_alloc(dst.size() * 4);
        void* dm = dev_alloc(map.size() * 4);
        CHECK(ds && dd && dm);
        if (ds && dd && dm) {
            CHECK_OK(memcpy_sync(ds, src.data(), src.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dd, dst.data(), dst.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dm, map.data(), map.size() * 4, kHostToDevice));
            scatter_rows_f32(static_cast<const float*>(ds), static_cast<float*>(dd), static_cast<const int32_t*>(dm), rows,
                             width, st);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> got(want.size());
            CHECK_OK(memcpy_sync(got.data(), dd, got.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool ok = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
            std::printf("vk_vwsmall_test: scatter_rows_f32 (3 rows into 4): %s\n", ok ? "bitwise" : "*** DIFFERS ***");
            if (!ok) ++g_fail;
        }
        for (void* p : {ds, dd, dm}) if (p) CHECK_OK(free_device(p));
    }


    // ---- 7. gdn_conv_l2_multi (and gdn_conv_commit): FOUR tokens of a window against the per-token
    //         fused_gdn_conv_l2 its contract names, each called with the history that precedes its own token.
    //         The real geometry: 10240 channels = 80 slices of 128, the first 32 of them q/k.
    {
        const int C = 10240, qk = 32, T = 4;
        const float eps = 1e-6f;
        std::vector<float> hist0 = payload(size_t(C * 3));            // [channel][3]
        std::vector<float> qkv = payload(size_t(T * C));
        std::vector<float> w = payload(size_t(C * 4));

        // the window's rows and the history each token's per-token call must see
        std::vector<std::vector<float>> hist_t(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            hist_t[size_t(t)].assign(size_t(C * 3), 0.0f);
            for (int c = 0; c < C; ++c)
                for (int j = 0; j < 3; ++j) {
                    const int src = t + j;   // into [hist(3) | x_0 ..]
                    hist_t[size_t(t)][size_t(c * 3 + j)] =
                        src < 3 ? hist0[size_t(c * 3 + src)] : qkv[size_t((src - 3) * C + c)];
                }
        }
        void* dqkv = dev_alloc(qkv.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        void* dh = dev_alloc(size_t(T * C) * 4);
        void* dhist = dev_alloc(hist0.size() * 4);
        void* dhref = dev_alloc(hist0.size() * 4);
        void* dht = dev_alloc(size_t(C) * 4);
        CHECK(dqkv && dw && dh && dhist && dhref && dht);
        if (dqkv && dw && dh && dhist && dhref && dht) {
            CHECK_OK(memcpy_sync(dqkv, qkv.data(), qkv.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dw, w.data(), w.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dhist, hist0.data(), hist0.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dh, 0xCD, size_t(T * C) * 4));
            gdn_conv_l2_multi(static_cast<const float*>(dhist), static_cast<const float*>(dqkv),
                              static_cast<const float*>(dw), static_cast<float*>(dh), C, qk, eps, T, st, 0, false);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> got(size_t(T * C));
            CHECK_OK(memcpy_sync(got.data(), dh, got.size() * 4, kDeviceToHost));
            // the history the multi form read must be untouched (commit is false)
            std::vector<float> hist_after(hist0.size());
            CHECK_OK(memcpy_sync(hist_after.data(), dhist, hist_after.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool hist_ok = std::memcmp(hist_after.data(), hist0.data(), hist0.size() * 4) == 0;
            std::printf("vk_vwsmall_test: gdn_conv_l2_multi history (commit false): %s\n",
                        hist_ok ? "untouched" : "*** WRITTEN ***");
            if (!hist_ok) ++g_fail;

            bool all = true;
            for (int t = 0; t < T; ++t) {
                CHECK_OK(memcpy_sync(dh, hist_t[size_t(t)].data(), hist_t[size_t(t)].size() * 4, kHostToDevice));
                CHECK_OK(memset_device(dht, 0, size_t(C) * 4));
                fused_gdn_conv_l2(static_cast<float*>(dh), static_cast<const float*>(dqkv) + size_t(t) * C,
                                  static_cast<const float*>(dw), static_cast<float*>(dht), C, qk, eps, st);
                CHECK_OK(stream_synchronize(st));
                std::vector<float> one(static_cast<size_t>(C));
                CHECK_OK(memcpy_sync(one.data(), dht, one.size() * 4, kDeviceToHost));
                const bool ok = std::memcmp(one.data(), got.data() + size_t(t * C), one.size() * 4) == 0;
                all = all && ok;
                ++g_checks;
                if (!ok) {
                    std::printf("vk_vwsmall_test: gdn_conv_l2_multi token %d *** DIFFERS *** from the per-token read\n", t);
                    ++g_fail;
                }
            }
            std::printf("vk_vwsmall_test: gdn_conv_l2_multi: 4 tokens %s fused_gdn_conv_l2 per token\n",
                        all ? "bitwise" : "*** DIFFER FROM ***");

            // commit (one token): the history keeps it - [h1, h2, x_0]
            CHECK_OK(memcpy_sync(dhist, hist0.data(), hist0.size() * 4, kHostToDevice));
            gdn_conv_l2_multi(static_cast<const float*>(dhist), static_cast<const float*>(dqkv),
                              static_cast<const float*>(dw), static_cast<float*>(dh), C, qk, eps, 1, st, 0, true);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> hc(hist0.size());
            CHECK_OK(memcpy_sync(hc.data(), dhist, hc.size() * 4, kDeviceToHost));
            bool cok = true;
            for (int c = 0; c < C; ++c) {
                cok = cok && hc[size_t(c * 3)] == hist0[size_t(c * 3 + 1)] &&
                      hc[size_t(c * 3 + 1)] == hist0[size_t(c * 3 + 2)] &&
                      hc[size_t(c * 3 + 2)] == qkv[size_t(c)];
            }
            ++g_checks;
            std::printf("vk_vwsmall_test: gdn_conv_l2_multi commit: history %s [h1, h2, x_0]\n",
                        cok ? "is exactly" : "*** IS NOT ***");
            if (!cok) ++g_fail;

            // gdn_conv_commit with n_keep = 3: the last three of [hist | x_0 .. x_2]
            CHECK_OK(memcpy_sync(dhist, hist0.data(), hist0.size() * 4, kHostToDevice));
            int32_t n_keep = 3;
            void* dnk = dev_alloc(4);
            CHECK(dnk);
            if (dnk) {
                CHECK_OK(memcpy_sync(dnk, &n_keep, 4, kHostToDevice));
                gdn_conv_commit(static_cast<float*>(dhist), static_cast<const float*>(dqkv), C,
                                static_cast<const int32_t*>(dnk), st);
                CHECK_OK(stream_synchronize(st));
                CHECK_OK(memcpy_sync(hc.data(), dhist, hc.size() * 4, kDeviceToHost));
                bool kok = true;
                for (int c = 0; c < C; ++c)
                    for (int j = 0; j < 3; ++j) {
                        const int src = n_keep + j;   // into [hist(3) | x_0 ..]
                        const float want = src < 3 ? hist0[size_t(c * 3 + src)] : qkv[size_t((src - 3) * C + c)];
                        kok = kok && hc[size_t(c * 3 + j)] == want;
                    }
                ++g_checks;
                std::printf("vk_vwsmall_test: gdn_conv_commit (n_keep 3): history %s the last three inputs\n",
                            kok ? "is exactly" : "*** IS NOT ***");
                if (!kok) ++g_fail;
                CHECK_OK(free_device(dnk));
            }
        }
        for (void* p : {dqkv, dw, dh, dhist, dhref, dht}) if (p) CHECK_OK(free_device(p));
    }


    // ---- 8. gdn_step_norm_multi: three tokens of a window against three fused_gdn_step_norm calls, the state
    //         advancing between them.  n_keep null leaves the window's state alone; with 3 it commits.
    {
        const int h_k = 16, h_v = 48, S = 128, T = 3;
        const int C = S * (2 * h_k + h_v), value_dim = S * h_v;
        const float eps = 1e-6f;
        std::vector<float> hbuf = payload(size_t(T) * C), gate = payload(size_t(T * h_v)),
                           beta = payload(size_t(T * h_v)), z = payload(size_t(T) * value_dim),
                           gamma = payload(size_t(S)), state0 = payload(size_t(S) * h_v * S);
        for (auto& v : beta) v = std::fabs(v);   // a sigmoid argument's sign is fine either way; keep it finite
        std::vector<float> y_multi(size_t(T) * value_dim), y_ref(size_t(T) * value_dim);

        void* dh = dev_alloc(hbuf.size() * 4);
        void* dg = dev_alloc(gate.size() * 4);
        void* db = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dst = dev_alloc(state0.size() * 4);
        void* dstr = dev_alloc(state0.size() * 4);
        void* dy = dev_alloc(y_multi.size() * 4);
        void* dyr = dev_alloc(y_ref.size() * 4);
        CHECK(dh && dg && db && dz && dgm && dst && dstr && dy && dyr);
        if (dh && dg && db && dz && dgm && dst && dstr && dy && dyr) {
            CHECK_OK(memcpy_sync(dh, hbuf.data(), hbuf.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dg, gate.data(), gate.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(db, beta.data(), beta.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dz, z.data(), z.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dgm, gamma.data(), gamma.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dst, state0.data(), state0.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dstr, state0.data(), state0.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dy, 0xCD, y_multi.size() * 4));
            CHECK_OK(memset_device(dyr, 0xCD, y_ref.size() * 4));

            // the reference: T per-token calls, the state advancing
            for (int t = 0; t < T; ++t)
                fused_gdn_step_norm(static_cast<float*>(dstr), static_cast<const float*>(dh) + size_t(t) * C,
                                    static_cast<const float*>(dh) + size_t(t) * C + S * h_k,
                                    static_cast<const float*>(dh) + size_t(t) * C + 2 * S * h_k,
                                    static_cast<const float*>(dg) + size_t(t) * h_v,
                                    static_cast<const float*>(db) + size_t(t) * h_v,
                                    static_cast<const float*>(dz) + size_t(t) * value_dim,
                                    static_cast<const float*>(dgm), eps, static_cast<float*>(dyr) + size_t(t) * value_dim,
                                    h_k, h_v, st);
            CHECK_OK(stream_synchronize(st));

            // the window's form: n_keep null, the state read and left alone
            gdn_step_norm_multi(static_cast<float*>(dst), static_cast<const float*>(dh), C, static_cast<const float*>(dg),
                                static_cast<const float*>(db), static_cast<const float*>(dz),
                                static_cast<const float*>(dgm), eps, static_cast<float*>(dy), h_k, h_v, T, nullptr, st);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> gm(y_multi.size()), gr(y_ref.size()), s_after(state0.size());
            CHECK_OK(memcpy_sync(gm.data(), dy, gm.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(gr.data(), dyr, gr.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(s_after.data(), dst, s_after.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool yok = std::memcmp(gm.data(), gr.data(), gm.size() * 4) == 0;
            std::printf("vk_vwsmall_test: gdn_step_norm_multi: 3 tokens %s fused_gdn_step_norm per token\n",
                        yok ? "bitwise" : "*** DIFFER FROM ***");
            if (!yok) ++g_fail;
            ++g_checks;
            const bool s_ok = std::memcmp(s_after.data(), state0.data(), s_after.size() * 4) == 0;
            std::printf("vk_vwsmall_test: gdn_step_norm_multi state (n_keep null): %s\n",
                        s_ok ? "untouched" : "*** WRITTEN ***");
            if (!s_ok) ++g_fail;

            // the commit: 3 tokens, the state written - and equal to the reference's after its three calls
            int32_t n_keep = 3;
            void* dk = dev_alloc(4);
            CHECK(dk);
            if (dk) {
                CHECK_OK(memcpy_sync(dk, &n_keep, 4, kHostToDevice));
                CHECK_OK(memcpy_sync(dst, state0.data(), state0.size() * 4, kHostToDevice));
                gdn_step_norm_multi(static_cast<float*>(dst), static_cast<const float*>(dh), C,
                                    static_cast<const float*>(dg), static_cast<const float*>(db),
                                    static_cast<const float*>(dz), static_cast<const float*>(dgm), eps,
                                    static_cast<float*>(dy), h_k, h_v, T, static_cast<const int32_t*>(dk), st);
                CHECK_OK(stream_synchronize(st));
                std::vector<float> s_commit(state0.size()), s_ref(state0.size());
                CHECK_OK(memcpy_sync(s_commit.data(), dst, s_commit.size() * 4, kDeviceToHost));
                CHECK_OK(memcpy_sync(s_ref.data(), dstr, s_ref.size() * 4, kDeviceToHost));
                ++g_checks;
                const bool cok = std::memcmp(s_commit.data(), s_ref.data(), s_commit.size() * 4) == 0;
                std::printf("vk_vwsmall_test: gdn_step_norm_multi commit (n_keep 3): state %s the three calls'\n",
                            cok ? "bitwise" : "*** DIFFERS FROM ***");
                if (!cok) ++g_fail;
                CHECK_OK(free_device(dk));
            }
        }
        for (void* p : {dh, dg, db, dz, dgm, dst, dstr, dy, dyr}) if (p) CHECK_OK(free_device(p));
    }


    // ---- 8b. gdn_step_norm_multi over a long window's second token group: 12 tokens (past the 8 rows of a group) from
    //          the untouched state, outputs from token 8 on - what verify's split window launches (an MTP or lookup
    //          window of 12).  Rows 8..11 equal 12 per-token calls; rows 0..7 are not written.
    {
        const int h_k = 16, h_v = 48, S = 128, T = 12, T0 = 8;
        const int C = S * (2 * h_k + h_v), value_dim = S * h_v;
        const float eps = 1e-6f;
        std::vector<float> hbuf = payload(size_t(T) * C), gate = payload(size_t(T * h_v)),
                           beta = payload(size_t(T * h_v)), z = payload(size_t(T) * value_dim),
                           gamma = payload(size_t(S)), state0 = payload(size_t(S) * h_v * S);
        for (auto& v : beta) v = std::fabs(v);
        for (auto& v : gate) v = -std::fabs(v);   // a decay (exp(gate) <= 1) keeps twelve steps finite
        void* dh = dev_alloc(hbuf.size() * 4);
        void* dg = dev_alloc(gate.size() * 4);
        void* db = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(z.size() * 4);
        void* dgm = dev_alloc(gamma.size() * 4);
        void* dst = dev_alloc(state0.size() * 4);
        void* dstr = dev_alloc(state0.size() * 4);
        void* dy = dev_alloc(size_t(T) * value_dim * 4);
        void* dyr = dev_alloc(size_t(T) * value_dim * 4);
        CHECK(dh && dg && db && dz && dgm && dst && dstr && dy && dyr);
        if (dh && dg && db && dz && dgm && dst && dstr && dy && dyr) {
            CHECK_OK(memcpy_sync(dh, hbuf.data(), hbuf.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dg, gate.data(), gate.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(db, beta.data(), beta.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dz, z.data(), z.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dgm, gamma.data(), gamma.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dst, state0.data(), state0.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dstr, state0.data(), state0.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dy, 0xCD, size_t(T) * value_dim * 4));
            CHECK_OK(memset_device(dyr, 0xCD, size_t(T) * value_dim * 4));
            for (int t = 0; t < T; ++t)
                fused_gdn_step_norm(static_cast<float*>(dstr), static_cast<const float*>(dh) + size_t(t) * C,
                                    static_cast<const float*>(dh) + size_t(t) * C + S * h_k,
                                    static_cast<const float*>(dh) + size_t(t) * C + 2 * S * h_k,
                                    static_cast<const float*>(dg) + size_t(t) * h_v,
                                    static_cast<const float*>(db) + size_t(t) * h_v,
                                    static_cast<const float*>(dz) + size_t(t) * value_dim,
                                    static_cast<const float*>(dgm), eps, static_cast<float*>(dyr) + size_t(t) * value_dim,
                                    h_k, h_v, st);
            CHECK_OK(stream_synchronize(st));
            gdn_step_norm_multi(static_cast<float*>(dst), static_cast<const float*>(dh), C, static_cast<const float*>(dg),
                                static_cast<const float*>(db), static_cast<const float*>(dz),
                                static_cast<const float*>(dgm), eps, static_cast<float*>(dy), h_k, h_v, T, nullptr, st, T0);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> gm(size_t(T) * value_dim), gr(size_t(T) * value_dim), s_after(state0.size());
            CHECK_OK(memcpy_sync(gm.data(), dy, gm.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(gr.data(), dyr, gr.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(s_after.data(), dst, s_after.size() * 4, kDeviceToHost));
            const size_t tail = size_t(T - T0) * value_dim, head = size_t(T0) * value_dim;
            ++g_checks;
            const bool yok = std::memcmp(gm.data() + head, gr.data() + head, tail * 4) == 0;
            std::printf("vk_vwsmall_test: gdn_step_norm_multi 12-token window from token 8: rows 8..11 %s fused_gdn_step_norm\n",
                        yok ? "bitwise" : "*** DIFFER FROM ***");
            if (!yok) ++g_fail;
            ++g_checks;
            bool untouched = true;
            const uint32_t fill = 0xCDCDCDCDu;
            for (size_t i = 0; i < head && untouched; ++i) untouched = std::memcmp(&gm[i], &fill, 4) == 0;
            std::printf("vk_vwsmall_test: gdn_step_norm_multi 12-token window: rows 0..7 %s, state %s\n",
                        untouched ? "untouched" : "*** WRITTEN ***",
                        std::memcmp(s_after.data(), state0.data(), s_after.size() * 4) == 0 ? "untouched" : "*** WRITTEN ***");
            if (!untouched || std::memcmp(s_after.data(), state0.data(), s_after.size() * 4) != 0) ++g_fail;
        }
        for (void* p : {dh, dg, db, dz, dgm, dst, dstr, dy, dyr}) if (p) CHECK_OK(free_device(p));
    }


    // ---- 9. rebase_ptrs: the resident experts' address table (the caller's table wins where it has an entry)
    {
        const int32_t n = 3;
        const int64_t blob_bytes = 34;
        const unsigned long long alt = 0xAAAA0000ull;
        void* dbase = dev_alloc(64);
        void* dptr = dev_alloc(3 * 8);
        void* dptr2 = dev_alloc(3 * 8);
        void* dn = dev_alloc(4);
        void* dalt = dev_alloc(3 * 8);
        CHECK(dbase && dptr && dptr2 && dn && dalt);
        if (dbase && dptr && dptr2 && dn && dalt) {
            CHECK_OK(memcpy_sync(dn, &n, 4, kHostToDevice));
            const unsigned long long alts[3] = {0ull, alt, 0ull};
            CHECK_OK(memcpy_sync(dalt, alts, 3 * 8, kHostToDevice));
            uint64_t base_addr = 0;
            CHECK(device_address(dbase, &base_addr));
            const unsigned long long want0[3] = {base_addr, base_addr + 34, base_addr + 68};
            const unsigned long long want2[3] = {base_addr, alt, base_addr + 68};
            rebase_ptrs(static_cast<unsigned long long*>(dptr), static_cast<const int32_t*>(dn),
                        static_cast<uint8_t*>(dbase), blob_bytes, st);
            rebase_ptrs(static_cast<unsigned long long*>(dptr2), static_cast<const int32_t*>(dn),
                        static_cast<uint8_t*>(dbase), blob_bytes, st, static_cast<const unsigned long long*>(dalt));
            CHECK_OK(stream_synchronize(st));
            unsigned long long g0[3] = {0, 0, 0}, g2[3] = {0, 0, 0};
            CHECK_OK(memcpy_sync(g0, dptr, 3 * 8, kDeviceToHost));
            CHECK_OK(memcpy_sync(g2, dptr2, 3 * 8, kDeviceToHost));
            ++g_checks;
            const bool ok = std::memcmp(g0, want0, 3 * 8) == 0 && std::memcmp(g2, want2, 3 * 8) == 0;
            std::printf("vk_vwsmall_test: rebase_ptrs: base + k*%lld %s, the caller's table overrides %s\n",
                        (long long) blob_bytes, std::memcmp(g0, want0, 3 * 8) == 0 ? "exact" : "*** WRONG ***",
                        std::memcmp(g2, want2, 3 * 8) == 0 ? "exact" : "*** WRONG ***");
            if (!ok) ++g_fail;
        }
        for (void* p : {dbase, dptr, dptr2, dn, dalt}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 10. row_top_prob: the window's picked-token probability (verify_kernels.cu's one-block kernel).
    //      The reference is a float32 transcription of the kernel's own order - 1,024 strided partials, the
    //      32-lane xor tree, the 32 warp sums added ascending - so the only difference left is `exp`.
    {
        auto ref_top = [](const std::vector<float>& logits, int nv, int row, int id) {
            const float* l = &logits[size_t(row) * size_t(nv)];
            const float m = l[size_t(id)];
            float part[32];
            for (int w = 0; w < 32; ++w) {
                float lane[32], next[32];
                for (int t = 0; t < 32; ++t) {
                    float s = 0.0f;
                    for (int i = w * 32 + t; i < nv; i += 1024) s += std::exp(l[size_t(i)] - m);
                    lane[t] = s;
                }
                for (int o = 16; o > 0; o >>= 1) {
                    for (int t = 0; t < 32; ++t) next[t] = lane[t] + lane[t ^ o];
                    std::memcpy(lane, next, sizeof lane);
                }
                part[w] = lane[0];
            }
            float tot = 0.0f;
            for (int w = 0; w < 32; ++w) tot += part[w];
            return 1.0f / tot;
        };
        auto run = [&](int nv, int rows, const char* label, bool overflow_row) {
            std::vector<float> logits(size_t(nv) * size_t(rows), 0.0f);
            g_seed = 77;
            for (auto& x : logits) x = unit() * 20.0f;
            std::vector<int32_t> ids(size_t(rows), 0);
            for (int r = 0; r < rows; ++r) ids[size_t(r)] = int32_t((unsigned(r) * 7919u + 13u) % unsigned(nv));
            if (overflow_row && rows > 0)   // the pick far below the row's maximum: exp overflows, probs 0
                logits[size_t(rows - 1) * size_t(nv) + size_t(ids[size_t(rows - 1)])] = -200.0f;

            void* dl = dev_alloc(logits.size() * 4);
            void* di = dev_alloc(ids.size() * 4);
            void* dp = dev_alloc(size_t(rows) * 4);
            void* dp2 = dev_alloc(size_t(rows) * 4);
            CHECK(dl && di && dp && dp2);
            if (dl && di && dp && dp2) {
                CHECK_OK(memcpy_sync(dl, logits.data(), logits.size() * 4, kHostToDevice));
                CHECK_OK(memcpy_sync(di, ids.data(), ids.size() * 4, kHostToDevice));
                CHECK_OK(memset_device(dp, 0xCD, size_t(rows) * 4));
                CHECK_OK(memset_device(dp2, 0xCD, size_t(rows) * 4));
                row_top_prob(static_cast<const float*>(dl), rows, nv, static_cast<const int32_t*>(di),
                             static_cast<float*>(dp), st);
                row_top_prob_split(static_cast<const float*>(dl), rows, nv, static_cast<const int32_t*>(di),
                                   static_cast<float*>(dp2), nullptr, st);
                CHECK_OK(stream_synchronize(st));
                std::vector<float> got(size_t(rows), 0.0f), got2(size_t(rows), 0.0f);
                CHECK_OK(memcpy_sync(got.data(), dp, got.size() * 4, kDeviceToHost));
                CHECK_OK(memcpy_sync(got2.data(), dp2, got2.size() * 4, kDeviceToHost));
                double worst = 0.0;
                bool ok = true;
                for (int r = 0; r < rows; ++r) {
                    const float want = ref_top(logits, nv, r, ids[size_t(r)]);
                    if (want == 0.0f) {
                        ok = ok && got[size_t(r)] == 0.0f;   // the overflow row: 1/inf is 0 on both sides
                        continue;
                    }
                    const double rel = std::fabs(double(got[size_t(r)] - want)) / double(want);
                    worst = std::max(worst, rel);
                    ok = ok && rel <= 1e-4;
                }
                ++g_checks;
                std::printf("vk_vwsmall_test: row_top_prob %s (%d rows x %d vocab): worst rel %.2e, %s\n", label,
                            rows, nv, worst, ok ? "within 1e-4" : "*** DIFFERS ***");
                if (!ok) ++g_fail;
                ++g_checks;
                const bool same = std::memcmp(got.data(), got2.data(), got.size() * 4) == 0;
                std::printf("vk_vwsmall_test: row_top_prob_split %s: %s the one-block call\n", label,
                            same ? "bitwise" : "*** DIFFERS FROM ***");
                if (!same) ++g_fail;
            }
            for (void* p : {dl, di, dp, dp2}) if (p) CHECK_OK(free_device(p));
        };
        CHECK(row_top_prob_scratch_bytes(8) == 0);   // no split kernel: no per-row scratch (CUDA's #else)
        run(4096, 4, "small", false);
        run(248320, 3, "the model's vocab", true);
    }

    // ---- 11. logits_nonfinite_rows: #879's guard, into a device buffer and into PINNED HOST (the window's
    //      own array, which the CPU reads after the window with no copy)
    {
        const int rows = 3, n = 1000;   // per_block 63: block 0 is 0..62, block 4 is 252..314, block 15 is 945..999
        std::vector<float> logits(size_t(rows) * size_t(n), 0.5f);
        logits[size_t(0) * size_t(n) + 5] = std::numeric_limits<float>::quiet_NaN();
        logits[size_t(0) * size_t(n) + 999] = std::numeric_limits<float>::infinity();
        logits[size_t(1) * size_t(n) + 300] = -std::numeric_limits<float>::infinity();
        std::vector<uint32_t> want(size_t(rows) * size_t(kNonfiniteBlocks), 0u);
        want[0] = 1u;                            // row 0, block 0 (the NaN at index 5)
        want[15] = 1u;                           // row 0, block 15 (the +inf at index 999)
        want[size_t(kNonfiniteBlocks) + 4] = 1u; // row 1, block 4 (the -inf at index 300)
        void* dl = dev_alloc(logits.size() * 4);
        void* dflags = dev_alloc(want.size() * 4);
        uint32_t* hflags = nullptr;
        CHECK_OK(host_alloc(&hflags, want.size() * 4, kHostAllocMapped));
        CHECK(dl && dflags && hflags);
        if (dl && dflags && hflags) {
            CHECK_OK(memcpy_sync(dl, logits.data(), logits.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dflags, 0xCD, want.size() * 4));
            std::fill(hflags, hflags + want.size(), 0xCDCDCDCDu);
            logits_nonfinite_rows(static_cast<const float*>(dl), rows, n, static_cast<uint32_t*>(dflags), st);
            logits_nonfinite_rows(static_cast<const float*>(dl), rows, n, hflags, st);
            CHECK_OK(stream_synchronize(st));
            std::vector<uint32_t> got(want.size(), 0u);
            CHECK_OK(memcpy_sync(got.data(), dflags, got.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool dev_ok = std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
            const bool host_ok = std::memcmp(hflags, want.data(), want.size() * 4) == 0;   // the alias: no copy
            std::printf("vk_vwsmall_test: logits_nonfinite (%d rows x %d): device flags %s, pinned-host flags %s\n",
                        rows, n, dev_ok ? "exact" : "*** WRONG ***", host_ok ? "exact" : "*** WRONG ***");
            if (!dev_ok) {
                for (size_t i = 0; i < got.size(); ++i)
                    if (got[i] != want[i])
                        std::printf("   flag %zu (row %zu block %zu): device %u, want %u\n", i, i / 16, i % 16,
                                    got[i], want[i]);
            }
            if (!dev_ok || !host_ok) ++g_fail;
        }
        if (hflags) CHECK_OK(free_host(hflags));
        for (void* p : {dl, dflags}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 12. gdn_commit_layers: the commit's TWO batched launches (the conv history and the state-only
    //      recurrence) over the window's GDN layers, against the per-layer calls - the CUDA file's own contract
    //      ("only its state-only kernel is batched here").  Plus its FALSE answers, which make verify.cpp run
    //      the per-layer loop instead.
    {
        const int h_k = 16, h_v = 48, S = 128, T = 4, L = 2;
        const int C = S * (2 * h_k + h_v);
        const int64_t conv_off = (int64_t) S * h_v * S;            // the recurrence state precedes the history
        const int64_t conv_len = (int64_t) 3 * C;
        const int64_t state_stride = conv_off + conv_len;          // floats per layer
        const float eps = 1e-6f;
        std::vector<float> state0 = payload(size_t(L * state_stride));
        std::vector<float> qkv = payload(size_t(L) * size_t(T) * size_t(C));
        std::vector<float> hbuf = payload(size_t(L) * size_t(T) * size_t(C));
        std::vector<float> gate = payload(size_t(L) * size_t(T) * size_t(h_v));
        std::vector<float> beta = payload(size_t(L) * size_t(T) * size_t(h_v));
        for (auto& v : beta) v = std::fabs(v);

        void* dstate_a = dev_alloc(state0.size() * 4);
        void* dstate_b = dev_alloc(state0.size() * 4);
        void* dq = dev_alloc(qkv.size() * 4);
        void* dh2 = dev_alloc(hbuf.size() * 4);
        void* dga = dev_alloc(gate.size() * 4);
        void* dbe = dev_alloc(beta.size() * 4);
        void* dz = dev_alloc(size_t(S) * h_v * S * 4);
        void* dgm = dev_alloc(size_t(S) * 4);
        void* dy = dev_alloc(size_t(T) * size_t(S) * size_t(h_v) * 4);
        void* dn = dev_alloc(4);   // n_keep is read by the kernels, so it is device memory
        void* dnk = dev_alloc(4);
        CHECK(dstate_a && dstate_b && dq && dh2 && dga && dbe && dz && dgm && dy && dn && dnk);
        if (dstate_a && dstate_b && dq && dh2 && dga && dbe && dz && dgm && dy && dn && dnk) {
            const int32_t keep = 2;
            CHECK_OK(memcpy_sync(dn, &keep, 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dnk, &keep, 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dstate_a, state0.data(), state0.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dstate_b, state0.data(), state0.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dq, qkv.data(), qkv.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dh2, hbuf.data(), hbuf.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dga, gate.data(), gate.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dbe, beta.data(), beta.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dz, std::vector<float>(size_t(S) * h_v * S, 0.0f).data(),
                                 size_t(S) * h_v * S * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dgm, std::vector<float>(size_t(S), 1.0f).data(), size_t(S) * 4, kHostToDevice));
            CHECK_OK(memset_device(dy, 0xCD, size_t(T) * size_t(S) * size_t(h_v) * 4));

            const bool batched = gdn_commit_layers(
                static_cast<float*>(dstate_a), state_stride, conv_off, static_cast<const float*>(dq),
                (int64_t) T * C, static_cast<const float*>(dh2), (int64_t) T * C, static_cast<const float*>(dga),
                static_cast<const float*>(dbe), (int64_t) T * h_v, C, h_k, h_v, T, L,
                static_cast<const int32_t*>(dn), st);
            ++g_checks;
            std::printf("vk_vwsmall_test: gdn_commit_layers answers true for the window's shape: %s\n",
                        batched ? "yes" : "*** NO ***");
            if (!batched) ++g_fail;

            // the per-layer reference: the conv commit and the window's state-only step commit, layer by layer
            for (int l = 0; l < L; ++l)
                gdn_conv_commit(static_cast<float*>(dstate_b) + size_t(l) * size_t(state_stride) + size_t(conv_off),
                                static_cast<const float*>(dq) + size_t(l) * size_t(T) * size_t(C), C,
                                static_cast<const int32_t*>(dnk), st);
            for (int l = 0; l < L; ++l)
                gdn_step_norm_multi(static_cast<float*>(dstate_b) + size_t(l) * size_t(state_stride),
                                    static_cast<const float*>(dh2) + size_t(l) * size_t(T) * size_t(C), C,
                                    static_cast<const float*>(dga) + size_t(l) * size_t(T) * size_t(h_v),
                                    static_cast<const float*>(dbe) + size_t(l) * size_t(T) * size_t(h_v),
                                    static_cast<const float*>(dz), static_cast<const float*>(dgm), eps,
                                    static_cast<float*>(dy), h_k, h_v, T, static_cast<const int32_t*>(dnk), st, 0,
                                    nullptr);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> sa(state0.size()), sb(state0.size());
            CHECK_OK(memcpy_sync(sa.data(), dstate_a, sa.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(sb.data(), dstate_b, sb.size() * 4, kDeviceToHost));
            ++g_checks;
            const bool same = std::memcmp(sa.data(), sb.data(), sa.size() * 4) == 0;
            std::printf("vk_vwsmall_test: gdn_commit_layers (%d layers, n_keep 2): state %s the per-layer commits\n", L,
                        same ? "bitwise" : "*** DIFFERS FROM ***");
            if (!same) ++g_fail;

            // its false answers: a null n_keep, a bad head ratio, a layer count past the grid, and a window past
            // kVerifyLongT.  Each must leave the caller on the per-layer path, not launch something.
            ++g_checks;
            const bool no_keep = gdn_commit_layers(static_cast<float*>(dstate_a), state_stride, conv_off,
                                                   static_cast<const float*>(dq), (int64_t) T * C,
                                                   static_cast<const float*>(dh2), (int64_t) T * C,
                                                   static_cast<const float*>(dga), static_cast<const float*>(dbe),
                                                   (int64_t) T * h_v, C, h_k, h_v, T, L, nullptr, st);
            const bool bad_heads = gdn_commit_layers(static_cast<float*>(dstate_a), state_stride, conv_off,
                                                     static_cast<const float*>(dq), (int64_t) T * C,
                                                     static_cast<const float*>(dh2), (int64_t) T * C,
                                                     static_cast<const float*>(dga), static_cast<const float*>(dbe),
                                                     (int64_t) T * h_v, C, h_k, h_v - 1, T, L, static_cast<const int32_t*>(dn), st);
            const bool bad_layers = gdn_commit_layers(static_cast<float*>(dstate_a), state_stride, conv_off,
                                                      static_cast<const float*>(dq), (int64_t) T * C,
                                                      static_cast<const float*>(dh2), (int64_t) T * C,
                                                      static_cast<const float*>(dga), static_cast<const float*>(dbe),
                                                      (int64_t) T * h_v, C, h_k, h_v, T, 65536, static_cast<const int32_t*>(dn), st);
            const bool bad_window = gdn_commit_layers(static_cast<float*>(dstate_a), state_stride, conv_off,
                                                      static_cast<const float*>(dq), (int64_t) T * C,
                                                      static_cast<const float*>(dh2), (int64_t) T * C,
                                                      static_cast<const float*>(dga), static_cast<const float*>(dbe),
                                                      (int64_t) T * h_v, C, h_k, h_v, kVerifyLongT + 1, L, static_cast<const int32_t*>(dn), st);
            std::printf("vk_vwsmall_test: gdn_commit_layers false answers: null n_keep %s, bad heads %s, 65536 "
                        "layers %s, window past kVerifyLongT %s\n",
                        !no_keep ? "no" : "*** YES ***", !bad_heads ? "no" : "*** YES ***",
                        !bad_layers ? "no" : "*** YES ***", !bad_window ? "no" : "*** YES ***");
            if (no_keep || bad_heads || bad_layers || bad_window) ++g_fail;
        }
        if (dn) CHECK_OK(free_device(dn));
        if (dnk) CHECK_OK(free_device(dnk));
        for (void* p : {dstate_a, dstate_b, dq, dh2, dga, dbe, dz, dgm, dy}) if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(st));
    std::printf("vk_vwsmall_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
