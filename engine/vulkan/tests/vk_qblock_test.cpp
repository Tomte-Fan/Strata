// engine/vulkan/tests/vk_qblock_test.cpp - the test for the prompt's selection: qsa_block_scores (the warp
// scorer) and qsa_block_topk (the weighted radix select), plus the tc scorer's false answer.
//
//   scores   the four indexer heads' dots against a float64 reference (the device sums four f32 products a lane,
//            CUDA's 32-lane xor tree, relu per head, then the heads' sum), with the incomplete block's +1e9 rule;
//            a tolerance, since the summation order is the device's.
//   topk     EXACT ids against a reference that walks the same rule - the largest key whose weight reaches the
//            selection width, then the cells above it in block order and cell order, the ones equal to it up to
//            the remaining budget - because a selection is discrete: one differing id is one wrong thought.
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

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

constexpr int IDX_DIM = 128, IDX_HEADS = 4, RB = 4;

uint32_t g_seed = 17;
float unit() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return float(g_seed >> 8) / float(1u << 24);
}
std::vector<float> payload(size_t n, unsigned seed) {
    g_seed = seed * 2654435761u + 1u;
    std::vector<float> v(n);
    for (auto& x : v) x = unit() * 2.0f - 1.0f;
    return v;
}

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}

// qsa_select.cu's score, in double
void ref_scores(const std::vector<float>& pooled, const std::vector<float>& dead, const std::vector<float>& q_idx,
                const std::vector<int32_t>& steps, int64_t nq, int64_t max_blocks, std::vector<double>& out) {
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int64_t n_kv = steps[size_t(qi * 4 + 1)], n_bid = steps[size_t(qi * 4 + 2)];
        for (int64_t b = 0; b <= n_bid; ++b) {
            const float* key = b == n_bid ? dead.data() : pooled.data() + b * IDX_DIM;
            double score = 0.0;
            for (int h = 0; h < IDX_HEADS; ++h) {
                double d = 0.0;
                for (int d2 = 0; d2 < IDX_DIM; ++d2)
                    d += double(key[d2]) * double(q_idx[size_t((qi * IDX_HEADS + h) * IDX_DIM + d2)]);
                score += d > 0.0 ? d : 0.0;
            }
            if (b == n_bid && (n_kv % RB) != 0) score += 1e9;
            out[size_t(qi * max_blocks + b)] = score;
        }
    }
}

// the top-k rule: the largest key whose weighted reach covers the width, then block order
void ref_topk(const std::vector<float>& scores, const std::vector<int32_t>& steps, int64_t nq, int64_t max_blocks,
              int64_t cap, std::vector<int32_t>& ids) {
    auto key = [](float s) {
        const float v = s + 0.0f;
        if (!(v == v)) return 0u;
        const uint32_t b = 0;
        (void) b;
        const uint32_t bits = [] (float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }(v);
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    };
    for (int64_t qi = 0; qi < nq; ++qi) {
        const int64_t n_kv = steps[size_t(qi * 4 + 1)], n_bid = steps[size_t(qi * 4 + 2)], width = steps[size_t(qi * 4 + 3)];
        int32_t* out = ids.data() + qi * cap;
        if (n_kv <= width) {
            for (int64_t j = 0; j < n_kv; ++j) out[j] = int32_t(j);
            continue;
        }
        auto weight = [&](int64_t b) -> int64_t { return b < n_bid ? RB : (n_kv - n_bid * RB); };
        const float* sc = scores.data() + qi * max_blocks;
        // the threshold: walk the keys from the largest down, accumulating weights
        std::vector<int64_t> blocks;
        for (int64_t b = 0; b <= n_bid; ++b)
            if (weight(b) > 0) blocks.push_back(b);
        std::stable_sort(blocks.begin(), blocks.end(), [&](int64_t a, int64_t b) { return key(sc[a]) > key(sc[b]); });
        int64_t cum = 0, thr_block = -1;
        for (int64_t b : blocks) {
            if (cum + weight(b) >= width) { thr_block = b; break; }
            cum += weight(b);
        }
        if (thr_block < 0) thr_block = blocks.empty() ? 0 : blocks.back();
        const uint32_t thr = key(sc[thr_block]);
        // `above`: the cells strictly above the threshold (the walk above stopped at the first block that reaches
        // the width, so cum is exactly them)
        int64_t above = 0;
        for (int64_t b = 0; b <= n_bid; ++b)
            if (weight(b) > 0 && key(sc[b]) > thr) above += weight(b);
        int64_t budget = width - above;
        int64_t wpos = 0;
        for (int64_t b = 0; b <= n_bid; ++b) {
            const int64_t w = weight(b);
            if (w == 0) continue;
            const uint32_t k = key(sc[b]);
            if (k > thr) {
                for (int64_t c = 0; c < w; ++c) out[wpos++] = int32_t(b * RB + c);
            } else if (k == thr) {
                for (int64_t c = 0; c < w && budget > 0; ++c, --budget) out[wpos++] = int32_t(b * RB + c);
            }
        }
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_qblock_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_qblock_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    const QsaShapes s = qsa_real_shapes();
    const int64_t cells[4] = {5, 130, 1023, 4096};
    const int64_t nq = 4;
    const int64_t max_blocks = 4096;
    const int64_t cap = qsa_selection_width(cells[3], s) + 8;

    std::vector<int32_t> steps(size_t(nq * 4));
    for (int64_t q = 0; q < nq; ++q) {
        steps[size_t(q * 4 + 0)] = int32_t(cells[q] - 1);
        steps[size_t(q * 4 + 1)] = int32_t(cells[q]);
        steps[size_t(q * 4 + 2)] = int32_t(cells[q] / RB);
        steps[size_t(q * 4 + 3)] = int32_t(qsa_selection_width(cells[q], s));
    }
    std::vector<float> pooled = payload(size_t(max_blocks + 1) * IDX_DIM, 21);
    std::vector<float> dead = payload(IDX_DIM, 22);
    std::vector<float> q_idx = payload(size_t(nq * IDX_HEADS * IDX_DIM), 23);

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    void* dpooled = dev_alloc(pooled.size() * 4);
    void* ddead = dev_alloc(dead.size() * 4);
    void* dq = dev_alloc(q_idx.size() * 4);
    void* dsteps = dev_alloc(steps.size() * 4);
    void* dscores = dev_alloc(size_t(nq * max_blocks) * 4);
    void* dids = dev_alloc(size_t(nq * cap) * 4);
    CHECK(dpooled && ddead && dq && dsteps && dscores && dids);
    if (dpooled && ddead && dq && dsteps && dscores && dids) {
        CHECK_OK(memcpy_sync(dpooled, pooled.data(), pooled.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(ddead, dead.data(), dead.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(dq, q_idx.data(), q_idx.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(dsteps, steps.data(), steps.size() * 4, kHostToDevice));
        CHECK_OK(memset_device(dscores, 0, size_t(nq * max_blocks) * 4));

        // ---- the tc scorer switched off declines, and says nothing was launched
        setenv("STRATA_VK_SEL_TILE", "0", 1);
        const bool tc = qsa_block_scores_tc(static_cast<const float*>(dpooled), static_cast<const float*>(ddead),
                                            static_cast<const float*>(dq), static_cast<const int32_t*>(dsteps), nq,
                                            max_blocks, s, static_cast<float*>(dscores), stream, 0);
        unsetenv("STRATA_VK_SEL_TILE");
        ++g_checks;
        std::printf("vk_qblock_test: qsa_block_scores_tc with STRATA_VK_SEL_TILE=0: %s\n", tc ? "*** CLAIMED A LAUNCH ***" : "false, nothing launched");
        if (tc) ++g_fail;
        {   // ---- the tiled FP32 scorer (STRATA_VK_SEL_TILE=1, qsa_score_t.comp) against the double reference
            CHECK_OK(memset_device(dscores, 0, size_t(nq * max_blocks) * 4));
            setenv("STRATA_VK_SEL_TILE", "1", 1);
            const bool ran = qsa_block_scores_tc(static_cast<const float*>(dpooled), static_cast<const float*>(ddead),
                                                 static_cast<const float*>(dq), static_cast<const int32_t*>(dsteps), nq,
                                                 max_blocks, s, static_cast<float*>(dscores), stream, cells[3] / RB + 1);
            unsetenv("STRATA_VK_SEL_TILE");
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> gt(size_t(nq * max_blocks));
            CHECK_OK(memcpy_sync(gt.data(), dscores, gt.size() * 4, kDeviceToHost));
            std::vector<double> wt(size_t(nq * max_blocks), 0.0);
            ref_scores(pooled, dead, q_idx, steps, nq, max_blocks, wt);
            double worst = 0.0, scale = 0.0;
            size_t bad = 0;
            bool flagged_ok = true;
            for (size_t i = 0; i < wt.size(); ++i)
                if (std::fabs(wt[i]) < 1e8) scale = std::max(scale, std::fabs(wt[i]));
            for (int64_t q = 0; q < nq; ++q)
                for (int64_t b = 0; b <= steps[size_t(q * 4 + 2)]; ++b) {
                    const size_t i = size_t(q * max_blocks + b);
                    if (std::fabs(wt[i]) >= 1e8) {
                        flagged_ok = flagged_ok && gt[i] > 5e8f && std::fabs((double(gt[i]) - 1e9) - (wt[i] - 1e9)) <= 256.0;
                        continue;
                    }
                    const double e = std::fabs(double(gt[i]) - wt[i]);
                    worst = std::max(worst, e);
                    if (e > 1e-4 * std::max(1e-3, scale)) ++bad;
                }
            ++g_checks;
            std::printf("vk_qblock_test: qsa_block_scores_tc (tiled FP32) 4 queries: %s, worst |err| %.3g of a %.3g scale, %zu over, "
                        "flagged blocks %s\n", ran ? "ran" : "*** DECLINED ***", worst, scale, bad, flagged_ok ? "exact" : "*** DIFFER ***");
            if (!ran || bad != 0 || !flagged_ok) ++g_fail;
        }

        // ---- the warp scorer
        const int64_t active = cells[3] / RB + 1;
        qsa_block_scores(static_cast<const float*>(dpooled), static_cast<const float*>(ddead),
                         static_cast<const float*>(dq), static_cast<const int32_t*>(dsteps), nq, max_blocks, s,
                         static_cast<float*>(dscores), stream, active);
        CHECK_OK(stream_synchronize(stream));
        std::vector<float> got(size_t(nq * max_blocks));
        CHECK_OK(memcpy_sync(got.data(), dscores, got.size() * 4, kDeviceToHost));
        std::vector<double> want(size_t(nq * max_blocks), 0.0);
        ref_scores(pooled, dead, q_idx, steps, nq, max_blocks, want);
        // the +1e9 block is a constant offset and would swamp any global scale, so the ordinary scores are held to
        // their own scale (the device's f32 order against a double sum) and the flagged block is checked exactly
        double worst = 0.0, scale = 0.0;
        size_t bad = 0, flagged = 0;
        bool flagged_ok = true;
        for (size_t i = 0; i < want.size(); ++i)
            if (std::fabs(want[i]) < 1e8) scale = std::max(scale, std::fabs(want[i]));
        for (int64_t q = 0; q < nq; ++q) {
            const int64_t n_kv = steps[size_t(q * 4 + 1)], n_bid = steps[size_t(q * 4 + 2)];
            for (int64_t b = 0; b <= n_bid; ++b) {
                const size_t i = size_t(q * max_blocks + b);
                if (std::fabs(want[i]) >= 1e8) {
                    ++flagged;
                    // the flag is added in f32, where 1e9 has a 64-wide ulp: what must survive is the *offset*,
                    // within a few ulps of the sum, and the flag itself
                    flagged_ok = flagged_ok && got[i] > 5e8f &&
                                 std::fabs((double(got[i]) - 1e9) - (want[i] - 1e9)) <= 256.0;
                    continue;
                }
                const double e = std::fabs(double(got[i]) - want[i]);
                worst = std::max(worst, e);
                if (e > 1e-4 * std::max(1e-3, scale)) ++bad;
            }
        }
        ++g_checks;
        std::printf("vk_qblock_test: qsa_block_scores 4 queries (cells 5/130/1023/4096): worst |err| %.3g of a %.3g "
                    "scale, %zu over, the %zu flagged blocks %s\n",
                    worst, scale, bad, flagged, flagged_ok ? "exact" : "*** DIFFER ***");
        if (bad != 0 || !flagged_ok) ++g_fail;
        {   // the other scorer form (STRATA_VK_SEL_Q8: the query in registers, or read again a block): the same bits
            const char* was = std::getenv("STRATA_VK_SEL_Q8");
            const bool q8_now = !(was != nullptr && was[0] == '0');
            setenv("STRATA_VK_SEL_Q8", q8_now ? "0" : "1", 1);
            CHECK_OK(memset_device(dscores, 0xCD, got.size() * 4));
            qsa_block_scores(static_cast<const float*>(dpooled), static_cast<const float*>(ddead),
                             static_cast<const float*>(dq), static_cast<const int32_t*>(dsteps), nq, max_blocks, s,
                             static_cast<float*>(dscores), stream, active);
            CHECK_OK(stream_synchronize(stream));
            if (was) setenv("STRATA_VK_SEL_Q8", was, 1); else unsetenv("STRATA_VK_SEL_Q8");
            std::vector<float> got2(got.size());
            CHECK_OK(memcpy_sync(got2.data(), dscores, got2.size() * 4, kDeviceToHost));
            size_t diff = 0;
            for (int64_t q = 0; q < nq; ++q)
                for (int64_t b = 0; b <= steps[size_t(q * 4 + 2)] && b < max_blocks; ++b) {
                    const size_t i = size_t(q * max_blocks + b);
                    diff += std::memcmp(&got[i], &got2[i], 4) != 0;
                }
            ++g_checks;
            std::printf("vk_qblock_test: qsa_block_scores, a warp a query (8 blocks) against a warp a block: %zu scores differ: %s\n",
                        diff, diff == 0 ? "bitwise" : "*** DIFFERENT ***");
            if (diff != 0) ++g_fail;
            CHECK_OK(memcpy_sync(dscores, got.data(), got.size() * 4, kHostToDevice));   // the topk below reads these
        }

        // ---- the radix select, EXACT
        CHECK_OK(memset_device(dids, 0xCD, size_t(nq * cap) * 4));
        qsa_block_topk(static_cast<const float*>(dscores), static_cast<const int32_t*>(dsteps), nq, max_blocks, cap, s,
                       static_cast<int32_t*>(dids), stream, active);
        CHECK_OK(stream_synchronize(stream));
        std::vector<int32_t> gids(size_t(nq * cap), 0), wids(size_t(nq * cap), -1);
        CHECK_OK(memcpy_sync(gids.data(), dids, gids.size() * 4, kDeviceToHost));
        ref_topk(got, steps, nq, max_blocks, cap, wids);
        bool all = true;
        for (int64_t q = 0; q < nq; ++q) {
            const int64_t width = steps[size_t(q * 4 + 3)];
            size_t diff = 0;
            for (int64_t j = 0; j < width; ++j)
                if (gids[size_t(q * cap + j)] != wids[size_t(q * cap + j)]) ++diff;
            // the cells past the width must be untouched
            bool tail = true;
            for (int64_t j = width; j < cap; ++j)
                tail = tail && gids[size_t(q * cap + j)] == int32_t(0xCDCDCDCDu);   // the canary the buffer was set to
            ++g_checks;
            std::printf("vk_qblock_test: qsa_block_topk query %lld (%lld cells, width %lld): %s, tail %s\n",
                        (long long) q, (long long) cells[q], (long long) width,
                        diff == 0 ? "ids exact" : "*** DIFFER ***", tail ? "untouched" : "*** WRITTEN ***");
            if (diff != 0 || !tail) all = false;
        }
        if (!all) ++g_fail;
    }
    CHECK_OK(stream_destroy(stream));
    for (void* p : {dpooled, ddead, dq, dsteps, dscores, dids}) if (p) CHECK_OK(free_device(p));

    {   // the radix select on many queries with ties (scores on a coarse grid), both forms of its scans
        // (STRATA_VK_TOPK_SCAN 1 / 0) against the host reference: EXACT ids
        const int64_t nq2 = 96, mb2 = 4096;
        std::vector<int32_t> st2(size_t(nq2 * 4));
        int64_t cap2 = 0;
        for (int64_t q = 0; q < nq2; ++q) {
            const int64_t n = 2100 + q * 151 % 14000;   // past the width: the radix path
            st2[size_t(q * 4 + 0)] = int32_t(n - 1);
            st2[size_t(q * 4 + 1)] = int32_t(n);
            st2[size_t(q * 4 + 2)] = int32_t(n / RB);
            st2[size_t(q * 4 + 3)] = int32_t(qsa_selection_width(n, s));
            cap2 = std::max<int64_t>(cap2, qsa_selection_width(n, s) + 8);
        }
        std::vector<float> sc2(size_t(nq2 * mb2));
        uint32_t r = 12345u;
        for (auto& v : sc2) {
            r = r * 1664525u + 1013904223u;
            v = float(int((r >> 8) % 64u) - 8) * 0.25f;   // 64 levels, many ties, some negative
        }
        Stream stream = nullptr;
        CHECK_OK(stream_create(&stream));
        void* ds = dev_alloc(sc2.size() * 4);
        void* dst = dev_alloc(st2.size() * 4);
        void* di = dev_alloc(size_t(nq2 * cap2) * 4);
        CHECK(ds && dst && di);
        if (ds && dst && di) {
            CHECK_OK(memcpy_sync(ds, sc2.data(), sc2.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dst, st2.data(), st2.size() * 4, kHostToDevice));
            std::vector<int32_t> want(size_t(nq2 * cap2), -1);
            ref_topk(sc2, st2, nq2, mb2, cap2, want);
            for (const char* mode : {"1", "0"}) {
                setenv("STRATA_VK_TOPK_SCAN", mode, 1);
                CHECK_OK(memset_device(di, 0xCD, size_t(nq2 * cap2) * 4));
                qsa_block_topk(static_cast<const float*>(ds), static_cast<const int32_t*>(dst), nq2, mb2, cap2, s,
                               static_cast<int32_t*>(di), stream, 0);
                CHECK_OK(stream_synchronize(stream));
                std::vector<int32_t> got(size_t(nq2 * cap2));
                CHECK_OK(memcpy_sync(got.data(), di, got.size() * 4, kDeviceToHost));
                size_t diff = 0;
                for (int64_t q = 0; q < nq2; ++q)
                    for (int64_t j = 0; j < st2[size_t(q * 4 + 3)]; ++j) diff += got[size_t(q * cap2 + j)] != want[size_t(q * cap2 + j)];
                ++g_checks;
                std::printf("vk_qblock_test: qsa_block_topk %lld queries with ties, STRATA_VK_TOPK_SCAN=%s: %zu ids differ: %s\n",
                            (long long) nq2, mode, diff, diff == 0 ? "exact" : "*** DIFFER ***");
                if (diff != 0) ++g_fail;
            }
            unsetenv("STRATA_VK_TOPK_SCAN");
        }
        for (void* p : {ds, dst, di}) if (p) CHECK_OK(free_device(p));
        CHECK_OK(stream_destroy(stream));
    }
    {   // a prompt chunk's shape: NQ queries at positions P0.. (cells P0 + 1 ..), the warp scorer against the tiled one
        // (STRATA_VK_SEL_TILE): the scores' worst gap to the warp kernel's on their scale, and the selected cells that differ.
        // VK_QBLOCK_BENCH=1 also times both scorers and the top-k (5 calls each after a warm-up).
        auto env_i = [](const char* k, int64_t d) { const char* v = std::getenv(k); return v ? (int64_t) std::atoll(v) : d; };
        const int64_t nq3 = env_i("VK_QBLOCK_NQ", 512), p0 = env_i("VK_QBLOCK_P0", 12000);
        const int64_t mb3 = (p0 + nq3) / RB + 8;
        std::vector<int32_t> st3(size_t(nq3 * 4));
        int64_t cap3 = 0;
        for (int64_t q = 0; q < nq3; ++q) {
            const int64_t n = p0 + q + 1;
            st3[size_t(q * 4 + 0)] = int32_t(n - 1);
            st3[size_t(q * 4 + 1)] = int32_t(n);
            st3[size_t(q * 4 + 2)] = int32_t(n / RB);
            st3[size_t(q * 4 + 3)] = int32_t(qsa_selection_width(n, s));
            cap3 = std::max<int64_t>(cap3, qsa_selection_width(n, s) + 8);
        }
        std::vector<float> pool3 = payload(size_t(mb3) * IDX_DIM, 31), dead3 = payload(IDX_DIM, 32),
                           q3 = payload(size_t(nq3 * IDX_HEADS * IDX_DIM), 33);
        Stream st = nullptr;
        CHECK_OK(stream_create(&st));
        void* dp = dev_alloc(pool3.size() * 4);
        void* dd = dev_alloc(dead3.size() * 4);
        void* dq3 = dev_alloc(q3.size() * 4);
        void* ds3 = dev_alloc(st3.size() * 4);
        void* sa = dev_alloc(size_t(nq3 * mb3) * 4);
        void* sb = dev_alloc(size_t(nq3 * mb3) * 4);
        void* ia = dev_alloc(size_t(nq3 * cap3) * 4);
        void* ib = dev_alloc(size_t(nq3 * cap3) * 4);
        CHECK(dp && dd && dq3 && ds3 && sa && sb && ia && ib);
        if (dp && dd && dq3 && ds3 && sa && sb && ia && ib) {
            CHECK_OK(memcpy_sync(dp, pool3.data(), pool3.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dd, dead3.data(), dead3.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(dq3, q3.data(), q3.size() * 4, kHostToDevice));
            CHECK_OK(memcpy_sync(ds3, st3.data(), st3.size() * 4, kHostToDevice));
            const int64_t active = (p0 + nq3) / RB + 1;
            auto warp = [&] {
                qsa_block_scores(static_cast<const float*>(dp), static_cast<const float*>(dd), static_cast<const float*>(dq3),
                                 static_cast<const int32_t*>(ds3), nq3, mb3, s, static_cast<float*>(sa), st, active);
            };
            auto tile = [&] {
                setenv("STRATA_VK_SEL_TILE", "1", 1);
                const bool ok = qsa_block_scores_tc(static_cast<const float*>(dp), static_cast<const float*>(dd),
                                                    static_cast<const float*>(dq3), static_cast<const int32_t*>(ds3), nq3, mb3,
                                                    s, static_cast<float*>(sb), st, active);
                unsetenv("STRATA_VK_SEL_TILE");
                return ok;
            };
            auto topk = [&](void* sc, void* ids) {
                qsa_block_topk(static_cast<const float*>(sc), static_cast<const int32_t*>(ds3), nq3, mb3, cap3, s,
                               static_cast<int32_t*>(ids), st, active);
            };
            warp();
            const bool ran = tile();
            topk(sa, ia);
            topk(sb, ib);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> a(size_t(nq3 * mb3)), b(a.size());
            std::vector<int32_t> x(size_t(nq3 * cap3)), y(x.size());
            CHECK_OK(memcpy_sync(a.data(), sa, a.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(b.data(), sb, b.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(x.data(), ia, x.size() * 4, kDeviceToHost));
            CHECK_OK(memcpy_sync(y.data(), ib, y.size() * 4, kDeviceToHost));
            double scale = 0.0, worst = 0.0;
            size_t cells_diff = 0, cells = 0, q_diff = 0;
            for (int64_t q = 0; q < nq3; ++q)
                for (int64_t bb = 0; bb < st3[size_t(q * 4 + 2)]; ++bb) scale = std::max(scale, (double) std::fabs(a[size_t(q * mb3 + bb)]));
            for (int64_t q = 0; q < nq3; ++q) {
                for (int64_t bb = 0; bb <= st3[size_t(q * 4 + 2)]; ++bb)
                    worst = std::max(worst, std::fabs(double(a[size_t(q * mb3 + bb)]) - double(b[size_t(q * mb3 + bb)])));
                const int64_t w = st3[size_t(q * 4 + 3)];
                std::vector<int32_t> u(x.begin() + q * cap3, x.begin() + q * cap3 + w), v(y.begin() + q * cap3, y.begin() + q * cap3 + w);
                std::sort(u.begin(), u.end());
                std::sort(v.begin(), v.end());
                std::vector<int32_t> common;
                std::set_intersection(u.begin(), u.end(), v.begin(), v.end(), std::back_inserter(common));
                cells += size_t(w);
                cells_diff += size_t(w) - common.size();
                q_diff += common.size() != size_t(w);
            }
            ++g_checks;
            const bool ok = ran && worst <= 1e-5 * scale;
            std::printf("vk_qblock_test: tiled scorer vs warp scorer, %lld queries from cell %lld: worst |diff| %.3g of a %.3g scale "
                        "(bound 1e-5), %zu of %zu selected cells differ (%zu queries): %s\n",
                        (long long) nq3, (long long) p0 + 1, worst, scale, cells_diff, cells, q_diff, ok ? "ok" : "*** OUT OF BOUND ***");
            if (!ok) ++g_fail;
            if (std::getenv("VK_QBLOCK_BENCH") != nullptr) {
                auto time = [&](auto&& f) {
                    f();
                    CHECK_OK(stream_synchronize(st));
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < 5; ++r) f();
                    CHECK_OK(stream_synchronize(st));
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5;
                };
                const double tw = time(warp), tt = time(tile), tk = time([&] { topk(sa, ia); });
                std::printf("vk_qblock_bench: %lld queries from cell %lld: warp scorer %.3f ms, tiled scorer %.3f ms, top-k %.3f ms a call\n",
                            (long long) nq3, (long long) p0 + 1, tw, tt, tk);
            }
        }
        for (void* p : {dp, dd, dq3, ds3, sa, sb, ia, ib}) if (p) CHECK_OK(free_device(p));
        CHECK_OK(stream_destroy(st));
    }
    std::printf("vk_qblock_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
