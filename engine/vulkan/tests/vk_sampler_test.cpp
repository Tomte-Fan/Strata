// engine/vulkan/tests/vk_sampler_test.cpp - the sampler/head test: src/engine/sampler.cpp's greedy pick and
// src/engine/mmvq.cpp's native_q5_k_f32 (the head's Q5_K read).
//
//   sample_tokens (greedy)   the CUDA kernel's rules, each its own case: the strided ascending scan's
//                            lowest-index tie rule, NaN never winning, all `-inf` answering 0, the penalty
//                            window (`apply_penalties`), and a `-inf` logit bias.  A float32 host transcription
//                            of the same scan gives the expected id, and the 248,320-wide Case runs too.
//   sample_tokens (sampled)  the split path (sampler_split.comp) pick for pick against a serial host transcription
//                            of HIP's chain: top_k, top_p, min_keep, min_p, temperature, the Philox draw and the
//                            Gumbel-max pick, penalties and a logit bias, ties, rows with fewer finite logits than k.
//   native_q5_k_f32          bitwise against its own definition in native_mmvq.cu (quantize_q8_1 then the Q5_K
//                            MMVQ), on a structurally valid but random Q5_K blob.
//
// SKIPs with 77 where there is no AMD/RADV device.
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
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"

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

// sampler.cu's apply_penalties, in float32
float penalize(float logit, int count, const SamplerParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else logit /= p.penalty_repeat;
    logit -= float(count) * p.penalty_freq + 1.0f * p.penalty_present;
    return logit;
}

// the block kernel's answer for row 0, computed serially with its rules
int ref_greedy(const std::vector<float>& logits, const std::vector<int>& history, const SamplerParams& p,
               const std::vector<float>* bias) {
    const int n_vocab = int(logits.size());
    const int hlen = p.penalty_last_n > 0 ? std::min(p.penalty_last_n, int(history.size())) : 0;
    float bv = -std::numeric_limits<float>::infinity();
    int best = n_vocab;
    for (int v = 0; v < n_vocab; ++v) {
        float s = logits[size_t(v)];
        if (bias) s += (*bias)[size_t(v)];
        int count = 0;
        for (int i = 0; i < hlen; ++i)
            if (history[size_t(history.size() - size_t(hlen) + size_t(i))] == v) ++count;
        s = penalize(s, count, p);
        if (s > bv) { bv = s; best = v; }
    }
    return best < n_vocab ? best : 0;
}

// ---- the sampled chain: sampler.cu's split path (selection order, then sampled_tail_warp), serially ----
float host_philox_uniform(uint64_t seed, uint64_t counter) {   // sampler_parity.cpp's transcription
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32), hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
        const uint32_t lo0 = 0x9E3779B9u * c0, lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ i, n1 = lo1, n2 = hi0 ^ c3, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}
double host_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return -std::log(((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0));
}
// One row: `window` is the counted history (the row's last penalty_last_n entries).  The kernels' semantics
// (sampler_parity's mirror_select + mirror_pick): a round that finds nothing gives id 0 at -inf.
int ref_sampled(const float* l, int nv, const float* bias, const std::vector<int>& window, const SamplerParams& p, int row) {
    std::vector<float> s((size_t) nv);
    for (int v = 0; v < nv; ++v) {
        int c = 0;
        for (int h : window) c += h == v;
        s[(size_t) v] = penalize(bias ? l[v] + bias[v] : l[v], c, p);
    }
    const int k = std::min(nv, (p.top_k > 0 && p.top_k < 64) ? p.top_k : 64);
    std::vector<int> ids;
    std::vector<float> sel;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = nv;
        float bv = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < nv; ++v)
            if (!taken[(size_t) v] && s[(size_t) v] > bv) { bv = s[(size_t) v]; best = v; }
        const int id = best < nv ? best : 0;
        taken[(size_t) id] = 1;
        ids.push_back(id);
        sel.push_back(bv);
    }
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    int n_keep = k;
    float mx = sel[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel[(size_t) i]);
    std::vector<double> ex((size_t) k);
    if (p.top_p < 1.0f) {
        for (int i = 0; i < k; ++i) ex[(size_t) i] = std::exp((double) sel[(size_t) i] - (double) mx);
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += ex[(size_t) i];
        for (int i = 0; i < k; ++i) ex[(size_t) i] = ex[(size_t) i] / sum;
        int cut = k;
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += ex[(size_t) i];
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel[(size_t) i] < thresh) { n_keep = i; break; }
    }
    float smx = sel[0] * inv_t;
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, sel[(size_t) i] * inv_t);
    for (int i = 0; i < n_keep; ++i) ex[(size_t) i] = std::exp((double) (sel[(size_t) i] * inv_t) - (double) smx);
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += ex[(size_t) i];
    for (int i = 0; i < n_keep; ++i) ex[(size_t) i] = ex[(size_t) i] / sum;
    int pick = ids[(size_t) (n_keep > 0 ? n_keep - 1 : 0)];
    if (p.gumbel) {
        double best = -1.0;
        for (int i = 0; i < n_keep; ++i) {
            const double r = ex[(size_t) i] / host_gumbel_exp(p.seed, p.counter + (uint64_t) row, (uint32_t) ids[(size_t) i]);
            if (r > best) { best = r; pick = ids[(size_t) i]; }
        }
        return pick;
    }
    const float u = host_philox_uniform(p.seed, p.counter + (uint64_t) row);
    double cum = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        cum += ex[(size_t) i];
        if ((double) u < cum) { pick = ids[(size_t) i]; break; }
    }
    return pick;
}

// The sampled path against ref_sampled: `rows` rows of `nv` logits (row t's logits differ), `seeds` calls with
// consecutive seeds, every pick compared.  `shape`: 0 peaked random, 1 all equal, 2 only 5 finite logits a row.
void test_sampled(Stream stream, const char* name, int nv, int rows, int seeds, SamplerParams p, bool penalties,
                  bool bias, int shape) {
    std::vector<float> logits((size_t) rows * nv);
    for (int t = 0; t < rows; ++t) {
        std::vector<float> r = payload((size_t) nv, 700u + (unsigned) t);
        for (int v = 0; v < nv; ++v) {
            float x = r[(size_t) v] * 2.5f;
            if (shape == 1) x = 0.75f;
            if (shape == 2) x = (v % (nv / 5) == 3) ? r[(size_t) v] : -std::numeric_limits<float>::infinity();
            logits[(size_t) t * nv + v] = x;
        }
    }
    const int hl = 12;
    std::vector<int> hist((size_t) rows * hl);
    for (size_t i = 0; i < hist.size(); ++i) hist[i] = (int) ((i * 2654435761u) % (uint32_t) std::min(nv, 4000));
    std::vector<float> hb;
    if (bias) {
        hb.assign((size_t) nv, 0.0f);
        for (int v = 0; v < nv; v += 3) hb[(size_t) v] = (v % 2) ? -std::numeric_limits<float>::infinity() : 1.5f;
    }
    float* d_l = (float*) dev_alloc(logits.size() * 4);
    int* d_h = penalties ? (int*) dev_alloc(hist.size() * 4) : nullptr;
    float* d_b = bias ? (float*) dev_alloc(hb.size() * 4) : nullptr;
    int* d_out = (int*) dev_alloc((size_t) (rows + 4) * 4);
    if (!d_l || !d_out || (penalties && !d_h) || (bias && !d_b) || !upload(d_l, logits.data(), logits.size() * 4) ||
        (d_h && !upload(d_h, hist.data(), hist.size() * 4)) || (d_b && !upload(d_b, hb.data(), hb.size() * 4))) {
        std::printf("FAIL %s: setup\n", name);
        ++g_fail;
        return;
    }
    p.greedy = false;
    p.penalty_last_n = penalties ? 8 : 0;
    p.logit_bias = d_b;
    int wrong = 0, distinct = 0, total = 0;
    std::vector<int> seen;
    for (int sd = 0; sd < seeds; ++sd) {
        p.seed = 0x5EED0000ull + (uint64_t) sd * 7919u;
        p.counter = 1000u + (uint64_t) sd * 13u;
        // out at an element offset: the destination's byte offset path
        sample_tokens(d_l, rows, nv, d_h, penalties ? hl : 0, p, d_out + 3, stream);
        CHECK_OK(stream_synchronize(stream));
        std::vector<int> got((size_t) rows + 4, -7);
        if (!download(got.data(), d_out, got.size() * 4)) { ++wrong; continue; }
        for (int t = 0; t < rows; ++t) {
            std::vector<int> window;
            if (penalties) for (int i = hl - 8; i < hl; ++i) window.push_back(hist[(size_t) t * hl + i]);
            SamplerParams pr = p;
            const int want = ref_sampled(&logits[(size_t) t * nv], nv, bias ? hb.data() : nullptr, window, pr, t);
            ++total;
            if (got[(size_t) t + 3] != want) {
                if (wrong++ < 3) std::printf("  %s: seed %d row %d got %d want %d\n", name, sd, t, got[(size_t) t + 3], want);
            }
            if (std::find(seen.begin(), seen.end(), want) == seen.end()) { seen.push_back(want); ++distinct; }
        }
    }
    ++g_checks;
    std::printf("vk_sampler_test: sampled %-44s %s (%d picks, %d distinct tokens)\n", name,
                wrong == 0 ? "matches HIP's chain" : "*** DIFFERS ***", total, distinct);
    if (wrong) ++g_fail;
    free_device(d_l);
    if (d_h) free_device(d_h);
    if (d_b) free_device(d_b);
    free_device(d_out);
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_sampler_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_sampler_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));

    struct Case {
        const char* name;
        int n_vocab;
        bool penalties;
        bool bias;
        int special;   // 0 none, 1 all -inf, 2 NaN at the argmax, 3 all equal
    };
    const Case cases[] = {
        {"random 4096", 4096, false, false, 0},
        {"random 248320 (the model's width)", 248320, false, false, 0},
        {"all equal -> lowest index", 4096, false, false, 3},
        {"all -inf -> 0", 2048, false, false, 1},
        {"NaN never wins", 4096, false, false, 2},
        {"penalty window", 4096, true, false, 0},
        {"-inf logit bias", 4096, false, true, 0},
    };
    for (const Case& c : cases) {
        SamplerParams p;
        p.greedy = true;
        p.temperature = 0.0f;
        p.penalty_last_n = c.penalties ? 8 : 0;
        p.penalty_repeat = c.penalties ? 2.0f : 1.5f;   // 1/2 - 3*0.1 - 0.25 < 0: the penalty must bite
        p.penalty_freq = 0.1f;
        p.penalty_present = 0.25f;
        std::vector<float> logits = payload(size_t(c.n_vocab), 131);
        std::vector<int> history(size_t(c.penalties ? 8 : 0), 0);
        std::vector<float> bias;
        if (c.special == 1) std::fill(logits.begin(), logits.end(), -std::numeric_limits<float>::infinity());
        if (c.special == 3) std::fill(logits.begin(), logits.end(), 0.5f);
        if (c.special == 2) {
            std::fill(logits.begin(), logits.end(), 0.0f);
            logits[10] = 3.0f;                                       // the true argmax
            logits[11] = std::numeric_limits<float>::quiet_NaN();     // must not win
        }
        if (c.penalties) {
            // make the case DECIDE something: token 7 is the raw argmax (1.0 against 0 everywhere) and appears
            // three times in the window, so apply_penalties must push it below token 0 and the answer must be 0.
            // Without the window the answer is 7, so a weight of zero on either side fails this case.
            std::fill(logits.begin(), logits.end(), 0.0f);
            logits[7] = 1.0f;
            for (int i = 0; i < 8; ++i) history[size_t(i)] = i < 3 ? 7 : 100 + i;   // token 7 three times
        }
        if (c.bias) {
            bias = payload(size_t(c.n_vocab), 132);
            int best = 0;
            for (int i = 1; i < c.n_vocab; ++i)
                if (logits[size_t(i)] > logits[size_t(best)]) best = i;
            bias[size_t(best)] = -std::numeric_limits<float>::infinity();
        }
        const int want = ref_greedy(logits, history, p, c.bias ? &bias : nullptr);

        void* dl = dev_alloc(logits.size() * 4);
        void* dh = dev_alloc(history.size() * 4 > 0 ? history.size() * 4 : 4);
        void* db = dev_alloc(bias.size() * 4 > 0 ? bias.size() * 4 : 4);
        void* dout = dev_alloc(4);
        CHECK(dl && dh && db && dout);
        if (dl && dh && db && dout) {
            CHECK(upload(dl, logits.data(), logits.size() * 4));
            if (!history.empty()) CHECK(upload(dh, history.data(), history.size() * 4));
            if (c.bias) CHECK(upload(db, bias.data(), bias.size() * 4));
            p.logit_bias = c.bias ? static_cast<const float*>(db) : nullptr;
            sample_tokens(static_cast<const float*>(dl), 1, c.n_vocab, history.empty() ? nullptr : static_cast<const int*>(dh),
                          int(history.size()), p, static_cast<int*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            int got = -1;
            CHECK(download(&got, dout, 4));
            ++g_checks;
            std::printf("vk_sampler_test: %-34s got %d, want %d%s\n", c.name, got, want,
                        got == want ? "" : "  *** DIFFER ***");
            if (got != want) ++g_fail;
            if (c.penalties) {   // the case must be observable, not merely self-consistent
                ++g_checks;
                std::printf("vk_sampler_test:   the penalty is observable: raw argmax 7, penalized answer %d (+/- 0)\n", got);
                if (got == 7) ++g_fail;
            }
        }
        for (void* q : {dl, dh, db, dout}) if (q) CHECK_OK(free_device(q));
    }

    // ---- the verify window's destination: `out` in PINNED HOST memory.  CUDA kernels address pinned host
    //      directly, and the window reads the ids from the same pages after the sync; this backend binds the
    //      import as a descriptor (the sampler's destination is binding 1 for exactly this case).
    {
        const int nv = 248320;
        SamplerParams p;
        p.greedy = true;
        p.temperature = 0.0f;
        std::vector<float> logits = payload(size_t(nv), 151);
        const int want = ref_greedy(logits, {}, p, nullptr);
        void* dl = dev_alloc(logits.size() * 4);
        int* hout = nullptr;
        CHECK_OK(host_alloc(&hout, 4, kHostAllocMapped));
        CHECK(dl && hout);
        if (dl && hout) {
            *hout = -1;
            CHECK(upload(dl, logits.data(), logits.size() * 4));
            sample_tokens(static_cast<const float*>(dl), 1, nv, nullptr, 0, p, hout, stream);
            CHECK_OK(stream_synchronize(stream));
            ++g_checks;
            std::printf("vk_sampler_test: host (pinned) out: got %d, want %d%s\n", *hout, want,
                        *hout == want ? "" : "  *** DIFFER ***");
            if (*hout != want) ++g_fail;
        }
        if (hout) CHECK_OK(free_host(hout));
        if (dl) CHECK_OK(free_device(dl));
    }

    // ---- native_q5_k_f32: its own definition, bitwise
    {
        const int n_in = 2560, n_out = 8, ncols = 1;
        const size_t blocks = size_t(n_in / 256);
        std::vector<uint8_t> weights(blocks * 176 * size_t(n_out));   // struct block_q5_K
        uint32_t s = 77;
        for (auto& b : weights) { s = s * 1664525u + 1013904223u; b = uint8_t(s >> 24); }
        // make every super-block's d/dmin finite halves so the outputs are numbers, not NaN
        for (size_t i = 0; i < weights.size(); i += 176) {
            weights[i] = 0x00;
            weights[i + 1] = 0x24;      // d = 2^-14ish
            weights[i + 2] = 0x00;
            weights[i + 3] = 0x24;
        }
        std::vector<float> x = payload(size_t(n_in), 141);
        void* dw = dev_alloc(weights.size());
        void* dx = dev_alloc(x.size() * 4);
        void* dq = dev_alloc(size_t(native_q8_1_bytes(n_in)));
        void* dy1 = dev_alloc(size_t(n_out) * 4);
        void* dy2 = dev_alloc(size_t(n_out) * 4);
        CHECK(dw && dx && dq && dy1 && dy2);
        if (dw && dx && dq && dy1 && dy2) {
            CHECK(upload(dw, weights.data(), weights.size()));
            CHECK(upload(dx, x.data(), x.size() * 4));
            native_q5_k_f32(dw, static_cast<const float*>(dx), dq, static_cast<float*>(dy1), n_in, n_out, ncols, stream);
            native_quantize_q8_1(static_cast<const float*>(dx), dq, n_in, ncols, stream);
            native_mmvq(13, dw, dq, static_cast<float*>(dy2), n_in, n_out, ncols, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> y1(static_cast<size_t>(n_out)), y2(static_cast<size_t>(n_out));
            CHECK(download(y1.data(), dy1, y1.size() * 4));
            CHECK(download(y2.data(), dy2, y2.size() * 4));
            ++g_checks;
            const bool same = std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0;
            std::printf("vk_sampler_test: native_q5_k_f32 vs quantize+Q5_K MMVQ: %s\n", same ? "bitwise" : "DIFFER");
            if (!same) ++g_fail;
            bool finite = true;
            for (float v : y1) finite = finite && std::isfinite(v);
            ++g_checks;
            std::printf("vk_sampler_test: native_q5_k_f32 outputs finite: %s\n", finite ? "yes" : "NO");
            if (!finite) ++g_fail;
        }
        for (void* q : {dw, dx, dq, dy1, dy2}) if (q) CHECK_OK(free_device(q));
    }

    // the sampled chain (sampler_split.comp) against HIP's, pick for pick
    {
        SamplerParams q;                      // the server's usual request: top_k 20, top_p 0.95, temperature 0.7
        q.top_k = 20; q.top_p = 0.95f; q.min_p = 0.0f; q.temperature = 0.7f;
        q.penalty_repeat = 1.5f; q.penalty_freq = 0.5f; q.penalty_present = 0.25f;   // exact products: no fma question
        test_sampled(stream, "248320 x 6 rows, top_k 20 top_p 0.95 t 0.7", 248320, 6, 24, q, false, false, 0);
        SamplerParams w = q;                  // the widest list, no cut, temperature 1
        w.top_k = 0; w.top_p = 1.0f; w.temperature = 1.0f;
        test_sampled(stream, "248320 x 3 rows, top_k off (64), t 1", 248320, 3, 24, w, false, false, 0);
        SamplerParams m = q;                  // min_p and a hot temperature
        m.top_k = 40; m.top_p = 0.9f; m.min_p = 0.05f; m.temperature = 1.6f;
        test_sampled(stream, "248320 x 16 rows, min_p 0.05 top_k 40 t 1.6", 248320, 16, 8, m, false, false, 0);
        test_sampled(stream, "penalties (window 8 of 12) + logit bias", 248320, 4, 16, q, true, true, 0);
        SamplerParams one = q;
        one.top_k = 1;
        test_sampled(stream, "top_k 1 is the argmax", 248320, 4, 4, one, false, false, 0);
        SamplerParams mk = q;
        mk.top_p = 0.1f; mk.min_keep = 3;
        test_sampled(stream, "top_p 0.1 with min_keep 3", 248320, 4, 16, mk, false, false, 0);
        test_sampled(stream, "all equal: the lowest ids, in order", 248320, 3, 16, q, false, false, 1);
        test_sampled(stream, "5 finite logits a row, top_k 20 (sentinels)", 248320, 3, 16, q, false, false, 2);
        test_sampled(stream, "a narrow vocabulary (1000: one block)", 1000, 5, 24, q, false, false, 0);
        SamplerParams g = q;
        g.gumbel = true;
        test_sampled(stream, "the Gumbel-max pick (STRATA_SPEC_GUMBEL)", 248320, 4, 16, g, false, false, 0);
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_sampler_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
