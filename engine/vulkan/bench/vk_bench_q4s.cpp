// vk_bench_q4s - GPU time of the prompt's Qwen4 (Q4S) expert products, q4s_prefill_grouped_host (gate/up tiles, SwiGLU / S_xd /
// FWHT, down tiles), at Qwen4-35B-A3B's shapes (n_embd 2048, n_ff 512): `ng` experts of `per` entries each, as one flush of the
// prompt's expert groups.  The blobs are synthetic (random payload bytes, superblock gains near 0.01, S_xd 1): the timing does not
// depend on the values.  The codes follow the Compact pack's (gate/up, down) pairs unless BENCH_GU / BENCH_DN pin them.
// Sets of blobs past the 96 MB last-level cache are cycled, so the weights come from VRAM as in a prompt.  Not a test.
//   vk-bench-q4s [reps] [ng] [per]
//   BENCH_GU=c BENCH_DN=c   one code pair for every expert
//   BENCH_HASH=1            print an FNV hash of one call's output (compare two builds' kernels on the same inputs)
//   STRATA_VK_Q4S_MM_CHECK=1  the tiles against the decode kernels (FP32 sums), as in the engine
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "strata/core/q4s_header.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/q4s_expert.hpp"

using namespace strata::gpu;

namespace {
int sb_bytes(int code) {
    switch (code) {
    case 1: return 58;
    case 2: return 70;
    case 3: return 102;
    case 4: return 134;
    case 5: return 166;
    case 6: return 198;
    case 7: return 70;
    case 8: return 262;
    default: return 0;
    }
}
uint16_t f16_of(float f) {   // finite normal values only
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = int((u >> 23) & 255u) - 127 + 15;
    const uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return uint16_t(s);
    return uint16_t(s | (uint32_t(e) << 10) | m);
}
// a weight matrix of `rows` rows of K values: superblocks of 256 (fp16 D, 4 u8 scales, payload)
void fill_matrix(std::vector<uint8_t>& b, size_t off, int code, int rows, int K, std::mt19937& rng) {
    const int sbb = sb_bytes(code), nsb = K / 256;
    for (int r = 0; r < rows; ++r)
        for (int s = 0; s < nsb; ++s) {
            uint8_t* p = b.data() + off + ((size_t) r * nsb + s) * sbb;
            const uint16_t d = f16_of(0.004f + 0.012f * float(rng() & 1023) / 1023.0f);
            std::memcpy(p, &d, 2);
            for (int j = 0; j < 4; ++j) p[2 + j] = uint8_t(128 + (rng() & 127));
            for (int j = 6; j < sbb; ++j) p[j] = uint8_t(rng());
        }
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("no device\n"); return 77; }
    const int reps = argc > 1 ? std::atoi(argv[1]) : 50;
    const int ng = argc > 2 ? std::atoi(argv[2]) : 64;
    const int per = argc > 3 ? std::atoi(argv[3]) : 128;
    const int n_embd = 2048, n_ff = 512;
    const int pin_gu = std::getenv("BENCH_GU") ? std::atoi(std::getenv("BENCH_GU")) : 0;
    const int pin_dn = std::getenv("BENCH_DN") ? std::atoi(std::getenv("BENCH_DN")) : 0;
    // the Compact pack's (gate/up, down) code pairs and their counts over its 10,240 experts
    const int pairs[6][3] = {{3, 3, 2016}, {3, 4, 1408}, {4, 4, 768}, {4, 5, 704}, {7, 3, 3808}, {7, 7, 1536}};
    if (!strata::kernels::q4s_init(-1)) { std::printf("q4s_init failed\n"); return 1; }
    std::mt19937 rng(7);
    // per expert: its codes and blob
    std::vector<std::vector<uint8_t>> blobs((size_t) ng);
    size_t set_bytes = 0;
    for (int g = 0; g < ng; ++g) {
        int gc = pin_gu, dc = pin_dn;
        if (!pin_gu || !pin_dn) {   // the g-th of ng experts by the pack's shares (largest share first)
            int acc = 0, pick = 0;
            const int pos = int((long long) g * 10240 / ng);
            for (int i = 0; i < 6; ++i) { acc += pairs[i][2]; if (pos < acc) { pick = i; break; } }
            if (!pin_gu) gc = pairs[pick][0];
            if (!pin_dn) dc = pairs[pick][1];
        }
        const size_t sxd = (size_t) n_ff * 2, gu = (size_t) 2 * n_ff * (n_embd / 256) * sb_bytes(gc),
                     dn = (size_t) n_embd * (n_ff / 256) * sb_bytes(dc);
        const size_t body = sxd + gu + dn;
        auto& b = blobs[(size_t) g];
        b.assign(256 + ((body + 255) & ~(size_t) 255), 0);
        const auto h = strata::core::make_q4s_blob_header(uint8_t(gc), uint8_t(dc), uint32_t(sxd + gu), uint32_t(body), 0,
                                                          uint32_t(sxd), 0, uint32_t(g));
        std::memcpy(b.data(), &h, sizeof h);
        for (int i = 0; i < n_ff; ++i) {
            const uint16_t v = f16_of(0.75f + 0.5f * float(rng() & 255) / 255.0f);
            std::memcpy(b.data() + 256 + 2 * i, &v, 2);
        }
        fill_matrix(b, 256 + sxd, gc, 2 * n_ff, n_embd, rng);
        fill_matrix(b, 256 + sxd + gu, dc, n_embd, n_ff, rng);
        set_bytes += b.size();
    }
    const bool hot = std::getenv("STRATA_BENCH_HOT") != nullptr;
    const int nsets = hot ? 1 : int((256u << 20) / set_bytes) + 1;
    std::vector<std::vector<uint64_t>> ptrs((size_t) nsets);
    for (int k = 0; k < nsets; ++k) {
        for (int g = 0; g < ng; ++g) {
            void* p = nullptr;
            const auto& b = blobs[(size_t) g];
            if (malloc_device_raw(&p, b.size()) != kSuccess) { std::printf("no memory\n"); return 1; }
            memcpy_sync(p, b.data(), b.size(), kHostToDevice);
            ptrs[(size_t) k].push_back(reinterpret_cast<uint64_t>(p));
        }
        // BENCH_SAME=1 (measurement): every group the first group's weights
        if (std::getenv("BENCH_SAME")) for (auto& q : ptrs[(size_t) k]) q = ptrs[(size_t) k][0];
    }
    // BENCH_SKEW=s: entries per expert drawn log-normal (sigma s) around `per`, as a prompt's routing spreads them (0: all `per`);
    // BENCH_TOK=n: the prompt's tokens (the gather's rows; default 4096, a prompt chunk)
    const double skew = std::getenv("BENCH_SKEW") ? std::atof(std::getenv("BENCH_SKEW")) : 0.0;
    const int n_tok = std::getenv("BENCH_TOK") ? std::atoi(std::getenv("BENCH_TOK")) : 4096;
    std::vector<int32_t> start((size_t) ng + 1, 0);
    {
        std::lognormal_distribution<double> ln(0.0, skew > 0 ? skew : 1e-9);
        std::vector<double> w((size_t) ng);
        double sum = 0;
        for (auto& v : w) { v = ln(rng); sum += v; }
        for (int g = 0; g < ng; ++g)
            start[(size_t) g + 1] = start[(size_t) g] + std::max(1, int(std::lround(w[(size_t) g] / sum * double(ng) * per)));
    }
    const int n_entries = start[(size_t) ng];
    std::vector<int32_t> tok((size_t) n_entries);
    for (int g = 0; g < ng; ++g) {   // each expert's tokens ascending, as the prompt's grouping writes them
        std::vector<int32_t> t;
        for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) t.push_back(int32_t(rng() % (unsigned) n_tok));
        if (std::getenv("BENCH_SHUF")) std::shuffle(t.begin(), t.end(), rng);   // (measurement) not in order
        else std::sort(t.begin(), t.end());
        std::copy(t.begin(), t.end(), tok.begin() + start[(size_t) g]);
    }
    std::vector<float> hx((size_t) n_tok * n_embd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : hx) v = nd(rng);
    void *dtok = nullptr, *dx = nullptr, *dgu = nullptr, *dact = nullptr, *dout = nullptr;
    malloc_device_raw(&dtok, tok.size() * 4);
    malloc_device_raw(&dx, hx.size() * 4);
    malloc_device_raw(&dgu, (size_t) n_entries * 2 * n_ff * 4);
    malloc_device_raw(&dact, (size_t) n_entries * n_ff * 4);
    malloc_device_raw(&dout, (size_t) n_entries * n_embd * 4);
    memcpy_sync(dtok, tok.data(), tok.size() * 4, kHostToDevice);
    memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
    Stream s = nullptr;
    stream_create(&s, kStreamNonBlocking);
    Event e0 = nullptr, e1 = nullptr;
    event_create(&e0);
    event_create(&e1);
    int rep = 0;
    auto call = [&] {
        const auto& p = ptrs[(size_t) (rep++ % nsets)];
        strata::kernels::q4s_prefill_grouped_host(p.data(), start.data(), nullptr, (const int32_t*) dtok, ng, n_entries, n_tok,
                                                  (const float*) dx, (float*) dgu, (float*) dact, (float*) dout, n_embd, n_ff, s);
    };
    if (std::getenv("BENCH_HASH")) {
        rep = 0;
        call();
        stream_synchronize(s);
        auto hash = [&](const char* what, void* d, size_t n) {
            std::vector<float> h(n);
            memcpy_sync(h.data(), d, n * 4, kDeviceToHost);
            uint64_t x = 1469598103934665603ull;
            double ss = 0;
            for (float f : h) { uint32_t u; std::memcpy(&u, &f, 4); x = (x ^ u) * 1099511628211ull; ss += double(f) * f; }
            std::printf("hash %s %016llx rms %.6e\n", what, (unsigned long long) x, std::sqrt(ss / double(n)));
        };
        hash("gate/up", dgu, (size_t) n_entries * 2 * n_ff);
        hash("down", dout, (size_t) n_entries * n_embd);
    }
    for (int r = 0; r < 3; ++r) call();
    stream_synchronize(s);
    event_record(e0, s);
    for (int r = 0; r < reps; ++r) call();
    event_record(e1, s);
    stream_synchronize(s);
    float ms = 0;
    event_elapsed_ms(&ms, e0, e1);
    const double us = 1000.0 * ms / reps;
    const double ops = 2.0 * double(n_entries) * 3.0 * double(n_embd) * double(n_ff);   // gate, up, down
    std::printf("q4s prompt experts: %d groups, %d entries (%d a group, skew %.2f), %d tokens (%s codes): %8.1f us a call, %6.2f TOPS\n",
                ng, n_entries, per, skew, n_tok, (pin_gu && pin_dn) ? "pinned" : "the pack's", us, ops / (us * 1e6));
    return 0;
}
