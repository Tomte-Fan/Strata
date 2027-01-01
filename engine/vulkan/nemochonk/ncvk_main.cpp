// ncvk_main.cpp - driver of the Vulkan NemoChonk engine (a port of engine/src/nemochonk/sycl/ncsy/ncsy_main.cpp): greedy generation, logit dumps
// for golden/KL, speed rows, and the strata-nemochonk entry points the server starts (--serve, --info, --version).
//   strata-nemochonk --pack P.strata --prompts prompts.txt --gen N [--dump out.bin] [--chunk 1024] [--ctx 32768] [--pool-gib X] [--prof]
//   strata-nemochonk --pack ... --bench-prefill 4096 [--bench-decode 64]
//   strata-nemochonk spec | ident | ident2 | bench-window --model PACK --prompts P.json ...   (speculative decoding: ncvk_spec_cmd.cpp)
// prompts.txt: one prompt per line: "<name> <id> <id> ..."
#include "ncvk_engine.hpp"
#include "ncvk_serve.hpp"
#include "ncvk_spec.hpp"
#include "ncx_pack.hpp"

#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace ncvk;

template <class T>
static T* dev_alloc(size_t n) {
    T* p = nullptr;
    if (gpu::malloc_device(&p, n * sizeof(T)) != gpu::kSuccess || !p) throw std::runtime_error("device allocation failed");
    return p;
}
static DevQueue make_queue() {
    DevQueue q;
    if (gpu::stream_create(&q.s) != gpu::kSuccess) throw std::runtime_error("no Vulkan device");
    return q;
}
static std::string device_name() {
    gpu::DeviceProp p{};
    if (gpu::get_device_properties(&p, 0) == gpu::kSuccess) return p.name;
    return "?";
}

static void topk64(const float* l, int V, int32_t* ids, float* vals, float* lse) {
    std::vector<int> ix(V);
    std::iota(ix.begin(), ix.end(), 0);
    std::partial_sort(ix.begin(), ix.begin() + 64, ix.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    float m = l[ix[0]];
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(l[i] - m));
    *lse = m + static_cast<float>(std::log(s));
    for (int i = 0; i < 64; ++i) { ids[i] = ix[i]; vals[i] = l[ix[i]]; }
}

// unit check of the top-2048 selection kernel against a CPU selection (ties included)
static int selftest_topk() {
    DevQueue q = make_queue();
    const int T = 4, past = 3000, stride = 8192, k = 2048;
    std::vector<float> sc(static_cast<size_t>(T) * stride, 0.f);
    uint32_t s = 12345u;
    for (auto& v : sc) { s = s * 1664525u + 1013904223u; v = static_cast<float>(static_cast<int>(s >> 20) % 400 - 200) * 0.25f; }  // many ties
    float* d = dev_alloc<float>(sc.size());
    int32_t* sel = dev_alloc<int32_t>(static_cast<size_t>(T) * k);
    q.memcpy(d, sc.data(), sc.size() * 4).wait();
    ncvk::g_pp_cm = std::getenv("NCVK_PP_CM") ? std::atoi(std::getenv("NCVK_PP_CM")) : 0;
    ncvk::dsa_topk(q, d, stride, sel, T, past, k);
    std::vector<int32_t> hs(static_cast<size_t>(T) * k);
    q.memcpy(hs.data(), sel, hs.size() * 4).wait();
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        const int n = past + t + 1;
        std::vector<float> v(sc.begin() + static_cast<size_t>(t) * stride, sc.begin() + static_cast<size_t>(t) * stride + n);
        std::vector<float> sorted = v;
        std::nth_element(sorted.begin(), sorted.begin() + (k - 1), sorted.end(), std::greater<float>());
        const float thr = sorted[k - 1];
        int gt = 0;
        for (float x : v) gt += x > thr;
        std::vector<char> seen(n, 0);
        int cgt = 0, ceq = 0, dup = 0, oob = 0, other = 0;
        for (int j = 0; j < k; ++j) {
            const int i = hs[static_cast<size_t>(t) * k + j];
            if (i < 0 || i >= n) { ++oob; continue; }
            if (seen[i]) ++dup;
            seen[i] = 1;
            if (v[i] > thr) ++cgt; else if (v[i] == thr) ++ceq; else ++other;
        }
        const bool ok = (cgt == gt && ceq == k - gt && !dup && !oob && !other);
        std::printf("topk t=%d n=%d thr=%.3f gt=%d  got gt=%d eq=%d dup=%d oob=%d below=%d  %s\n", t, n, thr, gt, cgt, ceq, dup, oob, other, ok ? "OK" : "FAIL");
        bad += !ok;
    }
    return bad;
}

// --bench-attn <T> <past>: the prompt attention on made-up rows, the plain kernel against the matrix cores': time and how far apart
static int bench_attn(int T, int past) {
    DevQueue q = make_queue();
    const int n = past + T, k = 2048;
    std::vector<float> hq(static_cast<size_t>(T) * 4096), hk(static_cast<size_t>(n) * 256), hv(hk.size());
    uint32_t s = 7;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f; };
    for (auto& x : hq) x = 2.0f * rnd();
    for (auto& x : hk) x = 2.0f * rnd();
    for (auto& x : hv) x = 1.0f * rnd() + 0.2f;
    std::vector<int32_t> hs(static_cast<size_t>(T) * k, 0);
    for (int t = 0; t < T; ++t) {
        const int m = past + t + 1;
        if (m > k) for (int j = 0; j < k; ++j) hs[static_cast<size_t>(t) * k + j] = static_cast<int32_t>(static_cast<int64_t>(j) * m / k);
    }
    float* dq = dev_alloc<float>(hq.size()); float* dk = dev_alloc<float>(hk.size()); float* dv = dev_alloc<float>(hv.size());
    float* o = dev_alloc<float>(hq.size()); int32_t* sel = dev_alloc<int32_t>(hs.size());
    q.memcpy(dq, hq.data(), hq.size() * 4).wait(); q.memcpy(dk, hk.data(), hk.size() * 4).wait(); q.memcpy(dv, hv.data(), hv.size() * 4).wait();
    q.memcpy(sel, hs.data(), hs.size() * 4).wait();
    std::vector<float> r[2];
    for (int round = 0; round < 2; ++round) for (int m = 0; m < 2; ++m) {
        ncvk::g_pp_cm = m;
        for (int i = 0; i < 3; ++i) ncvk::dsa_attn(q, dq, dk, dv, sel, k, o, T, past);
        q.wait();
        const double t0 = now_s();
        for (int i = 0; i < 20; ++i) ncvk::dsa_attn(q, dq, dk, dv, sel, k, o, T, past);
        q.wait();
        std::printf("attn T %d past %d %s: %.3f ms\n", T, past, m ? "matrix" : "plain ", (now_s() - t0) / 20 * 1e3);
        r[m].resize(hq.size());
        q.memcpy(r[m].data(), o, hq.size() * 4).wait();
    }
    double mx = 0, e2 = 0, a2 = 0;
    for (size_t i = 0; i < r[0].size(); ++i) { const double d = r[1][i] - r[0][i]; mx = std::max(mx, std::fabs(d)); e2 += d * d; a2 += static_cast<double>(r[0][i]) * r[0][i]; }
    std::printf("difference: rms %.2e of the output's rms, largest %.2e (output rms %.3f)\n", std::sqrt(e2 / a2), mx, std::sqrt(a2 / r[0].size()));
    return !(e2 / a2 < 1e-4);
}

// --bench-idx <T> <past>: the indexer's scores and its top 2048 on made-up rows, the plain scores against the matrix cores'
static int bench_idx(int T, int past) {
    DevQueue q = make_queue();
    const size_t n = static_cast<size_t>(past) + T, t = static_cast<size_t>(T);
    std::vector<float> hq(t * 512), hw(t * 4), hk(n * 128);
    uint32_t s = 7;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f; };
    for (auto& x : hq) x = 2.0f * rnd();
    for (auto& x : hw) x = 0.05f * rnd() + 0.05f;
    for (auto& x : hk) x = 1.5f * rnd();
    if (std::getenv("NCVK_BENCH_TIES")) for (auto& x : hw) x = 0.f;   // every score the same
    float *dq = dev_alloc<float>(hq.size()), *dw = dev_alloc<float>(hw.size()), *dk = dev_alloc<float>(hk.size()), *sc = dev_alloc<float>(t * n);
    int32_t* sel = dev_alloc<int32_t>(t * 2048);
    q.memcpy(dq, hq.data(), hq.size() * 4).wait(); q.memcpy(dw, hw.data(), hw.size() * 4).wait(); q.memcpy(dk, hk.data(), hk.size() * 4).wait();
    auto timed = [&](const char* name, auto&& f) {
        for (int i = 0; i < 2; ++i) f();
        q.wait();
        const double t0 = now_s();
        for (int i = 0; i < 10; ++i) f();
        q.wait();
        std::printf("idx T %d past %d %-14s %.3f ms\n", T, past, name, (now_s() - t0) / 10 * 1e3);
    };
    std::vector<float> r[2];
    std::vector<int32_t> p[2];
    for (int m = 0; m < 2; ++m) {
        ncvk::g_pp_cm = m * 8;
        timed(m ? "scores matrix" : "scores plain", [&] { ncvk::dsa_scores(q, dq, dw, dk, sc, n, T, past); });
        if (m == 0) {   // the short top-k takes the same keys of the same scores
            ncvk::g_pp_cm = 16;
            timed("top 2048 new", [&] { ncvk::dsa_topk(q, sc, n, sel, T, past, 2048); });
            std::vector<int32_t> a(t * 2048), b(t * 2048);
            q.memcpy(a.data(), sel, a.size() * 4).wait();
            ncvk::g_pp_cm = 0;
            ncvk::dsa_topk(q, sc, n, sel, T, past, 2048);
            q.memcpy(b.data(), sel, b.size() * 4).wait();
            size_t bad = 0;
            for (size_t i = 0; i < t; ++i) {
                if (past + i + 1 <= 2048) continue;
                std::sort(a.begin() + i * 2048, a.begin() + (i + 1) * 2048);
                std::sort(b.begin() + i * 2048, b.begin() + (i + 1) * 2048);
                for (int k = 0; k < 2048; ++k) bad += a[i * 2048 + k] != b[i * 2048 + k];
            }
            std::printf("new top 2048 against the old: %zu keys differ\n", bad);
        }
        timed("top 2048", [&] { ncvk::dsa_topk(q, sc, n, sel, T, past, 2048); });
        r[m].resize(t * n);
        p[m].resize(t * 2048);
        q.memcpy(r[m].data(), sc, r[m].size() * 4).wait();
        q.memcpy(p[m].data(), sel, p[m].size() * 4).wait();
    }
    double e2 = 0, a2 = 0;
    size_t same = 0, all = 0;
    for (size_t i = 0; i < t; ++i) {
        const size_t len = past + i + 1;
        for (size_t j = 0; j < len; ++j) { const double a = r[0][i * n + j], d = r[1][i * n + j] - a; e2 += d * d; a2 += a * a; }
        if (len <= 2048) continue;
        std::vector<char> in(n, 0);
        for (int k = 0; k < 2048; ++k) in[p[0][i * 2048 + k]] = 1;
        for (int k = 0; k < 2048; ++k) same += in[p[1][i * 2048 + k]];
        all += 2048;
    }
    std::printf("scores: rms difference %.2e of the rms; the same keys chosen: %.4f%%\n", std::sqrt(e2 / a2), all ? 100.0 * same / all : 100.0);
    return !(e2 / a2 < 1e-4);
}

// --bench-gdp <T>: the prompt mixer's passes on made-up rows, each timed; the matrix cores' scan against the plain one
static int bench_gdp(int T) {
    DevQueue q = make_queue();
    const int ps = 18528, C = 16896;
    std::vector<float> hp(static_cast<size_t>(T) * ps), hA(24), hb(24);
    uint32_t s = 7;
    auto rnd = [&] { s = s * 1664525u + 1013904223u; return static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f; };
    for (auto& x : hp) x = 2.0f * rnd();
    for (int i = 0; i < 24; ++i) { hA[i] = -4.f + 0.15f * i; hb[i] = -1.f + 0.05f * i; }
    std::vector<uint16_t> hw(static_cast<size_t>(C) * 4, 0x3F00);  // BF16 0.5
    auto up = [&](const auto& v) { auto* d = dev_alloc<std::decay_t<decltype(v[0])>>(v.size()); q.memcpy(d, v.data(), v.size() * sizeof(v[0])).wait(); return d; };
    float *proj = up(hp), *A = up(hA), *b = up(hb);
    uint16_t* wc = up(hw);
    const size_t t = static_cast<size_t>(T), nS = 24 * 64 * 128;
    float *prev = dev_alloc<float>(3 * C), *co = dev_alloc<float>(t * C), *qn = dev_alloc<float>(t * 3072), *kn = dev_alloc<float>(t * 9216), *beta = dev_alloc<float>(t * 72);
    float *decay = dev_alloc<float>(t * 24), *S = dev_alloc<float>(nS), *out = dev_alloc<float>(t * 1536);
    auto timed = [&](const char* name, auto&& f) {
        for (int i = 0; i < 3; ++i) f();
        q.wait();
        const double t0 = now_s();
        for (int i = 0; i < 20; ++i) f();
        q.wait();
        std::printf("gdp T %d %-6s %.3f ms\n", T, name, (now_s() - t0) / 20 * 1e3);
    };
    std::vector<float> r[2], st[2], cv[2];
    for (int m = 0; m < 2; ++m) {
        ncvk::g_pp_cm = m * 4;
        q.memset(prev, 0, 3 * C * 4);
        timed("conv", [&] { ncvk::gdp_conv(q, proj, ps, prev, wc, co, T, C); });
        cv[m].resize(t * C);
        q.memcpy(cv[m].data(), co, cv[m].size() * 4).wait();
        ncvk::g_pp_cm = m * 6;
        if (m) timed("conv16", [&] { ncvk::gdp_conv(q, proj, ps, prev, wc, co, T, C); });
        timed("mix", [&] { ncvk::gdp_mix(q, S, co, proj, ps, A, b, qn, kn, beta, decay, out, T, C); });
        q.memset(S, 0, nS * 4);
        for (int i = 0; i < 2; ++i) ncvk::gdp_mix(q, S, co, proj, ps, A, b, qn, kn, beta, decay, out, T, C);  // the second starts from a real state
        r[m].resize(t * 1536); st[m].resize(nS);
        q.memcpy(r[m].data(), out, r[m].size() * 4).wait();
        q.memcpy(st[m].data(), S, nS * 4).wait();
    }
    auto diff = [](const char* n, const std::vector<float>& a, const std::vector<float>& c) {
        double e2 = 0, a2 = 0;
        for (size_t i = 0; i < a.size(); ++i) { const double d = c[i] - a[i]; e2 += d * d; a2 += static_cast<double>(a[i]) * a[i]; }
        std::printf("%s: rms difference %.2e of the rms (%.4f)\n", n, std::sqrt(e2 / a2), std::sqrt(a2 / a.size()));
        return e2 / a2;
    };
    diff("conv", cv[0], cv[1]);
    const double d1 = diff("output", r[0], r[1]), d2 = diff("state", st[0], st[1]);
    return !(d1 < 1e-4 && d2 < 1e-4);
}

// gemv micro-benchmark on random weight bytes: --bench-gemv <code> <N> <K> <M>; the weights are copied until they pass 384 MB and the runs
// rotate through the copies (an RX 6900 XT has a 128 MB Infinity Cache, an RX 7900 XTX 96 MB: one small matrix would stay in it)
static int bench_gemv(int code, int N, int K, int M) {
    DevQueue q = make_queue();
    const size_t wb = ncvk::mat_bytes(code, N, K);
    const size_t stride = (wb + 4095) & ~static_cast<size_t>(4095);
    const int copies = static_cast<int>(std::max<size_t>(1, (384u << 20) / stride + 1));
    uint8_t* W = dev_alloc<uint8_t>(stride * copies + 4096);
    float* X = dev_alloc<float>(static_cast<size_t>(M) * K);
    float* Y = dev_alloc<float>(static_cast<size_t>(M) * N);
    uint8_t* e8 = dev_alloc<uint8_t>(2048);
    std::vector<uint8_t> h(wb);
    uint32_t s = 7;
    for (auto& b : h) { s = s * 1664525u + 1013904223u; b = static_cast<uint8_t>(s >> 24); }
    // keep fp16 scales finite: first two bytes of every superblock = 0x3C00 (1.0)
    if (code >= 2 && code <= 8) { const int bs = ncvk::sb_bytes(code); for (size_t o = 0; o + bs <= wb; o += bs) { h[o] = 0; h[o + 1] = 0x3C; } }
    std::vector<float> hx(static_cast<size_t>(M) * K, 0.01f);
    for (int c = 0; c < copies; ++c) q.memcpy(W + stride * c, h.data(), wb).wait();
    q.memcpy(X, hx.data(), hx.size() * 4).wait();
    q.memset(e8, 1, 2048).wait();
    ncvk::init(e8);
    for (int i = 0; i < 3; ++i) ncvk::gemv(q, code, W, N, K, X, Y, M);
    q.wait();
    const int it = std::getenv("NCVK_BENCH_IT") ? std::atoi(std::getenv("NCVK_BENCH_IT")) : std::max(20, 2 * copies);
    const double t0 = now_s();
    for (int i = 0; i < it; ++i) ncvk::gemv(q, code, W + stride * (i % copies), N, K, X, Y, M);
    q.wait();
    const double dt = (now_s() - t0) / it;
    std::printf("gemv code %d N %d K %d M %d: %.3f ms  weights %.1f MB -> %.0f GB/s  %.1f GFMA/s (x%d rows)\n", code, N, K, M, dt * 1e3, wb / 1e6, wb / dt / 1e9, 1.0 * N * K * M / dt / 1e9, M);
    return 0;
}


#ifndef NCVK_VERSION
#define NCVK_VERSION "0.1.85"
#endif

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
static int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), static_cast<unsigned>(p.profile), p.size / 1073741824.0);
    for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

// --bench-pcie: the routed-expert GEMV reading 10 experts from VRAM vs from pinned RAM, and moving those 10 slabs into VRAM by the copy
// queue (DMA) vs by the shader cores (nc_copy)
static int bench_pcie(Engine& E) {
    std::vector<int> g;
    for (size_t i = 0; i < E.ents.size() && g.size() < 10; ++i) if (E.exp_dev[i] && E.exp_host[i]) g.push_back(static_cast<int>(i));
    if (g.size() < 10) { std::fprintf(stderr, "bench-pcie: need 10 experts in VRAM and RAM\n"); return 1; }
    size_t bytes = 0;
    for (int i : g) bytes += E.ents[i].body_bytes;
    float* xin = E.dalloc<float>(10 * 768);
    float* h = E.dalloc<float>(10 * 4096);
    float* eo = E.dalloc<float>(10 * 768);
    E.q.memset(xin, 0, 10 * 768 * 4).wait();
    MultiItem* it_d = E.dalloc<MultiItem>(20);
    auto run_multi = [&](bool host, int iters) {
        std::vector<MultiItem> it(20);
        for (int j = 0; j < 10; ++j) {
            const ExpertEntry& en = E.ents[g[j]];
            const uint8_t* s = host ? E.exp_host[g[j]] : E.exp_dev[g[j]];
            it[j] = MultiItem{addr(s), addr(xin + j * 768), addr(h + j * 4096), en.w1_code, 0};
            it[10 + j] = MultiItem{addr(s + en.w2_off), addr(h + j * 4096), addr(eo + j * 768), en.w2_code, 0};
        }
        E.q.memcpy(it_d, it.data(), 20 * sizeof(MultiItem)).wait();
        const double t0 = now_s();
        for (int i = 0; i < iters; ++i) { gemv_multi(E.q, it_d, 10, 4096, 768); gemv_multi(E.q, it_d + 10, 10, 768, 4096); }
        E.q.wait();
        return (now_s() - t0) / iters;
    };
    run_multi(false, 5);
    const double tv = run_multi(false, 200), th = run_multi(true, 100);
    std::printf("expert GEMV, 10 experts (%.1f MB): from VRAM %.3f ms, from pinned RAM %.3f ms (%.1f GB/s)\n", bytes / 1e6, tv * 1e3, th * 1e3, bytes / th / 1e9);
    // the slabs into VRAM scratch
    std::vector<CopyEnt> ce(10);
    uint32_t mx = 0;
    for (int j = 0; j < 10; ++j) {
        ce[j] = CopyEnt{addr(E.exp_host[g[j]]), addr(E.scratch[j]), E.ents[g[j]].body_bytes & ~15u, 0};
        mx = std::max(mx, ce[j].bytes);
    }
    CopyEnt* ce_d = E.dalloc<CopyEnt>(10);
    E.q.memcpy(ce_d, ce.data(), sizeof(CopyEnt) * 10).wait();
    copy_slabs(E.q, ce_d, 10, mx);
    E.q.wait();
    double t0 = now_s();
    for (int i = 0; i < 50; ++i) copy_slabs(E.q, ce_d, 10, mx);
    E.q.wait();
    const double tk = (now_s() - t0) / 50;
    t0 = now_s();
    for (int i = 0; i < 50; ++i) for (int j = 0; j < 10; ++j) E.qc.memcpy(E.scratch[j], E.exp_host[g[j]], E.ents[g[j]].body_bytes);
    E.qc.wait();
    const double td = (now_s() - t0) / 50;
    std::printf("10 slabs into VRAM: nc_copy %.3f ms (%.1f GB/s), copy queue %.3f ms (%.1f GB/s)\n", tk * 1e3, bytes / tk / 1e9, td * 1e3, bytes / td / 1e9);
    return 0;
}

// strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
static int strata_entry(int argc, char** argv) {
    bool serve = false, info = false, kv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") serve = true;
        else if (a == "--info") info = true;
        else if (a == "--kv") kv = true;
    }
    std::string model;
    Opts o;
    ServeOpts so;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--model") model = nx();
        else if (a == "--info") { if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) model = nx(); }
        else if (a == "--serve" || a == "--kv") {}
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk" || a == "--tmax") o.chunk = std::atoi(nx().c_str());
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--vram-gib") o.vram_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--prefix-cache") so.prefix_cache = std::atoi(nx().c_str()) != 0;
        else if (a == "--vision") so.vision = nx();
        else if (a == "--vision-mode") {
            const std::string m = nx();
            so.vision_cpu = m == "cpu";
            if (m != "gpu" && m != "cpu" && m != "auto") { std::fprintf(stderr, "--vision-mode takes auto, cpu or gpu\n"); return 2; }
        }
        else if (a == "--max-ckpts") so.max_ckpts = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--prof") o.prof = true;
        else if (a == "--dmtp5") o.dmtp5 = nx();
        else if (a == "--dmtp5-lossy") o.lossy = true;
        else if (a == "--spec") o.spec = std::atoi(nx().c_str()) != 0;
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else {
            // flags of the CUDA engine that this one has no use for (vision, drafter, second card, CPU experts ...): accepted and ignored, said on stderr
            std::string val;
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) val = argv[++i];
            std::fprintf(stderr, "[ncvk] ignoring %s %s (not used by the Vulkan engine)\n", a.c_str(), val.c_str());
        }
    }
    if (info && !serve) return cmd_info(model, kv);
    if (!serve) { std::fprintf(stderr, "strata-nemochonk: no command (use --serve --model PACK, --info FILE [--kv], --version)\n"); return 1; }
    if (model.empty()) { std::fprintf(stderr, "strata-nemochonk: --serve needs --model PACK\n"); return 1; }
    if (o.chunk != 0 && (o.chunk < 64 || o.chunk > 8192)) o.chunk = 0;
    o.pack = model;
    try {
        Engine E;
        std::fprintf(stderr, "[ncvk] device %s\n", device_name().c_str());
        o.logit_rows = Engine::kHistSlots;
        E.load(o);
        return run_serve(E, so);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncvk error: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--features") {  // what `strata components add-build` writes into the manifest
        std::printf("nemochonk_pictures\n");
        return 0;
    }
    if (argc >= 2 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
        std::printf("strata-nemochonk %s (ncvk runtime, NemoChonk .strata v3.1, Vulkan)\n", NCVK_VERSION);
        return 0;
    }
    if (argc >= 2) {  // speculative decoding: spec / ident / ident2 / bench-window (ncvk_spec_cmd.cpp)
        const std::string c = argv[1];
        if (c == "spec" || c == "ident" || c == "ident2" || c == "bench-window") return ncvk::spec_main(argc, argv);
    }
    for (int i = 1; i < argc; ++i) { const std::string a = argv[i]; if (a == "--serve" || a == "--info" || a == "--model") return strata_entry(argc, argv); }
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-topk") return selftest_topk() ? 1 : 0;
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--bench-gdp") return bench_gdp(std::atoi(argv[i + 1]));
    for (int i = 1; i + 2 < argc; ++i) if (std::string(argv[i]) == "--bench-idx") return bench_idx(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]));
    for (int i = 1; i + 2 < argc; ++i) if (std::string(argv[i]) == "--bench-attn") return bench_attn(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]));
    for (int i = 1; i + 4 < argc; ++i) if (std::string(argv[i]) == "--bench-gemv") return bench_gemv(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4]));
    Opts o;
    o.chunk = 1024;  // the dev runs: 1024 rows unless --chunk (serve chooses at load)
    std::string prompts, dump;
    int gen = 16, bench_prefill = 0, bench_decode = 0;
    bool golden = false, golden_decode = false, bench_pcie_on = false;
    std::vector<int> speed_sizes;
    int speed_decode = 64;
    std::string speed_tokens;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--pack") o.pack = nx();
        else if (a == "--idx") o.idx = nx();
        else if (a == "--prompts") prompts = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--dump") dump = nx();
        else if (a == "--chunk") o.chunk = std::atoi(nx().c_str());
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--prof") o.prof = true;
        else if (a == "--golden") golden = true;
        else if (a == "--golden-decode") golden = golden_decode = true;
        else if (a == "--bench-prefill") bench_prefill = std::atoi(nx().c_str());
        else if (a == "--speed") { std::istringstream ss(nx()); std::string t; while (std::getline(ss, t, '_')) { std::istringstream s2(t); std::string u; while (std::getline(s2, u, ',')) speed_sizes.push_back(std::atoi(u.c_str())); } }
        else if (a == "--speed-decode") speed_decode = std::atoi(nx().c_str());
        else if (a == "--speed-tokens") speed_tokens = nx();
        else if (a == "--bench-decode") bench_decode = std::atoi(nx().c_str());
        else if (a == "--bench-pcie") bench_pcie_on = true;
        else if (a == "--dmtp5") o.dmtp5 = nx();
        else if (a == "--dmtp5-lossy") o.lossy = true;
        else if (a == "--spec") o.spec = std::atoi(nx().c_str()) != 0;
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    try {
        Engine E;
        std::fprintf(stderr, "[ncvk] device %s\n", device_name().c_str());
        E.load(o);
        if (bench_pcie_on) return bench_pcie(E);
        const int V = E.V;
        std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
        if (!prompts.empty()) {
            std::ifstream f(prompts);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string name;
                ss >> name;
                std::vector<int32_t> ids;
                int x;
                while (ss >> x) ids.push_back(x);
                if (ids.empty()) continue;
                E.reset();
                if (golden) {  // teacher-forced: top-64 + logsumexp of every position
                    const double g0 = now_s();
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), static_cast<int32_t>(ids.size()), static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    E.all_cb = [&](const float* l, int, int nr) {
                        for (int r = 0; r < nr; ++r) {
                            int32_t tid[64]; float tv[64], lse;
                            topk64(l + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                            std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                        }
                    };
                    if (golden_decode) {  // the same positions one token at a time through the decode kernels (M=1 GEMVs, lane-contiguous experts, no-sync MoE)
                        E.all_cb = nullptr;
                        std::vector<float> l1;
                        for (size_t i = 0; i < ids.size(); ++i) {
                            E.forward(&ids[i], 1, &l1, 1);
                            int32_t tid[64]; float tv[64], lse;
                            topk64(l1.data(), V, tid, tv, &lse);
                            std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                        }
                    } else {
                    E.forward(ids.data(), static_cast<int>(ids.size()), nullptr, 0);
                    }
                    E.all_cb = nullptr;
                    std::printf("golden %s: %zu positions in %.1fs\n", name.c_str(), ids.size(), now_s() - g0);
                    std::fflush(stdout);
                    continue;
                }
                if (E.o.spec && !df) {  // --spec 1 / --dmtp5: the same greedy tokens through the speculative cycle (LOOK, then DMTP-5 when loaded)
                    static Look lk;
                    SpecStats st;
                    SpecOpts so;
                    so.eos = -1;  // (gen tokens, as the plain loop below)
                    std::vector<int32_t> gens;
                    double tpf = 0;
                    const double s0 = now_s();
                    spec_generate(E, ids, gen, gens, true, lk, st, so, &tpf);
                    const double s1 = now_s();
                    std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                    for (auto g : gens) std::printf(" %d", g);
                    std::printf("  | prefill %.2fs (%.1f tok/s) decode %.1f tok/s (speculative: windows %llu drafted %llu accepted %llu, dmtp5 %llu/%llu, look %llu/%llu)\n",
                                tpf, ids.size() / tpf, (gens.size() - 1) / std::max(1e-9, (s1 - s0) - tpf), static_cast<unsigned long long>(st.windows),
                                static_cast<unsigned long long>(st.drafted), static_cast<unsigned long long>(st.accepted), static_cast<unsigned long long>(st.mtp_accepted),
                                static_cast<unsigned long long>(st.mtp_drafted), static_cast<unsigned long long>(st.look_accepted), static_cast<unsigned long long>(st.look_drafted));
                    std::fflush(stdout);
                    continue;
                }
                const double t0 = now_s();
                std::vector<float> lg;
                const int nlog = std::min<int>(64, static_cast<int>(ids.size()));
                E.forward(ids.data(), static_cast<int>(ids.size()), &lg, nlog);
                const double t1 = now_s();
                std::vector<int32_t> gens;
                // the prompt positions: top-64 per logged position
                if (df) {
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), nlog, static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    for (int r = 0; r < nlog; ++r) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(lg.data() + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                }
                int32_t nxt = E.next_token_greedy_from(lg.data() + static_cast<size_t>(nlog - 1) * V);
                gens.push_back(nxt);
                const double t2 = now_s();
                for (int g = 1; g < gen; ++g) {
                    std::vector<float> l1;
                    E.forward(&nxt, 1, &l1, 1);
                    if (df) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(l1.data(), V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                    nxt = E.next_token_greedy_from(l1.data());
                    gens.push_back(nxt);
                }
                const double t3 = now_s();
                std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                for (auto g : gens) std::printf(" %d", g);
                std::printf("  | prefill %.2fs (%.1f tok/s) decode %.1f tok/s (incl. host argmax)\n", t1 - t0, ids.size() / (t1 - t0), (gen > 1) ? (gen - 1) / (t3 - t2) : 0.0);
                std::fflush(stdout);
            }
        }
        if (df) std::fclose(df);
        if (!speed_sizes.empty()) {
            // speed rows: real token stream (cycled), prefill at each size then a greedy decode at that context; JSON to stdout lines "SPEED {...}"
            std::vector<int32_t> pool_ids;
            {
                std::ifstream f(speed_tokens);
                std::string line;
                while (std::getline(f, line)) {
                    std::istringstream ss(line);
                    std::string nm;
                    ss >> nm;
                    int x;
                    while (ss >> x) pool_ids.push_back(x);
                }
            }
            if (pool_ids.empty()) { std::fprintf(stderr, "no --speed-tokens\n"); return 2; }
            for (int P : speed_sizes) {
                std::vector<int32_t> ids(P);
                for (int i = 0; i < P; ++i) ids[i] = pool_ids[i % pool_ids.size()];
                E.reset();
                E.n_hit = E.n_miss = E.n_ram_hit = E.n_disk_hit = 0;
                const double t0 = now_s();
                E.forward(ids.data(), P, nullptr, 1);
                const double t1 = now_s();
                E.fold_counters();
                const long h1 = E.n_hit, m1 = E.n_miss, rr1 = E.n_ram_hit, dd1 = E.n_disk_hit;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                // decode: the first token from the prefill logits, then speed_decode steps
                int32_t tok = E.next_token_greedy();
                E.fold_counters();
                E.n_hit = E.n_miss = 0;
                const double d0 = now_s();
                double rec = 0;  // host time spent recording the step (forward returns before the device is done)
                for (int g = 0; g < speed_decode; ++g) {
                    const double r0 = now_s();
                    E.forward(&tok, 1, nullptr, 1);
                    rec += now_s() - r0;
                    tok = E.next_token_greedy();
                }
                const double d1 = now_s();
                std::fprintf(stderr, "[ncvk] decode: %.2f ms a step, of which %.2f ms recording on the host; experts admitted %ld\n", 1e3 * (d1 - d0) / speed_decode, 1e3 * rec / speed_decode, E.n_promoted);
                E.fold_counters();
                std::printf("SPEED {\"prefill_tokens\": %d, \"prefill_s\": %.3f, \"prefill_tok_s\": %.1f, \"decode_tokens\": %d, \"decode_s\": %.3f, \"decode_tok_s\": %.2f, "
                            "\"prefill_expert_layer_hits\": %ld, \"prefill_expert_layer_misses\": %ld, \"decode_expert_hits\": %ld, \"decode_expert_misses\": %ld, \"misses_from_ram_tier\": %ld, \"misses_from_pack_file\": %ld, \"vram_free_gib\": %.2f}\n",
                            P, t1 - t0, P / (t1 - t0), speed_decode, d1 - d0, speed_decode / (d1 - d0), h1, m1, E.n_hit, E.n_miss, rr1, dd1, E.free_gib());
                std::fflush(stdout);
            }
        }
        if (bench_prefill > 0) {
            std::vector<int32_t> ids(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ids[i] = 1000 + (i * 7919) % 50000;
            E.reset();
            const double t0 = now_s();
            E.forward(ids.data(), bench_prefill, nullptr, 1);
            const double t1 = now_s();
            std::printf("BENCH prefill %d tokens: %.2fs = %.1f tok/s (expert hits %ld misses %ld)\n", bench_prefill, t1 - t0, bench_prefill / (t1 - t0), E.n_hit, E.n_miss);
            if (bench_decode > 0) {
                int32_t tok = ids.back();
                E.n_hit = E.n_miss = 0;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                const double d0 = now_s();
                for (int g = 0; g < bench_decode; ++g) {
                    E.forward(&tok, 1, nullptr, 1);
                    tok = E.next_token_greedy();
                }
                const double d1 = now_s();
                std::printf("BENCH decode %d tokens: %.2fs = %.2f tok/s (expert hits %ld misses %ld)\n", bench_decode, d1 - d0, bench_decode / (d1 - d0), E.n_hit, E.n_miss);
            }
        }
        if (o.prof) for (auto& kv : E.prof.t) std::printf("PROF %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]);
        std::printf("expert hits %ld misses %ld (from the RAM tier %ld, from the pack file %ld) resident %d ram-tier %d\n", E.n_hit, E.n_miss, E.n_ram_hit, E.n_disk_hit, E.n_resident, E.n_ram);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncvk error: %s\n", e.what());
        return 1;
    }
    return 0;
}
