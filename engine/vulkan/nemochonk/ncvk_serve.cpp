// ncvk_serve.cpp - see ncvk_serve.hpp
#include "ncvk_serve.hpp"

#include "ncvk_mtp.hpp"
#include "ncvk_spec.hpp"
#include "ncvk_vision.hpp"
#include "ncx_vision.hpp"
#include "ncx_vision_cpu.hpp"
#include "../nc_sampling.hpp"   // nc_random_seed: a request with no seed= gets a fresh one, as the CUDA / HIP / Metal engines (upstream c2d9fb78b)

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <random>

namespace ncvk {

namespace {

// one picture of a request: what its file holds (the same tokens with another picture are another prompt) and its [IMG] tokens
struct ImgSig {
    uint64_t hash = 0, bytes = 0;
    size_t n_tokens = 0;
    bool same_file(const ImgSig& o) const { return hash == o.hash && bytes == o.bytes; }
};

bool hash_file(const std::string& path, ImgSig& s) {  // FNV-1a, as ncx_serve.inc
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    s.hash = 14695981039346656037ull;
    s.bytes = 0;
    std::vector<uint8_t> buf(1 << 16);
    size_t n;
    while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
        s.bytes += n;
        for (size_t i = 0; i < n; ++i) { s.hash ^= buf[i]; s.hash *= 1099511628211ull; }
    }
    const bool ok = !std::ferror(f);
    std::fclose(f);
    return ok;
}

std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) && std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o.push_back(static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16)));
            i += 2;
        } else o.push_back(s[i]);
    }
    return o;
}

struct Ckpt {
    std::vector<int> toks;      // tokens covered by the state (size == past)
    std::vector<ImgSig> imgs;   // the pictures whose [IMG] tokens lie in toks (whole pictures only)
    std::shared_ptr<std::vector<float>> blob;   // per GDP layer: ssm state, conv tails
    uint64_t used = 0;
    // (a drafting server) the DMTP-5 drafter's state at the same position: its window (INT8 K / V and scales, 4.2 MiB at W = 8192), its
    // position and h_prev, so a request that resumes here drafts from its first token with the whole window
    bool has_mtp = false;
    int mtp_mpos = 0, mtp_mpos_lo = 0;
    std::shared_ptr<std::vector<uint8_t>> mtp;   // h_prev [D] f32, kc [W][256] i8, vc [W][256] i8, ks [W] f32, vs [W] f32
    // (the end of a plain decode) the logits row after the last token it covers: a request whose prompt is exactly toks resumes here with
    // no prompt row to run.  A stopped answer's checkpoint covers every token it emitted but the last; its continuation (the prompt, the
    // answer) found no checkpoint shorter than itself but the end of the prompt and ran the answer again as a prompt
    std::vector<float> logits;
    std::shared_future<void> ready;   // blob and mtp are filled (ckpt_save: a worker copies them out of the pinned buffer)
};

// The card copies a checkpoint into this pinned buffer (~5 ms); a worker moves it to the checkpoint's own memory beside the next work.
// Copied there directly, a new checkpoint's 32 MB of fresh pages cost ~30 ms, twice before a turn's first token.
struct CkptPin {
    uint8_t* p = nullptr;
    size_t bytes = 0;
    std::shared_future<void> busy;    // the worker still reads it
};

constexpr size_t kSsm = 24 * 64 * 128, kPrev = 3 * 16896;

// the drafter's part of a checkpoint (queued with the GDP copies; the caller waits).  Only a window that follows the trunk exactly: after
// the waiting cells went in, its next cell is the trunk's last position (mpos == past - 1), h_prev that position's hidden row
size_t ckpt_mtp_bytes(const Engine& e) { return static_cast<size_t>(e.D) * 4 + static_cast<size_t>(e.mtp->W) * 520; }
void ckpt_save_mtp(Engine& e, Ckpt& c, uint8_t* pin = nullptr) {
    MtpState& m = *e.mtp;
    mtp_flush(e);
    c.has_mtp = m.mpos == e.past - 1;
    if (!c.has_mtp) {
        std::fprintf(stderr, "[ncvk] serve: the drafter's window is at %d, the trunk at %d: the checkpoint keeps no window\n", m.mpos, e.past);
        return;
    }
    const size_t W = static_cast<size_t>(m.W), D = static_cast<size_t>(e.D);
    c.mtp_mpos = m.mpos;
    c.mtp_mpos_lo = m.mpos_lo;
    if (!pin) c.mtp = std::make_shared<std::vector<uint8_t>>(ckpt_mtp_bytes(e));
    uint8_t* b = pin ? pin : c.mtp->data();
    e.q.memcpy(b, m.h_prev, D * 4);
    e.q.memcpy(b + D * 4, m.kc, W * 256);
    e.q.memcpy(b + D * 4 + W * 256, m.vc, W * 256);
    e.q.memcpy(b + D * 4 + W * 512, m.ks, W * 4);
    e.q.memcpy(b + D * 4 + W * 512 + W * 4, m.vs, W * 4);
}

void ckpt_save(Engine& e, Ckpt& c, bool save_mtp, CkptPin& pin) {
    const size_t n = e.gdp_S.size(), nb = n * (kSsm + kPrev) * 4, nm = save_mtp ? ckpt_mtp_bytes(e) : 0;
    if (pin.busy.valid()) pin.busy.wait();
    if (pin.bytes < nb + nm) {
        pin.p = e.halloc<uint8_t>(nb + nm);  // (at most twice in a server's life: without and with the drafter's part)
        if (!pin.p) throw std::runtime_error("pinned allocation failed (checkpoint)");
        pin.bytes = nb + nm;
    }
    for (size_t i = 0; i < n; ++i) {
        float* b = reinterpret_cast<float*>(pin.p) + i * (kSsm + kPrev);
        e.q.memcpy(b, e.gdp_S[i], kSsm * 4);
        e.q.memcpy(b + kSsm, e.gdp_prev[i], kPrev * 4);
    }
    c.has_mtp = false;
    if (save_mtp) ckpt_save_mtp(e, c, pin.p + nb);
    e.q.wait();
    c.blob = std::make_shared<std::vector<float>>();
    if (c.has_mtp) c.mtp = std::make_shared<std::vector<uint8_t>>();
    c.ready = pin.busy = std::async(std::launch::async, [blob = c.blob, mtp = c.has_mtp ? c.mtp : nullptr, src = pin.p, nb, nm]() {
        const float* f = reinterpret_cast<const float*>(src);
        blob->assign(f, f + nb / 4);
        if (mtp) mtp->assign(src + nb, src + nb + nm);
    }).share();
}

// restore_mtp: the drafter's window too (the checkpoint has one and the request drafts)
void ckpt_restore(Engine& e, const Ckpt& c, bool restore_mtp) {
    if (c.ready.valid()) c.ready.get();
    const size_t n = e.gdp_S.size();
    for (size_t i = 0; i < n; ++i) {
        const float* b = c.blob->data() + i * (kSsm + kPrev);
        e.q.memcpy(e.gdp_S[i], b, kSsm * 4);
        e.q.memcpy(e.gdp_prev[i], b + kSsm, kPrev * 4);
    }
    if (restore_mtp) {
        MtpState& m = *e.mtp;
        const size_t W = static_cast<size_t>(m.W), D = static_cast<size_t>(e.D);
        const uint8_t* b = c.mtp->data();
        e.q.memcpy(m.h_prev, b, D * 4);
        e.q.memcpy(m.kc, b + D * 4, W * 256);
        e.q.memcpy(m.vc, b + D * 4 + W * 256, W * 256);
        e.q.memcpy(m.ks, b + D * 4 + W * 512, W * 4);
        e.q.memcpy(m.vs, b + D * 4 + W * 512 + W * 4, W * 4);
        m.mpos = c.mtp_mpos;
        m.mpos_lo = c.mtp_mpos_lo;
    }
    e.q.wait();
    e.past = static_cast<int>(c.toks.size());
}

size_t lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    const size_t n = std::min(std::min(a.size(), b.size()), lim);
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// one draw from the n largest logits lg (idx: their tokens), largest first
int draw(const int* idx, const float* lg, int n, float temp, float top_p, float min_p, std::mt19937_64& rng) {
    std::vector<double> p(static_cast<size_t>(n));
    const double mx = lg[0];
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[static_cast<size_t>(i)] = std::exp((lg[static_cast<size_t>(i)] - mx) / temp); sum += p[static_cast<size_t>(i)]; }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[static_cast<size_t>(i)] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[static_cast<size_t>(i)]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[static_cast<size_t>(i)];
    if (!(tot > 0.0) || !std::isfinite(tot)) return idx[0];
    const double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    double c = 0;
    for (int i = 0; i < keep; ++i) { c += p[static_cast<size_t>(i)]; if (r <= c) return idx[static_cast<size_t>(i)]; }
    return idx[0];
}

constexpr int kTop = 512, kCap = 2046;   // the candidates of a draw; the most entries nc_cand.comp returns a row

// sample() from a row's candidates (nc_cand.comp: {count, flag, (index, logit bits) ..}), the same token; -1: they do not do, take the row
int sample_cands(const uint32_t* c, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const uint32_t m = c[0];
    if (c[1] != 0 || m < static_cast<uint32_t>(kTop) || m > static_cast<uint32_t>(kCap)) return -1;
    static thread_local std::vector<std::pair<float, int>> v;
    v.resize(m);
    for (uint32_t i = 0; i < m; ++i) { float x; std::memcpy(&x, c + 3 + 2 * i, 4); v[i] = {x, static_cast<int>(c[2 + 2 * i])}; }
    const int n = top_k > 0 ? std::min(kTop, top_k) : kTop;
    std::partial_sort(v.begin(), v.begin() + n, v.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    int idx[kTop];
    float lg[kTop];
    for (int i = 0; i < n; ++i) { idx[i] = v[static_cast<size_t>(i)].second; lg[i] = v[static_cast<size_t>(i)].first; }
    return draw(idx, lg, n, temp, top_p, min_p, rng);
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p).  A logit that is not finite counts as
// -1e30 and a row whose weights sum to zero or to no number takes its top candidate (ncx_sample's rule).  The sort orders infinities and
// never prefers a NaN found past its first NC entries (it compares false both ways), so the row itself is sorted unless a NaN is among
// those entries or a candidate is not finite; only then a cleaned copy is sorted again.  A row of finite logits goes as before (a
// separate pass over the row to find a NaN cost 0.07 ms a token on the CPU of this machine)
int sample(const float* row, size_t V, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = kTop;
    int n = NC;
    if (top_k > 0) n = std::min(n, top_k);
    // the NC largest, equal logits by the lower index.  The NC-th largest of the 64-entry blocks' maxima is a floor under the row's NC-th
    // value: only the entries at or over it are sorted (131072 random logits: 0.47 -> 0.19 ms a token, EPYC 7453, 2026-12-28)
    std::vector<int> idx;
    std::vector<float> bm;
    auto top = [&](const float* l) -> bool {
        constexpr size_t B = 64;
        const size_t nb = V / B;
        float floor = -INFINITY;
        bm.resize(nb);
        for (size_t b = 0; b < nb; ++b) {
            float x = -INFINITY;
            for (size_t i = 0; i < B; ++i) { const float y = l[b * B + i]; x = y > x ? y : x; }  // (a NaN is passed over)
            bm[b] = x;
        }
        if (nb >= static_cast<size_t>(NC)) {
            std::vector<float> t(bm);
            std::nth_element(t.begin(), t.begin() + (NC - 1), t.end(), std::greater<float>());
            floor = t[static_cast<size_t>(NC - 1)];
        }
        idx.clear();
        for (size_t b = 0; b < nb; ++b)
            if (bm[b] >= floor)
                for (size_t i = b * B; i < (b + 1) * B; ++i) if (l[i] >= floor) idx.push_back(static_cast<int>(i));
        for (size_t i = nb * B; i < V; ++i) if (l[i] >= floor) idx.push_back(static_cast<int>(i));
        if (idx.size() < static_cast<size_t>(NC)) return false;  // (NaNs: the cleaned row has none)
        std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) {
            const float x = l[static_cast<size_t>(a)], y = l[static_cast<size_t>(b)];
            return x > y || (x == y && a < b);
        });
        return true;
    };
    bool bad = false;
    for (int i = 0; i < NC; ++i) bad |= !std::isfinite(row[static_cast<size_t>(i)]);
    if (!bad) {
        bad = !top(row);
        for (int i = 0; i < n && !bad; ++i) bad |= !std::isfinite(row[static_cast<size_t>(idx[static_cast<size_t>(i)])]);
    }
    std::vector<float> clean;
    if (bad) {
        clean.assign(row, row + V);
        for (float& v : clean) if (!std::isfinite(v)) v = -1e30f;
        top(clean.data());
    }
    const float* lg = bad ? clean.data() : row;
    std::vector<float> top_v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) top_v[static_cast<size_t>(i)] = lg[static_cast<size_t>(idx[static_cast<size_t>(i)])];
    return draw(idx.data(), top_v.data(), n, temp, top_p, min_p, rng);
}

struct Queue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> cmds;
    bool eof = false;
    // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
    std::atomic<uint64_t> stop_for{0};
};

}  // namespace

int run_serve(Engine& e, const ServeOpts& so) {
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Queue> qp = std::make_shared<Queue>();
    Queue& q = *qp;
    std::thread rd([qp]() {
        Queue& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    rd.detach();

    const int V = e.V;
    const int tmax = e.CH;
    // SPECULATIVE DECODING (Opts::spec, which --dmtp5 turns on): a greedy request (temperature <= 0) drafts, LOOK first, then the DMTP-5
    // drafter when it is loaded; a verify window keeps the drafts the trunk itself would have produced, so the answer is the plain one.  A
    // sampled request decodes one token a step, unless the DMTP-5 drafter is loaded or NCVK_SPEC_SAMPLED=1: then a window's rows are sampled in order with the request's own
    // random numbers and a draft is kept when the sampled token equals it, the same tokens as without drafting for the same seed.  Only where a window gives the decode step's bits (Engine::window_exact)
    const bool serve_spec = e.o.spec && e.window_exact();
    const bool serve_mtp = serve_spec && e.mtp && e.mtp->loaded;
    // sampled requests draft where the DMTP-5 drafter is loaded (RX 9070 XT, temperature 0.7: chat 74.4 -> 80.9 tok/s, code conversation 74.8 ->
    // 83.2); with LOOK alone it brought nothing (75.1 / 72.5), so they decode plain there
    const bool spec_sampled = serve_spec && (std::getenv("NCVK_SPEC_SAMPLED") ? std::atoi(std::getenv("NCVK_SPEC_SAMPLED")) != 0 : serve_mtp || e.o.spec_sampled);
    if (e.o.spec && !serve_spec)
        std::fprintf(stderr, "[ncvk] serve: drafting off: the verify window is exact only when every expert is in VRAM or pinned RAM (more --ram-gib)\n");
    // the picture reader: on the card (ncvk_vision.hpp), and on the processor with --vision-mode cpu, for a picture the card's prompt buffers
    // do not hold, or on a card without the prompt's fast products; the processor's copy is loaded when it is first needed
    std::unique_ptr<NcxVision> vis_cpu;
    std::unique_ptr<VisionGpu> vis_gpu;
    const bool vis = !so.vision.empty();
    auto load_cpu = [&](std::string& err) {
        if (vis_cpu) return true;
        const double tv = now_s();
        std::unique_ptr<NcxVision> p(new NcxVision());
        if (!p->load(so.vision, false, err)) return false;
        vis_cpu = std::move(p);
        std::fprintf(stderr, "[ncvk] picture reader on the processor (%s): %.2f GiB of RAM, loaded in %.1f s\n", ncx_vision_cpu_isa(), vis_cpu->ram_bytes() / 1073741824.0, now_s() - tv);
        return true;
    };
    if (vis) {
        std::string err;
        if (!so.vision_cpu) {
            const double tv = now_s();
            vis_gpu.reset(new VisionGpu(e));
            if (!vis_gpu->load(so.vision, err)) { std::fprintf(stderr, "[ncvk] --vision: %s\n", err.c_str()); return 1; }
            if (vis_gpu->max_patches() <= 0) vis_gpu.reset();
            else std::fprintf(stderr, "[ncvk] picture reader on the card: %.2f GiB of pinned RAM, pictures of up to %d tokens, loaded in %.1f s\n",
                              vis_gpu->ram_bytes() / 1073741824.0, vis_gpu->max_patches() / 4, now_s() - tv);
        }
        if (!vis_gpu && !load_cpu(err)) { std::fprintf(stderr, "[ncvk] --vision: %s\n", err.c_str()); return 1; }
    }
    static const bool vis_check = std::getenv("NCVK_VISION_CHECK") != nullptr;  // (a test) both readers on every picture, their rows compared
    std::printf("INFO engine=ncvk-serve-0 arch=nemochonk backend=vulkan gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d\n",
                V, tmax, e.n_resident, static_cast<int>(e.ents.size()), e.n_resident, static_cast<int>(e.ents.size()), static_cast<int>(e.ram_bytes >> 20), serve_mtp ? 1 : 0,
                vis ? 1 : 0, so.prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e.o.max_ctx);
    std::fflush(stdout);

    std::vector<Ckpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    uint64_t clock = 0;
    e.reset();
    float* const row = e.halloc<float>(static_cast<size_t>(V) * Engine::kHistSlots);  // pinned: the sampled rows on the host
    if (!row) throw std::runtime_error("pinned logits rows: allocation failed");
    // the sampler's candidates are picked on the card (nc_cand.comp); NCVK_GPU_CANDS=0: the host reads whole rows, 2 (a test): both, compared
    const int gpu_cands = std::getenv("NCVK_GPU_CANDS") ? std::atoi(std::getenv("NCVK_GPU_CANDS")) : 1;
    const size_t cstride = 2 + 2 * static_cast<size_t>(kCap);
    uint32_t* const cand_w = gpu_cands ? e.dalloc<uint32_t>(static_cast<size_t>(Engine::kHistSlots) * 264) : nullptr;
    uint32_t* const cand_d = gpu_cands ? e.dalloc<uint32_t>(static_cast<size_t>(Engine::kHistSlots) * cstride) : nullptr;
    uint32_t* const cand_h = gpu_cands ? e.halloc<uint32_t>(static_cast<size_t>(Engine::kHistSlots) * cstride) : nullptr;
    if (gpu_cands && !cand_h) throw std::runtime_error("pinned candidates: allocation failed");
    long cand_n = 0, cand_whole = 0, cand_bad = 0;
    auto fetch_rows = [&](int n) {
        if (gpu_cands) {
            cand_rows(e.q.s, e.logits, V, cand_w, cand_d, n, kTop, kCap);
            e.q.memcpy(cand_h, cand_d, static_cast<size_t>(n) * cstride * 4).wait();
        } else {
            e.q.memcpy(row, e.logits, static_cast<size_t>(n) * V * 4).wait();
        }
    };
    auto sample_row = [&](int r, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) -> int {
        if (!gpu_cands) return sample(row + static_cast<size_t>(r) * V, static_cast<size_t>(V), temp, top_p, min_p, top_k, rng);
        std::mt19937_64 before;
        if (gpu_cands == 2) before = rng;
        const int t = sample_cands(cand_h + static_cast<size_t>(r) * cstride, temp, top_p, min_p, top_k, rng);
        ++cand_n;
        if (t >= 0 && gpu_cands != 2) return t;
        cand_whole += t < 0;
        e.q.memcpy(row, e.logits + static_cast<size_t>(r) * V, static_cast<size_t>(V) * 4).wait();
        if (t < 0) return sample(row, static_cast<size_t>(V), temp, top_p, min_p, top_k, rng);
        const int w = sample(row, static_cast<size_t>(V), temp, top_p, min_p, top_k, before);
        if (w != t) ++cand_bad;
        if (cand_n % 500 == 0) std::fprintf(stderr, "[ncvk] candidates: %ld draws, %ld from the whole row, %ld that differ\n", cand_n, cand_whole, cand_bad);
        return t;
    };
    std::vector<ImgSig> live_imgs;  // the pictures of `live`, in order
    // the pictures inside the first n tokens of `live`; false when n cuts one in two (no checkpoint there)
    auto imgs_at = [&](size_t n, std::vector<ImgSig>& out) {
        out.clear();
        if (live_imgs.empty()) return true;
        size_t c = static_cast<size_t>(std::count(live.begin(), live.begin() + static_cast<long>(n), static_cast<int>(Engine::kImgToken)));
        for (const auto& im : live_imgs) {
            if (c == 0) break;
            if (c < im.n_tokens) return false;
            c -= im.n_tokens;
            out.push_back(im);
        }
        return true;
    };
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size()) cks.erase(cks.begin() + static_cast<long>(i)); else ++i;
        }
    };
    // save_mtp: the drafter's window follows the trunk (a drafting request): the checkpoint keeps it.  save_logits: the logits row 0 is
    // the one after the state's last token (the end of a plain decode loop): the checkpoint keeps it
    CkptPin ck_pin[2];
    int ck_n = 0;
    auto add_ckpt = [&](bool save_mtp, bool save_logits = false) {
        if (!so.prefix_cache || e.past < 16) return;
        for (auto& c : cks) {
            if (c.toks.size() == static_cast<size_t>(e.past) && lcp(c.toks, live, c.toks.size()) == c.toks.size()) {
                if (save_mtp && !c.has_mtp) { if (c.ready.valid()) c.ready.wait(); ckpt_save_mtp(e, c); e.q.wait(); }
                if (save_logits && c.logits.empty()) { c.logits.resize(static_cast<size_t>(V)); e.q.memcpy(c.logits.data(), e.logits, static_cast<size_t>(V) * 4).wait(); }
                c.used = ++clock;
                return;
            }
        }
        std::vector<ImgSig> c_imgs;
        if (!imgs_at(static_cast<size_t>(e.past), c_imgs)) return;
        if (static_cast<int>(cks.size()) >= so.max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + static_cast<long>(v));
        }
        Ckpt c;
        c.toks.assign(live.begin(), live.begin() + e.past);
        c.imgs = std::move(c_imgs);
        if (save_logits) { c.logits.resize(static_cast<size_t>(V)); e.q.memcpy(c.logits.data(), e.logits, static_cast<size_t>(V) * 4); }
        ckpt_save(e, c, save_mtp, ck_pin[ck_n ^= 1]);  // (two buffers: the prompt's last two checkpoints come 15 ms apart)
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    uint64_t gen_seq = 0;
    try {
        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(q.mu);
                q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
                if (q.cmds.empty()) break;
                line = q.cmds.front();
                q.cmds.pop_front();
            }
            if (line == "QUIT" || line == "EXIT") break;
            if (line.rfind("GEN ", 0) != 0) continue;
            const uint64_t gen_no = ++gen_seq;
            auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
            std::istringstream iss(line.substr(4));
            std::string mn;
            if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
            int max_new = std::max(0, std::atoi(mn.c_str()));
            float temp = 0.f, top_p = 1.f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 0;
            bool has_seed = false;
            bool prefill_only = false;
            std::vector<std::string> img_paths;
            std::string tok, csv;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) { csv = tok; continue; }
                const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "temperature" || k == "temp") temp = static_cast<float>(std::atof(v.c_str()));
                else if (k == "top_p") top_p = static_cast<float>(std::atof(v.c_str()));
                else if (k == "min_p") min_p = static_cast<float>(std::atof(v.c_str()));
                else if (k == "top_k") top_k = std::atoi(v.c_str());
                else if (k == "seed" && !v.empty()) {
                    char* endp = nullptr;
                    const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                    if (endp != v.c_str() && *endp == '\0') { seed = static_cast<uint64_t>(uv); has_seed = true; }
                }
                else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
                else if (k == "image") img_paths.push_back(pct_decode(v));
                // predict= (the client's predicted output, a draft source of the CUDA engine's verify loop) is not used: LOOK finds text the
                // answer repeats from the prompt
            }
            if (prefill_only) max_new = 0;
            std::vector<int> ids;
            {
                const char* p = csv.c_str();
                char* endp = nullptr;
                while (*p) {
                    const long v = std::strtol(p, &endp, 10);
                    if (endp == p) { ids.clear(); break; }
                    ids.push_back(static_cast<int>(v));
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
            {
                bool bad = false;
                for (int t : ids) if (t < 0 || t >= V) { bad = true; break; }
                if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
            }
            if (!img_paths.empty() && !vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
            if (static_cast<int>(ids.size()) >= e.o.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
            std::mt19937_64 rng(has_seed ? seed : strata::nemochonk::nc_random_seed());
            const long h0 = e.n_hit, m0 = e.n_miss;

            std::vector<ImgSig> req_imgs(img_paths.size());
            {
                bool bad = false;
                for (size_t i = 0; i < img_paths.size() && !bad; ++i) bad = !hash_file(img_paths[i], req_imgs[i]);
                if (bad) { std::printf("ERR image_failed the picture's file cannot be read\n"); std::fflush(stdout); continue; }
            }
            // a checkpoint holds this request's pictures: its own are the request's first ones, and every [IMG] token of it belongs to one
            auto imgs_ok = [&](const Ckpt& c) {
                if (c.imgs.size() > req_imgs.size()) return false;
                size_t n10 = 0;
                for (size_t i = 0; i < c.imgs.size(); ++i) {
                    if (!c.imgs[i].same_file(req_imgs[i])) return false;
                    n10 += c.imgs[i].n_tokens;
                }
                return req_imgs.empty() || n10 == static_cast<size_t>(std::count(c.toks.begin(), c.toks.end(), static_cast<int>(Engine::kImgToken)));
            };

            // this request drafts (on a drafting server: a greedy one, with NCVK_SPEC_SAMPLED=1 a sampled one too); with the DMTP-5 drafter: its window follows the prompt
            const bool spec_req = serve_spec && (temp <= 0.f || spec_sampled);
            if (serve_mtp && spec_req) e.mtp->sampled_mode(temp > 0.f);
            const bool mtp_req = spec_req && serve_mtp;
            // ---- choose the checkpoint to resume from ----
            // (one that covers the whole prompt only with its logits row, and not for a DMTP-5 request: its drafter needs the prompt's last row)
            int reused = 0;
            const Ckpt* best = nullptr;
            if (so.prefix_cache) {
                for (auto& c : cks) {
                    const size_t pc = c.toks.size();
                    if (pc > ids.size() || (pc == ids.size() && (c.logits.empty() || mtp_req))) continue;
                    if (lcp(c.toks, ids, pc) < pc || !imgs_ok(c)) continue;
                    if (!best || pc > best->toks.size()) best = &c;
                }
            }
            const double t0 = now_s();
            e.img_on = false;
            if (!req_imgs.empty()) {  // read the pictures the checkpoint does not hold
                const size_t skip = best ? best->imgs.size() : 0, from = best ? best->toks.size() : 0;
                std::string err;
                e.img_rows.clear();
                for (size_t i = 0; i < skip; ++i) req_imgs[i].n_tokens = best->imgs[i].n_tokens;
                size_t total = 0;
                for (size_t i = skip; i < img_paths.size() && err.empty(); ++i) {
                    try {
                        std::vector<float> chw;
                        std::vector<uint16_t> rows;
                        int ih = 0, iw = 0, gh = 0, gw = 0;
                        if (!ncx_load_image_rgb(img_paths[i], 0, 0, chw, &ih, &iw)) { err = "the picture cannot be read"; break; }
                        const bool card = vis_gpu && ih / 14 * (iw / 14) <= vis_gpu->max_patches();
                        double ms[4] = {0, 0, 0, 0};
                        gh = ih / 28;
                        gw = iw / 28;
                        if (card ? !vis_gpu->encode(chw.data(), ih, iw, rows, ms, err) : !(load_cpu(err) && vis_cpu->encode(chw.data(), ih, iw, rows, gh, gw, err))) {
                            if (err.empty()) err = "the encoder failed";
                            break;
                        }
                        if (!card) std::copy(vis_cpu->last_ms, vis_cpu->last_ms + 4, ms);
                        if (card && vis_check) {
                            std::vector<uint16_t> want;
                            if (!load_cpu(err) || !vis_cpu->encode(chw.data(), ih, iw, want, gh, gw, err)) break;
                            double lo = 1, sum = 0;
                            for (int t = 0; t < gh * gw; ++t) {
                                double ab = 0, aa = 0, bb = 0;
                                for (int d = 0; d < e.D; ++d) {
                                    const double x = ncxv::bf16_to_f(rows[static_cast<size_t>(t) * e.D + d]), y = ncxv::bf16_to_f(want[static_cast<size_t>(t) * e.D + d]);
                                    ab += x * y; aa += x * x; bb += y * y;
                                }
                                const double c = ab / std::sqrt(aa * bb);
                                lo = std::min(lo, c);
                                sum += c;
                            }
                            std::fprintf(stderr, "[ncvk] vision check: cosine to the processor's rows: mean %.6f, lowest %.6f; processor %.0f ms\n", sum / (gh * gw), lo, vis_cpu->last_ms[3]);
                        }
                        std::fprintf(stderr, "[ncvk] picture %dx%d: %d tokens, read on the %s in %.0f ms (patches %.0f, layers %.0f, adapter %.0f)\n", iw, ih, gh * gw,
                                     card ? "card" : "processor", ms[3], ms[0], ms[1], ms[2]);
                        req_imgs[i].n_tokens = static_cast<size_t>(gh) * gw;
                        total += req_imgs[i].n_tokens;
                        const size_t at = e.img_rows.size();
                        e.img_rows.resize(at + rows.size());
                        for (size_t j = 0; j < rows.size(); ++j) e.img_rows[at + j] = ncxv::bf16_to_f(rows[j]);
                    } catch (const std::bad_alloc&) { err = "out_of_memory"; } catch (const std::exception& ex) { err = ex.what(); }
                }
                if (!err.empty()) { std::printf("ERR image_failed %s\n", err.c_str()); std::fflush(stdout); continue; }
                const size_t n10 = static_cast<size_t>(std::count(ids.begin() + static_cast<long>(from), ids.end(), static_cast<int>(Engine::kImgToken)));
                if (n10 != total || e.img_rows.size() != total * static_cast<size_t>(e.D)) {
                    std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n10, total);
                    std::fflush(stdout);
                    continue;
                }
                e.img_next = 0;
                e.img_on = total > 0;
            }
            const bool mtp_resume = mtp_req && best && best->has_mtp;
            if (serve_spec) {  // (the GDP history and the drafter's weights: theirs, or lent to the expert cache: Engine::lg)
                if (spec_req) {
                    e.loan_take(Engine::kLoanDraftWin);
                    if (!e.hist_loan) e.loan_take(Engine::kLoanHist);  // (else SpecRun takes it back before a window)
                } else {
                    e.loan_give(Engine::kLoanHist);
                    e.loan_give(Engine::kLoanDraftWin);
                }
                if (serve_mtp && mtp_req) e.mtp->new_request();
                if (serve_mtp && (!mtp_req || e.mtp->gate_closed())) mtp_drafter_vram(e, false);
                else if (serve_mtp) mtp_drafter_vram(e, true);
            }
            if (e.cache_check_wanted()) e.cache_check(spec_req ? "greedy request start" : "sampled request start");
            if (best) {
                ckpt_restore(e, *best, mtp_resume);
                e.pp_fresh = false;  // (no prompt-end admissions: Engine::pp_fresh)
                reused = static_cast<int>(best->toks.size());
                const_cast<Ckpt*>(best)->used = ++clock;
                live.resize(static_cast<size_t>(reused));  // KV beyond the resume point is about to be overwritten
                prune();
                e.kv_lend_from(reused);  // (the KV bands past it: lent to the expert cache until the request grows into them)
                if (reused == static_cast<int>(ids.size())) e.q.memcpy(e.logits, best->logits.data(), static_cast<size_t>(V) * 4).wait();
                std::printf("RESUME %d\n", reused);
            } else {
                e.reset();
                live.clear();
                cks.clear();
            }
            live.insert(live.end(), ids.begin() + reused, ids.end());
            live_imgs = std::move(req_imgs);

            // ---- prefill ----
            const int n = static_cast<int>(ids.size());
            // the drafter's window: its cells for the prompt's last W positions are written chunk by chunk (Engine::chunk_cb), h_prev follows;
            // from a checkpoint's window when there is one, else it starts empty at the resume point
            if (mtp_req) mtp_prompt_begin(e, ids.data(), n, reused, mtp_resume);
            int o = reused;
            bool stopped = false;
            double last_pp = t0;
            // with the reasoning off a prompt ends in an empty [THINK] (34) [/THINK] (35), which the same turn leaves out once a reply
            // follows it: a checkpoint right before the pair, or the next turn finds none past the last 4096 border and reads the
            // conversation again (ncx_main.cu's pre_tail).  NCVK_PRE_TAIL=0: off
            int pre_tail = -1;
            static const bool pre_tail_on = !std::getenv("NCVK_PRE_TAIL") || std::atoi(std::getenv("NCVK_PRE_TAIL")) != 0;
            if (pre_tail_on && so.prefix_cache && n >= 18) {
                int pt = n;
                if (ids[static_cast<size_t>(pt - 1)] == 35) --pt;
                if (ids[static_cast<size_t>(pt - 1)] == 34) --pt;
                if (pt < n && pt > reused) pre_tail = pt;
            }
            // NCVK_PP_WIN=N: up to N prompt rows run as verify windows of 8 rows, the decode step's products, not as a chunk (a chunk's expert
            // tiles have room for 16-64 rows, and all its missed experts come before its last layer).  0: off.  The rows are the decode
            // step's bits, not the chunk's, so an answer may differ from the one with it off.  A short turn after a kept prompt, ms for 8 / 20 / 32 / 48 / 64 new
            // tokens, chunk -> windows, 2026-12-28: RX 7900 XTX 104 / 148 / 163 / 180 / 206 -> 43 / 83 / 117 / 168 / 241, RX 6900 XT
            // 138 / 264 / 305 / 348 / 417 -> 76 / 164 / 278 / 370 / 540: 32 is a good N on both
            static const int pp_win = std::getenv("NCVK_PP_WIN") ? std::atoi(std::getenv("NCVK_PP_WIN")) : 32;
            while (o < n) {
                int T = std::min(tmax, n - o);
                const int to4k = 4096 - (o % 4096);
                // (a checkpoint at every 4096th token, but not for a few rows past it: they would cost a chunk of their own, ~190 ms for 23 rows on
                //  the RX 7900 XTX, and the prompt's end has a checkpoint)
                if (to4k < T && n - (o + to4k) >= 256) T = to4k;
                if (o < pre_tail && o + T > pre_tail) T = pre_tail - o;
                e.pp_last = o + T == pre_tail;
                if (T <= pp_win && e.window_exact()) {
                    // a few rows: verify windows (8 rows a window), which read and copy only what their rows use, not a chunk's 64-row products
                    e.loan_take(Engine::kLoanHist);
                    for (int k = 0; k < T;) {
                        const int w = std::min(Engine::kHistSlots, T - k);
                        e.verify(ids.data() + o + k, w);
                        e.rollback(w - 1);  // (every row is kept)
                        k += w;
                        if (k == T && w > 1) e.q.memcpy(e.logits, e.logits + static_cast<size_t>(w - 1) * V, static_cast<size_t>(V) * 4);
                    }
                } else if (o + T == n) e.forward(ids.data() + o, T, nullptr, 1);  // the last chunk also computes the logits of its last row
                else { e.prefill_chunk(ids.data() + o, T, false, 0); e.sync(); }
                o += T;
                if (o < n && (o % 4096 == 0 || o == pre_tail)) {
                    std::vector<int> save(live);
                    live.resize(static_cast<size_t>(o));
                    add_ckpt(mtp_req && e.mtp->have_prev);
                    live = std::move(save);
                }
                const double nw = now_s();
                if (nw - last_pp > 0.25 || o == n) {
                    std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                    std::fflush(stdout);
                    last_pp = nw;
                }
                if (stop_req()) { stopped = true; break; }
            }
            if (mtp_req) {
                if (stopped) mtp_prompt_abort(e);
                else mtp_prompt_end(e, ids.data(), n);  // (the request's context rows of the draft head)
            }
            const double pp_ms = (now_s() - t0) * 1000.0;
            if (stopped) {
                live.resize(static_cast<size_t>(o));
                prune();
                std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
                std::fflush(stdout);
                continue;
            }
            add_ckpt(mtp_req);  // end of prompt
            e.fold_counters();
            const unsigned long long hits_pp = static_cast<unsigned long long>(e.n_hit - h0), look_pp = static_cast<unsigned long long>(e.n_hit - h0 + e.n_miss - m0);
            if (max_new == 0) {
                std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, hits_pp, look_pp);
                std::fflush(stdout);
                continue;
            }

            e.img_on = false;  // (a draft may hold the [IMG] id)
            // ---- decode ----
            auto pick = [&]() -> int {
                if (temp <= 0.f) return e.next_token_greedy();
                fetch_rows(1);
                return sample_row(0, temp, top_p, min_p, top_k, rng);
            };
            int next = pick();
            int gen_cnt = 0;
            const char* finish = "length";
            const double tg0 = now_s();
            SpecStats st;
            double ws0[7], ls0[5] = {e.ls_lent, e.ls_used, e.ls_win, e.ls_want, e.ls_demand};
            std::copy(e.ws, e.ws + 7, ws0);
            bool mtp_live = false;  // (a drafting request) the drafter's window still follows the answer at the end
            if (spec_req) {
                // cycles of the speculative decoder (ncvk_spec.hpp): each feeds the last token and the accepted drafts and emits n_acc + 1
                // tokens.  A window never runs past the context: max_rows is the room left, the last tokens are plain steps
                Look lk;
                const SpecOpts sop;
                SpecRun R(e, lk, st, sop);
                R.fetch = fetch_rows;
                if (temp > 0.f) R.pick = [&](int r) -> int32_t { return sample_row(r, temp, top_p, min_p, top_k, rng); };
                R.begin(ids.data(), n, next, mtp_req);
                int32_t em[Engine::kHistSlots];
                if (!stop_req()) {
                    std::printf("T %d\n", next);
                    std::fflush(stdout);
                    ++gen_cnt;
                    if (next == 2) finish = "stop";
                } else {
                    finish = "stopped";
                }
                while (std::strcmp(finish, "length") == 0 && gen_cnt < max_new) {
                    if (stop_req()) { finish = "stopped"; break; }
                    if (e.past + 1 >= e.o.max_ctx) break;
                    const int ne = R.cycle(max_new - gen_cnt, std::min(Engine::kHistSlots, e.o.max_ctx - 1 - e.past), em);
                    live.push_back(next);  // the last token was fed, and so were the accepted drafts; the last emitted token is not fed yet
                    for (int i = 0; i + 1 < ne; ++i) live.push_back(em[i]);
                    for (int i = 0; i < ne; ++i) std::printf("T %d\n", em[i]);
                    std::fflush(stdout);
                    gen_cnt += ne;
                    next = em[ne - 1];
                    if (next == 2) finish = "stop";
                }
                mtp_live = R.m != nullptr;
                if (st.look_drafted || st.mtp_drafted || st.mtp_gated || st.mtp_plain)
                    std::fprintf(stderr, "[ncvk] spec: %d tokens in %llu cycles (%llu windows, %llu plain steps), lookup %llu/%llu accepted, dmtp5 %llu/%llu accepted (%llu cycles, %llu gated, %llu then plain)\n",
                                 gen_cnt, static_cast<unsigned long long>(st.cycles), static_cast<unsigned long long>(st.windows),
                                 static_cast<unsigned long long>(st.plain_steps), static_cast<unsigned long long>(st.look_accepted),
                                 static_cast<unsigned long long>(st.look_drafted), static_cast<unsigned long long>(st.mtp_accepted),
                                 static_cast<unsigned long long>(st.mtp_drafted), static_cast<unsigned long long>(st.mtp_cycles),
                                 static_cast<unsigned long long>(st.mtp_gated), static_cast<unsigned long long>(st.mtp_plain));
                if (e.win_stat) {  // (NCVK_WIN_STATS=1) the request's windows: time by rows, and where their experts came from
                    std::fprintf(stderr, "[ncvk] spec windows ms by rows:");
                    for (int t = 1; t <= Engine::kHistSlots; ++t)
                        if (st.win_n[t]) std::fprintf(stderr, " T%d %.2f (%llu)", t, st.win_ms[t] / st.win_n[t], static_cast<unsigned long long>(st.win_n[t]));
                    const double w = std::max(1.0, e.ws[0] - ws0[0]), pairs = e.ws[1] - ws0[1], items = e.ws[2] - ws0[2], mi = e.ws[3] - ws0[3];
                    const double lr = e.ws[4] - ws0[4], ram = e.ws[5] - ws0[5];
                    const double lw = std::max(1.0, e.ls_win - ls0[2]), took = e.ws[6] - ws0[6];
                    std::fprintf(stderr, "; a window: rows %.2f, items %.1f (%.2f pairs an item), misses %.1f: lent slots %.1f, step ring %.1f, layer ring %.1f, from RAM %.1f; "
                                 "slots wanted %.1f, lent %.1f, kept %.1f (misses that asked %.1f)\n",
                                 pairs / w / (10.0 * e.moe_lids.size()), items / w, pairs / std::max(1.0, items), (mi + took) / w, took / w, (mi - lr - ram) / w, lr / w, ram / w,
                                 (e.ls_want - ls0[3]) / lw, (e.ls_lent - ls0[0]) / lw, (e.ls_used - ls0[1]) / lw, (e.ls_demand - ls0[4]) / lw);
                }
            } else {
                while (gen_cnt < max_new) {
                    if (stop_req()) { finish = "stopped"; break; }
                    std::printf("T %d\n", next);
                    std::fflush(stdout);
                    ++gen_cnt;
                    if (next == 2) { finish = "stop"; break; }
                    if (gen_cnt >= max_new || e.past + 1 >= e.o.max_ctx) { finish = "length"; break; }
                    e.forward(&next, 1, nullptr, 1);
                    live.push_back(next);
                    next = pick();
                }
            }
            const double tg_ms = (now_s() - tg0) * 1000.0;
            add_ckpt(mtp_req && mtp_live, !spec_req);  // end of generation (covers the prompt and every token fed back)
            if (e.cache_check_wanted()) e.cache_check("request end");
            e.fold_counters();
            // <mtp_acc> <mtp_drafted>: the DMTP-5 drafter's drafts (as the CUDA engine's DONE); the lookup's are on stderr
            std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu 0 0\n", gen_cnt, n, pp_ms, tg_ms, finish, static_cast<unsigned long long>(st.mtp_accepted),
                        static_cast<unsigned long long>(st.mtp_drafted), reused, static_cast<unsigned long long>(e.n_hit - h0),
                        static_cast<unsigned long long>(e.n_hit - h0 + e.n_miss - m0));
            std::fflush(stdout);
        }
    } catch (const std::exception& ex) {
        std::printf("ERR engine_failed %s\n", ex.what());
        std::fflush(stdout);
        std::fprintf(stderr, "[ncvk] serve: %s\n", ex.what());
        std::fflush(stderr);
        std::_Exit(1);
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);  // the reader thread may sit in getline: leave without destructors
}

}  // namespace ncvk
