// ncvk_spec.cpp - see ncvk_spec.hpp.  LOOK is ncsy_mtp.cpp's (look_hash4 / look_reset / look_append / look_propose, c7084cf8f); the cycle
// follows ncsy mtp_spec_cycle and ncx spec_generate: one window [y_cur, drafts], the longest prefix of drafts that the window's own argmax
// confirms is kept, plus the window's next token (the bonus), the GDP state goes back to after the last kept token.
#include "ncvk_spec.hpp"

#include "ncvk_mtp.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ncvk {

// (a test) NCVK_SPEC_LOG=FILE: one line a cycle: kind (L lookup, M DMTP-5, P plain after a draft, G gated, F forced plain, - plain), the
// drafts k, the accepted n_acc, the cycle's ms (draft + verify), the DMTP-5 chain's probabilities
static FILE* spec_log() {
    static FILE* f = [] { const char* p = std::getenv("NCVK_SPEC_LOG"); return p ? std::fopen(p, "a") : nullptr; }();
    return f;
}

static inline uint32_t look_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    const uint32_t h = (static_cast<uint32_t>(a) * 2654435761u) ^ (static_cast<uint32_t>(b) * 2246822519u) ^ (static_cast<uint32_t>(c) * 3266489917u) ^
                       (static_cast<uint32_t>(d) * 668265263u);
    return (h ^ (h >> 16)) & Look::kMask;
}

// ---- LOOK version 2 -------------------------------------------------------------------------------------------------------------------

namespace {
// a card's start times (ms) of a window of T rows (T = 1: a plain step), lossless windows (bench-window and spec runs, 2026-12-22/23);
// T values not measured are interpolated.  RX 9070 XT: with the missed experts over the copy queue, 2026-12-29
struct LookCard { const char* match[3]; const char* name; double cw[Engine::kHistSlots + 1]; };
const LookCard kLookCards[] = {
    {{"GFX1201", "9070", nullptr}, "RX 9070 XT", {0, 13.0, 16.9, 17.6, 20.2, 23.4, 26.5, 31.2, 35.9}},
    {{"NAVI31", "7900", nullptr}, "RX 7900 XTX", {0, 9.9, 11.7, 13.3, 15.0, 16.6, 18.2, 19.8, 21.3}},
    {{"NAVI21", "6900", nullptr}, "RX 6900 XT", {0, 16.7, 22.4, 28.2, 34.0, 38.5, 43.0, 47.6, 52.1}},
};
// the prior chance of a LOOK draft by the match's bin (LookModel::bin: 3-4, 5-7, 8-13, 14-31, 32+ tokens), weight kPriorN drafts
constexpr double kLookPrior[LookModel::kBins] = {0.40, 0.65, 0.85, 0.93, 0.96};
constexpr double kPriorN = 4.0;

inline uint32_t look_hash_n(const int32_t* p, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; ++i) h = (h ^ static_cast<uint32_t>(p[i])) * 16777619u + static_cast<uint32_t>(i) * 2654435761u;
    return (h ^ (h >> 15) ^ (h >> 27)) & Look::kMask;
}
}  // namespace

LookModel& look_model() {
    static LookModel m;
    return m;
}

void LookModel::start(const char* dev_name) {
    init = true;
    const LookCard* t = &kLookCards[0];
    for (const LookCard& c : kLookCards)
        for (const char* k : c.match)
            if (k && dev_name && std::strstr(dev_name, k)) { t = &c; card = c.name; }
    std::memcpy(cw0, t->cw, sizeof cw0);
    if (const char* e = std::getenv("NCVK_LOOK_MARGIN")) margin = std::atof(e);
    std::fprintf(stderr, "[ncvk] LOOK: window times start from the %s table (T2 = %.2f plain steps)\n", card, cw0[2] / cw0[1]);
}

double LookModel::t_of(int T) const {
    T = std::max(1, std::min(Engine::kHistSlots, T));
    const double scale = cw[1] > 0 ? cw[1] / cw0[1] : 1.0;
    const double plain = cw[1] > 0 ? cw[1] : cw0[1];
    if (T == 1) return plain;
    // the fitted line, with the start table's T = 2 and T = 8 (scaled) as one window each
    const double x2 = 1.0, y2 = cw0[2] * scale, x8 = Engine::kHistSlots - 1.0, y8 = cw0[Engine::kHistSlots] * scale;
    const double w = sw + 2.0, x = sx + x2 + x8, xx = sxx + x2 * x2 + x8 * x8, y = sy + y2 + y8, xy = sxy + x2 * y2 + x8 * y8;
    const double den = w * xx - x * x;
    const double B = den > 1e-9 ? (w * xy - x * y) / den : (y8 - y2) / (x8 - x2);
    const double A = (y - B * x) / w;
    return std::max(plain, A + std::max(0.0, B) * (T - 1));
}

void LookModel::note_window(int T, double ms) {
    if (T < 1 || T > Engine::kHistSlots || !(ms > 0)) return;
    if (seen[T] < (T == 1 ? 2 : 1)) { ++seen[T]; return; }  // the first windows of a size run cold (pipelines, caches): not a measurement
    if (T == 1) {
        if (cw[1] <= 0) cw[1] = cw0[1];                       // (the average starts from the start table)
        cw[1] = 0.85 * cw[1] + 0.15 * ms;
        return;
    }
    const double d = 0.97, x = T - 1.0;
    sw = d * sw + 1.0; sx = d * sx + x; sxx = d * sxx + x * x; sy = d * sy + ms; sxy = d * sxy + x * ms;
}

double LookModel::q(int b, int j) const {
    b = std::max(0, std::min(kBins - 1, b));
    j = std::max(0, std::min(Engine::kHistSlots - 1, j));
    // (the prior of a later draft: its run of matched tokens is one longer)
    const double pr = j == 0 ? kLookPrior[b] : std::min(0.97, kLookPrior[b] + 0.15);
    return (acc2[mode][b][j] + pr * kPriorN) / (dr2[mode][b][j] + kPriorN);
}

void LookModel::note(int b, int k, int n_acc) {
    b = std::max(0, std::min(kBins - 1, b));
    auto &acc = acc2[mode], &dr = dr2[mode];
    // draft j was checked when drafts 0..j-1 were accepted (j <= n_acc), accepted when j < n_acc; old counts fade
    for (int j = 0; j < k && j < Engine::kHistSlots; ++j) {
        acc[b][j] *= 0.98;
        dr[b][j] *= 0.98;
        if (j > n_acc) continue;
        dr[b][j] += 1.0;
        if (j < n_acc) acc[b][j] += 1.0;
    }
}

int LookModel::choose(int b, int avail) const {
    // every 16th choice takes all the drafts there are: the later drafts' chances stay measured
    if ((++n_choose & 15u) == 0) return std::min(avail, Engine::kHistSlots - 1);
    const double plain = (1.0 + margin) / t_of(1);
    int best = 0;
    double best_v = plain, e = 1.0, run = 1.0;
    for (int k = 1; k <= avail && k + 1 <= Engine::kHistSlots; ++k) {
        run *= q(b, k - 1);
        e += run;
        const double v = e / t_of(k + 1);
        if (v > best_v) { best_v = v; best = k; }
    }
    return best;
}

void Look::index2(size_t p) {
    for (int t = 0; t < kTabs; ++t) {
        const int n = kGram[t];
        if (p + 1 < static_cast<size_t>(n)) break;
        const uint32_t s = look_hash_n(toks.data() + p + 1 - n, n);
        tab[t][s * kWays + head[t][s]] = static_cast<int32_t>(p);
        head[t][s] = static_cast<uint8_t>((head[t][s] + 1) & (kWays - 1));
    }
}

void Look::reset(const int32_t* prompt, int n) {
    static const int ver = [] { const char* e = std::getenv("NCVK_LOOK"); return e ? std::atoi(e) : 2; }();
    static const int mm = [] { const char* e = std::getenv("NCVK_LOOK_MIN"); return e ? std::max(2, std::atoi(e)) : 3; }();
    version = ver == 1 ? 1 : 2;
    min_match = mm;
    toks.assign(prompt, prompt + std::max(0, n));
    cur_end = -1;
    cur_sz = 0;
    last_len = 0;
    if (version == 1) {
        htab.assign(kMask + 1, -1);
        for (int i = 3; i + 1 < n; ++i) htab[look_hash4(prompt[i - 3], prompt[i - 2], prompt[i - 1], prompt[i])] = i;
        return;
    }
    for (int t = 0; t < kTabs; ++t) {
        tab[t].assign(static_cast<size_t>(kMask + 1) * kWays, -1);
        head[t].assign(kMask + 1, 0);
    }
    for (int i = 0; i + 1 < n; ++i) index2(static_cast<size_t>(i));
}

void Look::append(const int32_t* t, int n) {
    for (int i = 0; i < n; ++i) {
        const size_t sz = toks.size();
        if (version == 1) {
            if (sz >= 4) htab[look_hash4(toks[sz - 4], toks[sz - 3], toks[sz - 2], toks[sz - 1])] = static_cast<int32_t>(sz - 1);
        } else if (sz >= 1) {
            index2(sz - 1);
        }
        toks.push_back(t[i]);
    }
}

int Look::match(int& len, int want) const {
    len = 0;
    const int sz = static_cast<int>(toks.size());
    if (sz < min_match + 1) return -1;
    const int32_t* T = toks.data();
    // the longest match wins; past kSure tokens every match is sure, and the one with more tokens after it (up to `want`) wins: the latest
    // repeat of a long run is often the answer itself, a few tokens back, with too few tokens after it for a full window
    constexpr int kSure = 24;
    int best = -1, best_len = 0, best_av = 0;
    auto check = [&](int p) {
        if (p < 0 || p + 1 >= sz || p == best) return;
        int L = 0;
        while (L < kMaxMatch && p - L >= 0 && T[p - L] == T[sz - 1 - L]) ++L;
        if (L < min_match) return;
        const int av = std::min(want, sz - 1 - p), Ls = std::min(L, kSure), Lb = std::min(best_len, kSure);
        if (Ls > Lb || (Ls == Lb && (av > best_av || (av == best_av && (L > best_len || (L == best_len && p > best)))))) {
            best_len = L; best = p; best_av = av;
        }
    };
    if (cur_end >= 0) check(cur_end + static_cast<int>(toks.size() - cur_sz));
    for (int t = kTabs - 1; t >= 0; --t) {
        const int n = kGram[t];
        if (sz < n) continue;
        const uint32_t s = look_hash_n(T + sz - n, n);
        for (int w = 0; w < kWays; ++w) check(tab[t][s * kWays + w]);
    }
    len = best_len;
    return best;
}

int Look::propose(int32_t y_cur, int max_k, int32_t* out, const LookModel* model) {
    last_len = 0;
    if (version == 1) return propose1(y_cur, max_k, out);
    if (!on || max_k <= 0) return 0;
    const size_t sz = toks.size();
    if (sz < 4 || toks[sz - 1] != y_cur) return 0;
    int L = 0;
    const int p = match(L, max_k);
    if (p < 0) { cur_end = -1; return 0; }
    cur_end = p;
    cur_sz = sz;
    last_len = L;
    int avail = 0;
    const int lim = std::min<int>(max_k, static_cast<int>(sz - 1 - static_cast<size_t>(p)));
    while (avail < lim && toks[static_cast<size_t>(p + 1 + avail)] != 2) ++avail;  // stop before EOS
    const int k = model ? model->choose(LookModel::bin(L), avail) : avail;
    for (int i = 0; i < k; ++i) out[i] = toks[static_cast<size_t>(p + 1 + i)];
    return k;
}

int Look::propose1(int32_t y_cur, int max_k, int32_t* out) const {
    if (!on || max_k <= 0) return 0;
    const size_t sz = toks.size();
    if (sz < 5 || toks[sz - 1] != y_cur) return 0;
    const int32_t a = toks[sz - 4], b = toks[sz - 3], c = toks[sz - 2], d = y_cur;
    const int p = htab[look_hash4(a, b, c, d)];
    if (p < 3 || static_cast<size_t>(p + 1) >= sz) return 0;
    if (toks[static_cast<size_t>(p - 3)] != a || toks[static_cast<size_t>(p - 2)] != b || toks[static_cast<size_t>(p - 1)] != c || toks[static_cast<size_t>(p)] != d) return 0;
    const bool match5 = p >= 4 && sz >= 6 && toks[static_cast<size_t>(p - 4)] == toks[sz - 5];
    const int cap = std::min(max_k, match5 ? 7 : 3);
    const int lim = std::min<int>(cap, static_cast<int>(sz - 1 - static_cast<size_t>(p)));
    int k = 0;
    for (int i = 0; i < lim; ++i) {
        const int32_t t = toks[static_cast<size_t>(p + 1 + i)];
        if (t == 2) break;  // stop before EOS
        out[k++] = t;
    }
    return k;
}

void SpecRun::begin(const int32_t* prompt, int n, int32_t y0, bool mtp) {
    m = mtp ? E.mtp : nullptr;
    // h_prev after a one-row step: the decode step leaves its final hidden row unrotated in hfin when the lm_head takes the fused rotation
    const Tensor& lmw = E.T("output.weight");
    hfin_raw1 = !lmw.fwht || gemv_fwht_shape(lmw.code, lmw.cols, false);
    y = y0;
    LookModel& lm = look_model();
    if (!lm.init) {
        gpu::DeviceProp dp{};
        lm.start(gpu::get_device_properties(&dp, 0) == gpu::kSuccess ? dp.name : "");
    }
    lm.mode = pick ? 1 : 0;
    if (FILE* f = spec_log()) std::fprintf(f, "R %d %d\n", n, m ? 1 : 0);
    lk.reset(prompt, n);
    lk.append(&y, 1);
    if (m) mtp_note_tokens(E, &y, 1);
}

int SpecRun::cycle(int budget, int max_rows, int32_t* em) {
    const int32_t EOS = so.eos;
    int32_t chain[Engine::kHistSlots], vt[Engine::kHistSlots];
    ++st.cycles;
    const double td0 = now_s();
    const int max_win = std::min(std::min(std::min(so.max_window, max_rows), Engine::kHistSlots) - 1, budget - 1);
    const int eff_d = m ? std::max(1, std::min(m->max_depth, max_win)) : 0;
    LookModel& lm = look_model();
    int k = max_win > 0 ? lk.propose(y, max_win, chain, &lm) : 0;
    const int look_len = lk.last_len;
    bool used_look = false, used_mtp = false, forced_plain = false;
    int m_depth_last = 0;
    bool gated_now = false;
    const bool exploring = m && m->gate_closed();  // (a DMTP-5 cycle now is an exploring one)
    // with the DMTP-5 drafter (its gate open), a LOOK draft goes first only from a strong match (8 tokens, or 6 and 3 drafts): a short match
    // in free text drafts worse than DMTP-5 (RX 7900 XTX, the stopped chats: 111-113 tok/s with 4-gram LOOK, 107 with every 3-token match)
    const bool look_strong = lk.version != 2 || look_len >= 8 || (look_len >= 6 && k >= 3);
    if (k >= std::max(1, so.look_min) && (!m || ((k >= 2 || eff_d == 1) && (look_strong || m->gate_closed())))) {
        used_look = true;
    } else if (m && max_win > 0 && m->gate_on && m->since_plain >= 64) {
        k = 0;  // a plain step after 64 cycles without one: plain_ms stays measured (else slow cold first steps could hold the gate open)
        forced_plain = true;
    } else if (m && max_win > 0 && m->gate_closed() &&
               (E.lg[Engine::kLoanDraftStep].cache ? (++m->gated % m->loan_explore) != 0 : (++m->gated & ((8u << m->explore) - 1u)) != 0)) {
        k = 0;  // drafting has cost more than it saved lately: a plain step (every 8th, 16th or 32nd cycle still drafts: MtpState::explore)
        ++st.mtp_gated;
        ++m->closed_run;
        gated_now = true;
    } else if (m && max_win > 0) {
        // DMTP-5: the chain on the card, cut on the host at the first draft below dcut (or EOS): the drafts of a step-by-step chain.
        // Policy 1 runs it only as deep as the time model could use it (every 32nd cycle the whole depth: the times stay measured).
        int dd = eff_d;
        if (m->policy == 1 && m->adapt && ((m->cycles + 1) & 31u) != 0) dd = std::min(eff_d, std::max(1, m->useful_depth()));
        mtp_draft(E, y, dd);
        m_depth_last = dd;
        m->mpos += 1;  // step 0's cell (y_cur, h_prev) is committed
        k = 0;
        chain[k++] = m->res_h[0].tok;
        for (int d = 1; d < dd; ++d) {
            if (m->res_h[d - 1].tok == EOS || m->res_h[d - 1].prob < m->dcut) break;
            chain[k++] = m->res_h[d].tok;
        }
        if (m->policy == 1 && (++m->cycles & 31u) != 0) {  // (every 32nd cycle keeps the whole cut chain: the window times stay measured)
            float pr[MtpState::kMaxDepth];
            for (int d = 0; d < k; ++d) pr[d] = m->res_h[d].prob;
            k = m->choose_k(pr, k);
        }
        used_mtp = true;
        st.mtp_steps += static_cast<uint64_t>(dd);
    } else {
        k = 0;
    }
    const double tv0 = now_s();
    st.t_draft += tv0 - td0;
    if (m) m->since_plain = k == 0 ? 0 : m->since_plain + 1;
    // a closed gate lends the draft-step weights to the expert cache (an exploring cycle takes them back: mtp_draft)
    if (m && m->gate_closed() && E.lg[Engine::kLoanDraftStep].on && !E.lg[Engine::kLoanDraftStep].cache) mtp_drafter_vram(E, false);
    if (k == 0 && E.hist_loan && ++since_win >= E.hist_idle && !E.lg[Engine::kLoanHist].cache) E.loan_give(Engine::kLoanHist);
    if (k == 0) {  // no draft: a plain decode step
        E.forward(&y, 1, nullptr, 1);
        const int32_t y0 = y;
        if (pick) {
            E.q.memcpy(rows, E.logits, static_cast<size_t>(E.V) * 4).wait();
            y = pick(rows);
        } else {
            y = E.next_token_greedy();
        }
        em[0] = y;
        lk.append(&y, 1);
        if (m) {
            mtp_note_tokens(E, &y, 1);
            if (!used_mtp) mtp_defer_cell(E, y0, m->h_prev);  // the cell (y_cur, h_prev) (a draft step 0 wrote it), then h_prev
            if (hfin_raw1) E.q.memcpy(m->h_prev, E.hfin, static_cast<size_t>(E.D) * 4);
            else m = nullptr;  // (no unrotated row to continue from: LOOK only from here)
        }
        ++st.plain_steps;
        ++st.emitted;
        const double dt = now_s() - tv0;
        // (a forced plain step is the only fresh plain time while the gate is open: it weighs more)
        if (m) m->note_window(1, 1e3 * dt, forced_plain ? 0.5 : 0.1);
        lm.note_window(1, 1e3 * dt);
        if (used_mtp) {  // (E.mtp: m is null here when the step above had no unrotated row)
            ++st.mtp_plain;
            E.mtp->gain = 0.9 * E.mtp->gain - 0.1 * 1e3 * (tv0 - td0);  // the draft time, nothing saved
            if (exploring) E.mtp->explore = std::min(2, E.mtp->explore + 1);
        }
        st.t_verify += dt;
        st.win_ms[1] += 1e3 * dt;
        ++st.win_n[1];
        if (FILE* f = spec_log()) {
            std::fprintf(f, "%c 0 0 %.3f %.3f", used_mtp ? 'P' : forced_plain ? 'F' : gated_now ? 'G' : '-', 1e3 * (now_s() - td0), 1e3 * (tv0 - td0));
            if (used_mtp) for (int d = 0; d < m_depth_last; ++d) std::fprintf(f, " %.3f", E.mtp->res_h[d].prob);
            std::fprintf(f, "\n");
        }
        return 1;
    }
    const int T = k + 1;
    since_win = 0;
    if (E.lg[Engine::kLoanHist].cache) E.loan_take(Engine::kLoanHist);  // (the GDP history was lent between windows: NCVK_HIST_LOAN)
    vt[0] = y;
    for (int i = 0; i < k; ++i) vt[i + 1] = chain[i];
    E.verify(vt, T);
    int n_acc = 0;
    int32_t bonus;
    if (pick) {
        // sampled: the plain loop's sampler on row 0, 1, ..: a row's token that equals the draft accepts it, the first other token is the
        // window's last one.  One draw a token emitted and none after it, so the answer is the plain loop's for the same seed
        const size_t V = static_cast<size_t>(E.V);
        E.q.memcpy(rows, E.logits, static_cast<size_t>(T) * V * 4).wait();
        for (;;) {
            bonus = pick(rows + static_cast<size_t>(n_acc) * V);
            if (n_acc >= k || bonus != chain[n_acc] || bonus == EOS || n_acc >= budget - 1) break;
            ++n_acc;
        }
    } else {
        while (n_acc < k && E.am_h[n_acc] == chain[n_acc]) ++n_acc;
        for (int j = 0; j < n_acc; ++j) if (chain[j] == EOS) { n_acc = j; break; }
        if (n_acc > budget - 1) n_acc = std::max(0, budget - 1);
        bonus = E.am_h[n_acc];
    }
    const double tp = now_s();
    st.t_verify += tp - tv0;
    st.win_ms[T] += 1e3 * (tp - tv0);
    if (m) m->note_window(T, 1e3 * (tp - tv0));
    lm.note_window(T, 1e3 * (tp - tv0));
    if (used_look && lk.version == 2) lm.note(LookModel::bin(look_len), k, n_acc);
    if (used_mtp) {
        const double g = (n_acc + 1) * m->plain_ms() - 1e3 * (tp - td0);
        m->gain = 0.9 * m->gain + 0.1 * g;
        if (!m->gate_closed()) m->closed_run = 0;
        if (exploring) m->explore = g < 0 ? std::min(2, m->explore + 1) : 0;
    }
    ++st.win_n[T];
    ++st.windows;
    st.drafted += static_cast<uint64_t>(k);
    st.accepted += static_cast<uint64_t>(n_acc);
    if (used_mtp) {
        ++st.mtp_cycles; st.mtp_drafted += static_cast<uint64_t>(k); st.mtp_accepted += static_cast<uint64_t>(n_acc);
        for (int d = 0; d < k && d <= n_acc && d < 8; ++d) {
            const int pb = std::max(0, std::min(9, static_cast<int>(m->res_h[d].prob * 10.f)));
            ++st.d_tried[d]; ++st.p_tried[pb];
            if (d < n_acc) { ++st.d_acc[d]; ++st.p_acc[pb]; }
            m->note_draft(m->res_h[d].prob, d < n_acc);
        }
    }
    if (FILE* f = spec_log()) {
        std::fprintf(f, "%c %d %d %.3f %.3f", used_look ? 'L' : 'M', k, n_acc, 1e3 * (now_s() - td0), 1e3 * (tv0 - td0));
        if (used_look) std::fprintf(f, " len %d q %.3f %.3f", look_len, lm.q(LookModel::bin(look_len), 0), lm.q(LookModel::bin(look_len), k - 1));
        if (used_mtp) for (int d = 0; d < m_depth_last; ++d) std::fprintf(f, " %.3f", m->res_h[d].prob);
        std::fprintf(f, "\n");
    }
    if (used_look) { ++st.look_cycles; st.look_drafted += static_cast<uint64_t>(k); st.look_accepted += static_cast<uint64_t>(n_acc); }
    E.rollback(n_acc);
    // the accepted drafts (none is EOS: the accept stops before one) and the window's next token (the bonus): n_acc + 1 <= budget tokens
    for (int j = 0; j < n_acc; ++j) em[j] = chain[j];
    em[n_acc] = bonus;
    st.emitted += static_cast<uint64_t>(n_acc) + 1;
    if (n_acc > 0) lk.append(chain, n_acc);
    lk.append(&bonus, 1);
    if (m) {
        // the drafter's window: the accepted cells (draft j, the trunk's hidden row j), h_prev = the trunk's row n_acc
        if (n_acc > 0) mtp_note_tokens(E, chain, n_acc);
        mtp_note_tokens(E, &bonus, 1);
        if (used_look) mtp_forward_batch(E, &y, m->h_prev, 1, true);  // (LOOK skipped step 0, which writes the cell (y_cur, h_prev))
        if (n_acc > 0) mtp_forward_batch(E, chain, E.hfin_raw, n_acc, true);
        E.q.memcpy(m->h_prev, E.hfin_raw + static_cast<size_t>(n_acc) * E.D, static_cast<size_t>(E.D) * 4);
    }
    y = bonus;
    st.t_post += now_s() - tp;
    return n_acc + 1;
}

int spec_generate(Engine& E, const std::vector<int32_t>& prompt, int max_new, std::vector<int32_t>& out, bool use_spec, Look& lk, SpecStats& st,
                  const SpecOpts& so, double* t_prefill) {
    const int32_t EOS = so.eos;
    out.clear();
    E.reset();
    const bool mtp = use_spec && so.mtp && E.mtp && E.mtp->loaded && E.window_exact();
    const double tp0 = now_s();
    if (mtp) mtp_forward_prompt(E, prompt.data(), static_cast<int>(prompt.size()));  // + the drafter's window and h_prev
    else E.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr, 1);
    int32_t y = E.next_token_greedy();
    if (t_prefill) *t_prefill = now_s() - tp0;
    out.push_back(y);
    if (use_spec && !E.window_exact()) {  // a window would not give the decode step's bits here: plain decode, the same answer
        static bool said = false;
        if (!said) std::fprintf(stderr, "[ncvk] drafting off: the verify window is exact only when every expert is in VRAM or pinned RAM (more --ram-gib)\n");
        said = true;
        use_spec = false;
    }
    if (!use_spec) {
        while (static_cast<int>(out.size()) < max_new && y != EOS) {
            E.forward(&y, 1, nullptr, 1);
            y = E.next_token_greedy();
            out.push_back(y);
        }
        return static_cast<int>(out.size());
    }
    SpecRun R(E, lk, st, so);
    R.begin(prompt.data(), static_cast<int>(prompt.size()), y, mtp);
    int32_t em[Engine::kHistSlots];
    while (static_cast<int>(out.size()) < max_new && R.y != EOS) {
        const int ne = R.cycle(max_new - static_cast<int>(out.size()), Engine::kHistSlots, em);
        out.insert(out.end(), em, em + ne);
    }
    return static_cast<int>(out.size());
}

}  // namespace ncvk
