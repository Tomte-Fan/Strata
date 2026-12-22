// ncvk_spec.cpp - see ncvk_spec.hpp.  LOOK is ncsy_mtp.cpp's (look_hash4 / look_reset / look_append / look_propose, c7084cf8f); the cycle
// follows ncsy mtp_spec_cycle and ncx spec_generate: one window [y_cur, drafts], the longest prefix of drafts that the window's own argmax
// confirms is kept, plus the window's next token (the bonus), the GDP state goes back to after the last kept token.
#include "ncvk_spec.hpp"

#include <algorithm>

namespace ncvk {

static inline uint32_t look_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    const uint32_t h = (static_cast<uint32_t>(a) * 2654435761u) ^ (static_cast<uint32_t>(b) * 2246822519u) ^ (static_cast<uint32_t>(c) * 3266489917u) ^
                       (static_cast<uint32_t>(d) * 668265263u);
    return (h ^ (h >> 16)) & Look::kMask;
}

void Look::reset(const int32_t* prompt, int n) {
    htab.assign(kMask + 1, -1);
    toks.assign(prompt, prompt + std::max(0, n));
    for (int i = 3; i + 1 < n; ++i) htab[look_hash4(prompt[i - 3], prompt[i - 2], prompt[i - 1], prompt[i])] = i;
}

void Look::append(const int32_t* t, int n) {
    for (int i = 0; i < n; ++i) {
        const size_t sz = toks.size();
        if (sz >= 4) htab[look_hash4(toks[sz - 4], toks[sz - 3], toks[sz - 2], toks[sz - 1])] = static_cast<int32_t>(sz - 1);
        toks.push_back(t[i]);
    }
}

int Look::propose(int32_t y_cur, int max_k, int32_t* out) const {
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

int spec_generate(Engine& E, const std::vector<int32_t>& prompt, int max_new, std::vector<int32_t>& out, bool use_spec, Look& lk, SpecStats& st,
                  const SpecOpts& so, double* t_prefill) {
    constexpr int32_t EOS = 2;
    out.clear();
    E.reset();
    const double tp0 = now_s();
    E.forward(prompt.data(), static_cast<int>(prompt.size()), nullptr, 1);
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
    lk.reset(prompt.data(), static_cast<int>(prompt.size()));
    lk.append(&y, 1);
    int32_t chain[Engine::kHistSlots], vt[Engine::kHistSlots];
    while (static_cast<int>(out.size()) < max_new && y != EOS) {
        ++st.cycles;
        const int budget = max_new - static_cast<int>(out.size());
        const double td0 = now_s();
        const int max_win = std::min(std::min(so.max_window, Engine::kHistSlots) - 1, budget - 1);
        const int k = max_win > 0 ? lk.propose(y, max_win, chain) : 0;
        const double tv0 = now_s();
        st.t_draft += tv0 - td0;
        if (k < std::max(1, so.look_min)) {  // no draft: a plain decode step
            E.forward(&y, 1, nullptr, 1);
            y = E.next_token_greedy();
            out.push_back(y);
            lk.append(&y, 1);
            ++st.plain_steps;
            ++st.emitted;
            const double dt = now_s() - tv0;
            st.t_verify += dt;
            st.win_ms[1] += 1e3 * dt;
            ++st.win_n[1];
            continue;
        }
        const int T = k + 1;
        vt[0] = y;
        for (int i = 0; i < k; ++i) vt[i + 1] = chain[i];
        E.verify(vt, T);
        int n_acc = 0;
        while (n_acc < k && E.am_h[n_acc] == chain[n_acc]) ++n_acc;
        for (int j = 0; j < n_acc; ++j) if (chain[j] == EOS) { n_acc = j; break; }
        if (n_acc > budget - 1) n_acc = std::max(0, budget - 1);
        const double tp = now_s();
        st.t_verify += tp - tv0;
        st.win_ms[T] += 1e3 * (tp - tv0);
        ++st.win_n[T];
        ++st.windows;
        st.drafted += static_cast<uint64_t>(k);
        st.accepted += static_cast<uint64_t>(n_acc);
        E.rollback(n_acc);
        bool stop = false;
        for (int j = 0; j < n_acc && !stop; ++j) {
            if (static_cast<int>(out.size()) >= max_new) { stop = true; break; }
            out.push_back(chain[j]);
            if (chain[j] == EOS) stop = true;
        }
        const int32_t bonus = E.am_h[n_acc];
        if (!stop && static_cast<int>(out.size()) < max_new) out.push_back(bonus);
        st.emitted += static_cast<uint64_t>(n_acc) + 1;
        if (n_acc > 0) lk.append(chain, n_acc);
        lk.append(&bonus, 1);
        y = bonus;
        st.t_post += now_s() - tp;
        if (stop) break;
    }
    return static_cast<int>(out.size());
}

}  // namespace ncvk
