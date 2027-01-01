// ncvk_spec_cmd.cpp - the speculative-decoding commands of the dev program (upstream ncx has the same ones):
//   strata-nemochonk spec   --model PACK [--dmtp5 SHARD] --prompts P.json [--first-prompt A] [--max-prompts N] [--gen G] [--look-min K] [--no-look]
//                           [--no-mtp] [--mtp-depth D] [--dcut F]
//       plain greedy vs speculative greedy on the same prompts, upstream's SPEC lines (prompt included in the timing), then a SPEC-DECODE line
//       per prompt (decode only, prompt time taken out) with `identical YES/NO`, the totals and the window cost by rows
//   strata-nemochonk ident  --model PACK --prompts P.json [--first-prompt A] [--rows T|all]
//       T decode steps against one T-row window over the same tokens: per-layer, final-hidden and logit differences (bit for bit)
//   strata-nemochonk ident2 --model PACK --prompts P.json [--first-prompt A] [--gen N]
//       the rollback: plain decode, then the same tokens in windows of 1..8 rows, some with a wrong token planted; every row before the
//       planted one must equal the plain run's row bit for bit
//   strata-nemochonk bench-window --model PACK --prompts P.json [--first-prompt A] [--reps R]
//       the cost of a window of T = 1..8 rows (all drafts right), of a plain step, and of the rollback copy
// P.json: [{"id": "...", "ids": [token ids]}, ...] (upstream's prompt file).  Engine flags: --ctx --chunk --ram-gib --reserve-gib --pool-gib --vram-gib.
// --dmtp5 FILE loads the DMTP-5 drafter (ncvk_mtp.hpp): a cycle tries LOOK first, then DMTP-5.
#include "ncvk_spec.hpp"

#include "ncvk_mtp.hpp"

#include "ncx_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

namespace ncvk {

namespace {

struct Prompt { std::string id; std::vector<int32_t> ids; };

bool read_prompts(const std::string& path, std::vector<Prompt>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string txt = ss.str();
    ncx::Json j;
    std::string err;
    if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return false; }
    for (size_t i = 0; i < j.arr.size(); ++i) {
        Prompt p;
        const ncx::Json* ids = j.arr[i].get("ids");
        if (!ids) continue;
        for (auto& v : ids->arr) p.ids.push_back(static_cast<int32_t>(v.i64()));
        p.id = j.arr[i].get("id") ? j.arr[i].get("id")->str : std::to_string(i);
        if (!p.ids.empty()) out.push_back(std::move(p));
    }
    return !out.empty();
}

void prefill(Engine& E, const std::vector<int32_t>& ids) {
    E.reset();
    E.forward(ids.data(), static_cast<int>(ids.size()), nullptr, 1);
}

std::vector<float> dev_floats(Engine& E, const float* p, size_t n) {
    std::vector<float> h(n);
    E.q.memcpy(h.data(), p, n * 4).wait();
    return h;
}

struct Diff { size_t n = 0, bad = 0; double maxabs = 0; };
Diff diff(const float* a, const float* b, size_t n) {
    Diff d;
    d.n = n;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, 4) != 0) {
            ++d.bad;
            d.maxabs = std::max(d.maxabs, static_cast<double>(std::fabs(a[i] - b[i])));
        }
    }
    return d;
}

int argmax_host(const float* l, int V) {
    int b = 0;
    for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i;
    return b;
}

// ---- spec ------------------------------------------------------------------------------------------------------------------------------
int cmd_spec(Engine& E, const std::vector<Prompt>& P, int first, int maxp, int gen, const SpecOpts& so, bool look_on) {
    Look lk;
    lk.on = look_on;
    SpecStats st, tot;
    double tp = 0, ts = 0, dp = 0, ds = 0;
    uint64_t ntp = 0, nts = 0, same = 0, cmp = 0, ident = 0, nprompt = 0;
    const bool mtp = so.mtp && E.mtp && E.mtp->loaded;
    const char* label = mtp ? "dmtp5" : "look";
    std::printf("SPEC drafter: %s%s%s, windows of up to %d rows, a window from %d LOOK drafts\n", look_on ? "LOOK 4/5-gram" : "", look_on && mtp ? " + " : "",
                mtp ? "DMTP-5" : (look_on ? "" : "none"), so.max_window, std::max(1, so.look_min));
    if (mtp) std::printf("SPEC DMTP-5: depth %d, dcut %.2f, top-%d of %d hot experts, head %d rows, window W=%d, %s\n", E.mtp->max_depth, E.mtp->dcut, E.mtp->topk,
                         E.mtp->n_hot, E.mtp->head_rows, E.mtp->W, E.mtp->policy == 1 ? "drafts per window by the time model" : "drafts per window by dcut");
    for (int pi = first; pi < static_cast<int>(P.size()) && static_cast<int>(nprompt) < maxp; ++pi, ++nprompt) {
        const Prompt& pr = P[static_cast<size_t>(pi)];
        std::vector<int32_t> o1, o2;
        double pf1 = 0, pf2 = 0;
        E.sync();
        const double t0 = now_s();
        spec_generate(E, pr.ids, gen, o1, false, lk, st, so, &pf1);
        const double t1 = now_s();
        st.clear();
        spec_generate(E, pr.ids, gen, o2, true, lk, st, so, &pf2);
        const double t2 = now_s();
        size_t k = 0;
        while (k < o1.size() && k < o2.size() && o1[k] == o2[k]) ++k;
        const bool idt = o1 == o2;
        tp += t1 - t0; ts += t2 - t1; ntp += o1.size(); nts += o2.size(); same += k; cmp += std::min(o1.size(), o2.size());
        // decode only: the first token comes from the prompt pass, so (n - 1) tokens in (time - prompt time)
        const double d1 = (t1 - t0) - pf1, d2 = (t2 - t1) - pf2;
        dp += d1; ds += d2; ident += idt ? 1 : 0;
        std::printf("SPEC %-18s plain %3zu tok %.3fs (%.1f t/s) | %s %3zu tok %.3fs (%.1f t/s) | same prefix %zu/%zu | cycles %llu drafted %llu accepted %llu tau %.2f\n",
                    pr.id.c_str(), o1.size(), t1 - t0, o1.size() / (t1 - t0), label, o2.size(), t2 - t1, o2.size() / (t2 - t1), k, std::min(o1.size(), o2.size()),
                    static_cast<unsigned long long>(st.cycles), static_cast<unsigned long long>(st.drafted), static_cast<unsigned long long>(st.accepted),
                    st.cycles ? static_cast<double>(st.emitted) / static_cast<double>(st.cycles) : 0.0);
        std::printf("SPEC-DECODE %-18s prompt %zu tok | plain %.1f t/s | spec %.1f t/s (x%.2f) | windows %llu plain-steps %llu | identical %s\n", pr.id.c_str(), pr.ids.size(),
                    (o1.size() - 1) / std::max(1e-9, d1), (o2.size() - 1) / std::max(1e-9, d2), ((o2.size() - 1) / std::max(1e-9, d2)) / ((o1.size() - 1) / std::max(1e-9, d1)),
                    static_cast<unsigned long long>(st.windows), static_cast<unsigned long long>(st.plain_steps), idt ? "YES" : "NO");
        std::fflush(stdout);
        tot.cycles += st.cycles; tot.windows += st.windows; tot.plain_steps += st.plain_steps; tot.drafted += st.drafted; tot.accepted += st.accepted;
        tot.emitted += st.emitted; tot.t_draft += st.t_draft; tot.t_verify += st.t_verify; tot.t_post += st.t_post;
        tot.mtp_cycles += st.mtp_cycles; tot.mtp_drafted += st.mtp_drafted; tot.mtp_accepted += st.mtp_accepted; tot.mtp_steps += st.mtp_steps;
        tot.look_cycles += st.look_cycles; tot.look_drafted += st.look_drafted; tot.look_accepted += st.look_accepted;
        tot.mtp_plain += st.mtp_plain; tot.mtp_gated += st.mtp_gated;
        for (int d = 0; d < 8; ++d) { tot.d_tried[d] += st.d_tried[d]; tot.d_acc[d] += st.d_acc[d]; }
        for (int b = 0; b < 10; ++b) { tot.p_tried[b] += st.p_tried[b]; tot.p_acc[b] += st.p_acc[b]; }
        for (int t = 0; t <= Engine::kHistSlots; ++t) { tot.win_ms[t] += st.win_ms[t]; tot.win_n[t] += st.win_n[t]; }
    }
    const double c = static_cast<double>(std::max<uint64_t>(1, st.cycles));
    std::printf("SPEC phases of the last prompt: draft %.2f ms, verify %.2f ms, post %.2f ms per cycle (%llu cycles)\n", 1e3 * st.t_draft / c, 1e3 * st.t_verify / c,
                1e3 * st.t_post / c, static_cast<unsigned long long>(st.cycles));
    std::printf("SPEC TOTAL plain %.1f tok/s, %s %.1f tok/s (x%.2f), prefix agreement %.1f%%\n", ntp / tp, label, nts / ts, (nts / ts) / (ntp / tp),
                100.0 * same / std::max<uint64_t>(1, cmp));
    std::printf("SPEC TOTAL decode-only plain %.1f tok/s, spec %.1f tok/s (x%.2f), identical %llu/%llu prompts, drafted %llu accepted %llu (%.1f%%), windows %llu plain-steps %llu\n",
                (ntp - nprompt) / dp, (nts - nprompt) / ds, ((nts - nprompt) / ds) / ((ntp - nprompt) / dp), static_cast<unsigned long long>(ident),
                static_cast<unsigned long long>(nprompt), static_cast<unsigned long long>(tot.drafted), static_cast<unsigned long long>(tot.accepted),
                100.0 * tot.accepted / std::max<uint64_t>(1, tot.drafted), static_cast<unsigned long long>(tot.windows), static_cast<unsigned long long>(tot.plain_steps));
    std::printf("SPEC SOURCES dmtp5 cycles %llu (+ %llu that became plain steps, %llu plain steps not drafted) drafted %llu accepted %llu (%.1f%%), steps %llu (%.3f ms a step) | look cycles %llu drafted %llu accepted %llu (%.1f%%)\n",
                static_cast<unsigned long long>(tot.mtp_cycles), static_cast<unsigned long long>(tot.mtp_plain), static_cast<unsigned long long>(tot.mtp_gated), static_cast<unsigned long long>(tot.mtp_drafted), static_cast<unsigned long long>(tot.mtp_accepted),
                100.0 * tot.mtp_accepted / std::max<uint64_t>(1, tot.mtp_drafted), static_cast<unsigned long long>(tot.mtp_steps),
                tot.mtp_steps && E.mtp ? 1e3 * E.mtp->t_step / static_cast<double>(E.mtp->steps) : 0.0, static_cast<unsigned long long>(tot.look_cycles),
                static_cast<unsigned long long>(tot.look_drafted), static_cast<unsigned long long>(tot.look_accepted), 100.0 * tot.look_accepted / std::max<uint64_t>(1, tot.look_drafted));
    if (E.mtp && E.mtp->times)
        std::printf("SPEC DMTP-5 draft time %.1f ms in %llu drafts: catch-up %.1f ms (%llu cells), context rows %.1f ms, the steps %.1f ms (%llu)\n", 1e3 * E.mtp->t_step,
                    static_cast<unsigned long long>(tot.mtp_cycles + tot.mtp_plain), 1e3 * E.mtp->t_flush, static_cast<unsigned long long>(E.mtp->n_flush),
                    1e3 * E.mtp->t_ctx, 1e3 * (E.mtp->t_step - E.mtp->t_flush - E.mtp->t_ctx), static_cast<unsigned long long>(E.mtp->steps));
    std::printf("SPEC DMTP-5 accepted by depth (checked):");
    for (int d = 0; d < 8; ++d) if (tot.d_tried[d]) std::printf(" d%d %.1f%% (%llu)", d, 100.0 * tot.d_acc[d] / tot.d_tried[d], static_cast<unsigned long long>(tot.d_tried[d]));
    std::printf("\nSPEC DMTP-5 accepted by draft probability:");
    for (int b = 0; b < 10; ++b) if (tot.p_tried[b]) std::printf(" %.1f-%.1f %.0f%% (%llu)", b / 10.0, (b + 1) / 10.0, 100.0 * tot.p_acc[b] / tot.p_tried[b], static_cast<unsigned long long>(tot.p_tried[b]));
    std::printf("\n");
    std::printf("SPEC TOTAL draft %.2f ms, verify %.2f ms, post %.2f ms per cycle (%llu cycles)\n", 1e3 * tot.t_draft / std::max<uint64_t>(1, tot.cycles),
                1e3 * tot.t_verify / std::max<uint64_t>(1, tot.cycles), 1e3 * tot.t_post / std::max<uint64_t>(1, tot.cycles), static_cast<unsigned long long>(tot.cycles));
    std::printf("SPEC WINDOW ms by rows (spec runs, verify + argmax readback):");
    for (int t = 1; t <= Engine::kHistSlots; ++t) if (tot.win_n[t]) std::printf(" T%d %.2f (%llu)", t, tot.win_ms[t] / tot.win_n[t], static_cast<unsigned long long>(tot.win_n[t]));
    std::printf("\n");
    if (E.win_stat && E.ws[0] > 0) {
        const double w = E.ws[0];
        std::printf("SPEC WINDOW stats (%d windows): rows %.2f, items %.1f (%.2f pairs an item), misses %.1f: step ring %.1f, layer ring %.1f, read from RAM %.1f\n",
                    static_cast<int>(w), E.ws[1] / w / (10.0 * E.moe_lids.size()), E.ws[2] / w, E.ws[1] / std::max(1.0, E.ws[2]), E.ws[3] / w,
                    (E.ws[3] - E.ws[4] - E.ws[5]) / w, E.ws[4] / w, E.ws[5] / w);
    }
    return ident == nprompt ? 0 : 3;
}

// ---- ident -----------------------------------------------------------------------------------------------------------------------------
int cmd_ident(Engine& E, const Prompt& pr, int T) {
    const int D = E.D, V = E.V, L = static_cast<int>(E.lids.size());
    // the window's tokens: the plain greedy continuation, so they are real
    prefill(E, pr.ids);
    std::vector<int32_t> win{E.next_token_greedy()};
    for (int i = 1; i < T; ++i) { E.forward(&win.back(), 1, nullptr, 1); win.push_back(E.next_token_greedy()); }
    std::vector<std::vector<float>> taps;  // [layer][rows][3][D]
    E.tap_cb = nullptr;
    auto tap = [&](int bi, int n) {
        if (static_cast<int>(taps.size()) <= bi) taps.resize(static_cast<size_t>(bi) + 1);
        const std::vector<float> h = dev_floats(E, E.cur, static_cast<size_t>(n) * 3 * D);
        taps[static_cast<size_t>(bi)].insert(taps[static_cast<size_t>(bi)].end(), h.begin(), h.end());
    };
    // T decode steps; with_taps: the state is read after every block (that splits the fused state norm: both runs do it)
    auto run_seq = [&](bool with_taps, std::vector<float>& fh, std::vector<float>& lg, std::vector<std::vector<float>>& tp) {
        prefill(E, pr.ids);
        taps.clear();
        if (with_taps) E.tap_cb = tap;
        for (int t = 0; t < T; ++t) {
            std::vector<float> l;
            E.forward(&win[static_cast<size_t>(t)], 1, &l, 1);
            const std::vector<float> h = dev_floats(E, E.hfin, static_cast<size_t>(D));
            fh.insert(fh.end(), h.begin(), h.end());
            lg.insert(lg.end(), l.begin(), l.end());
        }
        E.tap_cb = nullptr;
        tp = taps;
    };
    auto run_win = [&](bool with_taps, std::vector<float>& fh, std::vector<float>& lg, std::vector<std::vector<float>>& tp) {
        prefill(E, pr.ids);
        taps.clear();
        if (with_taps) E.tap_cb = tap;
        E.verify(win.data(), T);
        E.tap_cb = nullptr;
        fh = dev_floats(E, T == 1 ? E.hfin : E.hfin_raw, static_cast<size_t>(T) * D);
        lg = dev_floats(E, E.logits, static_cast<size_t>(T) * V);
        E.rollback(T - 1);
        tp = taps;
    };
    std::vector<float> fA, lA, fA2, lA2, fB, lB, fAt, lAt, fBt, lBt;
    std::vector<std::vector<float>> tA, tB, tdummy;
    run_seq(false, fA, lA, tdummy);
    run_seq(false, fA2, lA2, tdummy);
    run_win(false, fB, lB, tdummy);
    const Diff det = diff(fA.data(), fA2.data(), fA.size()), detl = diff(lA.data(), lA2.data(), lA.size());
    std::printf("IDENT T=%d prompt %s (%zu tokens): determinism (decode twice): final hidden %zu/%zu floats differ, logits %zu/%zu\n", T, pr.id.c_str(), pr.ids.size(), det.bad, det.n,
                detl.bad, detl.n);
    int am_same = 0;
    for (int t = 0; t < T; ++t) {
        const Diff dh = diff(fA.data() + static_cast<size_t>(t) * D, fB.data() + static_cast<size_t>(t) * D, D);
        const Diff dl = diff(lA.data() + static_cast<size_t>(t) * V, lB.data() + static_cast<size_t>(t) * V, V);
        const int a1 = argmax_host(lA.data() + static_cast<size_t>(t) * V, V), a2 = argmax_host(lB.data() + static_cast<size_t>(t) * V, V);
        am_same += a1 == a2;
        std::printf("IDENT T=%d row %d: final hidden %zu/%d floats differ (max |d| %.3g), logits %zu/%d differ (max |d| %.3g), argmax %d / %d %s\n", T, t, dh.bad, D, dh.maxabs,
                    dl.bad, V, dl.maxabs, a1, a2, a1 == a2 ? "same" : "DIFFER");
    }
    const Diff all_h = diff(fA.data(), fB.data(), fA.size()), all_l = diff(lA.data(), lB.data(), lA.size());
    // where it starts: the state after every block, both runs read the same way
    run_seq(true, fAt, lAt, tA);
    run_win(true, fBt, lBt, tB);
    int first_bad = -1;
    for (int li = 0; li < L && li < static_cast<int>(tA.size()) && li < static_cast<int>(tB.size()); ++li) {
        const Diff d = diff(tA[static_cast<size_t>(li)].data(), tB[static_cast<size_t>(li)].data(), std::min(tA[static_cast<size_t>(li)].size(), tB[static_cast<size_t>(li)].size()));
        if (d.bad && first_bad < 0) first_bad = li;
        if (d.bad || li < 3 || li == L - 1)
            std::printf("IDENT T=%d layer %2d (lid %2d %s): state floats differ %zu/%zu (max |d| %.3g)\n", T, li, E.lids[static_cast<size_t>(li)],
                        E.dsa_idx.count(E.lids[static_cast<size_t>(li)]) ? "dsa" : E.gdp_idx.count(E.lids[static_cast<size_t>(li)]) ? "gdp" : "ffn", d.bad, d.n, d.maxabs);
    }
    // inside one block (IDENT_LAYER, default the first one that differs): its named buffers, decode steps against the window
    {
        const int lay = std::getenv("IDENT_LAYER") ? std::atoi(std::getenv("IDENT_LAYER")) : first_bad;
        if (lay >= 0) {
            std::map<std::string, std::vector<float>> subA, subB;
            std::vector<std::string> order;
            std::map<std::string, std::vector<float>>* tgt = &subA;
            E.sub_cb = [&](const char* name, const float* p, size_t n) {
                if (E.cur_block != lay) return;
                const std::vector<float> h = dev_floats(E, p, n);
                auto& v = (*tgt)[name];
                v.insert(v.end(), h.begin(), h.end());
                if (std::find(order.begin(), order.end(), name) == order.end()) order.push_back(name);
            };
            std::vector<float> f1, l1, f2, l2;
            run_seq(false, f1, l1, tdummy);
            tgt = &subB;
            run_win(false, f2, l2, tdummy);
            E.sub_cb = nullptr;
            for (const auto& nm : order) {
                const auto& a = subA[nm];
                const auto& b = subB[nm];
                if (a.size() != b.size()) { std::printf("IDENT T=%d layer %d %-10s sizes differ (%zu / %zu)\n", T, lay, nm.c_str(), a.size(), b.size()); continue; }
                const Diff d = diff(a.data(), b.data(), a.size());
                std::printf("IDENT T=%d layer %d %-10s %zu/%zu floats differ (max |d| %.3g)\n", T, lay, nm.c_str(), d.bad, d.n, d.maxabs);
            }
        }
    }
    std::printf("IDENT T=%d RESULT: final hidden %zu/%zu differ, logits %zu/%zu differ, argmax same %d/%d, first layer that differs (tapped) %d -> %s\n", T, all_h.bad,
                all_h.n, all_l.bad, all_l.n, am_same, T, first_bad, (all_h.bad == 0 && all_l.bad == 0) ? "IDENTICAL" : "DIFFERENT");
    std::fflush(stdout);
    return (all_h.bad == 0 && all_l.bad == 0) ? 0 : 3;
}

// ---- ident2: the rollback --------------------------------------------------------------------------------------------------------------
int cmd_ident2(Engine& E, const Prompt& pr, int ntok) {
    const int D = E.D;
    prefill(E, pr.ids);
    std::vector<int32_t> y{E.next_token_greedy()};
    std::vector<std::vector<float>> hrow;
    for (int i = 0; i < ntok; ++i) {
        E.forward(&y[static_cast<size_t>(i)], 1, nullptr, 1);
        hrow.push_back(dev_floats(E, E.hfin, static_cast<size_t>(D)));  // the final hidden after feeding y[i]
        y.push_back(E.next_token_greedy());
    }
    prefill(E, pr.ids);
    const int pattern[] = {5, 3, 8, 2, 6, 4, 7, 1, 5, 8};
    const int corrupt[] = {0, 1, 0, 1, 1, 0, 1, 0, 1, 0};  // 1: a wrong token at a middle row
    int i = 0, w = 0, bad_rows = 0, rows = 0, bad_am = 0, partial = 0;
    uint64_t r = 88172645463325252ull;
    while (i + 9 < ntok) {
        const int T = pattern[w % 10];
        std::vector<int32_t> vt(static_cast<size_t>(T));
        for (int k = 0; k < T; ++k) vt[static_cast<size_t>(k)] = y[static_cast<size_t>(i + k)];
        int plant = -1;
        if (corrupt[w % 10] && T >= 3) {
            plant = 1 + (w % (T - 1));
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            int32_t bad = static_cast<int32_t>(r % 200000) + 1000;
            if (bad == vt[static_cast<size_t>(plant)]) ++bad;
            vt[static_cast<size_t>(plant)] = bad;
        }
        E.verify(vt.data(), T);
        const std::vector<float> h = dev_floats(E, T == 1 ? E.hfin : E.hfin_raw, static_cast<size_t>(T) * D);
        const int valid = plant < 0 ? T : plant;
        for (int k = 0; k < valid; ++k) {
            ++rows;
            if (std::memcmp(h.data() + static_cast<size_t>(k) * D, hrow[static_cast<size_t>(i + k)].data(), static_cast<size_t>(D) * 4) != 0) {
                ++bad_rows;
                if (bad_rows <= 6) std::printf("IDENT2 window %d (T=%d plant=%d) at token %d: row %d differs from the plain run\n", w, T, plant, i, k);
            }
            if (E.am_h[k] != y[static_cast<size_t>(i + k + 1)]) ++bad_am;
        }
        int n_acc = 0;
        while (n_acc < T - 1 && E.am_h[n_acc] == vt[static_cast<size_t>(n_acc) + 1]) ++n_acc;
        if (n_acc < T - 1) ++partial;
        E.rollback(n_acc);
        i += n_acc + 1;
        ++w;
    }
    std::printf("IDENT2 prompt %s: %d windows (%d rolled back), %d rows checked against the plain run, %d rows differ (bit for bit), %d argmax differ -> %s\n", pr.id.c_str(), w,
                partial, rows, bad_rows, bad_am, bad_rows == 0 && bad_am == 0 ? "OK" : "FAIL");
    std::fflush(stdout);
    return bad_rows == 0 && bad_am == 0 ? 0 : 3;
}

// ---- bench-window ----------------------------------------------------------------------------------------------------------------------
int cmd_bench_window(Engine& E, const Prompt& pr, int reps) {
    // (tests) NCVK_BW_T=a,b,..: only these window sizes; NCVK_BW_NEED=N: N plain steps first (default reps * 8 + 10); with --prof the
    // engine's stage times (each stage waits for the card) per plain step and per window
    const int need = std::getenv("NCVK_BW_NEED") ? std::max(reps * Engine::kHistSlots + Engine::kHistSlots + 2, std::atoi(std::getenv("NCVK_BW_NEED")))
                                                 : reps * Engine::kHistSlots + Engine::kHistSlots + 2;
    bool want_t[Engine::kHistSlots + 1] = {};
    if (const char* e = std::getenv("NCVK_BW_T")) {
        for (const char* c = e; *c;) { const int t = std::atoi(c); if (t >= 1 && t <= Engine::kHistSlots) want_t[t] = true; while (*c && *c != ',') ++c; if (*c) ++c; }
    } else {
        for (int t = 1; t <= Engine::kHistSlots; ++t) want_t[t] = true;
    }
    auto prof_out = [&](const char* tag, double n) {
        if (!E.o.prof) return;
        double tot = 0;
        for (auto& kv : E.prof.t) tot += kv.second;
        for (auto& kv : E.prof.t) std::printf("PROF-%s %-14s %8.3f ms  calls %.1f\n", tag, kv.first.c_str(), 1e3 * kv.second / n, E.prof.n[kv.first] / n);
        std::printf("PROF-%s %-14s %8.3f ms\n", tag, "(sum)", 1e3 * tot / n);
        E.prof.t.clear();
        E.prof.n.clear();
    };
    if (std::getenv("NCVK_BW_COPY")) {
        // (a test) PCIe copies of whole slabs from the RAM tier into the miss ring with nc_copy, as a window's MoE layer launches them:
        // n slabs in three parts (w1, then the two halves of the rest), one launch a part.  The slabs are the hottest non-resident experts.
        std::vector<int> cand;
        for (size_t g = 0; g < E.ents.size() && cand.size() < 512; ++g) if (!E.exp_dev[g] && E.exp_host[g]) cand.push_back(static_cast<int>(g));
        CopyEnt* ce = E.halloc<CopyEnt>(3 * 80);
        for (int n : {1, 4, 8, 16, 32, 64, 80}) {
            if (n > static_cast<int>(cand.size()) || n > E.nstep) break;
            for (int pass = 0; pass < 2; ++pass) {
                const int reps2 = pass == 0 ? 2 : 10;
                double bytes = 0;
                E.sync();
                const double c0 = now_s();
                for (int r = 0; r < reps2; ++r) {
                    std::memset(ce, 0, 3 * 80 * sizeof(CopyEnt));
                    for (int i = 0; i < n; ++i) {
                        const int g = cand[static_cast<size_t>((r * n + i) % cand.size())];
                        const ExpertEntry& en = E.ents[static_cast<size_t>(g)];
                        const uint32_t total = (en.body_bytes + 15u) & ~15u, cut = std::min(total, (en.w2_off + 15u) & ~15u);
                        const uint32_t cut2 = cut + (((total - cut) / 2u + 15u) & ~15u);
                        const uint64_t src = addr(E.exp_host[static_cast<size_t>(g)]), dst = addr(E.scratch[0] + static_cast<size_t>(i) * E.scratch_bytes);
                        ce[i] = CopyEnt{src, dst, cut, 0};
                        ce[80 + i] = CopyEnt{src + cut, dst + cut, cut2 - cut, 0};
                        ce[160 + i] = CopyEnt{src + cut2, dst + cut2, total - cut2, 0};
                        bytes += total;
                    }
                    for (int part = 0; part < 3; ++part) copy_slabs(E.q, ce + 80 * part, n, static_cast<uint32_t>(E.scratch_bytes));
                    E.sync();
                }
                const double dt = now_s() - c0;
                if (pass == 1) std::printf("COPY %2d slabs in 3 launches: %.3f ms, %.1f GB/s (%.2f MiB a slab)\n", n, 1e3 * dt / reps2, bytes / dt / 1e9, bytes / reps2 / n / 1048576.0);
            }
        }
    }
    const bool same = std::getenv("NCVK_BW_SAME") != nullptr;
    prefill(E, pr.ids);
    std::vector<int32_t> y{E.next_token_greedy()};
    E.sync();
    E.prof.t.clear();
    E.prof.n.clear();
    double t0 = now_s();
    for (int i = 0; i < need; ++i) { E.forward(&y.back(), 1, nullptr, 1); y.push_back(E.next_token_greedy()); }
    const double plain_ms = 1e3 * (now_s() - t0) / need;
    std::printf("WINDOW plain decode step (forward + argmax readback): %.2f ms (%d steps)\n", plain_ms, need);
    prof_out("PLAIN", need);
    for (int T = 1; T <= Engine::kHistSlots; ++T) {
        if (!want_t[T]) continue;
        prefill(E, pr.ids);
        // warm-up window, not timed
        E.verify(y.data(), T);
        int n_acc = 0;
        while (n_acc < T - 1 && E.am_h[n_acc] == y[static_cast<size_t>(n_acc) + 1]) ++n_acc;
        E.rollback(n_acc);
        int i = n_acc + 1, emitted = 0, wrong = 0;
        E.sync();
        E.prof.t.clear();
        E.prof.n.clear();
        t0 = now_s();
        for (int k = 0; k < reps && i + T < static_cast<int>(y.size()); ++k) {
            if (same) {  // (the same tokens again and all of them kept: no expert is missed after the first windows, as HIP's tprof)
                E.verify(y.data(), T);
                E.rollback(T - 1);
                emitted += T;
                continue;
            }
            E.verify(y.data() + i, T);
            n_acc = 0;
            while (n_acc < T - 1 && E.am_h[n_acc] == y[static_cast<size_t>(i + n_acc) + 1]) ++n_acc;
            wrong += n_acc < T - 1;
            E.rollback(n_acc);
            i += n_acc + 1;
            emitted += n_acc + 1;
        }
        E.sync();
        const double ms = 1e3 * (now_s() - t0) / reps;
        std::printf("WINDOW T=%d: %.2f ms a window (%.2f x the plain step), %.2f tokens a window, %.1f tok/s at full acceptance, windows not fully accepted %d/%d\n", T, ms,
                    ms / plain_ms, emitted / static_cast<double>(reps), emitted / (ms * 1e-3 * reps), wrong, reps);
        {
            char tg[16];
            std::snprintf(tg, sizeof tg, "T%d", T);
            prof_out(tg, reps);
        }
        if (E.win_stat && E.ws[0] > 0) {
            const double w = E.ws[0];
            std::printf("WINDOW T=%d stats (%d windows): routed pairs %.0f, items %.1f (%.2f pairs an item), misses %.1f: step ring %.1f, layer ring %.1f, "
                        "read from RAM %.1f\n", T, static_cast<int>(w), E.ws[1] / w, E.ws[2] / w, E.ws[1] / std::max(1.0, E.ws[2]), E.ws[3] / w,
                        (E.ws[3] - E.ws[4] - E.ws[5]) / w, E.ws[4] / w, E.ws[5] / w);
        }
        for (double& v : E.ws) v = 0;
        std::fflush(stdout);
    }
    // the rollback copy alone (32 GDP layers, the state after token 0)
    E.verify(y.data(), 2);
    E.sync();
    t0 = now_s();
    for (int k = 0; k < 50; ++k) copy_slabs(E.q, E.rb_ents, E.n_rb, E.rb_max);
    E.sync();
    std::printf("WINDOW rollback copy (%d buffers, %.1f MB): %.3f ms\n", E.n_rb, E.gdp_S.size() * (24 * 64 * 128 + 3 * 16896) * 4 / 1e6, 1e3 * (now_s() - t0) / 50);
    E.rollback(1);
    return 0;
}

}  // namespace

int spec_main(int argc, char** argv) {
    const std::string cmd = argv[1];
    Opts o;
    o.chunk = 1024;
    o.spec = true;
    std::string prompts;
    int first = 0, maxp = 1 << 30, gen = 200, reps = 20, rows = 0;
    bool look_on = true, rows_all = false;
    SpecOpts so;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--model" || a == "--pack") o.pack = nx();
        else if (a == "--dmtp5") o.dmtp5 = nx();
        else if (a == "--dmtp5-lossy") o.lossy = true;
        else if (a == "--no-mtp") so.mtp = false;
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else if (a == "--prompts") prompts = nx();
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--max-prompts") maxp = std::atoi(nx().c_str());
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--reps") reps = std::atoi(nx().c_str());
        else if (a == "--rows") { const std::string v = nx(); if (v == "all") rows_all = true; else rows = std::atoi(v.c_str()); }
        else if (a == "--look-min") so.look_min = std::atoi(nx().c_str());
        else if (a == "--max-window") so.max_window = std::max(2, std::min(Engine::kHistSlots, std::atoi(nx().c_str())));
        else if (a == "--no-look") look_on = false;
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk" || a == "--tmax") o.chunk = std::atoi(nx().c_str());
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--vram-gib") o.vram_gib = std::atof(nx().c_str());
        else if (a == "--prof") o.prof = true;
        else { std::fprintf(stderr, "%s: unknown argument %s\n", cmd.c_str(), a.c_str()); return 2; }
    }
    if (o.pack.empty() || prompts.empty()) { std::fprintf(stderr, "%s needs --model PACK and --prompts P.json\n", cmd.c_str()); return 2; }
    std::vector<Prompt> P;
    if (!read_prompts(prompts, P)) return 2;
    if (first < 0 || first >= static_cast<int>(P.size())) { std::fprintf(stderr, "--first-prompt out of range\n"); return 2; }
    try {
        Engine E;
        E.load(o);
        if (cmd == "spec") return cmd_spec(E, P, first, maxp, gen, so, look_on);
        if (cmd == "ident") {
            int rc = 0;
            if (rows_all) { for (int T = 2; T <= Engine::kHistSlots; ++T) rc |= cmd_ident(E, P[static_cast<size_t>(first)], T); }
            else rc = cmd_ident(E, P[static_cast<size_t>(first)], rows > 0 ? std::min(rows, Engine::kHistSlots) : 4);
            return rc;
        }
        if (cmd == "ident2") {
            int rc = 0;
            for (int pi = first; pi < static_cast<int>(P.size()) && pi < first + maxp; ++pi) rc |= cmd_ident2(E, P[static_cast<size_t>(pi)], gen);
            return rc;
        }
        if (cmd == "bench-window") return cmd_bench_window(E, P[static_cast<size_t>(first)], reps);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncvk error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
}

}  // namespace ncvk
