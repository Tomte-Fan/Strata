// ncvk_moe.cpp - (a port of engine/src/nemochonk/sycl/ncsy/ncsy_moe.cpp) the routed-expert layer: grouped prefill GEMMs and the batched decode path, with asynchronous host->VRAM streaming of the
// experts that are not resident (pinned staging filled by a thread pool, copied on a second queue while the resident experts compute).
#include "ncvk_engine.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cstring>

namespace ncvk {

// (a verify window, M > 1: the rotation as the one-row fused product does it, where the decode step fuses it)
#define GEMV_T2(tn, X, Y, M)                                                                            do {                                                                                                    const Tensor& _t = T(tn);                                                                           if (!(_t.fwht && (M) == 1 && gemv_fwht(q, _t.code, _t.dev, _t.rows, _t.cols, X, Y))) { if (_t.fwht && vexact && (M) > 1 && gemv_fwht_shape(_t.code, _t.cols, false)) rot_rows_g1(q, X, M, _t.cols, false); else if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128)); mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M); }                                       } while (0)
// relu2(X) and then GEMV_T2: one product when the rotation is done inside it (X keeps its values then)
#define GEMV_TR2(tn, X, Y, M) do { const Tensor& _t = T(tn); if (!(_t.fwht && (M) == 1 && gemv_fwht(q, _t.code, _t.dev, _t.rows, _t.cols, X, Y, true))) { if (_t.fwht && vexact && (M) > 1 && gemv_fwht_shape(_t.code, _t.cols, true)) { rot_rows_g1(q, X, M, _t.cols, true); mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M); } else if (_t.fwht && (M) > 1 && !vexact) { fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128), 0xFFFFFFFFu, 1, true); mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M); } else { relu2(q, X, static_cast<size_t>(M) * _t.cols); GEMV_T2(tn, X, Y, M); } } } while (0)

// Copy the slabs of `slots` (pair: scratch slot index, expert entry) from the mapped pack into pinned memory (thread pool) and enqueue the
// pinned -> VRAM copies on the copy queue; `done` is the event of the last copy.
void Engine::stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, gpu::Event done, const std::vector<uint8_t*>* dst) {
    if (slots.empty()) return;
    const double t0 = now_s();
    // experts of the RAM tier are copied to VRAM straight from pinned RAM; the others are read from the mapped pack into pinned staging first
    std::vector<int> cold;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) if (!exp_host[slots[i].second - ents.data()]) cold.push_back(i);
    pool->run(static_cast<int>(cold.size()), [&](int c) {
        const auto& s = slots[cold[c]];
        map_willneed(sec4 + s.second->body_off, s.second->body_bytes);
        std::memcpy(pin[s.first], sec4 + s.second->body_off, s.second->body_bytes);
    });
    static const bool fake = std::getenv("NCVK_FAKE_STAGE") != nullptr;  // timing experiment only: skip the copies (wrong output)
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& s = slots[i];
        const uint8_t* src = exp_host[s.second - ents.data()];
        uint8_t* to = dst && (*dst)[i] ? (*dst)[i] : scratch[0] + static_cast<size_t>(s.first) * scratch_bytes;
        if (!fake) qc.memcpy(to, src ? src : pin[s.first], s.second->body_bytes);
        ++(src ? n_ram_hit : n_disk_hit);
    }
    gpu::event_record(done, qc.s);
    if (o.prof) { prof.t["stage_host"] += now_s() - t0; prof.n["stage_host"] += 1; }
}

bool Engine::pp_early(int Tn) const {
    static const bool simple = std::getenv("NCVK_SIMPLE_MOE") != nullptr;
    return pp_fast && !simple && Tn > 1 && !vexact && !sub_cb;
}

void Engine::pp_route(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xb, glog, Tn); }
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xb, zin, Tn); }
    moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), idx_d, wts, Tn, 3.16f);
    q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * 4);
    gpu::event_record(ev_route, q.s);  // (submits it)
    pp_routed = true;
}

void Engine::moe_layer(int lid, int Tn) {
    static const bool simple = std::getenv("NCVK_SIMPLE_MOE") != nullptr;
    if (simple) { moe_layer_simple(lid, Tn); return; }
    if (vexact && Tn >= 2 && Tn <= kHistSlots && window_moe_rows_ok()) { moe_layer_rows(lid, Tn); return; }
    // xa = routed-expert input (shortcut reader on the pre-mixer state), xb = shared-expert input
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    if (sub_cb) { sub("moe_xa", xa, static_cast<size_t>(Tn) * D); sub("moe_xb", xb, static_cast<size_t>(Tn) * D); }
    double t0 = now_s();
    // decode: independent products run side by side (no barrier between them; NCVK_NO_OVERLAP=1 keeps every barrier)
    static const bool overlap = !std::getenv("NCVK_NO_OVERLAP");
    const bool ovl = overlap && Tn == 1;
    const bool early = pp_routed;
    pp_routed = false;
    if (dma_seq == 0 && !early) {
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, glog, Tn); }
    if (ovl) no_barrier_next(q.s);  // the down projection reads xa too and writes zin: beside the gate
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
    }
    // a no-sync decode step routes into its layer's row of the step's history (read back by promote_step after the step)
    int32_t* ridx = (Tn == 1 && uniform_flags && async_ok && hist_d) ? hist_d + static_cast<size_t>(slot) * 10 : idx_d;
    // decode with every non-resident expert in pinned host RAM: no host round trip, the expert pointers are picked on the device (kernels read the
    // pinned slabs over PCIe); otherwise the routed ids are read back and the missing slabs are staged
    const bool dasync = Tn == 1 && uniform_flags && async_ok;
    static const bool ring_on = !std::getenv("NCVK_NO_RING");
    static const bool hits_first_on = [] { const char* e = std::getenv("NCVK_HITS_FIRST"); return !(e && e[0] == '0'); }();
    const bool hits_first = dasync && ovl && ring_on && ring_ents && ring_cnt && ones_d && hits_first_on;
    if (dma_seq == 0 && !early) moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), ridx, wts, Tn, 3.16f);
    if (hits_first && dma_seq == 0) {  // the routed input rotated once, beside the routing: row 0 of xin10 (nc_moe_prep points each expert at it or at zin)
        no_barrier_next(q.s);
        fwht128_flagged_src(q, false, zin, 0, xin10, 1, 6, ones_d);
    }
    std::vector<int32_t> idx(static_cast<size_t>(Tn) * 10);
    if (!dasync && !early) q.memcpy(idx.data(), idx_d, idx.size() * 4).wait();
    tick("moe_route", t0);
    t0 = now_s();

    auto shared_expert = [&]() {
        for (int r = 0; r < Tn; r += HB) {
            const int n = std::min(HB, Tn - r);
            GEMV_T2(pf + "shared_experts.w1.weight", xb + static_cast<size_t>(r) * D, hbuf, n);
            GEMV_TR2(pf + "shared_experts.w2.weight", hbuf, us + static_cast<size_t>(r) * D, n);
        }
    };
    bool shared_done = false;

    if (hits_first) {
        // HITS FIRST.  A missed expert's slab comes into the step's scratch ring over PCIe (nc_copy, ~26 GB/s) in three parts: its w1 part,
        // then the two halves of the rest.  The products that do not need a part run beside it (no barrier between them), so the copy is no
        // longer alone on the critical path:
        //   w1 part        | the shared expert's w1, the resident experts' w1 (items marked pad 0)
        //   w2, 1st half   | the missed experts' w1 (pad 1), the shared expert's w2, relu2 + rotation of the resident experts' rows
        //   w2, 2nd half   | relu2 + rotation of the missed experts' rows, the resident experts' w2
        //   then           | the missed experts' w2
        // RX 9070 XT on PCIe 4.0 x16, ~55 misses a step (~6.5 ms of copies in a ~16.5 ms step), 8 chats x 200: 62.0 -> 66.1-66.5 tok/s;
        // RX 7900 XTX 91.8-92.6 -> 96.2-96.5; RX 6900 XT 52.4-52.9 -> 56.5-56.6 (2026-12-20, the same tokens).  NCVK_HITS_FIRST=0: the order below.
        const uint32_t sb = static_cast<uint32_t>(scratch_bytes);
        if (dma_seq != 0) {  // routed before the mixer (dma_route), as in moe_layer_rows
            GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
            no_barrier_next(q.s);
            gemv_multi(q, items_d, 10, 4096, 768, 1);
            if (promo_pipe && slot + 1 < static_cast<int>(moe_lids.size())) {
                no_barrier_next(q.s);
                copy_slabs(q, promo_h + static_cast<size_t>(slot + 1) * promo_w, promo_n(), sb);
            }
            GEMV_TR2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
            no_barrier_next(q.s);
            fwht128_flagged_src(q, true, h10, 4096, h10, 10, 32, f2_d, 1);
            no_barrier_next(q.s);
            dma->wait_on(q, dma_seq, !dma->split());
            gemv_multi(q, items_d + 10, 10, 768, 4096, 1);
            no_barrier_next(q.s);
            gemv_multi(q, items_d, 10, 4096, 768, 2);
            fwht128_flagged_src(q, true, h10, 4096, h10, 10, 32, f2_d, 2);
            if (dma->split()) {
                no_barrier_next(q.s);
                dma->wait_on(q, dma_seq, true);
            }
            gemv_multi(q, items_d + 10, 10, 768, 4096, 2);
        } else {
            const MissRing ring{ring_ents, scratch[0] + static_cast<size_t>(ring_base()) * scratch_bytes, ring_cnt,
                                hist_d + moe_lids.size() * 10 + static_cast<size_t>(slot) * 10, static_cast<uint32_t>(ring_slots()), static_cast<uint32_t>(scratch_bytes)};
            moe_prep_items(q, ridx, ed_d + static_cast<size_t>(slot) * 512, items_d, xin10, h10, eo, f1_d, f2_d, cnt_d, &ring, zin);
            copy_slabs(q, ring_ents, 10, sb);
            if (promo_pipe && slot + 1 < static_cast<int>(moe_lids.size())) {  // the next MoE layer's admissions (VRAM -> VRAM) beside the PCIe copy
                no_barrier_next(q.s);
                copy_slabs(q, promo_h + static_cast<size_t>(slot + 1) * promo_w, promo_n(), sb);
            }
            no_barrier_next(q.s);
            GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
            no_barrier_next(q.s);
            gemv_multi(q, items_d, 10, 4096, 768, 1);
            copy_slabs(q, ring_ents + 10, 10, sb);
            no_barrier_next(q.s);
            gemv_multi(q, items_d, 10, 4096, 768, 2);
            no_barrier_next(q.s);
            GEMV_TR2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
            no_barrier_next(q.s);
            fwht128_flagged_src(q, true, h10, 4096, h10, 10, 32, f2_d, 1);  // relu2 + rotate the resident experts' rows, in place
            copy_slabs(q, ring_ents + 20, 10, sb);
            no_barrier_next(q.s);
            fwht128_flagged_src(q, true, h10, 4096, h10, 10, 32, f2_d, 2);  // ... and the missed experts' rows
            no_barrier_next(q.s);
            gemv_multi(q, items_d + 10, 10, 768, 4096, 1);
            gemv_multi(q, items_d + 10, 10, 768, 4096, 2);
        }
        shared_done = true;
        if (sub_cb) {
            sub("moe_glog", glog, 512); sub("moe_wts", wts, 10); sub("moe_zin", zin, 768); sub("moe_xrot", xin10, 768);
            sub("moe_h", h10, 10 * 4096); sub("moe_eo", eo, 10 * 768); sub("moe_us", us, D);
        }
    } else if (dasync) {
        // a missed expert goes into the step's VRAM scratch ring first (27 GB/s by nc_copy; the expert GEMV reads pinned RAM at ~14)
        const MissRing ring{ring_ents, scratch[0] + static_cast<size_t>(ring_base()) * scratch_bytes, ring_cnt,
                            hist_d + moe_lids.size() * 10 + static_cast<size_t>(slot) * 10, static_cast<uint32_t>(ring_slots()), static_cast<uint32_t>(scratch_bytes)};
        const bool use_ring = ring_on && ring_ents && ring_cnt;
        moe_prep_items(q, ridx, ed_d + static_cast<size_t>(slot) * 512, items_d, xin10, h10, eo, f1_d, f2_d, cnt_d, use_ring ? &ring : nullptr);
        if (use_ring) copy_slabs(q, ring_ents, 30, static_cast<uint32_t>(scratch_bytes));  // the three parts of every slab
        // beside the PCIe copy (only after it: the copy's barrier is the one that orders them after nc_moe_prep): the shared expert's
        // first product (xb -> hbuf) and the rotation of the routed input (zin -> xin10)
        const bool side = ovl && use_ring;
        if (side) {
            no_barrier_next(q.s);
            GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
            no_barrier_next(q.s);
        }
        fwht128_flagged_src(q, false, zin, 0, xin10, 10, 6, f1_d);  // replicate z to the 10 rows + rotate
        gemv_multi(q, items_d, 10, 4096, 768);
        if (side) {  // the shared expert's second product (hbuf -> us) beside the routed experts' first (-> h10)
            no_barrier_next(q.s);
            GEMV_TR2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
        } else {
            shared_expert();
        }
        shared_done = true;
        fwht128_flagged_src(q, true, h10, 4096, h10, 10, 32, f2_d);  // relu2 + rotate, in place
        gemv_multi(q, items_d + 10, 10, 768, 4096);
    } else if (Tn == 1 && uniform_flags) {
        // ---- decode: hits first, misses streamed on the copy queue while the hits and the shared expert compute ----
        const ExpertEntry* en[10];
        int order[10], nh = 0, nm = 0;
        for (int j = 0; j < 10; ++j) { en[j] = &ents[slot * 512 + idx[j]]; }
        for (int j = 0; j < 10; ++j) if (exp_dev[slot * 512 + idx[j]]) order[nh++] = j;
        int miss_j[10];
        for (int j = 0; j < 10; ++j) if (!exp_dev[slot * 512 + idx[j]]) miss_j[nm++] = j;
        for (int m = 0; m < nm; ++m) order[nh + m] = miss_j[m];
        n_hit += nh; n_miss += nm;
        const uint8_t* slab[10];
        std::vector<std::pair<int, const ExpertEntry*>> st;
        for (int p = 0; p < 10; ++p) {
            const int j = order[p];
            if (p < nh) slab[p] = exp_dev[slot * 512 + idx[j]];
            else { slab[p] = scratch[p - nh]; st.push_back({p - nh, en[j]}); }
        }
        uint32_t m1 = 0, m2 = 0;
        for (int p = 0; p < 10; ++p) {
            const ExpertEntry* e = en[order[p]];
            if ((e->flags & 1) && e->w1_code != C_MXFP4) m1 |= 1u << p;
            if ((e->flags & 2) && e->w2_code != C_MXFP4) m2 |= 1u << p;
            items_h[p] = MultiItem{addr(slab[p]), addr(xin10 + p * 768), addr(h10 + p * 4096), e->w1_code, 0};
            items_h[10 + p] = MultiItem{addr(slab[p] + e->w2_off), addr(h10 + p * 4096), addr(eo + static_cast<size_t>(order[p]) * 768), e->w2_code, 0};
        }
        q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
        replicate_row(q, zin, xin10, 10, 768);
        fwht128(q, xin10, 10 * 6, m1, 6);
        if (nh) gemv_multi(q, items_d, nh, 4096, 768);
        shared_expert();
        shared_done = true;
        if (nm) {
            stage_slots(st, ev_dec);
            gpu::stream_wait_event(q.s, ev_dec);
            gemv_multi(q, items_d + nh, nm, 4096, 768);  // items nh..9 (pointer offset keeps their x/y/W)
        }
        relu2(q, h10, 10 * 4096);
        fwht128(q, h10, 10 * 32, m2, 32);
        gemv_multi(q, items_d + 10, 10, 768, 4096);
    } else {
        // ---- prefill chunk: experts sorted by (resident first, then streamed rounds), grouped GEMMs ----
        if (!shared_done) {  // the card runs the shared expert while the host groups the rows by expert
            shared_expert();
            shared_done = true;
            gpu::event_record(ev_flush[0], q.s);  // (submits it)
        }
        if (early) {  // (the layers before this one are done then too: their scratch slots and pinned lists are free)
            gpu::event_synchronize(ev_route);
            std::memcpy(idx.data(), idx_h, idx.size() * 4);
            if (o.prof) { prof.t["moe_ids_wait"] += now_s() - t0; prof.n["moe_ids_wait"] += 1; }
        }
        std::vector<std::vector<int32_t>> byexp(512);
        for (int t = 0; t < Tn; ++t) for (int j = 0; j < 10; ++j) byexp[idx[static_cast<size_t>(t) * 10 + j]].push_back(t * 10 + j);
        std::vector<int> res, mis;
        for (int e = 0; e < 512; ++e) {
            if (byexp[e].empty()) continue;
            (exp_dev[slot * 512 + e] ? res : mis).push_back(e);
        }
        n_hit += res.size(); n_miss += mis.size();
        // rounds: 0 = resident, then groups of 32 streamed experts (NB banks of 32 scratch slots: the whole miss ring when every missed
        // expert is in pinned RAM, else the two that have pinned staging)
        const int kBank = kScratch / 2;
        static const int banks = std::getenv("NCVK_PP_BANKS") ? std::max(2, std::atoi(std::getenv("NCVK_PP_BANKS"))) : pp_fast ? 64 : 2;
        const size_t NB = async_ok ? static_cast<size_t>(std::min(banks, nring / kBank)) : 2;
        std::vector<std::vector<int>> rounds;
        rounds.push_back(res);
        for (size_t i = 0; i < mis.size(); i += kBank) rounds.push_back(std::vector<int>(mis.begin() + i, mis.begin() + std::min(mis.size(), i + kBank)));
        static const bool x16 = !std::getenv("NCVK_PP_X16") || std::atoi(std::getenv("NCVK_PP_X16")) != 0;  // the tiles' rows as FP16 once
        const bool use_mm = mm_ok() && Tn >= 16;  // matrix-core tiles (nc_mm.comp, 64 rows); else gemm_grouped's 8-row tiles
        const int tile_rows = use_mm ? 64 : 8;
        std::vector<int32_t> rows_all, pos_all;
        std::vector<uint8_t> rf1, rf2;
        std::vector<Tile> t1, t2;
        // a round runs in parts of at most ycap rows (y1 holds one part; a tile's rows count from its part's first)
        struct Part { int rs, re, tb, te; };
        std::vector<std::vector<Part>> parts(rounds.size());
        const int ycap = Y1R * 10;
        std::vector<std::vector<std::pair<int, const ExpertEntry*>>> r_stage(rounds.size());
        std::vector<std::vector<uint8_t*>> r_dst(rounds.size());
        // PROMPT-END ADMISSIONS (Engine::pp_admit): which missed experts go into a cache slot (the last row's first, then by rows)
        std::vector<uint8_t> admit_e;
        if (pp_admit_now && !mis.empty()) {
            admit_e.assign(512, 0);
            std::vector<int> cand;
            for (int j = 0; j < 10; ++j) {
                const int e = idx[static_cast<size_t>(Tn - 1) * 10 + j];
                if (!exp_dev[slot * 512 + e] && !admit_e[e]) { admit_e[e] = 1; cand.push_back(e); }
            }
            // then the experts of the chunk's last pp_admit_rows rows, by how many of those rows use them (a long prompt's other rows: no)
            std::vector<int> nt(512, 0), rest;
            for (int t = std::max(0, Tn - pp_admit_rows); t < Tn; ++t)
                for (int j = 0; j < 10; ++j) ++nt[idx[static_cast<size_t>(t) * 10 + j]];
            for (int e : mis) if (!admit_e[e] && nt[e] > 0) rest.push_back(e);
            std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return nt[a] > nt[b]; });
            cand.insert(cand.end(), rest.begin(), rest.end());
            if (static_cast<int>(cand.size()) > pp_admit) cand.resize(static_cast<size_t>(pp_admit));
            std::fill(admit_e.begin(), admit_e.end(), 0);
            for (int e : cand) admit_e[e] = 1;
        }
        rows_all.reserve(static_cast<size_t>(Tn) * 10); pos_all.reserve(static_cast<size_t>(Tn) * 10);
        for (size_t r = 0; r < rounds.size(); ++r) {
            parts[r].push_back(Part{static_cast<int>(rows_all.size()), 0, static_cast<int>(t1.size()), 0});
            int si = 0;
            auto close_part = [&]() {
                Part& p = parts[r].back();
                p.re = static_cast<int>(rows_all.size());
                p.te = static_cast<int>(t1.size());
                if (use_mm) {  // one launch per codec: the part's tiles sorted by codec (stable: the rows keep their order)
                    auto by_code = [](const Tile& a, const Tile& b) { return a.code != b.code ? a.code < b.code : mm_bucket(a.nrows) > mm_bucket(b.nrows); };
                    std::stable_sort(t1.begin() + p.tb, t1.end(), by_code);
                    std::stable_sort(t2.begin() + p.tb, t2.end(), by_code);
                }
            };
            for (int e : rounds[r]) {
                const ExpertEntry* en = &ents[slot * 512 + e];
                const uint8_t* slab;
                if (r == 0) slab = exp_dev[slot * 512 + e];
                else {
                    const int sl = static_cast<int>((r - 1) % NB) * kBank + si++;
                    uint8_t* to = !admit_e.empty() && admit_e[e] ? take_slot(slot * 512 + e, &byexp) : nullptr;
                    if (to) ++n_pp_admitted;
                    slab = to ? to : scratch[0] + static_cast<size_t>(sl) * scratch_bytes;
                    r_stage[r].push_back({sl, en});
                    r_dst[r].push_back(to);
                }
                const int R = static_cast<int>(byexp[e].size());
                if (static_cast<int>(rows_all.size()) - parts[r].back().rs + R > ycap) {
                    close_part();
                    parts[r].push_back(Part{static_cast<int>(rows_all.size()), 0, static_cast<int>(t1.size()), 0});
                }
                const int row0 = static_cast<int>(rows_all.size()) - parts[r].back().rs;
                const uint8_t f1 = ((en->flags & 1) && en->w1_code != C_MXFP4) ? 1 : 0;
                const uint8_t f2 = ((en->flags & 2) && en->w2_code != C_MXFP4) ? 1 : 0;
                for (int p : byexp[e]) { rows_all.push_back(p / 10); pos_all.push_back(p); rf1.push_back(f1); rf2.push_back(f2); }
                for (int m0 = 0; m0 < R; m0 += tile_rows) {
                    const int nr = std::min(tile_rows, R - m0);
                    t1.push_back(Tile{addr(slab), en->w1_code, row0 + m0, nr, 0});
                    t2.push_back(Tile{addr(slab + en->w2_off), en->w2_code, row0 + m0, nr, 0});
                }
            }
            close_part();
        }
        const size_t ntl = t1.size();
        if (2 * ntl > tiles_cap) throw std::runtime_error("tile buffer too small");
        std::memcpy(tiles_h, t1.data(), ntl * sizeof(Tile));
        std::memcpy(tiles_h + ntl, t2.data(), ntl * sizeof(Tile));
        const double th = now_s();
        if (o.prof) { prof.t["moe_host"] += th - t0; prof.n["moe_host"] += 1; }
        q.memcpy(tiles_d, tiles_h, 2 * ntl * sizeof(Tile));
        std::memcpy(rows_h, rows_all.data(), rows_all.size() * 4);
        std::memcpy(pos_h, pos_all.data(), pos_all.size() * 4);
        std::memcpy(rf1_h, rf1.data(), rf1.size());
        std::memcpy(rf2_h, rf2.data(), rf2.size());
        q.memcpy(rows_d, rows_h, rows_all.size() * 4);
        q.memcpy(pos_d, pos_h, pos_all.size() * 4);
        q.memcpy(rf1_d, rf1_h, rf1.size());
        q.memcpy(rf2_d, rf2_h, rf2.size());
        if (o.prof) { prof.t["moe_upload"] += now_s() - th; prof.n["moe_upload"] += 1; }
        const int Rall = static_cast<int>(rows_all.size());
        gather_rows(q, zin, rows_d, xall, Rall, 768);
        fwht128_flagged(q, xall, Rall, 6, rf1_d, false, use_mm && x16);
        if (ev_round.size() < rounds.size()) {
            const size_t old = ev_round.size();
            ev_round.resize(rounds.size());
            ev_copy_round.resize(rounds.size());
            for (size_t i = old; i < rounds.size(); ++i) {
                if (gpu::event_create(&ev_round[i]) != gpu::kSuccess || gpu::event_create(&ev_copy_round[i]) != gpu::kSuccess)
                    throw std::runtime_error("event creation failed");
            }
        }
        auto launch_round = [&](size_t r) {
            if (parts[r].back().re == parts[r].front().rs) return;
            if (r > 0) gpu::stream_wait_event(q.s, ev_copy_round[r]);
            // runs of one codec in [b, e) of the tile list `base`
            auto grouped = [&](const Tile* host, const Tile* dev, int b, int e, int N, int K, const float* X, float* Y, const int32_t* ymap) {
                if (!use_mm) { gemm_grouped(q, dev + b, e - b, N, K, X, Y, ymap); return; }
                for (int i = b; i < e;) {
                    int j = i;
                    while (j < e && host[j].code == host[i].code && mm_bucket(host[j].nrows) == mm_bucket(host[i].nrows)) ++j;
                    const int c = host[i].code;
                    if (i > b) no_barrier_next(q.s);  // (beside the launch before: the same input, other rows of the output)
                    if (c == C_E8P || c == C_S3K || c == C_MXFP4) mm_grouped(q, c, mm_bucket(host[i].nrows), dev + i, j - i, N, K, X, Y, ymap, x16);
                    else throw std::runtime_error("expert codec " + std::to_string(c) + " has no matrix-core prompt path (NCVK_NO_MM=1 runs it)");
                    i = j;
                }
            };
            for (const Part& p : parts[r]) {
                const int nr = p.re - p.rs;
                if (nr == 0) continue;
                grouped(t1.data(), tiles_d, p.tb, p.te, 4096, 768, xall + static_cast<size_t>(p.rs) * 768, y1, nullptr);
                fwht128_flagged(q, y1, nr, 32, rf2_d + p.rs, true, use_mm && x16);  // (relu2, then the rotation, in one pass)
                grouped(t2.data(), tiles_d + ntl, p.tb, p.te, 768, 4096, y1, eo, pos_d + p.rs);
            }
            gpu::event_record(ev_round[r], q.s);
        };
        // the copies of the first NB rounds are issued at once, those of round r + NB right after the kernels of round r are enqueued
        auto issue_copy = [&](size_t r) {
            if (r == 0 || r >= rounds.size() || r_stage[r].empty()) return;
            if (r > NB) {  // the bank of round r - NB: its kernels have finished (copy queue), and its copies have landed where they were staged (host)
                if (!async_ok) gpu::event_synchronize(ev_copy_round[r - NB]);
                gpu::stream_wait_event(qc.s, ev_round[r - NB]);
            }
            stage_slots(r_stage[r], ev_copy_round[r], &r_dst[r]);
        };
        for (size_t r = 1; r <= NB; ++r) issue_copy(r);
        launch_round(0);
        if (!shared_done) { shared_expert(); shared_done = true; }
        for (size_t r = 1; r < rounds.size(); ++r) {
            launch_round(r);
            issue_copy(r + NB);
        }
        const double tw = now_s();
        if (!early || o.prof) q.wait();  // (early: the next layer's ids, or the end of the chunk, are waited for)
        if (o.prof) { prof.t["moe_gpu_wait"] += now_s() - tw; prof.n["moe_gpu_wait"] += 1; }
    }
    tick("moe_experts", t0);
    t0 = now_s();
    {
        const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
        if (Tn == 1) moe_combine_rms1(q, eo, wts, zr, rnw, zn, 1e-5f);
        else { moe_combine(q, eo, wts, zr, Tn); rms_rows(q, zr, rnw, zn, Tn, 768, 1e-5f); }
    }
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, Tn); }
    if (!shared_done) shared_expert();
    if (Tn == 1) dma_seq = 0;
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
    if (sub_cb) { sub("moe_zn", zn, static_cast<size_t>(Tn) * 768); sub("moe_ur", ur, static_cast<size_t>(Tn) * D); sub("moe_uf", uf, static_cast<size_t>(Tn) * D); }
    tick("moe_shared", t0);
}

// the most of a verify window's tokens an item of the grouped products holds
static int window_group() {
    // NCVK_WIN_GROUP=G: at most G of the window's tokens an item (1..4).  2 by default on the RX 7900 XTX (NAVI31): an item of 2 rows
    // keeps the product's registers low (nc_multi2t built for 2 tokens).  bench-window look4, ms a window G 4 / 2 / 1, 2026-12-22:
    // RX 7900 XTX T2 12.13 / 11.78 / 11.98, T4 16.15 / 15.91 / 16.52, T8 22.05 / 21.67 / 22.98; RX 6900 XT G 4 / 2: T2 23.93 / 23.73,
    // T4 35.35 / 35.46, T8 55.08 / 55.51 (no gain: 4 stays)
    static const int g = [] {
        if (const char* e = std::getenv("NCVK_WIN_GROUP")) return std::max(1, std::min(4, std::atoi(e)));
        gpu::DeviceProp dp{};
        const char* nm = gpu::get_device_properties(&dp, 0) == gpu::kSuccess ? dp.name : "";
        return std::strstr(nm, "NAVI31") || std::strstr(nm, "7900") ? 2 : 4;
    }();
    return g;
}

// A VERIFY WINDOW's routed experts: the hits-first decode order (moe_layer) for the window's T tokens at once.  The T * 10 routed pairs
// are grouped by expert (nc_moe_vdedup.comp): one item a slab and up to 4 of its tokens, so a slab is read (and a miss copied over PCIe)
// once for the window, and nc_multi2t.comp computes each token's row as the decode step's product does (the same bits).  A missed expert
// takes a slot of the step's miss ring (the expert cache admits it after the window) or, past it, of the layer ring (the prompt scratch;
// not admitted); past both its slab is read from pinned RAM.  The gate / down / up products, the shared expert and the combine are the rows
// forms of the decode ones (vexact).  NCVK_WIN_NODEDUP=1: one item a token and expert (nc_moe_vprep.comp), the first version.
void Engine::moe_layer_rows(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    if (sub_cb) { sub("moe_xa", xa, static_cast<size_t>(Tn) * D); sub("moe_xb", xb, static_cast<size_t>(Tn) * D); }
    double t0 = now_s();
    const int n = Tn * 10;
    const uint32_t sb = static_cast<uint32_t>(scratch_bytes);
    const int win_group = window_group();
    if (dma_seq == 0) {
        { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, glog, Tn); }
        no_barrier_next(q.s);  // the down projection reads xa too and writes zin: beside the gate
        { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
        moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), idx_d, wts, Tn, 3.16f);
        no_barrier_next(q.s);  // every token's routed input rotated once (rows 0..T-1 of xin10), beside the routing
        fwht128_flagged_src(q, false, zin, 768, xin10, Tn, 6, ones_d);
        tick("moe_route", t0);
        t0 = now_s();
        static const bool nodedup = std::getenv("NCVK_WIN_NODEDUP") != nullptr;
        win_dedup = !nodedup && vitems_d && whist_d;
        if (win_dedup) {
            moe_vdedup(q, Tn, idx_d, ed_d + static_cast<size_t>(slot) * 512, vitems_d, xin10, zin, h10, eo, f1_d, f2_d, cnt_d, ring_ents,
                       scratch[0] + static_cast<size_t>(ring_base()) * scratch_bytes, ring_cnt, static_cast<uint32_t>(ring_slots()), sb,
                       whist_d + static_cast<size_t>(slot) * 160, win_group | (slot << 8));  // (the layer: its lent slots)
        } else {
            moe_vprep(q, Tn, idx_d, ed_d + static_cast<size_t>(slot) * 512, items_d, xin10, zin, h10, eo, f1_d, f2_d, cnt_d, ring_ents,
                      scratch[0] + static_cast<size_t>(ring_base()) * scratch_bytes, ring_cnt, static_cast<uint32_t>(ring_slots()), sb,
                      hist_d + static_cast<size_t>(slot) * 10, static_cast<uint32_t>(moe_lids.size() * 10 * 4));
        }
    }
    auto w1 = [&](int sel) { if (win_dedup) gemv_multi_t(q, vitems_d, n, ring_cnt + 1, 4096, 768, sel, win_group); else gemv_multi(q, items_d, n, 4096, 768, sel); };
    auto w2 = [&](int sel) { if (win_dedup) gemv_multi_t(q, vitems_d + n, n, ring_cnt + 1, 768, 4096, sel, win_group); else gemv_multi(q, items_d + n, n, 768, 4096, sel); };
    if (dma_seq != 0) {
        // routed before the mixer (dma_route): the missed slabs are on their way over the copy queue, and their products wait for them
        GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
        no_barrier_next(q.s);
        w1(1);
        if (promo_pipe && slot + 1 < static_cast<int>(moe_lids.size())) {  // the next MoE layer's admissions (VRAM -> VRAM)
            no_barrier_next(q.s);
            copy_slabs(q, promo_h + static_cast<size_t>(slot + 1) * promo_w, promo_n(), sb);
        }
        GEMV_TR2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
        no_barrier_next(q.s);
        fwht128_flagged_src(q, true, h10, 4096, h10, n, 32, f2_d, 1);
        no_barrier_next(q.s);
        dma->wait_on(q, dma_seq, !dma->split());
        w2(1);
        no_barrier_next(q.s);
        w1(2);
        fwht128_flagged_src(q, true, h10, 4096, h10, n, 32, f2_d, 2);
        if (dma->split()) {
            no_barrier_next(q.s);
            dma->wait_on(q, dma_seq, true);
        }
        w2(2);
    } else {
        copy_slabs(q, ring_ents, n, sb);
        if (promo_pipe && slot + 1 < static_cast<int>(moe_lids.size())) {  // the next MoE layer's admissions (VRAM -> VRAM) beside the PCIe copy
            no_barrier_next(q.s);
            copy_slabs(q, promo_h + static_cast<size_t>(slot + 1) * promo_w, promo_n(), sb);
        }
        no_barrier_next(q.s);
        GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
        no_barrier_next(q.s);
        w1(1);
        copy_slabs(q, ring_ents + n, n, sb);
        no_barrier_next(q.s);
        w1(2);
        no_barrier_next(q.s);
        GEMV_TR2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
        no_barrier_next(q.s);
        fwht128_flagged_src(q, true, h10, 4096, h10, n, 32, f2_d, 1);  // relu2 + rotate the resident experts' rows, in place
        copy_slabs(q, ring_ents + 2 * n, n, sb);
        no_barrier_next(q.s);
        fwht128_flagged_src(q, true, h10, 4096, h10, n, 32, f2_d, 2);  // ... and the missed experts' rows
        no_barrier_next(q.s);
        w2(1);
        w2(2);
    }
    dma_seq = 0;
    if (sub_cb) {
        sub("moe_glog", glog, static_cast<size_t>(Tn) * 512); sub("moe_wts", wts, static_cast<size_t>(Tn) * 10); sub("moe_zin", zin, static_cast<size_t>(Tn) * 768);
        sub("moe_xrot", xin10, static_cast<size_t>(Tn) * 768); sub("moe_h", h10, static_cast<size_t>(n) * 4096); sub("moe_eo", eo, static_cast<size_t>(n) * 768);
        sub("moe_us", us, static_cast<size_t>(Tn) * D);
    }
    tick("moe_experts", t0);
    t0 = now_s();
    {
        const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
        moe_combine_rms_rows(q, eo, wts, zr, rnw, zn, 1e-5f, Tn);
    }
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, Tn); }
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
    if (sub_cb) { sub("moe_zn", zn, static_cast<size_t>(Tn) * 768); sub("moe_ur", ur, static_cast<size_t>(Tn) * D); sub("moe_uf", uf, static_cast<size_t>(Tn) * D); }
    win_rows_moe = true;
    tick("moe_shared", t0);
}

// ---- the missed experts over the copy queue (ncvk_dma.hpp) ----

void Engine::dma_init() {
    const char* e = std::getenv("NCVK_DMA");
    // On by default for the verify windows (1) of the RX 6900 XT, 2026-12-29, off -> on, the same replies: agent sessions (48 turns a run)
    // 81.8-82.4 -> 93.8-94.2 tok/s, the answer to a long prompt 81.8-82.0 -> 91.2, sampled chat the same.  Single steps too (3): no gain.
    // RX 7900 XTX: 159.4-167.5 -> 188.5-190.2.  Off there at first: 6 of ~1,700 replayed turns gave another reply with it, 2 of ~1,400
    // without, cause not found (that card has a faulty memory bit).  On since 2027-01-02: 3,207 greedy turns with it and 1,104 without, all
    // the same replies; chat 147 -> 149.5 tok/s, sampled chat 130 -> 135.  Other cards: not measured, off
    // RX 9070 XT, the same day: every step (3), agent sessions 91.1-91.6 -> 105.9 tok/s (1: 103.5-103.7), chat 74.6 -> 77.0, the same replies
    gpu::DeviceProp dp{};
    const char* nm = gpu::get_device_properties(&dp, 0) == gpu::kSuccess ? dp.name : "";
    const int def = std::strstr(nm, "NAVI21") || std::strstr(nm, "6900") || std::strstr(nm, "7900 XTX") ? 1 : std::strstr(nm, "GFX1201") || std::strstr(nm, "9070") ? 3 : 0;
    dma_mode = e ? std::atoi(e) : def;
    auto off = [](const char* n) { const char* v = std::getenv(n); return v && v[0] == '0'; };
    if (dma_mode == 0 || !ed_h || !uniform_flags || !ring_ents || !ring_cnt || !ones_d || off("NCVK_HITS_FIRST") || std::getenv("NCVK_NO_RING") || std::getenv("NCVK_NO_OVERLAP") ||
        std::getenv("NCVK_SIMPLE_MOE") || std::getenv("NCVK_WIN_NODEDUP") || std::getenv("NCVK_COPY_ON_COMPUTE") || std::getenv("NCVK_ABL") || !gpu::vulkan::stream_own_queue(qc.s)) {
        dma_mode = 0;
        return;
    }
    const int L = static_cast<int>(moe_lids.size()), w = 10 * kHistSlots;
    uint32_t* words = halloc<uint32_t>(64);
    CopyEnt* rows = halloc<CopyEnt>(static_cast<size_t>(L) * w);
    if (!words || !rows) { dma_mode = 0; return; }
    std::vector<DmaPlanner::Block> blocks;
    for (const auto& b : dev_blocks) if (b.second >= 1u << 20) blocks.push_back({addr(b.first), b.first, b.second});
    std::unordered_map<uint64_t, const uint8_t*> src;
    std::unordered_map<uint64_t, uint32_t> cut;
    for (size_t g = 0; g < exp_host.size(); ++g)
        if (exp_host[g]) {
            const uint64_t a = addr(exp_host[g]);
            src[a] = exp_host[g];
            cut[a] = (ents[g].w2_off + 15u) & ~15u;
        }
    static const bool split = [] { const char* v = std::getenv("NCVK_DMA_SPLIT"); return !v || std::atoi(v) != 0; }();
    xr = dalloc<float>(static_cast<size_t>(kHistSlots) * D);
    for (auto& ev : ev_dma) if (gpu::event_create(&ev) != gpu::kSuccess) throw std::runtime_error("event creation failed");
    dma = std::make_unique<DmaPlanner>(qc.s, words, words + 32, rows, L, w, std::move(blocks), std::move(src), std::move(cut), split);
    dma_submit = std::getenv("NCVK_DMA_SUBMIT") ? std::atoi(std::getenv("NCVK_DMA_SUBMIT")) != 0 : !dma->uncached();
    std::fprintf(stderr, "[ncvk] missed experts over the copy queue: %s\n", dma_mode == 1 ? "verify windows" : dma_mode == 2 ? "single steps" : "every step");
}

bool Engine::dma_ready(int Tn) const {
    if (sub_cb) return false;
    if (vexact && Tn >= 2) return (dma_mode & 1) && Tn <= kHistSlots && vitems_d && whist_d;
    return Tn == 1 && (dma_mode & 2);
}

void Engine::dma_route(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    const int slot = moe_slot(lid);
    const bool win = Tn > 1;
    int32_t* ridx = win ? idx_d : hist_d + static_cast<size_t>(slot) * 10;
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xr, glog, Tn); }
    no_barrier_next(q.s);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xr, zin, Tn); }
    moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), ridx, wts, Tn, 3.16f);
    no_barrier_next(q.s);
    fwht128_flagged_src(q, false, zin, win ? 768 : 0, xin10, Tn, 6, ones_d);
    dma_seq = dma->next();
    const uint32_t tag = DmaPlanner::tag(dma_seq), sb = static_cast<uint32_t>(scratch_bytes);
    uint8_t* scr = scratch[0] + static_cast<size_t>(ring_base()) * scratch_bytes;
    const ExpDev* dir = ed_d + static_cast<size_t>(slot) * 512;
    if (win) {
        win_dedup = true;
        moe_vdedup(q, Tn, idx_d, dir, vitems_d, xin10, zin, h10, eo, f1_d, f2_d, cnt_d, dma->row(slot), scr, ring_cnt, static_cast<uint32_t>(ring_slots()), sb,
                   whist_d + static_cast<size_t>(slot) * 160, window_group() | (slot << 8), tag);
    } else {
        const MissRing ring{dma->row(slot), scr, ring_cnt, hist_d + moe_lids.size() * 10 + static_cast<size_t>(slot) * 10, static_cast<uint32_t>(ring_slots()), sb, tag};
        moe_prep_items(q, ridx, dir, items_d, xin10, h10, eo, f1_d, f2_d, cnt_d, &ring, zin);
    }
    // At most kAhead layers in flight.  The kernel takes 32 unfinished submits a queue; the next one waits for the oldest to end, and the copy
    // queue's submits wait behind it: the one that ends the oldest's wait would never go out (a GPU reset after 2 s, both rig cards, 2026-12-29)
    // (uncached pinned memory shows the entries to the thread without a submit: prefill_chunk's submits every few blocks do)
    if (dma_submit) {
        constexpr int kAhead = 20;
        if (dma_n >= kAhead) gpu::event_synchronize(ev_dma[(dma_n - kAhead) % 32]);
        gpu::event_record(ev_dma[dma_n++ % 32], q.s);
    }
    dma->post(slot, Tn * 10, dma_seq);
}

}  // namespace ncvk
