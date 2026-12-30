// ncvk_mtp.cpp - see ncvk_mtp.hpp.  mtp_load / mtp_step / mtp_forward_batch / mtp_prefill_tail / the context rows follow ncsy_mtp.cpp
// (f3d70331e, c7084cf8f); the hot experts by p_hit and the arch defaults follow ncx_dmtp.inc / ncx_arch.hpp.
#include "ncvk_mtp.hpp"

#include "ncx_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace ncvk {

namespace {

constexpr float kEps = 1e-5f;
constexpr int32_t kEos = 2;

float* upload_f32(Engine& E, const ncx::Pack& pk, const std::string& name) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) throw std::runtime_error("dmtp5: missing tensor " + name);
    const size_t n = static_cast<size_t>(t->numel());
    std::vector<float> h(n);
    if (t->code == ncx::C_F32) std::memcpy(h.data(), pk.ptr(*t), n * 4);
    else if (t->code == ncx::C_BF16) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(pk.ptr(*t));
        for (size_t i = 0; i < n; ++i) { const uint32_t u = static_cast<uint32_t>(b[i]) << 16; std::memcpy(&h[i], &u, 4); }
    } else throw std::runtime_error("dmtp5: " + name + " is not F32 / BF16");
    float* d = E.dalloc<float>(n);
    E.q.memcpy(d, h.data(), n * 4);
    return d;
}

// S8_K -> S8R (the trunk's own repack), other codecs as they are (BF16 and the superblock codecs: gemv reads them)
MtpLin upload_lin(Engine& E, const ncx::Pack& pk, const std::string& name, int loan_group = Engine::kLoanDraftWin) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) throw std::runtime_error("dmtp5: missing tensor " + name);
    MtpLin l;
    l.rows = static_cast<int>(t->rows());
    l.cols = static_cast<int>(t->cols());
    l.fwht = t->fwht;
    if (t->code == ncx::C_S8_K && l.cols % 256 == 0) {
        l.code = C_S8R;
        const size_t nb = mat_bytes(C_S8R, static_cast<size_t>(l.rows), static_cast<size_t>(l.cols));
        std::vector<uint8_t> tmp(nb);
        repack_s8k(pk.ptr(*t), l.rows, l.cols, tmp.data());
        l.dev = nb >= (4u << 20) ? E.dalloc_loan(nb, tmp.data(), loan_group) : E.dalloc<uint8_t>(nb);  // (a big one can be lent: Engine::lg)
        if (nb < (4u << 20)) E.q.memcpy(l.dev, tmp.data(), nb).wait();
    } else {
        l.code = code_of(t->fmt);
        if (l.code != C_BF16 && l.code != C_F32 && !(l.code >= 2 && l.code <= 8))
            throw std::runtime_error("dmtp5: " + name + " has codec " + t->fmt + ", which the drafter cannot read");
        l.dev = E.dalloc<uint8_t>(t->bytes);
        E.q.memcpy(l.dev, pk.ptr(*t), t->bytes);
    }
    return l;
}

// Y[M][rows] = L . X: the FWHT-128 of the input (and relu2 before it) as the matrix wants, fused into a one-row product where it can be
void lin(Engine& E, MtpState& m, const MtpLin& L, const float* X, float* Y, int M, bool relu2_first = false) {
    if (M == 1 && L.fwht && gemv_fwht(E.q, L.code, L.dev, L.rows, L.cols, X, Y, relu2_first)) return;
    const float* x = X;
    if (L.fwht || relu2_first) {
        const size_t n = static_cast<size_t>(M) * L.cols;
        E.q.memcpy(m.rot, X, n * 4);
        if (relu2_first) relu2(E.q, m.rot, n);
        if (L.fwht) fwht128(E.q, m.rot, n / 128);
        x = m.rot;
    }
    if (M == 1) gemv(E.q, L.code, L.dev, L.rows, L.cols, x, Y, 1);
    else E.mm(L.code, L.dev, L.rows, L.cols, x, Y, M);
}

float readout(const Engine& E, int s) { return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(E.hostf("wide_residual_readout.read_logit", s))))); }

// one draft step on the card: token tok_d[d], hidden h_in -> window cell `cell`, output row h_out, result res_d[d], token tok_d[d + 1]
void mtp_step(Engine& E, MtpState& m, int d, const float* h_in, float* h_out, int cell) {
    DevQueue& q = E.q;
    const int D = E.D;
    const Tensor& te = E.T("tok_embeddings.weight");
    embed_rows(q, te.code, te.dev, m.tok_d + d, m.emb, 1, D);
    if (te.fwht) fwht128(q, m.emb, static_cast<size_t>(D / 128));
    rms_rows(q, m.emb, m.norm_e, m.pe, 1, D, kEps);
    lin(E, m, m.lin_e, m.pe, m.u0e, 1);
    rms_rows(q, h_in, m.norm_h, m.ph, 1, D, kEps);
    lin(E, m, m.lin_h, m.ph, m.u0, 1);
    add_inplace(q, m.u0, m.u0e, static_cast<size_t>(D));
    // attention over the INT8 window (no RoPE, no indexer)
    rms_rows(q, m.u0, m.attn_norm, m.xat, 1, D, kEps);
    lin(E, m, m.wk, m.xat, m.kb, 1);
    lin(E, m, m.wv, m.xat, m.vb, 1);
    mtp_ring_append(q, m.kb, m.vb, m.kc, m.vc, m.ks, m.vs, cell, 1, m.W);
    lin(E, m, m.wq, m.xat, m.qb, 1);
    const int lo = std::min(cell, std::max(cell + 1 - m.W, m.mpos_lo));
    const int kv = cell + 1 - lo;
    const int nsplit = kv <= 256 ? 1 : std::min(32, (kv + 255) / 256);
    mtp_ring_attn(q, m.qb, m.kc, m.vc, m.ks, m.vs, cell, m.mpos_lo, 1, m.W, nsplit, m.split_o, m.split_ml, m.ao);
    lin(E, m, m.wo, m.ao, m.mix, 1);
    add_out(q, m.u1, m.u0, m.mix, static_cast<size_t>(D));
    // shortcut MoE on the pre-attention row: top-k of the resident hot experts
    rms_rows(q, m.u0, m.sc_norm, m.xsc, 1, D, kEps);
    lin(E, m, m.gate, m.xsc, m.glog, 1);
    mtp_router(q, m.glog, m.router_bias, m.res_mask, m.idx, m.wts, 1, m.topk, 3.16f);
    lin(E, m, m.down, m.xsc, m.zin, 1);
    if (m.exp_rot) fwht128(q, m.zin, 768 / 128);
    if (m.any_rot) {  // (all experts loaded) the experts with FWHT flags read rotated rows, the MXFP4 ones the raw rows
        q.memcpy(m.zinr, m.zin, 768 * 4);
        fwht128(q, m.zinr, 768 / 128);
    }
    mtp_items(q, m.idx, m.dir, m.items, m.zin, m.hexp, m.eo, m.topk, m.any_rot ? m.zinr : nullptr);
    gemv_multi(q, m.items, m.topk, 4096, 768);
    relu2(q, m.hexp, static_cast<size_t>(m.topk) * 4096);
    if (m.exp_rot) fwht128(q, m.hexp, static_cast<size_t>(m.topk) * (4096 / 128));
    if (m.any_rot) {
        q.memcpy(m.hexp + static_cast<size_t>(m.topk) * 4096, m.hexp, static_cast<size_t>(m.topk) * 4096 * 4);
        fwht128(q, m.hexp + static_cast<size_t>(m.topk) * 4096, static_cast<size_t>(m.topk) * (4096 / 128));
    }
    gemv_multi(q, m.items + m.topk, m.topk, 768, 4096);
    mtp_combine_rms(q, m.eo, m.wts, m.zn, 1, m.topk, kEps);
    lin(E, m, m.up, m.zn, m.routed, 1);
    // shared expert on the post-attention row
    rms_rows(q, m.u1, m.ffn_norm, m.xff, 1, D, kEps);
    lin(E, m, m.sh_w1, m.xff, m.shh, 1);
    lin(E, m, m.sh_w2, m.shh, m.sho, 1, true);
    mtp_res3_rms(q, m.u1, m.sho, m.routed, m.norm_out, h_out, 1, D, kEps);
    // the draft head: exact rows of the trunk's lm_head
    const Tensor& lm = E.T("output.weight");
    const MtpLin head{m.head, C_S8R, m.head_rows, D, lm.fwht};
    lin(E, m, head, h_out, m.head_logits, 1);
    mtp_head_top1(q, m.head_logits, m.map_d, m.head_rows, m.head_part, MtpState::kHeadG, m.res_d + d, m.tok_d + d + 1);
}

void flush_ctx(Engine& E, MtpState& m) {
    if (E.lg[Engine::kLoanDraftStep].cache) {  // (the head is lent: mtp_drafter_vram copies every context row when it takes it back)
        m.pend_rows.clear();
        E.q.memcpy(m.map_d + m.head_base, m.map_h.data() + m.head_base, MtpState::kCtx * sizeof(int32_t));
        return;
    }
    if (m.pend_rows.empty()) return;
    std::sort(m.pend_rows.begin(), m.pend_rows.end());
    m.pend_rows.erase(std::unique(m.pend_rows.begin(), m.pend_rows.end()), m.pend_rows.end());
    const Tensor& lm = E.T("output.weight");
    const int K = E.D, n = static_cast<int>(m.pend_rows.size());
    static const bool host_rows = std::getenv("NCVK_MTP_CTX_HOST") != nullptr;
    if (lm.code == C_S8R && K % 64 == 0 && m.ctx_ents && n <= 2 * MtpState::kCtx && !host_rows) {
        // the rows from the trunk's lm_head on the card (S8R already: the same bytes the host repack gives), one copy launch.  The host
        // path read them from the mapped pack: page faults, ~0.5 ms a row (RX 9070 XT box, 2026-12-22)
        const size_t sb = static_cast<size_t>(K / 64) * 2;
        uint8_t* sc_base = m.head + static_cast<size_t>(m.head_rows) * K;
        const uint8_t* lsc = lm.dev + static_cast<size_t>(lm.rows) * K;
        for (int i = 0; i < n; ++i) {
            const size_t r = static_cast<size_t>(m.pend_rows[static_cast<size_t>(i)]);
            const int32_t t = m.map_h[r];
            const size_t tok = static_cast<size_t>(t < 0 ? 0 : t);
            m.ctx_ents[2 * i] = CopyEnt{addr(lm.dev + tok * K), addr(m.head + r * K), static_cast<uint32_t>(K), 0};
            m.ctx_ents[2 * i + 1] = CopyEnt{addr(lsc + tok * sb), addr(sc_base + r * sb), static_cast<uint32_t>(sb), 0};
        }
        copy_slabs(E.q, m.ctx_ents, 2 * n, static_cast<uint32_t>(K));
        E.q.memcpy(m.map_d + m.head_base, m.map_h.data() + m.head_base, MtpState::kCtx * sizeof(int32_t));
        m.pend_rows.clear();
        return;
    }
    const size_t src_row = static_cast<size_t>(K / 256) * 262;
    std::vector<uint8_t> s8k(static_cast<size_t>(n) * src_row), s8r(mat_bytes(C_S8R, static_cast<size_t>(n), static_cast<size_t>(K)));
    for (int i = 0; i < n; ++i) {
        const int32_t tok = m.map_h[static_cast<size_t>(m.pend_rows[static_cast<size_t>(i)])];
        std::memcpy(s8k.data() + static_cast<size_t>(i) * src_row, lm.host + static_cast<size_t>(tok < 0 ? 0 : tok) * src_row, src_row);
    }
    repack_s8k(s8k.data(), n, K, s8r.data());
    const size_t sb = static_cast<size_t>(K / 64) * 2;
    uint8_t* sc_base = m.head + static_cast<size_t>(m.head_rows) * K;
    for (int i = 0; i < n;) {  // runs of consecutive rows: one copy for the weights, one for the scales
        int j = i + 1;
        while (j < n && m.pend_rows[static_cast<size_t>(j)] == m.pend_rows[static_cast<size_t>(j - 1)] + 1) ++j;
        const size_t r0 = static_cast<size_t>(m.pend_rows[static_cast<size_t>(i)]);
        E.q.memcpy(m.head + r0 * K, s8r.data() + static_cast<size_t>(i) * K, static_cast<size_t>(j - i) * K);
        E.q.memcpy(sc_base + r0 * sb, s8r.data() + static_cast<size_t>(n) * K + static_cast<size_t>(i) * sb, static_cast<size_t>(j - i) * sb);
        i = j;
    }
    E.q.memcpy(m.map_d + m.head_base, m.map_h.data() + m.head_base, MtpState::kCtx * sizeof(int32_t));
    m.pend_rows.clear();
}

void put_ctx(Engine& E, MtpState& m, int slot, int32_t tok) {
    const int row = m.head_base + slot;
    int32_t& old = m.ctx_ids[static_cast<size_t>(slot)];
    if (old >= 0) m.in_sub[static_cast<size_t>(old)] = 0;
    old = tok;
    m.in_sub[static_cast<size_t>(tok)] = 2;
    m.map_h[static_cast<size_t>(row)] = tok;
    if (!E.lg[Engine::kLoanDraftStep].cache) m.pend_rows.push_back(row);
}

void begin_request(Engine& E, MtpState& m, const int32_t* prompt, int n) {
    for (int i = 0; i < MtpState::kCtx; ++i) {
        int32_t& t = m.ctx_ids[static_cast<size_t>(i)];
        if (t >= 0) m.in_sub[static_cast<size_t>(t)] = 0;
        t = -1;
        m.map_h[static_cast<size_t>(m.head_base + i)] = -1;
    }
    m.ctx_prompt_used = 0;
    m.ctx_reply_cursor = 0;
    m.pend_rows.clear();
    for (int i = n - 1; i >= 0 && m.ctx_prompt_used < MtpState::kCtxPrompt; --i) {
        const int32_t tok = prompt[i];
        if (tok < 0 || tok >= E.V || m.in_sub[static_cast<size_t>(tok)] != 0) continue;
        put_ctx(E, m, m.ctx_prompt_used++, tok);
    }
    E.q.memcpy(m.map_d + m.head_base, m.map_h.data() + m.head_base, MtpState::kCtx * sizeof(int32_t));
    flush_ctx(E, m);
}

// a prompt chunk's catch-up (ncsy mtp_prefill_tail): cells for the positions in [Pn - 1 - W, Pn - 1) this chunk ends, h_prev
void prefill_tail(Engine& E, MtpState& m, int chunk_off, int chunk_T) {
    const int Pn = m.pr_n;
    const int first_cell = std::max(0, (Pn - 1) - m.W);
    const int c_beg = m.have_prev ? (chunk_off - 1) : chunk_off;
    const int c_end = chunk_off + chunk_T - 1;
    const int run_beg = std::max(c_beg, first_cell);
    const int run_end = std::min(c_end, Pn - 1);
    const bool keep_prev = chunk_off + chunk_T - 1 >= first_cell - 1 || chunk_off + chunk_T == Pn;
    if (run_beg < run_end || keep_prev) {
        wide_read_rms(E.q, E.cur, readout(E, 0), readout(E, 1), readout(E, 2), reinterpret_cast<const float*>(E.T("norm.weight").dev), m.hid_all, chunk_T, E.D, kEps);
    }
    if (run_beg < run_end) {
        if (m.mpos < run_beg) { m.mpos = run_beg; m.mpos_lo = std::max(m.mpos_lo, run_beg); }
        if (m.have_prev && run_beg == chunk_off - 1) {
            const int32_t t0 = m.pr_ids[chunk_off];
            mtp_forward_batch(E, &t0, m.h_prev, 1, true);
            if (run_end > chunk_off) mtp_forward_batch(E, m.pr_ids + chunk_off + 1, m.hid_all, run_end - chunk_off, true);
        } else {
            mtp_forward_batch(E, m.pr_ids + run_beg + 1, m.hid_all + static_cast<size_t>(run_beg - chunk_off) * E.D, run_end - run_beg, true);
        }
    } else if (c_end > m.mpos) {
        m.mpos = c_end;
        m.mpos_lo = std::max(m.mpos_lo, c_end);
    }
    if (keep_prev) {
        E.q.memcpy(m.h_prev, m.hid_all + static_cast<size_t>(chunk_T - 1) * E.D, static_cast<size_t>(E.D) * 4);
        m.have_prev = true;
    }
}

}  // namespace

bool mtp_load(Engine& E, const std::string& path) {
    const double t0 = now_s();
    const size_t tracked0 = E.tracked_bytes;
    ncx::Pack pk;
    std::string err;
    if (!pk.open(path, err) || !pk.read_sec1(err)) { std::fprintf(stderr, "[ncvk] dmtp5 %s: %s; drafting off\n", path.c_str(), err.c_str()); return false; }
    const Tensor& lm = E.T("output.weight");
    if (!lm.repack || lm.cols != E.D) {
        std::fprintf(stderr, "[ncvk] dmtp5: the draft head needs the trunk's output.weight as S8_K (repacked to S8R); drafting off\n");
        return false;
    }
    auto* mp = new MtpState;
    MtpState& m = *mp;
    auto envi = [](const char* n, int d) { const char* e = std::getenv(n); return e ? std::atoi(e) : d; };
    {
        // all 512 experts of the shard (top-10, as the trained block) on a card of 22 GiB or more, as ncx (default_mtp_hot_experts); else the 64
        // hottest MXFP4 ones with a top-6 router over them.  NCVK_MTP_HOT sets the number (512: all)
        gpu::DeviceProp dp{};
        const size_t vram = gpu::get_device_properties(&dp, 0) == gpu::kSuccess ? dp.totalGlobalMem : 0;
        m.hot = envi("NCVK_MTP_HOT", vram >= (static_cast<size_t>(22) << 30) ? 512 : m.hot);
        m.hot = std::max(10, std::min(512, m.hot));
        if (m.hot >= 512) m.topk = 10;
    }
    m.topk = std::max(1, std::min(10, envi("NCVK_MTP_TOPK", m.topk)));
    m.exp_rot = envi("NCVK_MTP_EXP_ROT", 0) != 0;
    m.policy = envi("NCVK_MTP_POLICY", m.policy);
    m.gate_on = envi("NCVK_MTP_GATE", m.policy == 1 ? 1 : 0);
    // lossy windows (Opts::lossy) cost less a row, so the gate may close from 1.25 plain steps for a 2-row window: RX 9070 XT lossy windows
    // (T2 1.34 plain steps) drafted at 1.4 and lost to plain decode (server, greedy chat 61.6 against plain 63.5 tok/s, 2026-12-22); the
    // RX 7900 XTX (1.17) stays open as before
    if (E.o.lossy) m.gate_ratio = 1.25;
    if (const char* e = std::getenv("NCVK_MTP_GATE_RATIO")) m.gate_ratio = std::atof(e);
    {
        gpu::DeviceProp dp{};
        mtp_card_table(m, gpu::get_device_properties(&dp, 0) == gpu::kSuccess ? dp.name : "", E.o.lossy);
        const int gs = envi("NCVK_MTP_GATE_START", -1);
        const bool closed = gs >= 0 ? gs != 0 : m.cw0[2] / m.cw0[1] > m.gate_ratio;
        m.gain = m.gain_start = closed ? -1.0 : 0.0;
    }
    if (const char* e = std::getenv("NCVK_MTP_REOPEN")) m.reopen = std::atof(e);
    m.robust = envi("NCVK_MTP_ROBUST", 1) != 0;
    m.adapt = envi("NCVK_MTP_ADAPT", 1);
    m.times = envi("NCVK_MTP_TIMES", 0) != 0;
    m.max_depth = std::max(1, std::min(MtpState::kMaxDepth, envi("NCVK_MTP_DEPTH", m.max_depth)));
    if (const char* e = std::getenv("NCVK_MTP_DCUT")) m.dcut = static_cast<float>(std::atof(e));
    if (E.o.mtp_depth > 0) m.max_depth = std::max(1, std::min(MtpState::kMaxDepth, E.o.mtp_depth));
    if (E.o.dcut >= 0.f) m.dcut = E.o.dcut;
    m.head_base = std::max(1024, std::min(32768, envi("NCVK_MTP_HEAD_ROWS", m.head_base))) & ~31;
    {
        const int w = std::max(1024, std::min(32768, envi("NCVK_MTP_WINDOW", m.W)));
        m.W = 1024;
        while ((m.W << 1) <= w) m.W <<= 1;
    }
    const int D = E.D;
    try {
        m.norm_e = upload_f32(E, pk, "mtp_norm_e.weight");
        m.norm_h = upload_f32(E, pk, "mtp_norm_h.weight");
        m.norm_out = upload_f32(E, pk, "mtp_norm.weight");
        // mtp_linear [D, 2D] S8_K: the first D columns read the embedding (W_e), the last D the hidden row (W_h)
        {
            const ncx::Tensor* t = pk.find("mtp_linear.weight");
            if (!t || t->code != ncx::C_S8_K || t->rows() != D || t->cols() != 2 * D) throw std::runtime_error("mtp_linear.weight is not S8_K [D, 2D]");
            const size_t half = static_cast<size_t>(D / 256) * 262;
            std::vector<uint8_t> se(static_cast<size_t>(D) * half), sh(static_cast<size_t>(D) * half);
            const uint8_t* src = pk.ptr(*t);
            for (int n = 0; n < D; ++n) {
                std::memcpy(se.data() + n * half, src + static_cast<size_t>(n) * 2 * half, half);
                std::memcpy(sh.data() + n * half, src + static_cast<size_t>(n) * 2 * half + half, half);
            }
            const size_t nb = mat_bytes(C_S8R, static_cast<size_t>(D), static_cast<size_t>(D));
            std::vector<uint8_t> r(nb);
            for (int k = 0; k < 2; ++k) {
                repack_s8k(k == 0 ? se.data() : sh.data(), D, D, r.data());
                MtpLin& l = k == 0 ? m.lin_e : m.lin_h;
                l = MtpLin{E.dalloc_loan(nb, r.data(), Engine::kLoanDraftWin), C_S8R, D, D, t->fwht};
            }
        }
        const std::string p = "mtp_layers.0.";
        m.attn_norm = upload_f32(E, pk, p + "attention_norm.weight");
        m.wq = upload_lin(E, pk, p + "attention.wq.weight", Engine::kLoanDraftStep);
        m.wk = upload_lin(E, pk, p + "attention.wk.weight");
        m.wv = upload_lin(E, pk, p + "attention.wv.weight");
        m.wo = upload_lin(E, pk, p + "attention.wo.weight", Engine::kLoanDraftStep);
        m.ffn_norm = upload_f32(E, pk, p + "ffn_norm.weight");
        m.sc_norm = upload_f32(E, pk, p + "shortcut_moe_pre_norm.weight");
        m.gate = upload_lin(E, pk, p + "gate.weight", Engine::kLoanDraftStep);
        m.router_bias = upload_f32(E, pk, p + "router_biases");
        m.down = upload_lin(E, pk, p + "routed_expert_down_proj.weight", Engine::kLoanDraftStep);
        m.up = upload_lin(E, pk, p + "routed_expert_up_proj.weight", Engine::kLoanDraftStep);
        m.sh_w1 = upload_lin(E, pk, p + "shared_experts.w1.weight", Engine::kLoanDraftStep);
        m.sh_w2 = upload_lin(E, pk, p + "shared_experts.w2.weight", Engine::kLoanDraftStep);
        if (m.wq.rows != 4096 || m.wk.rows != 256 || m.wv.rows != 256 || m.wo.cols != 4096 || m.gate.rows != 512 || m.down.rows != 768 || m.up.cols != 768 ||
            m.sh_w1.rows != 4096 || m.sh_w2.cols != 4096)
            throw std::runtime_error("unexpected MTP block shapes");
        // the hot experts: MXFP4 w1 and w2 (no FWHT in the drafter, as upstream), the most used first (pack p_hit, as ncx)
        if (pk.experts.size() != 512) throw std::runtime_error("expected 512 experts in the shard");
        std::vector<int> order(512);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pk.experts[static_cast<size_t>(a)].p_hit > pk.experts[static_cast<size_t>(b)].p_hit; });
        std::vector<int> keep;
        const bool all = m.hot >= 512;
        for (int e : order) {
            const ncx::Expert& x = pk.experts[static_cast<size_t>(e)];
            if (all || (static_cast<int>(keep.size()) < m.hot && x.c1 == ncx::C_MXFP4 && x.c2 == ncx::C_MXFP4 && (!g_multi_lc || x.w2off % 8 == 0)))
                keep.push_back(e);
        }
        if (keep.size() < static_cast<size_t>(m.topk)) throw std::runtime_error("fewer MXFP4 experts than top-k");
        // each expert's w2 at an offset of a multiple of 8 bytes in the arena (the lane-contiguous GEMV reads it so)
        size_t tot = 0;
        std::vector<size_t> offs(keep.size()), w2o(keep.size());
        for (size_t k = 0; k < keep.size(); ++k) {
            const ncx::Expert& x = pk.experts[static_cast<size_t>(keep[k])];
            offs[k] = tot;
            w2o[k] = (static_cast<size_t>(x.w2off) + 7u) & ~size_t(7);
            tot += (w2o[k] + (x.bytes - x.w2off) + 255u) & ~size_t(255);
        }
        std::vector<ExpDev> dir(512, ExpDev{});
        std::vector<uint8_t> mask(512, 0), hb(tot, 0), one;
        for (size_t k = 0; k < keep.size(); ++k) {
            const ncx::Expert& x = pk.experts[static_cast<size_t>(keep[k])];
            one.resize(x.bytes);
            if (!pk.pread_all(one.data(), x.off, x.bytes)) throw std::runtime_error("hot expert read failed");
            std::memcpy(hb.data() + offs[k], one.data(), x.w2off);
            std::memcpy(hb.data() + offs[k] + w2o[k], one.data() + x.w2off, x.bytes - x.w2off);
        }
        m.exp_arena = E.dalloc_loan(tot, hb.data(), Engine::kLoanDraftStep);
        for (size_t k = 0; k < keep.size(); ++k) {
            const ncx::Expert& x = pk.experts[static_cast<size_t>(keep[k])];
            ExpDev& d = dir[static_cast<size_t>(keep[k])];
            d.ptr = addr(m.exp_arena + offs[k]);
            d.w2_off = static_cast<uint32_t>(w2o[k]);
            d.w1_code = x.c1;
            d.w2_code = x.c2;
            // FWHT flags as the trunk's experts (ncvk_engine.cpp): none on an MXFP4 matrix (as ncx's drafter)
            d.rot1 = ((x.flags & 1) && x.c1 != ncx::C_MXFP4) ? 1 : 0;
            d.rot2 = ((x.flags & 2) && x.c2 != ncx::C_MXFP4) ? 1 : 0;
            if (d.rot1 || d.rot2) m.any_rot = true;
            d.vram = 1;
            d.bytes = static_cast<uint32_t>(w2o[k] + (x.bytes - x.w2off));
            mask[static_cast<size_t>(keep[k])] = 1;
        }
        if (m.exp_rot) m.any_rot = false;
        m.n_hot = static_cast<int>(keep.size());
        m.dir = E.dalloc<ExpDev>(512);
        m.res_mask = E.dalloc<uint8_t>(512);
        E.q.memcpy(m.dir, dir.data(), 512 * sizeof(ExpDev));
        E.q.memcpy(m.res_mask, mask.data(), 512);
        E.q.wait();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[ncvk] dmtp5 %s: %s; drafting off\n", path.c_str(), ex.what());
        delete mp;
        return false;
    }
    pk.release_sec1();
    pk.close();

    // the INT8 window
    m.kc = E.dalloc<int8_t>(static_cast<size_t>(m.W) * 256);
    m.vc = E.dalloc<int8_t>(static_cast<size_t>(m.W) * 256);
    m.ks = E.dalloc<float>(static_cast<size_t>(m.W));
    m.vs = E.dalloc<float>(static_cast<size_t>(m.W));
    m.split_o = E.dalloc<float>(static_cast<size_t>(32) * 16 * 256);
    m.split_ml = E.dalloc<float>(static_cast<size_t>(32) * 16 * 2);

    // the draft head: the pack's draft subset (Section 2 draft32k_ids_i32; ids below 5096 first, as upstream) and kCtx context rows
    {
        std::vector<int32_t> ids32k;
        ncx::Json jm;
        std::string e2;
        if (!E.manifest_text.empty() && ncx::json_parse(E.manifest_text.data(), E.manifest_text.size(), jm, e2)) {
            const ncx::Json* lay = jm.get("section2_layout");
            const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
            const ncx::Json* jo = ji ? ji->get("offset") : nullptr;
            if (jo && E.sec[2][1] >= static_cast<uint64_t>(jo->i64()) + 32768 * 4) {
                ids32k.resize(32768);
                std::memcpy(ids32k.data(), E.mf.p + E.sec[2][0] + jo->i64(), 32768 * 4);
            }
        }
        if (ids32k.empty()) { std::fprintf(stderr, "[ncvk] dmtp5: the trunk pack has no draft32k_ids_i32 (Section 2); drafting off\n"); delete mp; return false; }
        m.in_sub.assign(static_cast<size_t>(E.V), 0);
        m.ctx_ids.assign(MtpState::kCtx, -1);
        std::vector<int32_t> base;
        for (int pass = 0; pass < 2; ++pass)
            for (int32_t id : ids32k)
                if (id >= 0 && id < E.V && (pass == 1 || id < 5096) && !m.in_sub[static_cast<size_t>(id)] && static_cast<int>(base.size()) < m.head_base) {
                    m.in_sub[static_cast<size_t>(id)] = 1;
                    base.push_back(id);
                }
        m.head_base = static_cast<int>(base.size() + 31) & ~31;
        m.head_rows = m.head_base + MtpState::kCtx;
        m.map_h.assign(static_cast<size_t>(m.head_rows), -1);
        std::copy(base.begin(), base.end(), m.map_h.begin());
        const size_t src_row = static_cast<size_t>(D / 256) * 262;
        std::vector<uint8_t> s8k(base.size() * src_row), s8r(mat_bytes(C_S8R, base.size(), static_cast<size_t>(D)));
        for (size_t i = 0; i < base.size(); ++i) std::memcpy(s8k.data() + i * src_row, lm.host + static_cast<size_t>(base[i]) * src_row, src_row);
        repack_s8k(s8k.data(), static_cast<int>(base.size()), D, s8r.data());
        {
            std::vector<uint8_t> img(mat_bytes(C_S8R, static_cast<size_t>(m.head_rows), static_cast<size_t>(D)), 0);
            std::memcpy(img.data(), s8r.data(), base.size() * D);
            std::memcpy(img.data() + static_cast<size_t>(m.head_rows) * D, s8r.data() + base.size() * D, base.size() * (D / 64) * 2);
            m.head = E.dalloc_loan(img.size(), img.data(), Engine::kLoanDraftStep);
        }
        m.map_d = E.dalloc<int32_t>(static_cast<size_t>(m.head_rows));
        m.ctx_ents = E.halloc<CopyEnt>(4 * MtpState::kCtx);
        if (std::getenv("NCVK_MTP_TIMES") && lm.code == C_S8R && !base.empty()) {  // (a test) the card's lm_head rows are the host repack's bytes
            const size_t b0 = static_cast<size_t>(base[0]), sbb = static_cast<size_t>(D / 64) * 2;
            std::vector<uint8_t> w(static_cast<size_t>(D)), sc(sbb);
            E.q.memcpy(w.data(), lm.dev + b0 * D, w.size());
            E.q.memcpy(sc.data(), lm.dev + static_cast<size_t>(lm.rows) * D + b0 * sbb, sc.size());
            E.q.wait();
            const bool same = std::memcmp(w.data(), s8r.data(), w.size()) == 0 && std::memcmp(sc.data(), s8r.data() + base.size() * D, sc.size()) == 0;
            std::fprintf(stderr, "[ncvk] dmtp5: lm_head row %zu on the card %s the host repack\n", b0, same ? "equals" : "DIFFERS FROM");
        }
        E.q.memcpy(m.map_d, m.map_h.data(), m.map_h.size() * 4);
        m.head_logits = E.dalloc<float>(static_cast<size_t>(m.head_rows));
        m.head_part = E.dalloc<float>(MtpState::kHeadG * 4);
    }

    // scratch
    const size_t T = static_cast<size_t>(m.scratch_rows);
    m.emb = E.dalloc<float>(T * D); m.pe = E.dalloc<float>(T * D); m.ph = E.dalloc<float>(T * D);
    m.u0e = E.dalloc<float>(T * D); m.u0 = E.dalloc<float>(T * D); m.xat = E.dalloc<float>(T * D);
    m.kb = E.dalloc<float>(T * 256); m.vb = E.dalloc<float>(T * 256);
    m.rot = E.dalloc<float>(T * 4096);
    m.qb = E.dalloc<float>(4096); m.ao = E.dalloc<float>(4096); m.mix = E.dalloc<float>(D); m.u1 = E.dalloc<float>(D);
    m.xsc = E.dalloc<float>(D); m.xff = E.dalloc<float>(D); m.glog = E.dalloc<float>(512); m.zin = E.dalloc<float>(768);
    m.eo = E.dalloc<float>(10 * 768); m.zn = E.dalloc<float>(768); m.routed = E.dalloc<float>(D);
    m.shh = E.dalloc<float>(4096); m.sho = E.dalloc<float>(D); m.wts = E.dalloc<float>(10); m.hexp = E.dalloc<float>(20 * 4096);
    m.zinr = E.dalloc<float>(768);
    m.idx = E.dalloc<int32_t>(10); m.items = E.dalloc<MultiItem>(20);
    m.h_prev = E.dalloc<float>(D);
    m.outs = E.dalloc<float>(static_cast<size_t>(MtpState::kMaxDepth) * D);
    m.hid_all = E.dalloc<float>(static_cast<size_t>(E.CH) * D);
    m.pend_h = E.dalloc<float>(static_cast<size_t>(m.scratch_rows) * D);
    m.pend_tok.reserve(static_cast<size_t>(m.scratch_rows));
    m.res_d = E.dalloc<MtpRes>(MtpState::kMaxDepth);
    m.res_h = E.halloc<MtpRes>(MtpState::kMaxDepth);
    m.tok_d = E.dalloc<int32_t>(MtpState::kMaxDepth + 1);
    m.btok_d = E.dalloc<int32_t>(T);
    if (!m.res_h) { std::fprintf(stderr, "[ncvk] dmtp5: pinned allocation failed; drafting off\n"); delete mp; return false; }
    E.q.wait();
    m.loaded = true;
    E.mtp = mp;
    std::fprintf(stderr, "[ncvk] DMTP-5 drafter loaded: %d %s experts (top-%d), head %d + %d exact rows, INT8 window W=%d, depth %d, dcut %.2f, "
                         "%.1f MiB of VRAM, in %.1fs\n",
                 m.n_hot, m.hot >= 512 ? "(all)" : "hot MXFP4", m.topk, m.head_base, MtpState::kCtx, m.W, m.max_depth, m.dcut, (E.tracked_bytes - tracked0) / 1048576.0, now_s() - t0);
    if (m.gate_on)
        std::fprintf(stderr, "[ncvk] DMTP-5 gain gate: window times start from the %s table (T2 = %.2f plain steps), the gate starts %s\n", m.card,
                     m.cw0[2] / m.cw0[1], m.gain < 0 ? "closed" : "open");
    return true;
}

static void forward_cells(Engine& E, MtpState& m, const int32_t* tok, const float* hidden, int N, bool commit);

// the cells of plain steps wait (token on the host, hidden row on the card) and go in as one batch before the next use of the window
static void flush_cells(Engine& E, MtpState& m) {
    if (m.pend_tok.empty()) return;
    const int n = static_cast<int>(m.pend_tok.size());
    forward_cells(E, m, m.pend_tok.data(), m.pend_h, n, true);
    m.pend_tok.clear();
}

void mtp_defer_cell(Engine& E, int32_t tok, const float* hidden) {
    MtpState& m = *E.mtp;
    if (static_cast<int>(m.pend_tok.size()) >= m.scratch_rows) flush_cells(E, m);
    E.q.memcpy(m.pend_h + m.pend_tok.size() * static_cast<size_t>(E.D), hidden, static_cast<size_t>(E.D) * 4);
    m.pend_tok.push_back(tok);
}

void mtp_forward_batch(Engine& E, const int32_t* tok, const float* hidden, int N, bool commit) {
    MtpState& m = *E.mtp;
    flush_cells(E, m);
    forward_cells(E, m, tok, hidden, N, commit);
}

static void forward_cells(Engine& E, MtpState& m, const int32_t* tok, const float* hidden, int N, bool commit) {
    const int D = E.D;
    const Tensor& te = E.T("tok_embeddings.weight");
    for (int done = 0; done < N;) {
        const int c = std::min(m.scratch_rows, N - done);
        E.q.memcpy(m.btok_d, tok + done, static_cast<size_t>(c) * 4);
        embed_rows(E.q, te.code, te.dev, m.btok_d, m.emb, c, D);
        if (te.fwht) fwht128(E.q, m.emb, static_cast<size_t>(c) * (D / 128));
        rms_rows(E.q, m.emb, m.norm_e, m.pe, c, D, kEps);
        lin(E, m, m.lin_e, m.pe, m.u0e, c);
        rms_rows(E.q, hidden + static_cast<size_t>(done) * D, m.norm_h, m.ph, c, D, kEps);
        lin(E, m, m.lin_h, m.ph, m.u0, c);
        add_inplace(E.q, m.u0, m.u0e, static_cast<size_t>(c) * D);
        rms_rows(E.q, m.u0, m.attn_norm, m.xat, c, D, kEps);
        lin(E, m, m.wk, m.xat, m.kb, c);
        lin(E, m, m.wv, m.xat, m.vb, c);
        mtp_ring_append(E.q, m.kb, m.vb, m.kc, m.vc, m.ks, m.vs, m.mpos, c, m.W);
        if (commit) {
            m.mpos += c;
            m.mpos_lo = std::max(m.mpos_lo, m.mpos - m.W);
        }
        done += c;
    }
}

void mtp_prompt_begin(Engine& E, const int32_t* ids, int n, int reused, bool have_prev) {
    MtpState& m = *E.mtp;
    if (!have_prev) m.reset_ring(reused);
    m.pend_tok.clear();
    m.have_prev = have_prev;
    m.pr_ids = ids;
    m.pr_n = n;
    E.chunk_cb = [&E](int pos0, int c) { prefill_tail(E, *E.mtp, pos0, c); };
}

void mtp_prompt_abort(Engine& E) {
    E.chunk_cb = nullptr;
    E.mtp->pr_ids = nullptr;
}

void mtp_prompt_end(Engine& E, const int32_t* ids, int n) {
    mtp_prompt_abort(E);
    begin_request(E, *E.mtp, ids, n);
}

void mtp_flush(Engine& E) { flush_cells(E, *E.mtp); }

void mtp_drafter_vram(Engine& E, bool on) {
    MtpState& m = *E.mtp;
    if (!on) {
        E.loan_give(Engine::kLoanDraftStep);
        return;
    }
    if (!E.lg[Engine::kLoanDraftStep].cache) return;
    E.loan_take(Engine::kLoanDraftStep);
    // the head's context rows: all of them again from the trunk's lm_head (the lent head lost them)
    m.pend_rows.clear();
    for (int i = 0; i < MtpState::kCtx; ++i)
        if (m.map_h[static_cast<size_t>(m.head_base + i)] >= 0) m.pend_rows.push_back(m.head_base + i);
    flush_ctx(E, m);
    E.q.wait();
}

void mtp_forward_prompt(Engine& E, const int32_t* ids, int n) {
    mtp_prompt_begin(E, ids, n, 0, false);
    try {
        E.forward(ids, n, nullptr, 1);
    } catch (...) {
        mtp_prompt_abort(E);
        throw;
    }
    mtp_prompt_end(E, ids, n);
}

void mtp_note_tokens(Engine& E, const int32_t* toks, int n) {
    MtpState& m = *E.mtp;
    for (int i = 0; i < n; ++i) {
        const int32_t tok = toks[i];
        if (tok < 0 || tok >= E.V || m.in_sub[static_cast<size_t>(tok)] != 0) continue;
        put_ctx(E, m, MtpState::kCtxPrompt + (m.ctx_reply_cursor++ & (MtpState::kCtx - MtpState::kCtxPrompt - 1)), tok);
    }
}

void mtp_draft(Engine& E, int32_t y_cur, int depth) {
    MtpState& m = *E.mtp;
    if (E.lg[Engine::kLoanDraftStep].cache) mtp_drafter_vram(E, true);
    depth = std::max(1, std::min(depth, MtpState::kMaxDepth));
    const double t0 = now_s();
    m.n_flush += m.pend_tok.size();
    flush_cells(E, m);
    if (m.times) { E.q.wait(); m.t_flush += now_s() - t0; }
    const double t1 = now_s();
    flush_ctx(E, m);
    if (m.times) { E.q.wait(); m.t_ctx += now_s() - t1; }
    E.q.memcpy(m.tok_d, &y_cur, 4);
    const int p0 = m.mpos;
    for (int d = 0; d < depth; ++d) {
        const int cell = p0 + d;
        m.mpos_lo = std::max(m.mpos_lo, cell + 1 - m.W);
        mtp_step(E, m, d, d == 0 ? m.h_prev : m.outs + static_cast<size_t>(d - 1) * E.D, m.outs + static_cast<size_t>(d) * E.D, cell);
        if (d + 1 < depth) gpu::event_record(E.ev_flush[d % Engine::kFlushEv], E.q.s);  // the card starts while the next step is recorded
    }
    E.q.memcpy(m.res_h, m.res_d, static_cast<size_t>(depth) * sizeof(MtpRes));
    E.q.wait();
    m.steps += static_cast<uint64_t>(depth);
    m.t_step += now_s() - t0;
}

// the start of the tables: RX 9070 XT, 2026-12-22, spec nc-prompts8 --gen 200, depth 3, dcut 0.35 (accepted share per tenth of probability);
// window ms by rows with the grouped window experts, T = 1 the plain step: spec runs (nc-prompts8, look4) for T = 1, 2, 4, 8, bench-window
// for the others
static const double kCal0[10] = {0.04, 0.09, 0.17, 0.27, 0.26, 0.33, 0.36, 0.46, 0.57, 0.75};
static constexpr double kCalW = 20.0;  // the start counts as 20 drafts in each tenth

// the start of the window times by card (ms; T = 1 the plain step), scaled by the measured plain step until a window size is measured
namespace {
struct CardTable { const char* match[3]; const char* name; double cw[9]; };
const CardTable kCards[] = {
    // RX 9070 XT (RADV GFX1201), 2026-12-29, the missed experts over the copy queue: bench-window look4 (T = 2, 3, 4, 6, 8), the others between
    {{"GFX1201", "9070", nullptr}, "RX 9070 XT", {0, 13.0, 16.9, 17.6, 20.2, 23.4, 26.5, 31.2, 35.9}},
    // RX 7900 XTX (RADV NAVI31), 2026-12-22: bench-window nc-prompts8 p0 (T = 2, 4, 8: 12.2 / 16.5 / 30.0), plain step 9.9
    {{"NAVI31", "7900", nullptr}, "RX 7900 XTX", {0, 9.9, 12.2, 14.4, 16.5, 20.0, 23.5, 26.8, 30.0}},
};
// the same with LOSSY windows (Opts::lossy: the trunk products in int8, cheaper), bench-window look4, 20 windows a size, 2026-12-22
const CardTable kCardsLossy[] = {
    {{"GFX1201", "9070", nullptr}, "RX 9070 XT", {0, 14.9, 20.2, 25.9, 30.7, 35.2, 40.5, 46.6, 51.4}},
    {{"NAVI31", "7900", nullptr}, "RX 7900 XTX", {0, 9.9, 11.6, 12.8, 14.0, 15.3, 16.6, 17.9, 19.1}},
    {{"NAVI21", "6900", nullptr}, "RX 6900 XT", {0, 16.7, 22.3, 25.9, 32.9, 36.6, 40.5, 44.6, 48.4}},
};
}  // namespace

void mtp_card_table(MtpState& m, const char* dev_name, bool lossy) {
    const CardTable* t = &kCards[0];
    m.card = "default";
    for (const CardTable& c : kCards)
        for (const char* k : c.match)
            if (k && dev_name && std::strstr(dev_name, k)) { t = &c; m.card = c.name; }
    if (lossy) {
        t = &kCardsLossy[0];
        m.card = "default (lossy)";
        for (const CardTable& c : kCardsLossy)
            for (const char* k : c.match)
                if (k && dev_name && std::strstr(dev_name, k)) { t = &c; m.card = c.name; }
    }
    std::memcpy(m.cw0, t->cw, sizeof m.cw0);
}

bool MtpState::gate_closed() const { return gate_on && gain < 0.0 && win_ratio() > gate_ratio; }

void MtpState::new_request() {
    if (reopen <= 0.0 || !gate_closed() || closed_run < 64) return;
    gain = reopen;
    explore = 0;
    for (int T = 2; T <= 8; ++T) cw[T] = 0.0;  // the window times too: the table's, scaled by the measured plain step
    closed_run = 0;
}

int MtpState::choose_k(const float* prob, int n) const {
    // the measured times scale the ones not measured yet (another card, another context)
    double scale = 1.0;
    if (cw[1] > 0) scale = cw[1] / cw0[1];
    auto t_of = [&](int T) { return cw[T] > 0 ? cw[T] : cw0[T] * scale; };
    int best = 0;
    double best_v = 1.0 / t_of(1), pa = 1.0, e = 1.0;
    for (int k = 1; k <= n && k + 1 <= 8; ++k) {
        const int b = std::max(0, std::min(9, static_cast<int>(prob[k - 1] * 10.f)));
        pa *= (kCal0[b] * kCalW + cal_a[b]) / (kCalW + cal_n[b]);
        e += pa;
        const double v = e / t_of(k + 1);
        if (v > best_v) { best_v = v; best = k; }
    }
    return best;
}

int MtpState::useful_depth() const {
    double scale = 1.0;
    if (cw[1] > 0) scale = cw[1] / cw0[1];
    auto t_of = [&](int T) { return cw[T] > 0 ? cw[T] : cw0[T] * scale; };
    const double p = (kCal0[9] * kCalW + cal_a[9]) / (kCalW + cal_n[9]);
    int best = 0;
    double best_v = 1.0 / t_of(1), pa = 1.0, e = 1.0;
    for (int k = 1; k <= max_depth && k + 1 <= 8; ++k) {
        pa *= p;
        e += pa;
        const double v = e / t_of(k + 1);
        if (v > best_v) { best_v = v; best = k; }
    }
    return best;
}

double MtpState::win_ratio() const {
    const double scale = cw[1] > 0 ? cw[1] / cw0[1] : 1.0;
    const double t1 = cw[1] > 0 ? cw[1] : cw0[1], t2 = cw[2] > 0 ? cw[2] : cw0[2] * scale;
    return t2 / t1;
}

void MtpState::note_window(int T, double ms, double w) {
    if (T < 1 || T > 8) return;
    if (robust && T > 1) {
        // the first window of a server start, or after the draft-step weights came back from their loan, misses most of its experts and can take
        // several times its usual time.  Taken as it was, one such reading holds win_ratio() over gate_ratio for 28 to 44 windows (40 to 150 ms), and
        // a closed gate measures few of them.  So a size starts from the card's table and one reading counts for at most 1.5 times the estimate
        const double est = cw[T] > 0 ? cw[T] : cw0[T] * (cw[1] > 0 ? cw[1] / cw0[1] : 1.0);
        cw[T] = (1.0 - w) * est + w * std::min(ms, 1.5 * est);
        return;
    }
    cw[T] = cw[T] > 0 ? (1.0 - w) * cw[T] + w * ms : ms;
}

void MtpState::sampled_mode(bool on) {
    if (on == sampled) return;
    sampled = on;
    if (!other.init) { other.gain = gain_start; other.init = true; }
    std::swap(cal_n, other.cal_n);
    std::swap(cal_a, other.cal_a);
    std::swap(gain, other.gain);
    std::swap(explore, other.explore);
}

void MtpState::note_draft(float prob, bool accepted) {
    const int b = std::max(0, std::min(9, static_cast<int>(prob * 10.f)));
    cal_n[b] += 1.0;
    if (accepted) cal_a[b] += 1.0;
}

}  // namespace ncvk
