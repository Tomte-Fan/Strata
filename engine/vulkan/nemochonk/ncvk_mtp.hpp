#pragma once
// ncvk_mtp.hpp - the DMTP-5 drafter ("Fast Partial-MTP") of the Vulkan NemoChonk engine: one MTP block (mtp_layers.0 of the
// NemoChonk-...-DMTP5.strata shard) that proposes the next tokens from the trunk's last hidden row; the trunk's verify window
// (Engine::verify) keeps the ones it would have produced itself, so the answer does not change.
// The port of ncsy_mtp.{hpp,cpp} (engine/src/nemochonk/sycl/ncsy, f3d70331e .. c7084cf8f) with the algorithm and defaults of the HIP/CUDA
// engine ncx (ncx_dmtp.inc, ncx_arch.hpp: RDNA3 / RDNA4 depth 3, dcut 0.35):
//   - weights: mtp_linear split into W_e / W_h, the other S8_K matrices repacked to S8R, the 64 hot MXFP4 experts (by p_hit) with a
//     residency mask for a top-6 router, an INT8 K/V window of W = 8192 positions (no RoPE, no indexer);
//   - the draft head: the trunk's lm_head rows of the pack's 32768-token draft subset plus 512 rows for the request's own rare tokens
//     (the last 384 of the prompt, a ring of 128 for the answer), as exact S8R rows: one product over 33280 rows, then the top-1 and its
//     softmax probability over those rows (upstream scores a 2-bit proxy of the same rows and rescores its top 64 exactly);
//   - a cycle: depth 0 from (y_cur, h_prev) writes window cell mpos; depth d from (draft d-1, the last step's output) writes a provisional
//     cell.  The steps run back to back on the card (each step's token feeds the next one's embedding there), one readback after the last;
//     the chain is cut on the host at the first draft below dcut (or EOS), so the drafts equal those of a step-by-step chain.
#include "ncvk_engine.hpp"

#include <string>
#include <vector>

namespace ncvk {

struct MtpLin {
    uint8_t* dev = nullptr;
    int code = C_S8R, rows = 0, cols = 0;
    bool fwht = false;
};

struct MtpState {
    static constexpr int kMaxDepth = 7;
    static constexpr int kCtx = 512, kCtxPrompt = 384;
    bool loaded = false;
    int topk = 6, hot = 64, W = 8192, max_depth = 3, scratch_rows = 128, head_base = 32768;
    float dcut = 0.35f;
    bool exp_rot = false;          // (NCVK_MTP_EXP_ROT=1, a test) the hot experts' inputs rotated as the shard's expert flags say
    bool any_rot = false;          // some loaded experts (not MXFP4: all experts loaded) have FWHT flags: their rows are rotated per expert
    // how many drafts go into the window (policy 1, the default; NCVK_MTP_POLICY=0: the dcut cut alone): the k of the chain that gives the
    // most tokens a millisecond, (1 + sum of the chances that drafts 0..j-1 are all accepted) / (the window's time for k + 1 rows); k = 0
    // is a plain step.  The chance of a draft comes from its probability through a table per tenth of probability (a start from the
    // RX 9070 XT, 2026-12-22, nc-prompts8, then counted); the window times are measured (moving averages), the start is from the same card.
    int policy = 1;
    // (policy 1) the chain runs only as deep as the time model could use it: the k it picks if every draft had the acceptance of the
    // most sure tenth (useful_depth); 0: drafting cannot pay now (NCVK_MTP_ADAPT=0: the whole depth every cycle)
    int adapt = 1;
    int useful_depth() const;
    double cal_n[10] = {}, cal_a[10] = {};
    double cw[9] = {};             // ms a window of T rows (T = 1: a plain step), 0 = not measured
    double cw0[9] = {};            // the card's start table (card_table): the times before they are measured, scaled by the plain step's
    const char* card = "";         // the start table's card
    uint64_t cycles = 0;
    // whether to draft at all: a moving average of the milliseconds a DMTP-5 cycle saved against plain steps for the same tokens (its draft
    // time counted); below zero only every 8th cycle drafts (to keep measuring), the others are plain steps (NCVK_MTP_GATE=0: always draft).
    // The state lives as long as the engine: the requests of a server share what it learned.  It starts closed on a card whose start
    // table says a window of 2 rows costs more than gate_ratio plain steps (the RX 9070 XT), so the first request does not pay to learn it
    // (NCVK_MTP_GATE_START=0: starts open, 1: closed).  An exploring cycle that lost doubles the gap to the next one (8, 16, 32 cycles);
    // one that paid sets it back to 8.
    int gate_on = 1;
    double gain = 0.0;
    uint64_t gated = 0;
    // while the draft-step weights are lent (Engine::kLoanDraftStep: the gate closed), a closed gate explores only every loan_explore gated cycles
    // (taking them back copies 0.36 GiB and empties as many cache slots)
    uint32_t loan_explore = 512;
    int explore = 0;               // the gap between exploring cycles of a closed gate: 8 << explore
    int since_plain = 0;           // cycles since the last plain step (the gate takes one after 64)
    // what drafting learned is kept apart for greedy and for sampled requests (Opts::spec_sampled): a sampled token matches a draft less often.
    // The window times are the same for both.  sampled_mode() is called when a request starts
    double gain_start = 0.0;
    struct Learned { double cal_n[10] = {}, cal_a[10] = {}, gain = 0.0; int explore = 0; bool init = false; } other;
    bool sampled = false;
    void sampled_mode(bool on);
    double plain_ms() const { return cw[1] > 0 ? cw[1] : (cw0[1] > 0 ? cw0[1] : 16.6); }
    bool gate_closed() const;
    // a new request on a gate that has been closed for 64 cycles or more: other text, so drafting gets `reopen` ms of moving average (about ten
    // times that in lost time) to prove itself again.  Without it a few losing cycles on a cold cache kept a server on plain steps for the next
    // loan_explore cycles, five short replies.  NCVK_MTP_REOPEN=0: only the exploring cycles open it
    double reopen = 2.0;
    bool robust = true;            // note_window: a window size's time starts from the table and one reading counts for at most 1.5 times the estimate (NCVK_MTP_ROBUST=0: as read)
    uint64_t closed_run = 0;       // gated cycles since the gate last closed
    void new_request();
    // the gain gate closes only on a card where a window of 2 rows costs more than gate_ratio plain steps (NCVK_MTP_GATE_RATIO).
    // RX 9070 XT 1.50 (spec runs): the gate gave 65.1-65.4 tok/s on nc-prompts8 against 64.0-64.6 without it.  RX 7900 XTX 1.30: the
    // gate cost: nc-prompts8 decode-only 103.6-103.8 with it, 105.0-107.1 without; look4 131.8-136.7 with, 139.9 without (2026-12-22)
    double gate_ratio = 1.4;
    double win_ratio() const;
    int choose_k(const float* prob, int n) const;
    void note_window(int T, double ms, double w = 0.1);
    void note_draft(float prob, bool accepted);
    int mpos = 0, mpos_lo = 0;
    void reset_ring(int p = 0) { mpos = p; mpos_lo = p; }

    float *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr, *sc_norm = nullptr, *router_bias = nullptr;
    MtpLin lin_e, lin_h, wq, wk, wv, wo, gate, down, up, sh_w1, sh_w2;
    uint8_t* exp_arena = nullptr;
    uint8_t* res_mask = nullptr;
    ExpDev* dir = nullptr;
    int n_hot = 0;
    // the INT8 window
    int8_t *kc = nullptr, *vc = nullptr;
    float *ks = nullptr, *vs = nullptr, *split_o = nullptr, *split_ml = nullptr;
    // the draft head: head_rows exact S8R rows of output.weight, row r -> token map_h[r] (-1: empty)
    int head_rows = 0;
    uint8_t* head = nullptr;
    int32_t* map_d = nullptr;
    std::vector<int32_t> map_h;
    std::vector<uint8_t> in_sub;   // [V]: 0 not in the head, 1 base row, 2 context row
    std::vector<int32_t> ctx_ids;  // [kCtx]
    int ctx_prompt_used = 0, ctx_reply_cursor = 0;
    std::vector<int32_t> pend_rows;
    CopyEnt* ctx_ents = nullptr;   // pinned: the copies of new context rows from the trunk's lm_head (flush_ctx)
    uint8_t* stage = nullptr;      // pinned staging of context rows (kCtx S8R rows)
    float *head_logits = nullptr, *head_part = nullptr;
    static constexpr int kHeadG = 64;
    // per draft step results (pinned readback) and the chain's tokens on the card
    MtpRes *res_d = nullptr, *res_h = nullptr;
    int32_t* tok_d = nullptr;      // [kMaxDepth + 1]: tok_d[d] feeds step d
    int32_t *btok_d = nullptr, *btok_h = nullptr;  // the catch-up batch's tokens [scratch_rows]
    // scratch (scratch_rows rows for the catch-up batch, one row for a draft step)
    float *emb = nullptr, *pe = nullptr, *ph = nullptr, *u0e = nullptr, *u0 = nullptr, *xat = nullptr, *kb = nullptr, *vb = nullptr, *rot = nullptr;
    float *qb = nullptr, *ao = nullptr, *mix = nullptr, *u1 = nullptr, *xsc = nullptr, *xff = nullptr, *glog = nullptr, *zin = nullptr, *eo = nullptr, *zn = nullptr;
    float* zinr = nullptr;         // the rotated zin (any_rot)
    float *routed = nullptr, *shh = nullptr, *sho = nullptr, *wts = nullptr, *hexp = nullptr;
    int32_t* idx = nullptr;
    MultiItem* items = nullptr;
    float* h_prev = nullptr;       // the trunk's last final hidden row (unrotated)
    float* outs = nullptr;         // [kMaxDepth][D] each step's output row
    float* pend_h = nullptr;       // [scratch_rows][D] the hidden rows of cells not written yet (plain steps), tokens in pend_tok
    std::vector<int32_t> pend_tok;
    float* hid_all = nullptr;      // [CH][D] a prompt chunk's final hidden rows (the window catch-up)
    // the prompt being read (forward_prompt)
    const int32_t* pr_ids = nullptr;
    int pr_n = 0;
    bool have_prev = false;
    // stats
    uint64_t steps = 0;
    double t_step = 0;
    // (NCVK_MTP_TIMES=1, a test: the card waits after the catch-up) the catch-up's share of t_step, and its cells
    bool times = false;
    double t_flush = 0, t_ctx = 0;
    uint64_t n_flush = 0;
};

// the start table of the window times for the card of this name (MtpState::cw0, card); lossy: the lossy windows' (Opts::lossy)
void mtp_card_table(MtpState& m, const char* dev_name, bool lossy = false);
// the drafter's draft-step weights (Engine::kLoanDraftStep) in VRAM (on: taken back from the expert cache, waits for the device) or lent
void mtp_drafter_vram(Engine& E, bool on);
// load the shard (Opts::dmtp5); called by Engine::load before the expert pool is sized.  false: drafting off (said on stderr)
bool mtp_load(Engine& E, const std::string& path);
// the prompt through the trunk with the window catch-up of its last W positions and h_prev; then the request's context rows
void mtp_forward_prompt(Engine& E, const int32_t* ids, int n);
// the same in pieces, for a caller that runs the prompt's chunks itself (the server): begin sets the chunk hook (Engine::chunk_cb) for
// the prompt ids[0..n) whose first `reused` positions are already in the trunk's state; have_prev: the window and h_prev hold the state
// after position reused - 1 (a checkpoint's copy), else the window starts empty at `reused`.  Then the prompt's chunks, then end (the
// hook off, the request's context rows) or abort (the hook off: a stopped prompt)
void mtp_prompt_begin(Engine& E, const int32_t* ids, int n, int reused, bool have_prev);
void mtp_prompt_end(Engine& E, const int32_t* ids, int n);
void mtp_prompt_abort(Engine& E);
// the cells that wait (mtp_defer_cell) into the window now: afterwards mpos == the trunk's position - 1 (a checkpoint copies the window)
void mtp_flush(Engine& E);
// the K / V of N (token, hidden) pairs into window cells mpos.. (commit: mpos += N)
void mtp_forward_batch(Engine& E, const int32_t* tok, const float* hidden, int N, bool commit);
// the same for one cell, later: it goes in with the next batch, draft or prompt (a plain step's cell costs no launch of its own)
void mtp_defer_cell(Engine& E, int32_t tok, const float* hidden);
void mtp_note_tokens(Engine& E, const int32_t* toks, int n);
// up to `depth` chained draft steps from y_cur (all on the card, one readback): res_h[0..depth)
void mtp_draft(Engine& E, int32_t y_cur, int depth);

}  // namespace ncvk
