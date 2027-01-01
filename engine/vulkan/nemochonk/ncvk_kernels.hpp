#pragma once
// ncvk_kernels.hpp - the kernels of the NemoChonk Vulkan engine (ncvk), host side: one function per kernel of the SYCL engine
// (engine/src/nemochonk/sycl/ncsy/ncsy_kernels.hpp), same names and arguments, a gpu::Stream in place of the sycl::queue.  Each records a
// dispatch of a shader of nemochonk/shaders on the stream; the stream is in order, as the SYCL engine's queue.  Pointers are the runtime's
// device (or pinned host) pointers; the shaders read them through their device addresses (gpu::vulkan::device_address).
#include <cstddef>
#include <cstdint>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

namespace ncvk {

using Stream = strata::gpu::Stream;

// codec ids (same numbers as the .strata wire format; C_S8R is the engine's own repack of S8_K)
enum : int { C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9, C_BF16 = 16, C_F32 = 17, C_S8R = 30 };

inline int sb_bytes(int code) {
    switch (code) { case 2: return 70; case 3: return 102; case 4: return 134; case 5: return 166; case 6: return 198; case 7: return 70; case 8: return 262; default: return 0; }
}
inline size_t mat_bytes(int code, size_t rows, size_t cols) {
    switch (code) {
        case C_F32: return rows * cols * 4;
        case C_BF16: return rows * cols * 2;
        case C_MXFP4: return rows * cols / 2 + rows * cols / 32;
        case C_S8R: return rows * cols + rows * (cols / 64) * 2;
        default: return rows * (cols / 256) * (size_t)sb_bytes(code);
    }
}

struct CopyEnt { uint64_t src, dst; uint32_t bytes, pad; };  // nc_copy.comp
static_assert(sizeof(CopyEnt) == 24);

// the device tables: addresses, as the SYCL engine's hold USM pointers
struct Tile {        // nc_grouped.comp
    uint64_t W;
    int32_t code, row0, nrows, pad;
};
static_assert(sizeof(Tile) == 24);
struct MultiItem {   // nc_multi.comp / nc_moe_prep.comp
    uint64_t W, x, y;
    int32_t code, pad;
};
static_assert(sizeof(MultiItem) == 32);
struct VItem {       // nc_multi2t.comp / nc_moe_vdedup.comp: one expert slab and up to 4 tokens of a verify window
    uint64_t W, x[4], y[4];
    int32_t code, pad, cnt, pad2;
};
static_assert(sizeof(VItem) == 88);
struct ExpDev {      // nc_moe_prep.comp: the device expert directory of the no-sync decode path
    uint64_t ptr;
    uint32_t w2_off;
    uint8_t w1_code, w2_code, rot1, rot2;
    uint8_t vram, pad[3];
    uint32_t bytes;  // the slab's size (the miss copy)
};
static_assert(sizeof(ExpDev) == 24);

// one-time setup: the E8P table and the exact u/255 table live in device memory the kernels read (called by Engine::load)
void init(const uint8_t* e8p_dev);
// the device address of a runtime pointer (device or pinned host memory); exits with a message for anything else
uint64_t addr(const void* p);

void gemv(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M);
// the M = 2..8 rows of a verify window, each row bit-identical to the one-row decode product (nc_gemv1m.comp); false: not taken
bool gemv_rows(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M);
// (a LOSSY verify window, NCVK_WIN_LOSSY=1 / --dmtp5-lossy) the M = 2..8 rows of an S8R product in one pass with int8 activations
// (nc_q8x.comp into xq / xs, then nc_gemv1q.comp, dot4): not the decode product's bits.  xq: M * K bytes, xs: M * K / 16 floats.  false: not
// taken (another codec or shape, or a card without int8 dot4)
bool gemv_rows_q8(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M, uint8_t* xq, float* xs);
bool rows_q8_ok();   // the card has int8 dot4 (v_dot4_i32_i8) for gemv_rows_q8
// one row, x rotated by the FWHT-128 inside the product (X is not changed); false: not taken (the caller rotates X and calls gemv)
// relu2_first: x = relu2(x) before the rotation (X is not changed either)
bool gemv_fwht(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, bool relu2_first = false);
// would gemv_fwht take this shape (one row)?  And its rotation alone, for the M rows of a verify window, in place, done as nc_gemv1.comp
// does it inside the product (nc_g1rot.comp): then gemv_rows of the rotated rows equals gemv_fwht row by row
bool gemv_fwht_shape(int code, int K, bool relu2_first);
void rot_rows_g1(Stream q, float* X, int M, int K, bool relu2_first);
// strata::gpu::vulkan::stream_skip_next_barrier for the engine's streams
inline void no_barrier_next(Stream q) { strata::gpu::vulkan::stream_skip_next_barrier(q); }
// the prompt's products on the matrix cores (nc_mm.comp), when the device has float16 cooperative matrices (and NCVK_NO_MM is unset)
bool mm_ok();
// dense Y[T][N] = X[T][K] . W[N][K]^T for S8R / BF16 (K % 32 == 0); false: not taken (the caller uses gemv)
bool mm_dense(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int T);
// grouped: tiles of <= 64 rows sharing one codec (E8P, S3_K or MXFP4)
int mm_bucket(int nrows);  // the tile size of nrows rows: 0 (16), 1 (32), 2 (64)
void mm_grouped(Stream q, int code, int bucket, const Tile* tiles, int ntiles, int N, int K, const float* X, float* Y, const int32_t* ymap, bool xhalf = false);  // xhalf: X as fwht128_flagged(half16) leaves it
void gemm_grouped(Stream q, const Tile* tiles, int ntiles, int N, int K, const float* X, float* Y, const int32_t* ymap);
void fwht128(Stream q, float* X, size_t nblocks, uint32_t row_mask = 0xFFFFFFFFu, int blocks_per_row = 1, bool relu2 = false);  // relu2: relu2(X) first
void fwht128_flagged(Stream q, float* X, int nrows, int blocks_per_row, const uint8_t* flag, bool relu2 = false, bool half16 = false);  // relu2: relu2 of every row first; half16: every row left as FP16, in place
// rows: 0 all, 1 the rows whose flag bit 1 is clear, 2 those with it set
void fwht128_flagged_src(Stream q, bool relu2, const float* src, size_t src_stride, float* X, int nrows, int blocks_per_row, const uint8_t* flag, int rows = 0);
inline bool g_multi_lc = true;  // lane-contiguous expert GEMV (off when the expert slabs are not 8-byte aligned, or NCVK_OLD_MULTI)
// sel: 0 every item, 1 the items with pad 0 (resident or read from RAM), 2 those with pad 1 (in the step's scratch ring: copied this layer)
void gemv_multi(Stream q, const MultiItem* items, int nitems, int N, int K, int sel = 0);
// ring: the step's VRAM scratch ring for the missed experts (null: the items read the RAM slabs): copy entries ents[10], slot base scr of nscr
// slots of scr_bytes, the step's slot counter scnt, the layer's miss row (slot or -1 per routed expert)
struct MissRing { CopyEnt* ents; uint8_t* scr; uint32_t* scnt; int32_t* miss; uint32_t nscr, scr_bytes, tag = 0; };  // tag: nc_moe_prep.comp
void moe_prep_items(Stream q, const int32_t* idx, const ExpDev* ed, MultiItem* items, float* xin10, float* h10, float* eo, uint8_t* f1, uint8_t* f2, uint32_t* cnt,
                    const MissRing* ring = nullptr, const float* xraw = nullptr);  // xraw: see nc_moe_prep.comp
// a verify window of T tokens (nc_moe_vprep.comp): items i = t * 10 + j, w1 items [0, 10T), w2 items [10T, 20T), ring copy entries in three
// parts of 10T; hid: token 0's ids and ring slots into the step's history rows (hid, hid + hmoff bytes), or null
void moe_vprep(Stream q, int T, const int32_t* idx, const ExpDev* ed, MultiItem* items, const float* xrot, const float* xraw, float* h, float* eo, uint8_t* f1, uint8_t* f2,
               uint32_t* cnt, CopyEnt* ents, uint8_t* scr, uint32_t* scnt, uint32_t nscr, uint32_t scr_bytes, int32_t* hid, uint32_t hmoff);
// a verify window of T tokens grouped by expert (nc_moe_vdedup.comp): w1 items [0, n), w2 items [n, 2n) (n = 10T, the first scnt[1] of
// each are used), ring copy entries in three parts of n; hist: the layer's record for the expert cache (ids [80], ring slots [80]), or null;
// group: tokens an item at most (1..4)
void moe_vdedup(Stream q, int T, const int32_t* idx, const ExpDev* ed, VItem* items, const float* xrot, const float* xraw, float* h, float* eo, uint8_t* f1, uint8_t* f2,
                uint32_t* cnt, CopyEnt* ents, uint8_t* scr, uint32_t* scnt, uint32_t nscr, uint32_t scr_bytes, int32_t* hist, int group, uint32_t tag = 0);
// nc_multi2t.comp: the items of moe_vdedup (at most nmax; the count is *cntp on the device), sel as gemv_multi
void gemv_multi_t(Stream q, const VItem* items, int nmax, const uint32_t* cntp, int N, int K, int sel, int ntok = 4);
// slab copies by the shader cores (nc_copy.comp): n entries of at most max_bytes each
void copy_slabs(Stream q, const CopyEnt* ents, int n, uint32_t max_bytes);
void wait_word(Stream q, const uint32_t* word, uint32_t value, uint32_t* err, bool atomic);  // nc_wait.comp
void replicate_row(Stream q, const float* x, float* y, int n, int K);
// wide_write then wide_read_rms of the new state, one dispatch (false: D too large, nothing done)
bool wide_write_rms(Stream q, const float* pre, const float* upd, float* st_out, const float w[3], const float g[3], float a0, float a1, float a2, const float* nw,
                    float* out, int T, int D, float eps);
void wide_read_rms(Stream q, const float* st, float a0, float a1, float a2, const float* nw, float* out, int T, int D, float eps);
void rms_rows(Stream q, const float* x, const float* w, float* out, int T, int D, float eps);
void layernorm_rows(Stream q, const float* x, const float* w, const float* b, float* out, int T, int D, float eps);
void wide_write(Stream q, const float* pre, const float* upd, float* out, float w0, float w1, float w2, float g0, float g1, float g2, int T, int D);
void relu2(Stream q, float* x, size_t n);
void scale_inplace(Stream q, float* a, size_t n, float s);
void add_out(Stream q, float* o, const float* a, const float* b, size_t n);
void add_inplace(Stream q, float* a, const float* b, size_t n);
// the picture encoder (ncvk_vision_gpu.cpp): the 2D rotation of q or k [n][2048] in place (cs: (cos, sin) [position][64]), the attention of
// every patch over all n, a = silu(a) * b, gelu (tanh form), the 2 x 2 patches of a merged row side by side ([nt][8192])
void vis_rope(Stream q, float* t, const float* cs, int n, int wp);
void vis_attn(Stream q, const float* qr, const float* k, const float* v, float* out, int n);
void vis_swiglu(Stream q, float* a, const float* b, size_t n);
void vis_gelu(Stream q, float* a, size_t n);
void vis_unfold(Stream q, const float* x, float* out, int nt, int wp);
void spread3(Stream q, const float* emb, float* st, int T, int D);
void embed_rows(Stream q, int code, const uint8_t* W, const int32_t* ids, float* out, int T, int K);
void gdp_conv(Stream q, const float* proj, int proj_stride, float* prev, const uint16_t* wc_bf16, float* co, int T, int C);
void gdp_prep(Stream q, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay, int T);
void gdp_mix(Stream q, float* S, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay,
             float* out, int T, int C);
void gdp_scan(Stream q, float* S, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T);
// a verify window: the conv / scan of T tokens that also store the state after every token (prev_hist [T][3][C], S_hist [T][24*64*128])
void gdp_conv_hist(Stream q, const float* proj, int proj_stride, float* prev, float* prev_hist, const uint16_t* wc_bf16, float* co, int T, int C);
void gdp_scan_hist(Stream q, float* S, float* S_hist, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T);
void gdp_post(Stream q, const float* out, const float* proj, int proj_stride, const float* onorm, float* u, int T);
extern int g_pp_cm;   // NCVK_PP_CM once read (the bench switches it)
int pp_cm();
void dsa_attn(Stream q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int T, int past);
void dsa_attn_decode2(Stream q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part);
// a verify window's T rows at once (nc_dsa_dec_r): row t is dsa_attn_decode2 at past + t (q / out / sel rows t; sc and part: T rows of
// 16 * 2048 and 32 * 16 * 256 floats), the same bits
void dsa_attn_decode2_rows(Stream q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int past, int T, float* sc, float* part);
void dsa_scores(Stream q, const float* qi, const float* wi, const float* IK, float* scores, size_t stride, int T, int past);
void dsa_topk(Stream q, const float* scores, size_t stride, int32_t* sel, int T, int past, int k);
void moe_route(Stream q, const float* logits, const float* bias, int32_t* idx, float* w, int T, float scale);
void moe_combine(Stream q, const float* eo, const float* w, float* zr, int T);
void moe_combine_rms1(Stream q, const float* eo, const float* w, float* zr, const float* nw, float* zn, float eps);
void moe_combine_rms_rows(Stream q, const float* eo, const float* w, float* zr, const float* nw, float* zn, float eps, int T);  // moe_combine_rms1 for T tokens
void gather_rows(Stream q, const float* src, const int32_t* rows, float* dst, int R, int K);
void scatter_rows(Stream q, const float* src, const int32_t* pos, float* dst, int R, int K);
// the sampler's candidates of `rows` rows of logits (nc_cand.comp): `work` [rows][264] (zeroed here), `res` [rows][2 + 2 cap]
void cand_rows(Stream q, const float* logits, int V, uint32_t* work, uint32_t* res, int rows, int top, int cap);
void argmax_rows(Stream q, const float* logits, int V, int32_t* out, int rows);

// ---- the DMTP-5 drafter (nc_mtp.comp; ncvk_mtp.cpp) ----------------------------------------------------------------------------------------
struct MtpRes { int32_t tok; float prob, logit; int32_t row; };  // a draft: token, top-1 softmax probability, logit, head row
static_assert(sizeof(MtpRes) == 16);
// top-K of the 512 experts the mask marks (null: all), weights renormalised x scale
void mtp_router(Stream q, const float* logits, const float* bias, const uint8_t* mask, int32_t* idx, float* w, int N, int K, float scale);
// the K expert products' items of token 0 (w1 then w2) from the drafter's expert directory; zin_rot (not null): the rotated zin, read by
// the experts with rot1; those with rot2 read the rotated copy of their hidden row at h + (K + j) * 4096
void mtp_items(Stream q, const int32_t* idx, const ExpDev* dir, MultiItem* items, const float* zin, float* h, float* eo, int K, const float* zin_rot = nullptr);
// N rows of K / V into the INT8 window at rows (pos + t) & (W - 1)
void mtp_ring_append(Stream q, const float* k, const float* v, int8_t* kc, int8_t* vc, float* ks, float* vs, int pos, int N, int W);
// attention of N query rows (q_pos = pos + t) over the window, nsplit splits (<= 32) and their combine
void mtp_ring_attn(Stream q, const float* qv, const int8_t* kc, const int8_t* vc, const float* ks, const float* vs, int pos, int pos_lo, int N, int W, int nsplit,
                   float* split_o, float* split_ml, float* out);
void mtp_combine_rms(Stream q, const float* eo, const float* w, float* zn, int N, int K, float eps);
void mtp_res3_rms(Stream q, const float* a, const float* b, const float* c, const float* w, float* out, int N, int H, float eps);
// the draft head's top-1 over n logits rows (map: row -> token, -1 empty): partials part [G][4], result res, token tok_out[0] (optional)
void mtp_head_top1(Stream q, const float* logits, const int32_t* map, int n, float* part, int G, MtpRes* res, int32_t* tok_out);

}  // namespace ncvk
