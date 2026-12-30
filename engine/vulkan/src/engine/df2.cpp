// src/engine/df2.cpp - the DFlash2 drafter's kernels on Vulkan (include/strata/kernels/dflash2.hpp; the CUDA / HIP ones are
// kernels/cuda/dflash2.cu):
//
//   df2_gemm                                  shaders/df2_gemm.comp (five shapes, each with its dot4 twin)
//   df2_attention                             shaders/df2_attn.comp, then df2_small.comp's merge
//   df2_topk, df2_select                      shaders/df2_topk.comp
//   the quantizers, norms, ring, rope tables, shaders/df2_small.comp
//   weight tiling
//   df2_rope_inv                              on the host: the same double pow(theta, -2 i / 128), uploaded once at load
//
// The GEMM's shape by the launch's rows is HIP's RDNA3 / RDNA4 table for the Q4_0 pack (one row a subgroup up to 640 rows, else two
// subgroups of two) and CUDA's for Q8_0; every shape gives the same bits (the CUDA's rows-a-warp variants keep each lane's sums).
#include "strata/kernels/dflash2.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline module_pipe(const char* name) {
    static thread_local std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) throw std::runtime_error(std::string("vulkan dflash2: ") + err);
        break;
    }
    if (!p) throw std::runtime_error(std::string("vulkan dflash2: shader '") + name + "' is not in the embedded set");
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!p || !device_address(p, &a) || (a % 4u) != 0)
        throw std::invalid_argument(std::string("dflash2 ") + what + ": a pointer is not a 4-byte aligned device allocation");
    return a;
}

void launch(const char* shader, const void* pc, uint32_t pc_bytes, Grid g, uint32_t local, const char* what, void* stream,
            const void* const* binds = nullptr, uint32_t n_binds = 0) {
    const Error e = dispatch((Stream) stream, module_pipe(shader), pc, pc_bytes, binds, n_binds, g, Grid{local, 1, 1});
    if (e != kSuccess) throw std::runtime_error(std::string("dflash2 kernel ") + what + ": dispatch failed (" + std::to_string(int(e)) + ")");
}

Grid grid(uint32_t x, uint32_t y = 1) {
    Grid g;
    g.x = x;
    g.y = y;
    return g;
}

struct PcGemm {
    uint64_t q[3], d[3], y[3], xq, xd;
    int32_t n_out[3], nseg, n_in, ncols;
};
static_assert(sizeof(PcGemm) == 112, "df2_gemm.comp's push block");

struct PcSmall {
    int32_t mode, i0, i1, i2, i3, i4, i5, i6;
    float eps;
    int32_t pad0;
    uint64_t p[9];
};
static_assert(sizeof(PcSmall) == 112, "df2_small.comp's push block");

struct PcTopk {
    int32_t mode, n, rows, rank, q4, has_map;
    uint64_t a, b, c, d, e, f;
};
static_assert(sizeof(PcTopk) == 72, "df2_topk.comp's push block");

struct PcAttn {
    int32_t ring_slots, window, has_tag, causal;
    uint64_t q, kring, vring, kblk, vblk, anchor_pos, part, tag, epoch;
    int32_t kv_heads, groups_per_kv;
};
static_assert(sizeof(PcAttn) == 96, "df2_attn.comp's push block");

// modes 0..7 run their own build of df2_small.comp (df2_small_m<mode>: the other modes folded away); the rest the shared one
void small(PcSmall& pc, Grid g, const char* what, void* stream) {
    static const char* const kMode[8] = {"df2_small_m0", "df2_small_m1", "df2_small_m2", "df2_small_m3",
                                         "df2_small_m4", "df2_small_m5", "df2_small_m6", "df2_small_m7"};
    launch(pc.mode >= 0 && pc.mode < 8 ? kMode[pc.mode] : "df2_small", &pc, sizeof pc, g, 256, what, stream);
}

}  // namespace

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    (void) prefer_tc;   // CUDA's tensor-core choice; one kernel family here
    if (ncols > 8 && n >= 1 && n <= 3 && n_in % 512 == 0) {   // dflash2.cu's HIP path: launches of 8 columns (the prompt's context rows)
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, static_cast<const int8_t*>(xq) + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc);
        }
        return;
    }
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1 || ncols > 8)
        throw std::invalid_argument("df2_gemm: unsupported shape (" + std::to_string(n) + " matrices, n_in " + std::to_string(n_in) + ", " +
                                    std::to_string(ncols) + " columns)");
    PcGemm pc{};
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const uint8_t* q = static_cast<const uint8_t*>(mats[i].w);
        pc.q[i] = addr(q, "gemm weights");
        pc.d[i] = pc.q[i] + (uint64_t) mats[i].n_out * (uint64_t) n_in / (mats[i].q4 ? 2u : 1u);
        pc.y[i] = addr(mats[i].y, "gemm output");
        pc.n_out[i] = mats[i].n_out;
        rows += mats[i].n_out;
    }
    pc.nseg = n;
    pc.n_in = n_in;
    pc.ncols = ncols;
    pc.xq = addr(xq, "gemm activations");
    pc.xd = addr(xd, "gemm activation scales");
    const char* shader;
    uint32_t groups, local;
    if (mats[0].q4) {
        if (rows <= 640) { shader = "df2_gemm_q4r1"; groups = (uint32_t) rows; local = 32; }   // a row a subgroup
        else { shader = "df2_gemm"; groups = (uint32_t) rows / 4; local = 64; }               // two subgroups of two rows
    } else if (rows <= 1024) { shader = "df2_gemm_q8r1"; groups = (uint32_t) rows / 4; local = 128; }
    else if (rows <= 3072) { shader = "df2_gemm_q8r2"; groups = (uint32_t) rows / 16; local = 256; }
    else { shader = "df2_gemm_q8r4"; groups = (uint32_t) rows / 16; local = 128; }
    launch(shader, &pc, sizeof pc, grid(groups), local, "gemm", stream);
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    if (K % 32 != 0) throw std::invalid_argument("df2_quant_rows: K must be a multiple of 32");
    PcSmall pc{};
    pc.mode = 0;
    pc.i0 = K;
    pc.p[0] = addr(x, "quant_rows");
    pc.p[1] = addr(xq, "quant_rows");
    pc.p[2] = addr(xd, "quant_rows");
    small(pc, grid((uint32_t) (K / 32 + 7) / 8, (uint32_t) ncols), "quant_rows", stream);
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    if (N % 32 != 0) throw std::invalid_argument("df2_rms_quant: N must be a multiple of 32");
    PcSmall pc{};
    pc.mode = 1;
    pc.i0 = N;
    pc.i1 = xn != nullptr;
    pc.eps = eps;
    pc.p[0] = addr(h, "rms_quant");
    pc.p[1] = addr(gamma, "rms_quant");
    pc.p[2] = xn != nullptr ? addr(xn, "rms_quant") : pc.p[0];
    pc.p[3] = addr(xq, "rms_quant");
    pc.p[4] = addr(xd, "rms_quant");
    small(pc, grid((uint32_t) rows), "rms_quant", stream);
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream, int block_len) {
    if (block_len > 0) throw std::invalid_argument("df2_conv_quant: per-block conv positions (block_len) are not ported");
    if (H % 32 != 0) throw std::invalid_argument("df2_conv_quant: H must be a multiple of 32");
    PcSmall pc{};
    pc.mode = 2;
    pc.i0 = H;
    pc.i1 = group;
    pc.i2 = dyn_stride;
    pc.p[0] = addr(x, "conv_quant");
    pc.p[1] = addr(dyn, "conv_quant");
    pc.p[2] = addr(base, "conv_quant");
    pc.p[3] = addr(xq, "conv_quant");
    pc.p[4] = addr(xd, "conv_quant");
    small(pc, grid((uint32_t) (H / 32 + 7) / 8, (uint32_t) rows), "conv_quant", stream);
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int block_len) {
    if (block_len > 0) throw std::invalid_argument("df2_conv_rms_quant: per-block conv positions (block_len) are not ported");
    if (H > 3 * 1024 || H % 32 != 0) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    PcSmall pc{};
    pc.mode = 3;
    pc.i0 = H;
    pc.i1 = group;
    pc.i2 = dyn_stride;
    pc.i3 = xn != nullptr;
    pc.eps = eps;
    pc.p[0] = addr(x, "conv_rms_quant");
    pc.p[1] = addr(dyn, "conv_rms_quant");
    pc.p[2] = addr(base, "conv_rms_quant");
    pc.p[3] = addr(h, "conv_rms_quant");
    pc.p[4] = addr(gamma, "conv_rms_quant");
    pc.p[5] = xn != nullptr ? addr(xn, "conv_rms_quant") : pc.p[3];
    pc.p[6] = addr(xq, "conv_rms_quant");
    pc.p[7] = addr(xd, "conv_rms_quant");
    small(pc, grid((uint32_t) rows), "conv_rms_quant", stream);
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    PcSmall pc{};
    pc.mode = 4;
    pc.i0 = q_heads;
    pc.i1 = k_heads;
    pc.eps = eps;
    pc.p[0] = addr(q, "norm_rope_qk");
    pc.p[1] = addr(k, "norm_rope_qk");
    pc.p[2] = addr(gq, "norm_rope_qk");
    pc.p[3] = addr(gk, "norm_rope_qk");
    pc.p[4] = addr(table, "norm_rope_qk");
    pc.p[5] = addr(qo, "norm_rope_qk");
    pc.p[6] = addr(ko, "norm_rope_qk");
    small(pc, grid((uint32_t) rows, (uint32_t) (q_heads + k_heads + 1) / 2), "norm_rope_qk", stream);
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    PcSmall pc{};
    pc.mode = 5;
    pc.i0 = heads;
    pc.i1 = slots;
    pc.i2 = tag != nullptr;
    pc.eps = eps;
    pc.p[0] = addr(kin, "kv_ring");
    pc.p[1] = addr(vin, "kv_ring");
    pc.p[2] = addr(gk, "kv_ring");
    pc.p[3] = addr(pos, "kv_ring");
    pc.p[4] = addr(table, "kv_ring");
    pc.p[5] = addr(kring, "kv_ring");
    pc.p[6] = addr(vring, "kv_ring");
    if (tag != nullptr) {
        pc.p[7] = addr(tag, "kv_ring");
        pc.p[8] = addr(epoch, "kv_ring");
    }
    small(pc, grid((uint32_t) rows, (uint32_t) (heads + 1) / 2), "kv_ring", stream);
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    if (I % 32 != 0) throw std::invalid_argument("df2_swiglu_quant: I must be a multiple of 32");
    PcSmall pc{};
    pc.mode = 6;
    pc.i0 = I;
    pc.p[0] = addr(gate, "swiglu_quant");
    pc.p[1] = addr(up, "swiglu_quant");
    pc.p[2] = addr(xq, "swiglu_quant");
    pc.p[3] = addr(xd, "swiglu_quant");
    small(pc, grid((uint32_t) (I / 32 + 7) / 8, (uint32_t) rows), "swiglu_quant", stream);
}

// One workgroup a group of four query heads (dflash2.cu's qgroup), its K/V head the group / groups_per_kv: Flash-Next 32 / 8 heads, Qwen4-35B-A3B
// 16 / 2.  `causal` masks the block keys after a row's own (df2_block_key_visible; the Qwen4 default, dflash2_attention_mode.hpp).
void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag,
                   const int32_t* epoch, bool causal) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 != 0 || kv_heads < 1 || groups % kv_heads != 0)
        throw std::invalid_argument("df2_attention: each K/V head must serve whole groups of four query heads (" + std::to_string(q_heads) + " / " +
                                    std::to_string(kv_heads) + ")");
    PcAttn pa{};
    pa.ring_slots = ring_slots;
    pa.window = window;
    pa.has_tag = tag != nullptr;
    pa.causal = causal ? 1 : 0;
    pa.kv_heads = kv_heads;
    pa.groups_per_kv = groups / kv_heads;
    pa.q = addr(q, "attention");
    pa.kring = addr(kring, "attention");
    pa.vring = addr(vring, "attention");
    pa.kblk = addr(kblk, "attention");
    pa.vblk = addr(vblk, "attention");
    pa.anchor_pos = addr(anchor_pos, "attention");
    pa.part = addr(part, "attention");
    if (tag != nullptr) {
        pa.tag = addr(tag, "attention");
        pa.epoch = addr(epoch, "attention");
    }
    // STRATA_DF2_ATTN_F16=1 / 0: the products in packed FP16 (df2_attn_f16.comp) or not.  On for Qwen4, where
    // it was measured faster with the Q4_0 draft head (dflash2.cpp); it changes the drafts only, every kept token is the model's own
    static const bool f16 = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_F16");
        if (e && *e) return e[0] == '1';
#if defined(STRATA_Q4_LITE)
        return true;
#else
        return false;
#endif
    }();
    launch(f16 ? "df2_attn_f16" : "df2_attn", &pa, sizeof pa, grid((uint32_t) groups, (uint32_t) kDf2MaxChunks), 128, "attn_part", stream);
    PcSmall pc{};
    pc.mode = 7;
    pc.i0 = groups;
    pc.p[0] = pa.part;
    pc.p[1] = addr(xq, "attention");
    pc.p[2] = addr(xd, "attention");
    small(pc, grid((uint32_t) groups * 32 / 2), "attn_merge", stream);
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch,
                   bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch, causal);
}

// The BF16 K/V ring is CUDA's (sm_80+ tensor cores); here the ring stays FP32, as before it existed.
bool df2_bf16_ring_supported() { return false; }

void df2_rope_inv(float theta, double* inv, void* stream) {
    double h[64];
    for (int i = 0; i < 64; ++i) h[i] = std::pow((double) theta, -(double) (2 * i) / (double) kDf2Hd);
    if (strata::gpu::memcpy_async(inv, h, sizeof h, strata::gpu::kHostToDevice, (Stream) stream) != kSuccess ||
        strata::gpu::stream_synchronize((Stream) stream) != kSuccess)
        throw std::runtime_error("dflash2 rope_inv: upload failed");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    if (rows <= 0) return;
    PcSmall pc{};
    pc.mode = 8;
    pc.i0 = rows;
    pc.p[0] = addr(pos, "rope_table_inv");
    pc.p[1] = addr(inv, "rope_table_inv");
    pc.p[2] = addr(table, "rope_table_inv");
    small(pc, grid((uint32_t) (rows * 64 + 255) / 256), "rope_table_inv", stream);
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    PcSmall pc{};
    pc.mode = 9;
    pc.i0 = pos0;
    pc.i1 = rows;
    pc.p[0] = addr(pos, "iota_pos");
    small(pc, grid((uint32_t) (rows + 255) / 256), "iota_pos", stream);
}

namespace {
void tile(int mode, const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream, const char* what) {
    if (n_in % 512 != 0 || count % 2 != 0 || count > 0x7fffffffll) throw std::invalid_argument(std::string("dflash2 ") + what + ": unsupported shape");
    PcSmall pc{};
    pc.mode = mode;
    pc.i0 = n_in;
    pc.i1 = (int32_t) count;
    pc.p[0] = addr(blocks, what);
    pc.p[1] = addr(qs, what);
    pc.p[2] = addr(dpl, what);
    small(pc, grid((uint32_t) ((count / 2 + 255) / 256)), what, stream);
}
}  // namespace

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) { tile(10, blocks, qs, dpl, n_in, count, stream, "q8_tile"); }
void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) { tile(11, blocks, qs, dpl, n_in, count, stream, "q4_tile"); }

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream
#if defined(STRATA_Q4_LITE)
              , int ld   // floats from row to row (a padded Q4_0 draft head writes more rows than the vocabulary has); 0: n
#endif
) {
#if !defined(STRATA_Q4_LITE)
    constexpr int ld = 0;
#endif
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > 4096) throw std::invalid_argument("df2_topk: too many logits per row");
    if (rows <= 0) return;
    const uint32_t* cidx = scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK;
    PcTopk pc{};
    pc.mode = 0;
    pc.n = n;
    pc.rows = ld > 0 ? ld : n;
    pc.a = addr(logits, "topk");
    pc.b = addr(scratch, "topk");
    pc.c = addr(cidx, "topk");
    launch("df2_topk", &pc, sizeof pc, grid((uint32_t) rows, (uint32_t) kDf2TopBlocks), 256, "topk_part", stream);
    PcTopk pm{};
    pm.mode = 1;
    pm.a = pc.b;
    pm.b = pc.c;
    pm.has_map = idx_map != nullptr;
    pm.c = idx_map != nullptr ? addr(idx_map, "topk") : pc.c;
    pm.d = addr(val, "topk");
    pm.e = addr(tok, "topk");
    launch("df2_topk", &pm, sizeof pm, grid((uint32_t) rows), 256, "topk_merge", stream);
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    PcTopk pc{};
    pc.mode = 2;
    pc.rows = rows;
    pc.rank = rank;
    pc.q4 = cb_q4;
    pc.a = addr(hp, "select");
    pc.b = addr(unary, "select");
    pc.c = addr(tok, "select");
    pc.d = addr(pred_cb, "select");
    pc.e = addr(succ_cb, "select");
    pc.f = addr(anchor_tok, "select");
    const void* binds[2] = {out_tok, out_prob};   // host-mapped: bound, not addressed
    launch("df2_topk", &pc, sizeof pc, grid(1), 256, "select", stream, binds, 2);
}

// CUDA's pair scratch (its two-pass pair scores); this kernel scores in one pass and needs none.
void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
    (void) pair_scratch;
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4);
}

}  // namespace strata::kernels
