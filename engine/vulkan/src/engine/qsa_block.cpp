// src/engine/qsa_block.cpp - the QSA prompt's block selection on Vulkan: kernels::qsa_block_scores,
// qsa_block_scores_tc and qsa_block_topk over shaders/qsa_block.comp.
//
// qsa_select.cu's own fallback chain is what fixes the shapes here: `qsa_block_scores_tc` answers **false**
// (nothing launched) on a backend without mma.sync and TF32 - the caller then runs `qsa_block_scores`, the warp
// kernel, exactly as the CUDA's `if (!tp_call && (old_sel || !qsa_block_scores_tc(...)))` is written.  The
// tensor-core scorer and the register / wide / cluster top-k variants are documented as another summation order
// or "the same ids"; the warp scorer and the one-CTA radix select are the ones ported, so every id a caller gets
// here is the CUDA's base path bit for bit.
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

constexpr int IDX_DIM = 128, IDX_HEADS = 4, RB = 4, SCORE_WARPS = 8, TOPK_T = 256;

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "qsa_block") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan qsa block: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan qsa block: shader 'qsa_block' is not in the embedded set\n");
        std::exit(1);
    }
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) refuse(what, "a pointer is not a 4-byte aligned device allocation");
    return a;
}

struct PcBlock {
    int32_t mode;
    int32_t pad0;
    int64_t max_blocks;
    int64_t cap;
    uint64_t pooled, dead, q_idx, steps, dst;   // mode 1: `pooled` = the scores, `dst` = the ids
};
static_assert(sizeof(PcBlock) == 64, "qsa_block.comp's push block");

void geometry(const char* what, const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != RB)
        refuse(what, "unsupported indexer geometry (idx_dim 128, 4 indexer heads a block of 4)");
}

}  // namespace

// qsa_select.cu:2091, the warp kernel: 8 blocks a workgroup, one warp a block
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    const char* what = "qsa_block_scores";
    geometry(what, s);
    if (nq > 65535) refuse(what, "nq exceeds Vulkan's minimum grid-y bound (65535)");
    const int64_t reach = active_blocks > 0 ? active_blocks + 1 : max_blocks;
    // STRATA_VK_SEL_Q8 (read at each call; vk_qblock_test runs both): not set or 1 = mode 2, a warp a query and 8 blocks,
    // the query in registers (the same bits as mode 0, a warp a block that reads the query again for each block); 0 = mode 0.
    // 2026-12-22, Flash-Next IQ3_S, a 16,057-token prompt, "qsa select" summed, mode 0 -> 2: RX 7900 XTX 146 -> 123 ms,
    // RX 9070 XT 186 -> 163 ms (and with the topk's scans below: 103 and 139; HIP 0.2.37: 75 and 185).
    const char* q8 = std::getenv("STRATA_VK_SEL_Q8");
    const bool by8 = !(q8 != nullptr && q8[0] == '0');
    PcBlock pc{};
    pc.mode = by8 ? 2 : 0;
    pc.max_blocks = max_blocks;
    pc.pooled = addr(pooled, what);
    pc.dead = addr(dead, what);
    pc.q_idx = addr(q_idx, what);
    pc.steps = addr(steps, what);
    pc.dst = addr(scores, what);
    Grid g;
    g.x = static_cast<uint32_t>(by8 ? (reach + 8 * SCORE_WARPS - 1) / (8 * SCORE_WARPS) : (reach + SCORE_WARPS - 1) / SCORE_WARPS);
    g.y = static_cast<uint32_t>(nq);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{TOPK_T, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

// qsa_select.cu:2206, the tensor-core scorer: not this backend's kernel, and false is its answer where it does not
// apply (the caller then runs qsa_block_scores, bit for bit the CUDA's own fallback)
bool qsa_block_scores_tc(const float*, const float*, const float*, const int32_t*, int64_t nq, int64_t, const QsaShapes&,
                         float*, void*, int64_t) {
    return nq <= 0;   // "nothing to score" counts as handled; anything else declines
}

// qsa_select.cu:2913, the one-CTA weighted radix select: one workgroup a query
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t) {
    if (nq <= 0) return;
    const char* what = "qsa_block_topk";
    geometry(what, s);
    if (nq > 0x7FFFFFFFll) refuse(what, "nq is beyond the grid");
    // STRATA_VK_TOPK_SCAN (read at each call; vk_qblock_test runs both): not set or 1 = the digit search and the prefix
    // sums by workgroup scans (integers: the same ids), 0 = one invocation's serial loops
    const char* sc = std::getenv("STRATA_VK_TOPK_SCAN");
    PcBlock pc{};
    pc.mode = 1;
    pc.pad0 = (sc != nullptr && sc[0] == '0') ? 0 : 1;
    pc.max_blocks = max_blocks;
    pc.cap = cap;
    pc.pooled = addr(scores, what);   // the scores, in the slot mode 1 reads them from
    pc.steps = addr(steps, what);
    pc.dst = addr(ids, what);
    Grid g;
    g.x = static_cast<uint32_t>(nq);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{TOPK_T, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

// engine 0.2.37's SelectorOp overloads (qsa_select.hpp's last block): the verifier and the prompt pass their own
// immutable choices so a captured graph reads no environment.  Every choice in it picks between CUDA/HIP kernels that
// upstream documents as giving the same scores and the same ids as the warp scorer and qsa_block_topk_ref, which are
// the kernels this file ports, so the op chooses nothing here.  The old signatures stay: layer.cpp still calls them.
void qsa_block_scores(const operations::SelectorOp&, const float* pooled, const float* dead, const float* q_idx,
                      const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks) {
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}

void qsa_block_topk(const operations::SelectorOp&, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                    int64_t cap, const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
}

}  // namespace strata::kernels
