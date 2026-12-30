// src/engine/qsa_chain.cpp - the QSA decode chain's selection, window and output gates on Vulkan:
// the small kernels between the KV gather and the attention output.
//
//   verify_kernels.cu  window_ids, window_ids_floor(s) shaders/window_ids.comp
//   qsa.cu             qsa_index_step                 shaders/qsa_index.comp
//   qsa.cu             qsa_gate_apply_f32            shaders/qsa_gate.comp mode 0
//   native_qsa.cu      native_qsa_gate_apply         shaders/qsa_gate.comp mode 1
//
// Every per-token count comes from `step` in DEVICE memory and every grid is a constant capacity, so the whole
// chain captures (qsa.hpp's note).  window_ids writes back a width into its own step record; qsa_index returns
// for a pooled block past n_bid; the gates are plain per-element maps.
//
// Numerics, per kernel:
//   * qsa_index computes the dots in DOUBLE (`__dmul_rn`/`__dadd_rn` in CUDA).  The shader's doubles are
//     `precise`, so a product cannot be contracted into a sum and the 32-lane XOR reduction is the CUDA tree.
//   * qsa_gate_apply_f32 does the sigmoid and the multiply in double and narrows once; fp64_exp.glsl writes the
//     double exp from arithmetic because this front-end has none.
//   * native_qsa_gate_apply uses float `expf` and float arithmetic, as native_qsa.cu's `gate` does.  It keeps
//     CUDA's argument contract and throws `std::invalid_argument` for a null stream (the layer catches it).
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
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
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan qsa: %s\n", err.c_str());
            std::exit(1);
        }
        cache.emplace(name, p);
        return p;
    }
    std::fprintf(stderr, "vulkan qsa: shader '%s' is not in the embedded set\n", name);
    std::exit(1);
}

void need(bool ok, const char* what, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s: %s\n", what, why);
        std::exit(1);
    }
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    need(device_address(p, &a), what, "the buffer is not a live device allocation with a device address");
    need((a % 4) == 0, what, "the buffer address is not 4-byte aligned");
    return a;
}

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

struct PcWindow {
    int32_t mode, window, n, pad0;
    uint64_t steps, ids, floor_cell;
    int64_t stride;
    int32_t pad1;
};
static_assert(sizeof(PcWindow) == 56, "window_ids.comp's push block");

struct PcIndex {
    int32_t idx_n_head, idx_dim, idx_block, pad0;
    uint64_t pooled, q_idx, bias, cell_scores, step;
};
static_assert(sizeof(PcIndex) == 56, "qsa_index.comp's push block");

struct PcTopk {
    uint64_t scores, step, ids;
};
static_assert(sizeof(PcTopk) == 24, "qsa_topk.comp's push block");

struct PcGate {
    int32_t mode, n_head, head_dim, pad0;
    uint64_t attn, q_full, dst;
};
static_assert(sizeof(PcGate) == 40, "qsa_gate.comp's push block");

// mode: 0 window_ids, 1 one floor (floor_cell[0]), 2 a floor per query (floor_cell[q])
void window_ids_impl(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                     int32_t mode, void* stream, const char* what) {
    if (n <= 0) return;
    need(steps != nullptr && ids != nullptr, what, "a buffer is null");
    need(n <= 65535, what, "n exceeds Vulkan's minimum grid-y bound (65535)");
    need(ids_stride >= 0 && uint64_t(n - 1) * uint64_t(ids_stride) + 32768u <= 0xFFFFFFFFull, what,
         "ids rows exceed a 32-bit index");
    need((mode == 0) == (floor_cell == nullptr), what, "the floor cell is null");
    const PcWindow pc{mode,
                      window,
                      n,
                      0,
                      addr(steps, what),
                      addr(ids, what),
                      floor_cell == nullptr ? 0ull : addr(floor_cell, what),
                      ids_stride,
                      0};
    Grid g;
    g.x = 8;
    g.y = static_cast<uint32_t>(n);
    launched(what, dispatch((Stream) stream, module_pipe("window_ids"), &pc, sizeof pc, nullptr, 0, g,
                            Grid{256, 1, 1}));
}

void qsa_gate(int32_t mode, const float* attn, const float* q_full, float* out, int64_t n_head, int64_t head_dim,
              void* stream, const char* what) {
    need(n_head > 0 && head_dim > 0, what, "n_head and head_dim must be positive");
    need(attn != nullptr && q_full != nullptr && out != nullptr, what, "a buffer is null");
    const uint64_t n = uint64_t(n_head) * uint64_t(head_dim);
    need(n <= 0xFFFFFFFFull, what, "n_head * head_dim exceeds a 32-bit index");
    const PcGate pc{mode,
                    static_cast<int32_t>(n_head),
                    static_cast<int32_t>(head_dim),
                    0,
                    addr(attn, what),
                    addr(q_full, what),
                    addr(out, what)};
    Grid g;
    g.x = static_cast<uint32_t>((n + 255) / 256);
    launched(what, dispatch((Stream) stream, module_pipe("qsa_gate"), &pc, sizeof pc, nullptr, 0, g,
                            Grid{256, 1, 1}));
}

}  // namespace

// verify_kernels.cu:1100
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_impl(steps, n, window, ids, ids_stride, nullptr, 0, stream, "window_ids");
}

// verify_kernels.cu:1122
void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride,
                      const int32_t* floor_cell, void* stream) {
    need(floor_cell != nullptr, "window_ids_floor", "the floor cell is null");
    window_ids_impl(steps, n, window, ids, ids_stride, floor_cell, 1, stream, "window_ids_floor");
}

// verify_kernels.cu:2141 - the MTP draft batch: each query's own floor (its session's KVA cell floor)
void window_ids_floors(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride,
                       const int32_t* floor_cells, void* stream) {
    need(floor_cells != nullptr, "window_ids_floors", "the floor cells are null");
    window_ids_impl(steps, n, window, ids, ids_stride, floor_cells, 2, stream, "window_ids_floors");
}

// qsa.cu:608 - one workgroup per pooled block, one warp per indexer head, the grid a constant capacity.
void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream) {
    need(s.idx_n_head == 4 && s.idx_dim > 0 && s.idx_block > 0, "qsa_index_step",
         "this port is compiled for the pack's four indexer heads and a positive dim/block");
    need(max_blocks > 0, "qsa_index_step", "max_blocks must be positive");
    need(pooled != nullptr && q_idx != nullptr && step != nullptr && cell_scores != nullptr, "qsa_index_step",
         "a buffer is null");
    need(uint64_t(max_blocks) <= 0xFFFFFFFFull, "qsa_index_step", "max_blocks exceeds the grid bound");
    const PcIndex pc{static_cast<int32_t>(s.idx_n_head),
                     static_cast<int32_t>(s.idx_dim),
                     static_cast<int32_t>(s.idx_block),
                     0,
                     addr(pooled, "qsa_index_step"),
                     addr(q_idx, "qsa_index_step"),
                     bias != nullptr ? addr(bias, "qsa_index_step") : 0ull,
                     addr(cell_scores, "qsa_index_step"),
                     addr(step, "qsa_index_step")};
    Grid g;
    g.x = static_cast<uint32_t>(max_blocks);
    launched("qsa_index_step", dispatch((Stream) stream, module_pipe("qsa_index"), &pc, sizeof pc, nullptr, 0, g,
                                        Grid{128, 1, 1}));
}

// qsa.cu:622 - one 256-thread block selects width cells of the step's n_kv scores, ties by lowest index.
void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step, int32_t* ids,
                   void* stream) {
    need(cell_scores != nullptr && step != nullptr && ids != nullptr, "topk_512_step", "a buffer is null");
    const int64_t width_max = qsa_selection_width(kTopkMaxCells, s);
    need(cap >= width_max, "topk_512_step", "cap is below the largest possible selection width");
    const PcTopk pc{addr(cell_scores, "topk_512_step"), addr(step, "topk_512_step"), addr(ids, "topk_512_step")};
    Grid g;   // one block, already constant
    launched("topk_512_step", dispatch((Stream) stream, module_pipe("qsa_topk"), &pc, sizeof pc, nullptr, 0, g,
                                       Grid{256, 1, 1}));
}

// qsa.cu:803 - the double sigmoid and multiply, narrowed once.
void qsa_gate_apply_f32(const float* attn, const float* q_full, const QsaShapes& s, float* out, void* stream) {
    qsa_gate(0, attn, q_full, out, s.n_head, s.head_dim, stream, "qsa_gate_apply_f32");
}

// native_qsa.cu:160 - the native float gate; CUDA's argument contract throws for a null stream.
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output, int n_head, int head_dim,
                           void* stream) {
    if (stream == nullptr) throw std::invalid_argument("native QSA requires a stream");
    if (attn == nullptr || q_full == nullptr || output == nullptr)
        throw std::invalid_argument("native QSA requires non-null buffers");
    qsa_gate(1, attn, q_full, output, n_head, head_dim, stream, "native_qsa_gate_apply");
}

}  // namespace strata::kernels
