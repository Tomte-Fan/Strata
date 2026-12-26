// src/engine/native_qsa_indexer.cpp - native_qsa_indexer_append on Vulkan.
//
//   kernels/cuda/native_qsa_indexer.cu  native_qsa_indexer_append  shaders/indexer_append.comp
//
// The per-token append: the raw key goes to the tail, and a completed block is normed, gamma-scaled, rotated at
// the block's first cell and stored with the constant spare after it.  The position comes from DEVICE memory
// (`relative_pos_device` is the caller's step record), so the call captures.
//
// The launcher's validation is the CUDA file's, cause for cause: fixed geometry (idx_dim 128, block 4, n_rot
// 64), a positive bounded capacity, an aligned pos_base, positive finite epsilon, a valid scaling, non-null
// aligned spans and an explicit stream.  The analytic rotation is native_rope.cu's formula; with
// STRATA_ROPE_TABLE=1 the session's float64 table is used, which is the bit-exact path.
//
// The prompt's batch form (`native_qsa_indexer_append_batch`) is the same arithmetic in three launches: cell 0
// when the batch opens the sequence, the blocks this batch completes, and the raw tail - the CUDA's own order and
// its own block bounds, both derived here from p0 and n rather than passed.  `_steps` / `_steps_layers` stay
// named aborts; only the single-step append the decode path calls is ported.
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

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

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "indexer_append") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan indexer append: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan indexer append: shader 'indexer_append' is not in the embedded set\n");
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

// indexer_append.comp's push block, word for word (128 bytes: the whole Vulkan push-constant budget).
// `arg32` is mode 0's max_cells and modes 2/3's cell count; `pos_dev` is mode 0's position word and modes 2/3's
// p0 (the batch's first cell).  `tab_max > 0` is the table opt-in and its bound.
struct PcIndexer {
    int32_t mode, arg32, pos_base, tab_max;
    float epsilon;
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    int32_t pad0;
    uint64_t raw, pos_dev, gamma, tail, dead, pooled, block_pos, mtab, tab_cos, tab_sin;
};
static_assert(sizeof(PcIndexer) == 128, "indexer_append.comp's push block");
static_assert(sizeof(PcIndexer) == 128, "indexer_append.comp's push block");
static_assert((int) kStepPos == 0, "indexer_append.comp reads the step record's position");

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

}  // namespace

// native_qsa_indexer.cu:336 (the single-step form; the launcher's checks are :270-299's).
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s,
                               int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (stream == nullptr)
        throw std::invalid_argument("native QSA indexer requires an explicit stream");
    if (s.idx_dim != 128 || s.idx_block != 4 || s.n_rot != 64 || max_cells < 1 || max_cells > INT32_MAX ||
        pos_base < 0 || (pos_base % 4) != 0 || int64_t(pos_base) + max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive "
                                    "capacity/epsilon and a valid scaling");
    need(raw != nullptr && relative_pos_device != nullptr && gamma != nullptr && b.tail != nullptr &&
             b.dead != nullptr && b.pooled != nullptr && b.block_pos != nullptr,
         "native_qsa_indexer_append", "a buffer is null");

    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / 64.0f);
    const RopeKernelArgs k = scaling.kernel_args(64);
    const RopeTab tab = rope_table_for(scaling);
    const bool use_tab = tab.cos != nullptr && tab.sin != nullptr && tab.max_pos > 0;
    const int32_t* mtab = mrope_table();

    const PcIndexer pc{0,
                       static_cast<int32_t>(max_cells),
                       pos_base,
                       use_tab ? tab.max_pos : 0,
                       epsilon,
                       theta_scale,
                       k.freq_scale,
                       k.corr_low,
                       k.corr_high,
                       k.ext_factor,
                       k.attn_factor,
                       0,
                       addr(raw, "native_qsa_indexer_append"),
                       addr(relative_pos_device, "native_qsa_indexer_append"),
                       addr(gamma, "native_qsa_indexer_append"),
                       addr(b.tail, "native_qsa_indexer_append"),
                       addr(b.dead, "native_qsa_indexer_append"),
                       addr(b.pooled, "native_qsa_indexer_append"),
                       addr(b.block_pos, "native_qsa_indexer_append"),
                       mtab != nullptr ? addr(mtab, "native_qsa_indexer_append") : 0ull,
                       use_tab ? addr(tab.cos, "native_qsa_indexer_append") : 0ull,
                       use_tab ? addr(tab.sin, "native_qsa_indexer_append") : 0ull};
    Grid g;   // one block, 256 threads: the CUDA launcher's shape (128 key lanes + the spare warps)
    launched("native_qsa_indexer_append", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g,
                                                   Grid{256, 1, 1}));
}

// native_qsa_indexer.cu:270 - the verify window's multi-cell form (`append_body` in one launch): n_steps cells
// in sequence order, each reading pos_dev[i * pos_stride] and its 128 floats at raw + i * D.  ONE workgroup,
// deliberately: the tail and the shared value array carry from cell to cell, so the cells cannot run in
// parallel (CUDA's body loops, with a barrier between steps).
//
// The push block is at the Vulkan 128-byte ceiling, so the two extra words ride in `pad0`:
// (pos_stride << 8) | n_steps.  The host refuses a stride above 0xFFFFFF or a count above 255 rather than
// truncating them - T <= 16 and a stride in words is nowhere near either bound.
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device, int pos_stride,
                                     int n_steps, int32_t pos_base, const float* gamma, float epsilon,
                                     const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    if (stream == nullptr)
        throw std::invalid_argument("native QSA indexer requires an explicit stream");
    if (s.idx_dim != 128 || s.idx_block != 4 || s.n_rot != 64 || max_cells < 1 || max_cells > INT32_MAX ||
        pos_base < 0 || (pos_base % 4) != 0 || int64_t(pos_base) + max_cells > INT32_MAX ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive "
                                    "capacity/epsilon and a valid scaling");
    need(raw != nullptr && relative_pos_device != nullptr && gamma != nullptr && b.tail != nullptr &&
             b.dead != nullptr && b.pooled != nullptr && b.block_pos != nullptr,
         "native_qsa_indexer_append_steps", "a buffer is null");
    need(n_steps <= 0xFF, "native_qsa_indexer_append_steps", "n_steps exceeds the push block's 8-bit count");
    need(pos_stride >= 0 && pos_stride <= 0xFFFFFF, "native_qsa_indexer_append_steps",
         "pos_stride is negative or above the push block's 24-bit stride");

    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / 64.0f);
    const RopeKernelArgs k = scaling.kernel_args(64);
    const RopeTab tab = rope_table_for(scaling);
    const bool use_tab = tab.cos != nullptr && tab.sin != nullptr && tab.max_pos > 0;
    const int32_t* mtab = mrope_table();

    const PcIndexer pc{4,
                       static_cast<int32_t>(max_cells),
                       pos_base,
                       use_tab ? tab.max_pos : 0,
                       epsilon,
                       theta_scale,
                       k.freq_scale,
                       k.corr_low,
                       k.corr_high,
                       k.ext_factor,
                       k.attn_factor,
                       (pos_stride << 8) | n_steps,
                       addr(raw, "native_qsa_indexer_append_steps"),
                       addr(relative_pos_device, "native_qsa_indexer_append_steps"),
                       addr(gamma, "native_qsa_indexer_append_steps"),
                       addr(b.tail, "native_qsa_indexer_append_steps"),
                       addr(b.dead, "native_qsa_indexer_append_steps"),
                       addr(b.pooled, "native_qsa_indexer_append_steps"),
                       addr(b.block_pos, "native_qsa_indexer_append_steps"),
                       mtab != nullptr ? addr(mtab, "native_qsa_indexer_append_steps") : 0ull,
                       use_tab ? addr(tab.cos, "native_qsa_indexer_append_steps") : 0ull,
                       use_tab ? addr(tab.sin, "native_qsa_indexer_append_steps") : 0ull};
    Grid g;   // one workgroup: the cells are sequential (the tail carries), as CUDA loops them
    launched("native_qsa_indexer_append_steps", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0,
                                                         g, Grid{256, 1, 1}));
}



// native_qsa_indexer.cu:301 - the commit's append of the same window rows into several QSA layers, as
// `append_layers` runs it: layer i reads raw0 + i * raw_stride, its tail is first restored from tail_src[i]
// when that is set, and then the body runs.  THIS PORT DOES IT AS A LOOP of the single-layer steps call, which
// is what the header's contract names ("Bitwise the per-layer calls"): the batched launch exists to save
// launches (its own comment calls it engine-latency), and the loop is the arithmetic it reproduces.  The
// restore is the runtime's copy (device -> device here; a pinned host snapshot works the same way), as the old
// copy_from_mapped path did before the layers form existed.
void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (n_layers > QsaIndexerLayers::kMax)
        throw std::invalid_argument("native QSA indexer (layers): more layers than QsaIndexerLayers::kMax");
    for (int i = 0; i < n_layers; ++i) {
        if (layers.gamma[i] == nullptr || layers.tail[i] == nullptr || layers.dead[i] == nullptr ||
            layers.pooled[i] == nullptr || layers.block_pos[i] == nullptr)
            throw std::invalid_argument("native QSA indexer (layers): a layer buffer is null");
        if (layers.tail_src[i] != nullptr) {
            const Error e = memcpy_async(layers.tail[i], layers.tail_src[i], size_t(3) * 128u * sizeof(float),
                                         strata::gpu::kCopyDefault, (Stream) stream);
            if (e != kSuccess)
                throw std::runtime_error("native QSA indexer (layers): the tail restore copy failed");
        }
        const QsaIndexerBuffers b{layers.tail[i], layers.dead[i], layers.pooled[i], layers.block_pos[i]};
        native_qsa_indexer_append_steps(raw0 + size_t(i) * size_t(raw_stride), relative_pos_device, pos_stride,
                                        n_steps, pos_base, layers.gamma[i], epsilon, b, s, max_cells, scaling, stream);
    }
}

// The batch window's append (--parallel): one slot's indexer buffers and a run of rows per group, optionally with the
// slot's own positions (pos_ptr) and a tail to put back first (tail_src).  CUDA walks the groups inside one launch;
// here each run is its own multi-cell dispatch over that slot's buffers, which do not overlap another slot's.
void native_qsa_indexer_append_groups(const float* raw, const int32_t* pos, int pos_stride, const float* gamma,
                                      float epsilon, const QsaIndexerAppendGroups& groups, const QsaShapes& s,
                                      const RopeScaling& scaling, void* stream) {
    if (groups.ng < 1) return;
    if (stream == nullptr || groups.ng > QsaIndexerAppendGroups::kMax)
        throw std::invalid_argument("native QSA indexer (groups): no stream, or more groups than kMax");
    for (int i = 0; i < groups.ng; ++i) {
        const auto& g = groups.group[i];
        const int32_t* gpos = g.pos_ptr != nullptr ? g.pos_ptr
                                                   : (pos != nullptr ? pos + size_t(g.first) * size_t(pos_stride) : nullptr);
        const int gstride = g.pos_ptr != nullptr ? 1 : pos_stride;
        if (g.first < 0 || g.ntok < 1 || gpos == nullptr || (g.ntok > 1 && gstride <= 0))
            throw std::invalid_argument("native QSA indexer (groups): bad row range or missing positions");
        if (g.buffers.page_table != nullptr)
            throw std::invalid_argument("native QSA indexer (groups): the paged index pool (STRATA_SHARED_IDX_POOL) "
                                        "is not on the Vulkan engine");
        if (g.tail_src != nullptr &&
            memcpy_async(g.buffers.tail, g.tail_src, size_t(3) * 128u * sizeof(float), strata::gpu::kCopyDefault,
                         (Stream) stream) != kSuccess)
            throw std::runtime_error("native QSA indexer (groups): the tail restore copy failed");
        native_qsa_indexer_append_steps(raw + size_t(g.first) * 128u, gpos, gstride, g.ntok, 0, gamma, epsilon,
                                        g.buffers, s, g.max_cells, scaling, stream);
    }
}

// native_qsa_indexer.cu:341 - the prompt's batch append: cell 0 (when the batch starts the sequence), the blocks
// this batch completes, then the raw tail.  The CUDA's three launches, its own order.
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    if (stream == nullptr) throw std::invalid_argument("native QSA indexer requires an explicit stream");
    if (s.idx_dim != 128 || s.idx_block != 4 || s.n_rot != 64 || max_cells < 1 || max_cells > INT32_MAX ||
        p0 < 0 || p0 + n > max_cells || p0 + n > INT32_MAX || pos_base < 0 || (pos_base % 4) != 0 ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, a batch inside the capacity, an "
                                    "aligned position base, positive epsilon and a valid scaling");
    need(raw != nullptr && gamma != nullptr && b.tail != nullptr && b.dead != nullptr && b.pooled != nullptr &&
             b.block_pos != nullptr,
         "native_qsa_indexer_append_batch", "a buffer is null");

    const float theta_scale = std::pow((float) scaling.freq_base, -2.0f / 64.0f);
    const RopeKernelArgs k = scaling.kernel_args(64);
    const RopeTab tab = rope_table_for(scaling);
    const bool use_tab = tab.cos != nullptr && tab.sin != nullptr && tab.max_pos > 0;
    const int32_t* mtab = mrope_table();

    PcIndexer pc{};
    pc.arg32 = static_cast<int32_t>(n);
    pc.pos_base = pos_base;
    pc.tab_max = use_tab ? tab.max_pos : 0;
    pc.epsilon = epsilon;
    pc.theta_scale = theta_scale;
    pc.freq_scale = k.freq_scale;
    pc.corr_low = k.corr_low;
    pc.corr_high = k.corr_high;
    pc.ext_factor = k.ext_factor;
    pc.mscale = k.attn_factor;
    pc.raw = addr(raw, "native_qsa_indexer_append_batch");
    pc.pos_dev = static_cast<uint64_t>(p0);   // modes 2 / 3 read p0 from this slot, it is not a pointer here
    pc.gamma = addr(gamma, "native_qsa_indexer_append_batch");
    pc.tail = addr(b.tail, "native_qsa_indexer_append_batch");
    pc.dead = addr(b.dead, "native_qsa_indexer_append_batch");
    pc.pooled = addr(b.pooled, "native_qsa_indexer_append_batch");
    pc.block_pos = addr(b.block_pos, "native_qsa_indexer_append_batch");
    pc.mtab = mtab != nullptr ? addr(mtab, "native_qsa_indexer_append_batch") : 0ull;
    pc.tab_cos = use_tab ? addr(tab.cos, "native_qsa_indexer_append_batch") : 0ull;
    pc.tab_sin = use_tab ? addr(tab.sin, "native_qsa_indexer_append_batch") : 0ull;

    const char* what = "native_qsa_indexer_append_batch";
    auto run = [&](int32_t mode, Grid g) {
        pc.mode = mode;
        launched(what, dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
    };

    // 1. cell 0, when the batch opens the sequence
    if (p0 == 0) {
        Grid g;
        run(1, g);
    }
    // 2. the blocks whose last cell (R b + R - 1) lies in [p0, p0 + n): the CUDA's own bounds
    const int64_t first = p0 <= int64_t(s.idx_block) - 1 ? 0 : (p0 - (s.idx_block - 1) + s.idx_block - 1) / s.idx_block;
    const int64_t hi = p0 + n - 1 >= s.idx_block - 1 ? (p0 + n - 1 - (s.idx_block - 1)) / s.idx_block : -1;
    if (hi >= first) {
        Grid g;
        g.x = static_cast<uint32_t>(hi - first + 1);
        run(2, g);
    }
    // 3. the raw tail: R - 1 slots
    {
        Grid g;
        g.x = static_cast<uint32_t>(s.idx_block - 1);
        run(3, g);
    }
}

}  // namespace strata::kernels
