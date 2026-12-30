// src/engine/kv_q8.cpp - the int8 KV cache's append and gather on Vulkan.
//
//   kernels/cuda/kv_q8.cu  kv_append_q8_step   shaders/kv_q8.comp mode 0
//   kernels/cuda/kv_q8.cu  kv_append_q8_steps  shaders/kv_q8.comp mode 0 with a token dimension
//   kernels/cuda/kv_q8.cu  kv_append_q8_groups one kv_append_q8_steps dispatch per slot
//   kernels/cuda/kv_q8.cu  kv_gather_q8_step   shaders/kv_q8.comp mode 1
//
// These are the calls the canonical decode step makes for an int8 KV cache: the
// writer quantizes this token's K and V into the paged pool, the reader dequantizes a selected set of cells
// back to the fp16 scratch attention already reads.  Both take their position / width from `step` in DEVICE
// memory, so both are capturable - the reason the step entry points exist (qsa.hpp's five-entry-point note).
// `kv_append_q8_steps` is the verify window's multi-cell twin: token j reads step + j * step_stride and its
// rows at kcur / vcur + j * cur_stride, and the single call is the same dispatch with one token and zero
// strides (the CUDA kernel's MULTI template argument, kept as one transcription).
// The q4 twin, the FP16 pair (`kv_append_step` / `kv_gather_step`) and the stream/ring family are not
// ported here, answered by name in stubs_generated.inc.
//
// What this port keeps from CUDA, and why it is not a simplification:
//
//   * the block arithmetic is the writer's, operation for operation: max |x| over 64 values, scale =
//     f16(amax / 127), quantize against the STORED scale, RNE, clamp to [-127, 127], code = (int8_t) q.  The
//     host gate compares the bytes, not a tolerance (as the mmvq test does).
//   * `kv_append_q8_step` writes the VRAM pool only when the cell's page is resident (`table[pos/page_size]
//     >= 0`); a negative page is KV streaming's "not resident" and writes nothing, exactly as CUDA.
//   * the gather reads the REAL width from step[kStepWidth] while the grid is sized by the caller's capacity,
//     so a captured launch never shrinks (qsa.hpp's capacity rule).  Invocations past the width return.
//
// Two shape rules are this backend's, not CUDA's:
//
//   * head_dim must be a multiple of 128 (64 in CUDA).  The scale run of one row must start on a 32-bit word
//     because the shader writes fp16 scales as whole words - the alternative is a read-modify-write between
//     two rows for a 64-wide head, i.e. a race whose failure is a wrong scale now and then.  The compiled
//     geometry is 256, and 128 is covered by the gate; 64 would need a 16-bit store this shader cannot spell
//     portably, so it is refused loudly rather than run wrong.
//   * all of one head's 64-value groups are one workgroup (<= 256 lanes), so head_dim is capped at 256.
//
// A populated `KvHostPools` is KV streaming's host copy (`kv_stream.hpp`): the append writes the cell there too, in
// the identity layout, and the VRAM page only when its block is resident - as the CUDA kernels do.
#include "strata/kernels/kv_q8.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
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
        if (std::strcmp(shader_info(i).name, "kv_q8") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan kv_q8: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan kv_q8: shader 'kv_q8' is not in the embedded set\n");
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

// kv_q8.comp's push block, word for word.
struct PcKv {
    int32_t mode, n_head_kv, head_dim, page_size, groups, step_stride, cur_stride, n_cols;
    uint64_t k_q, v_q, k_scale, v_scale, table;
    uint64_t b0, b1, b2, b3;
    uint64_t h_v, h_ks, h_vs;   // append: the host copy's other arrays (b3 its k codes / k_pool)
};
static_assert(sizeof(PcKv) == 128, "kv_q8.comp's push block");
// kv_q8.comp cannot include qsa.hpp, so its #define constants are pinned here.
static_assert((int) kStepPos == 0 && (int) kStepWidth == 3, "kv_q8.comp's STEP_POS / STEP_WIDTH");

// kv_q8.cu's validate(), plus the two shape rules this shader needs (see the file header).
void validate(const QsaShapes& s, const char* what) {
    need(s.head_dim % KV_Q8_GROUP == 0 && s.n_head_kv > 0 && s.page_size > 0, what,
         "head_dim must be a multiple of 64, n_head_kv and page_size must be positive");
    need(s.head_dim >= 128 && s.head_dim <= 256 && (s.head_dim % 128) == 0, what,
         "head_dim must be 128 or 256 on this backend (a row's fp16 scale run must start on a word, and one "
         "workgroup holds a head's 64-value groups)");
    need(uint64_t(s.n_head_kv) <= 65535ull, what, "n_head_kv exceeds Vulkan's minimum grid-x bound (65535)");
}

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

// KV streaming's host copy (kv_stream.hpp): every append also writes the cell into it, identity layout.  Its arrays
// are pinned host memory the driver allocated (cudaHostAlloc), read here through their device addresses; device
// memory (the prompt path's staging pool) is taken as it is.
uint64_t host_array(const void* p, const char* what) {
    uint64_t a = 0, room = 0;
    if (host_device_address(p, &a, &room) || device_address(p, &a)) {
        need((a % 4) == 0, what, "a host K/V array is not 4-byte aligned");
        return a;
    }
    need(false, what, "the K/V host copy is not driver-allocated pinned memory or device memory");
    return 0;
}

// fills pc.b3 / h_v / h_ks / h_vs from a populated host copy (int8: codes and scales; fp16: the two pools)
void host_copy(PcKv& pc, const KvHostPools* host, bool int8, const char* what) {
    if (host == nullptr || !host->present()) return;
    if (int8) {
        need(host->k_q && host->v_q && host->k_scale && host->v_scale, what, "the int8 host copy is incomplete");
        pc.b3 = host_array(host->k_q, what);
        pc.h_v = host_array(host->v_q, what);
        pc.h_ks = host_array(host->k_scale, what);
        pc.h_vs = host_array(host->v_scale, what);
    } else {
        need(host->k_pool && host->v_pool, what, "the fp16 host copy is incomplete");
        pc.b3 = host_array(host->k_pool, what);
        pc.h_v = host_array(host->v_pool, what);
    }
}

void check_ptrs(const char* what, std::initializer_list<const void*> ptrs) {
    for (const void* p : ptrs) need(p != nullptr, what, "a buffer is null");
}

}  // namespace

// kv_q8.cu:182 - one dispatch, one workgroup per (KV head, token, K-or-V).  The single call is n_tok = 1 with
// both strides 0, which is what makes kv_append_q8_steps the same transcription rather than a second one.
void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8_step");
    check_ptrs("kv_append_q8_step", {k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur});
    PcKv pc{0,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  (int32_t) (s.head_dim / KV_Q8_GROUP),
                  0,
                  0,
                  0,
                  addr(k_q, "kv_append_q8_step"),
                  addr(v_q, "kv_append_q8_step"),
                  addr(k_scale, "kv_append_q8_step"),
                  addr(v_scale, "kv_append_q8_step"),
                  addr(page_table, "kv_append_q8_step"),
                  addr(step, "kv_append_q8_step"),
                  addr(kcur, "kv_append_q8_step"),
                  addr(vcur, "kv_append_q8_step"),
                  0ull};
    host_copy(pc, host, true, "kv_append_q8_step");
    Grid g;
    g.x = static_cast<uint32_t>(s.n_head_kv);
    g.y = 2;   // K then V, as CUDA's blockIdx.z
    launched("kv_append_q8_step", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g,
                                           Grid{256, 1, 1}));
}

// kv_q8.cu:193 - the window's multi-cell form: token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride.  One dispatch, grid.y = 2 * n_tok, every token's cells distinct.
void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8_steps");
    if (n_tok < 1) return;
    check_ptrs("kv_append_q8_steps", {k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur});
    need(step_stride >= 0 && cur_stride >= 0, "kv_append_q8_steps", "a negative token stride is not a layout");
    need(n_tok <= 32767, "kv_append_q8_steps", "2 * n_tok exceeds Vulkan's minimum grid-y bound (65535)");
    PcKv pc{0,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  (int32_t) (s.head_dim / KV_Q8_GROUP),
                  step_stride,
                  cur_stride,
                  0,
                  addr(k_q, "kv_append_q8_steps"),
                  addr(v_q, "kv_append_q8_steps"),
                  addr(k_scale, "kv_append_q8_steps"),
                  addr(v_scale, "kv_append_q8_steps"),
                  addr(page_table, "kv_append_q8_steps"),
                  addr(step, "kv_append_q8_steps"),
                  addr(kcur, "kv_append_q8_steps"),
                  addr(vcur, "kv_append_q8_steps"),
                  0ull};
    host_copy(pc, host, true, "kv_append_q8_steps");
    Grid g;
    g.x = static_cast<uint32_t>(s.n_head_kv);
    g.y = static_cast<uint32_t>(2 * n_tok);
    launched("kv_append_q8_steps", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g,
                                           Grid{256, 1, 1}));
}

// The batch window's append (--parallel): each group is another slot's pools and a run of rows in the shared input.
// CUDA walks the groups inside one launch; here each run is its own multi-cell dispatch.  The stores are the same, as
// the slots' pools do not overlap (the caller checks it).
void kv_append_q8_groups(const KvAppendQ8Groups& groups, const int32_t* step, int step_stride, const float* kcur,
                         const float* vcur, int cur_stride, int n_tok, const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q8_groups");
    if (n_tok < 1 || groups.ng < 1) return;
    need(groups.ng <= kKvAppendMaxGroups, "kv_append_q8_groups", "more groups than kKvAppendMaxGroups");
    check_ptrs("kv_append_q8_groups", {step, kcur, vcur});
    for (int i = 0; i < groups.ng; ++i) {
        const auto& g = groups.group[i];
        need(g.first >= 0 && g.ntok >= 0 && g.first + g.ntok <= n_tok, "kv_append_q8_groups",
             "a group's rows are outside the window");
        kv_append_q8_steps(g.k_q, g.v_q, g.k_scale, g.v_scale, g.page_table, step + (size_t) g.first * step_stride,
                           step_stride, kcur + (size_t) g.first * cur_stride, vcur + (size_t) g.first * cur_stride,
                           cur_stride, g.ntok, s, stream, &g.host);
    }
}

// kv_q8.cu:205 - one invocation per 4 values of one cell and head; the grid is the capacity, the count is in
// step[kStepWidth].
void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8_step");
    if (max_ids <= 0) return;
    check_ptrs("kv_gather_q8_step", {k_q, v_q, k_scale, v_scale, page_table, ids, step, k_scratch, v_scratch});
    const uint64_t per = uint64_t(s.head_dim) / 4;
    const uint64_t total = uint64_t(max_ids) * uint64_t(s.n_head_kv) * per;
    need(total <= 0xFFFFFFFFull, "kv_gather_q8_step", "max_ids * n_head_kv * head_dim/4 exceeds a 32-bit index");
    const PcKv pc{1,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  (int32_t) (s.head_dim / KV_Q8_GROUP),
                  0,   // step_stride: the gather does not read a per-token step record
                  0,   // cur_stride (unused by the gather)
                  0,
                  addr(k_q, "kv_gather_q8_step"),
                  addr(v_q, "kv_gather_q8_step"),
                  addr(k_scale, "kv_gather_q8_step"),
                  addr(v_scale, "kv_gather_q8_step"),
                  addr(page_table, "kv_gather_q8_step"),
                  addr(ids, "kv_gather_q8_step"),
                  addr(step, "kv_gather_q8_step"),
                  addr(k_scratch, "kv_gather_q8_step"),
                  addr(v_scratch, "kv_gather_q8_step")};
    Grid g;
    g.x = static_cast<uint32_t>((total + 255) / 256);
    launched("kv_gather_q8_step", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g,
                                           Grid{256, 1, 1}));
}

// qsa.cu:595 - the FP16 pools' writer (the DEFAULT --kv format).  One thread a (head, dim) element of this cell;
// the grid is the head x dim count, which is a constant, and the position comes from `step` so it captures.
void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream, const KvHostPools* host,
                    memory::KvFormat storage) {
    validate(s, "kv_append_step");
    need(storage == memory::KvFormat::Fp16, "kv_append_step", "the Vulkan engine stores the FP16 pools only (--kv fp16 or int8)");
    check_ptrs("kv_append_step", {k_pool, v_pool, page_table, step, kcur, vcur});
    const int64_t n = int64_t(s.n_head_kv) * int64_t(s.head_dim);
    need(n > 0 && n <= 0xFFFFFFFFll, "kv_append_step", "the cell element count exceeds a 32-bit index");
    PcKv pc{2,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  0,
                  0,
                  0,
                  (int32_t) n,
                  addr(k_pool, "kv_append_step"),
                  addr(v_pool, "kv_append_step"),
                  0ull,
                  0ull,
                  addr(page_table, "kv_append_step"),
                  addr(step, "kv_append_step"),
                  addr(kcur, "kv_append_step"),
                  addr(vcur, "kv_append_step"),
                  0ull};
    host_copy(pc, host, false, "kv_append_step");
    Grid g;
    g.x = static_cast<uint32_t>((n + 255) / 256);
    launched("kv_append_step", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// qsa.hpp: "bitwise the same stores as n_tokens calls to kv_append_step" - and so it is, one call a token (the
// verify window's few rows; what this build ran before the batched form existed).
void kv_append_steps(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* steps, int step_stride,
                     const float* kcur, const float* vcur, int cur_stride, int n_tokens, const QsaShapes& s, void* stream,
                     const KvHostPools* host, memory::KvFormat storage) {
    for (int j = 0; j < n_tokens; ++j)
        kv_append_step(k_pool, v_pool, page_table, steps + (size_t) j * step_stride, kcur + (size_t) j * cur_stride,
                       vcur + (size_t) j * cur_stride, s, stream, host, storage);
}

// qsa.cu:646 - the FP16 reader: a uint2 copy of `step[kStepWidth]` selected cells into the fp16 scratch.  The grid
// is the capacity and the real count is on the device, so a captured launch never shrinks.
void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
                    const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                    uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_step");
    if (max_ids <= 0) return;
    check_ptrs("kv_gather_step", {k_pool, v_pool, page_table, ids, step, k_scratch, v_scratch});
    const uint64_t per = uint64_t(s.head_dim) / 4;
    const uint64_t total = uint64_t(max_ids) * uint64_t(s.n_head_kv) * per;
    need(total <= 0xFFFFFFFFull, "kv_gather_step", "max_ids * n_head_kv * head_dim/4 exceeds a 32-bit index");
    const PcKv pc{3,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  0,
                  0,
                  0,
                  0,
                  addr(k_pool, "kv_gather_step"),
                  addr(v_pool, "kv_gather_step"),
                  0ull,
                  0ull,
                  addr(page_table, "kv_gather_step"),
                  addr(ids, "kv_gather_step"),
                  addr(step, "kv_gather_step"),
                  addr(k_scratch, "kv_gather_step"),
                  addr(v_scratch, "kv_gather_step")};
    Grid g;
    g.x = static_cast<uint32_t>((total + 255) / 256);
    launched("kv_gather_step", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

}  // namespace strata::kernels
