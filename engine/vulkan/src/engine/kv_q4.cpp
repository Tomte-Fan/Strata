// src/engine/kv_q4.cpp - the Q4_0 KV cache and its Hadamard rotation on Vulkan.
//
//   kernels/cuda/kv_q4.cu  kv_append_q4_step   shaders/kv_q4.comp mode 0
//   kernels/cuda/kv_q4.cu  kv_gather_q4_step   shaders/kv_q4.comp mode 1
//   kernels/cuda/kv_q4.cu  fwht256_cuda        shaders/fwht256.comp
//
// The q4 twin of kv_q8.cpp: the append quantizes a (already rotated) cell into ggml's q4_0 blocks, the gather
// dequantizes selected cells into the fp16 scratch, and fwht256_cuda is the orthonormal 256-point Hadamard
// transform the `--kv q4_0` and K8V4 modes put around K/V, the query and the attention output.  Both the
// position and the width come from `step` in DEVICE memory, so the pair captures.
//
// The block format is 18 packed bytes (2-byte fp16 scale + 16 code bytes), so a pool's bytes are not word
// aligned and two blocks share a word.  CUDA writes one u16 and one u8 per lane; this front-end has no 8/16-bit
// storage, so the shader writes bytes as AND/OR atomics on the containing word (see the shader's header).  The
// pools are therefore descriptor bindings at offset 0, with the pool's byte offset in a push constant - the
// same reason `buffer_base` exists.
//
// The arithmetic is kv_q4.cu's, operation for operation:
//   * q4_group's tie-broken amax (largest |x|, then largest value) over the 32-lane subgroup, so every lane
//     of a block agrees on d - a plain `a > amax` could leave opposite signs and two scales for one block;
//   * d = mval / -8, q = trunc(fma(x, 1/d, 8.5)) clamped to [0, 15], element t low, t+16 high;
//   * the gather reads the same nibbles back and stores fp16 (q - 8) * d into the scratch.
//
// A populated `KvHostPools` (KV streaming's pinned host mirror) is refused with a message; the engine's
// default `&st.host` with null pointers is accepted.  `kv_append_q4_steps` is the window's multi-cell twin
// (token j reads step + j * step_stride and its rows at j * n_head_kv * head_dim, as the CUDA kernel's own
// step_off); the single call is that dispatch with one token and a zero stride.  The prompt batch
// `kv_append_q4` stays a named abort.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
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
            std::fprintf(stderr, "vulkan kv_q4: %s\n", err.c_str());
            std::exit(1);
        }
        cache.emplace(name, p);
        return p;
    }
    std::fprintf(stderr, "vulkan kv_q4: shader '%s' is not in the embedded set\n", name);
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

// The pool's base (the descriptor's offset-0 view) and its byte offset.  The pool itself is a device
// allocation or a slice of one; a pinned host pointer is not a pool here (the host mirror is refused).
const void* pool_base(const void* p, uint32_t* off, const char* what) {
    const void* base = nullptr;
    uint64_t o = 0;
    need(buffer_base(p, &base, &o), what, "the q4 pool is not in a device or pinned-host allocation");
    need(o <= 0xFFFFFFFFull, what, "the q4 pool's byte offset exceeds a 32-bit index");
    need((o % 4) == 0, what, "the q4 pool's byte offset is not 4-byte aligned");
    *off = static_cast<uint32_t>(o);
    return base;
}

// kv_q4.comp's push block, word for word (80 bytes).
struct PcQ4 {
    int32_t mode, n_head_kv, head_dim, page_size, blocks, step_stride, planes, pad0;
    uint32_t k_off, v_off;
    uint64_t table, b0, b1, b2, b3;
};
static_assert(sizeof(PcQ4) == 80, "kv_q4.comp's push block");
static_assert((int) kStepPos == 0 && (int) kStepWidth == 3, "kv_q4.comp's STEP_POS / STEP_WIDTH");

void validate(const QsaShapes& s, const char* what) {
    need(s.head_dim == 256, what, "head_dim must be 256 (the Hadamard transform's size)");
    need(s.n_head_kv > 0 && s.page_size > 0, what, "n_head_kv and page_size must be positive");
    need(uint64_t(s.n_head_kv) <= 65535ull, what, "n_head_kv exceeds Vulkan's minimum grid-x bound (65535)");
}

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

void no_host_copy(const KvHostPools* host, const char* what) {
    if (host == nullptr || !host->present()) return;
    std::fprintf(stderr,
                 "%s: a populated KvHostPools is KV streaming's pinned host KV mirror, which this backend does "
                 "not port; run fully resident (the default)\n",
                 what);
    std::exit(1);
}

void check_ptrs(const char* what, std::initializer_list<const void*> ptrs) {
    for (const void* p : ptrs) need(p != nullptr, what, "a buffer is null");
}

}  // namespace

// kv_q4.cu:186 - one warp per row, the low five index bits across lanes and the high three across registers.
void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    need(src != nullptr && dst != nullptr, "fwht256_cuda", "a buffer is null");
    need(n_rows <= 0xFFFFFFFFll, "fwht256_cuda", "rows exceeds the 32-bit grid bound");
    const uint64_t s = addr(src, "fwht256_cuda"), d = addr(dst, "fwht256_cuda");
    struct { int64_t rows; uint64_t src, dst; } pc{n_rows, s, d};
    static_assert(sizeof pc == 24, "fwht256.comp's push block");
    Grid g;
    g.x = static_cast<uint32_t>(n_rows);
    launched("fwht256_cuda", dispatch((Stream) stream, module_pipe("fwht256"), &pc, sizeof pc, nullptr, 0, g,
                                      Grid{32, 1, 1}));
}

// kv_q4.cu:208 - one workgroup per KV head, one 32-lane subgroup per q4_0 block; y = K then V.
void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

// kv_q4.cu:195 - the window's multi-cell form: grid.y = n_steps * planes, token j reading step +
// j * step_stride and its rows at kcur / vcur + j * n_head_kv * head_dim (the CUDA kernel's own step_off).
void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q4_steps");
    no_host_copy(host, "kv_append_q4_steps");
    if (n_steps <= 0) return;
    const bool folded = v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur);
    check_ptrs("kv_append_q4_steps", {k_q4, folded ? k_q4 : v_q4, page_table, step, kcur, folded ? kcur : vcur});
    need(step_stride >= 0, "kv_append_q4_steps", "a negative step stride is not a layout");
    const int planes = folded ? 1 : 2;
    need(int64_t(n_steps) * planes <= 65535, "kv_append_q4_steps",
         "n_steps * planes exceeds Vulkan's minimum grid-y bound (65535)");
    uint32_t k_off = 0, v_off = 0;
    const void* k_base = pool_base(k_q4, &k_off, "kv_append_q4_steps");
    const void* v_base = folded ? k_base : pool_base(v_q4, &v_off, "kv_append_q4_steps");
    if (folded) v_off = k_off;
    const PcQ4 pc{0,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  (int32_t) (s.head_dim / QK4_0),
                  step_stride,
                  planes,
                  0,
                  k_off,
                  v_off,
                  addr(page_table, "kv_append_q4_steps"),
                  addr(step, "kv_append_q4_steps"),
                  addr(kcur, "kv_append_q4_steps"),
                  addr(folded ? kcur : vcur, "kv_append_q4_steps"),
                  0ull};
    const void* binds[2] = {k_base, v_base};
    Grid g;
    g.x = static_cast<uint32_t>(s.n_head_kv);
    g.y = static_cast<uint32_t>(n_steps * planes);
    launched("kv_append_q4_steps", dispatch((Stream) stream, module_pipe("kv_q4"), &pc, sizeof pc, binds, 2, g,
                                            Grid{256, 1, 1}));
}

// kv_q4.cu:227 - one invocation per 4 values of one cell and head; the grid is the capacity, the count is in
// step[kStepWidth].
void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q4_step");
    if (max_ids <= 0) return;
    check_ptrs("kv_gather_q4_step", {k_q4, v_q4, page_table, ids, step, k_scratch, v_scratch});
    uint32_t k_off = 0, v_off = 0;
    const void* k_base = pool_base(k_q4, &k_off, "kv_gather_q4_step");
    const void* v_base = pool_base(v_q4, &v_off, "kv_gather_q4_step");
    const uint64_t per = uint64_t(s.head_dim) / 4;
    const uint64_t total = uint64_t(max_ids) * uint64_t(s.n_head_kv) * per;
    need(total <= 0xFFFFFFFFull, "kv_gather_q4_step", "max_ids * n_head_kv * head_dim/4 exceeds a 32-bit index");
    const PcQ4 pc{1,
                  (int32_t) s.n_head_kv,
                  (int32_t) s.head_dim,
                  (int32_t) s.page_size,
                  (int32_t) (s.head_dim / QK4_0),
                  0,   // step_stride: the gather does not read a per-token step record
                  0,   // planes (unused by the gather)
                  0,
                  k_off,
                  v_off,
                  addr(page_table, "kv_gather_q4_step"),
                  addr(ids, "kv_gather_q4_step"),
                  addr(step, "kv_gather_q4_step"),
                  addr(k_scratch, "kv_gather_q4_step"),
                  addr(v_scratch, "kv_gather_q4_step")};
    const void* binds[2] = {k_base, v_base};
    Grid g;
    g.x = static_cast<uint32_t>((total + 255) / 256);
    launched("kv_gather_q4_step", dispatch((Stream) stream, module_pipe("kv_q4"), &pc, sizeof pc, binds, 2, g,
                                           Grid{256, 1, 1}));
}

}  // namespace strata::kernels
