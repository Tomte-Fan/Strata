// src/engine/qsa_decode_attn.cpp - qsa_decode_attn_step on Vulkan.
//
//   kernels/cuda/qsa_decode_attn.cu  qsa_decode_attn_step  shaders/qsa_decode_attn.comp (mode 0 chunk, mode 1
//                                                           merge)
//
// The decode step the layer takes when fast attention is on: one workgroup per (64-cell chunk, KV head) scores
// and accumulates the selected cells from the KV POOLS through the page table, then one workgroup per query
// head merges the chunks with the log-sum-exp rescale.  That is `attn_chunk_kernel<KV_MODE>` + `attn_merge_kernel`
// - the v2 merge is bitwise the same on CUDA per its own comment, so the simpler form is ported.
//
// All four KV formats are read: fp16, int8+scales, q4_0, and K8V4 (int8 K + q4_0 V).  The grid is sized by the
// caller's CAPACITY and the real width comes from step[kStepWidth] on the device, so the pair captures; every
// launch is constant across tokens.  `scratch` is `qsa_decode_attn_scratch_floats(cap, s)` floats
// (partial accumulators, maxima and sums), the caller's.
//
// The geometry checks are CUDA's: head_dim 256, G = n_head/n_head_kv a multiple of 4 up to 16, cap > 0.
// Pins 32: the score/softmax reductions are CUDA's 32-lane XOR trees.
#include "strata/kernels/qsa_decode_attn.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

constexpr int HD = 256;   // the kernel's head_dim, as qsa_decode_attn.cu fixes it
constexpr int CHUNK = 64;

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "qsa_decode_attn") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan qsa_decode_attn: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan qsa_decode_attn: shader 'qsa_decode_attn' is not in the embedded set\n");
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

// qsa_decode_attn.comp's push block, word for word (112 bytes).
struct PcAttn {
    int32_t mode, n_head_kv, page_size, n_chunks, cap, kv_mode, n_head;
    float scale;
    uint64_t q, p0, p1, p2, p3, table, ids, step, scratch, attn;
};
static_assert(sizeof(PcAttn) == 112, "qsa_decode_attn.comp's push block");

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

}  // namespace

namespace {

// The two dispatches, with grid.z = n_q: the batch form's queries each have their own q row, ids and step words
// and their own scratch slice, which the shader derives from gl_WorkGroupID.z (the CUDA's `q + qid * ...`).
void run_attn(PcAttn& pc, uint32_t n_q, uint32_t n_chunks, uint32_t n_head_kv, uint32_t n_head, void* stream,
              const char* what) {
    Grid g;
    g.x = n_chunks;
    g.y = n_head_kv;
    g.z = n_q;
    launched(what, dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
    pc.mode = 1;
    Grid m;
    m.x = n_head;
    m.z = n_q;
    launched(what, dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, m, Grid{256, 1, 1}));
}

}  // namespace

// qsa_decode_attn.cu:1217 (one query) and :1084 (the batch): one kernel pair, n_q queries
static void attn_impl(const char* what, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                      const int32_t* step, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q,
                      void* stream) {
    if (n_q <= 0) return;
    const int64_t G = s.n_head_kv > 0 ? s.n_head / s.n_head_kv : 0;
    need(s.head_dim == HD, what, "head_dim must be 256 (the compiled kernel's HD)");
    need(s.n_head_kv > 0 && G >= 4 && G <= 16 && (G % 4) == 0, what,
         "n_head/n_head_kv must be 4, 8, 12 or 16 (the kernel's float4 probability rows and 16-lane reduce)");
    need(cap > 0 && cap <= 0x7FFFFFFF && q != nullptr && ids != nullptr && step != nullptr && scratch != nullptr &&
             attn != nullptr && pools.page_table != nullptr,
         what, "unsupported geometry or a missing buffer");
    need(n_q <= 65535, what, "n_q exceeds Vulkan's minimum grid-z bound (65535)");

    const int kv_mode = pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3
                                                     : (pools.k_q != nullptr ? 1 : 0));
    const bool incomplete = kv_mode == 3 ? (pools.k_scale == nullptr || pools.v_q4 == nullptr)
                            : kv_mode == 2 ? pools.v_q4 == nullptr
                            : kv_mode == 1 ? (pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr)
                                           : (pools.k_pool == nullptr || pools.v_pool == nullptr);
    need(!incomplete, what, "incomplete KV pools");

    uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    if (kv_mode == 0) {
        p0 = addr(pools.k_pool, what);
        p1 = addr(pools.v_pool, what);
    } else if (kv_mode == 1) {
        p0 = addr(pools.k_q, what);
        p1 = addr(pools.v_q, what);
        p2 = addr(pools.k_scale, what);
        p3 = addr(pools.v_scale, what);
    } else if (kv_mode == 2) {
        p0 = addr(pools.k_q4, what);
        p1 = addr(pools.v_q4, what);
    } else {
        p0 = addr(pools.k_q, what);
        p1 = addr(pools.v_q4, what);
        p2 = addr(pools.k_scale, what);
    }

    // THE POOLS AND THE PAGE TABLE MUST COVER EVERY SELECTED CELL.  The shader computes
    //   r = (page * n_head_kv + kvh) * page_size + cell % page_size   (table[cell / page_size])
    // and reads row r straight out of the pool, so an id past what the pool or the table holds is a row or an
    // entry past the buffer - a VM fault on the card with no message.  `cap` is only the GRID bound (a caller may
    // pass a pool for the cells it has), so the check is on what the allocation holds, not on cap.
    {
        // bytes a pool ROW takes, per format, and which of the two pools bounds the row count:
        //   mode 0 fp16 (K and V are both uint16 rows), 1 int8 codes (both int8 rows),
        //   2 q4_0 (18-byte blocks), 3 K8V4 = int8 K + q4_0 V, so K's row is int8 and V's is q4.
        const uint64_t k_row = kv_mode == 0 ? uint64_t(HD) * 2
                              : kv_mode == 2 ? uint64_t(HD / 32) * 18
                                             : uint64_t(HD);
        const uint64_t v_row = kv_mode == 0 ? uint64_t(HD) * 2
                              : kv_mode == 1 ? uint64_t(HD)
                                             : uint64_t(HD / 32) * 18;
        const void* k_pool = kv_mode == 0 ? (const void*) pools.k_pool
                            : kv_mode == 2 ? (const void*) pools.k_q4 : (const void*) pools.k_q;
        const void* v_pool = kv_mode == 0 ? (const void*) pools.v_pool
                            : kv_mode == 2 ? (const void*) pools.v_q4
                            : kv_mode == 3 ? (const void*) pools.v_q4 : (const void*) pools.v_q;
        uint64_t k_room = 0, v_room = 0, tab_room = 0;
        need(allocation_range(k_pool, nullptr, &k_room) && allocation_range(v_pool, nullptr, &v_room) &&
                 allocation_range(pools.page_table, nullptr, &tab_room),
             what, "a KV pool or the page table is not a live device allocation");
        const uint64_t k_rows = k_room / k_row, v_rows = v_room / v_row;
        const uint64_t pool_rows = k_rows < v_rows ? k_rows : v_rows;
        const uint64_t table_entries = tab_room / 4;
        const uint64_t pages_held = pool_rows / (uint64_t(s.n_head_kv) * uint64_t(s.page_size));
        static const bool dbg = std::getenv("STRATA_VK_DEBUG_ATTN") != nullptr;
        if (dbg)
            std::fprintf(stderr, "vk attn: kv_mode %d cap %lld page_size %d | pool rows %llu = %llu pages | table %llu\n",
                         kv_mode, (long long) cap, s.page_size, (unsigned long long) pool_rows,
                         (unsigned long long) pages_held, (unsigned long long) table_entries);
        // The IDS are what the shader reads through, and they are device memory: read back the ones this
        // launch can name (step[kStepWidth] of them) and refuse an id the pool or the table cannot serve.  That
        // is the defect (seen once: a selection named a row past the pool); a table larger than the pool is
        // legal, and vk-qsa's fixture is exactly that.
        // Only for device-resident step/ids: a pinned host import is read on the CPU side, and reading it back
        // through memcpy_sync would be a device->device copy of host memory.
        // A diagnostic, OFF unless STRATA_VK_ATTN_IDS=1: the two read-backs are blocking copies, so on by default
        // they held the host for the stream to drain before every eager launch (the prompt path's: 335 waits,
        // 314 ms of a 902-token prompt on an RX 6900 XT).  A captured window runs it once, at capture.
        static const bool check_ids = [] {
            const char* e = std::getenv("STRATA_VK_ATTN_IDS");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        int32_t width = 0;
        if (check_ids) gpu::memcpy_sync(&width, reinterpret_cast<const uint8_t*>(step) + 3 * sizeof(int32_t),
                                        sizeof width, gpu::kCopyDefault);
        if (width > 0) {
            const int64_t n_read = width < cap ? width : cap;
            const uint64_t ids_room = [&] {
                uint64_t r = 0;
                return allocation_range(ids, nullptr, &r) ? r : 0;
            }();
            if (ids_room < uint64_t(n_read) * sizeof(int32_t)) {
                width = 0;   // the selection is not a device range this port can read back: leave it to the shader
            }
            std::vector<int32_t> host_ids(static_cast<size_t>(n_read));
            if (gpu::memcpy_sync(host_ids.data(), ids, static_cast<size_t>(n_read) * sizeof(int32_t),
                                 gpu::kCopyDefault) != kSuccess)
                need(false, what, "the selection could not be read back");
            int64_t worst = -1;
            for (int32_t cell : host_ids) {
                if (cell < 0) continue;
                const uint64_t page = uint64_t(cell) / uint64_t(s.page_size);
                if (page >= table_entries || page >= pages_held) { worst = cell; break; }
            }
            if (worst >= 0) {
                std::fprintf(stderr,
                             "%s: selection id %lld needs page %lld, but the pools hold %llu pages and the table "
                             "%llu entries\n",
                             what, (long long) worst, (long long) (worst / s.page_size),
                             (unsigned long long) pages_held, (unsigned long long) table_entries);
                std::exit(1);
            }
        }
    }
    const int n_chunks = static_cast<int>((cap + CHUNK - 1) / CHUNK);
    const uint64_t q_addr = addr(q, what);
    const uint64_t table = addr(pools.page_table, what);
    const uint64_t ids_addr = addr(ids, what);
    const uint64_t step_addr = addr(step, what);
    const uint64_t scratch_addr = addr(scratch, what);
    const uint64_t attn_addr = addr(attn, what);
    const float scale = 1.0f / std::sqrt(float(HD));

    PcAttn pc{0,
              static_cast<int32_t>(s.n_head_kv),
              static_cast<int32_t>(s.page_size),
              n_chunks,
              static_cast<int32_t>(cap),
              kv_mode,
              static_cast<int32_t>(s.n_head),
              scale,
              q_addr,
              p0,
              p1,
              p2,
              p3,
              table,
              ids_addr,
              step_addr,
              scratch_addr,
              attn_addr};
    run_attn(pc, static_cast<uint32_t>(n_q), static_cast<uint32_t>(n_chunks), static_cast<uint32_t>(s.n_head_kv),
             static_cast<uint32_t>(s.n_head), stream, what);
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    attn_impl("qsa_decode_attn_step", q, pools, ids, step, cap, s, scratch, attn, 1, stream);
}

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    attn_impl("qsa_decode_attn_batch", q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
}

}  // namespace strata::kernels
