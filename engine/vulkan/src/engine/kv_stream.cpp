// src/engine/kv_stream.cpp - the ring's two host-facing pieces on Vulkan:
//
//   kernels/cuda/kv_stream.cu  kv_ring_table    shaders/kv_ring_table.comp
//   kernels/cuda/kv_stream.cu  kv_ring_restore  host-side copies (the CUDA file's run loop, unchanged)
//
// The ring maps block b to slot b % n_slots.  `kv_ring_restore` copies blocks [b0, b1) from the session's
// pinned host copy into the slot pool in runs that stop at the ring's end, using the runtime's copy path.
// That path is vkCmdCopyBuffer's: the destination offset and the byte count are word multiples, and the
// scale run of a block is a multiple of 16 bytes (kv_stream.cu's own check; this backend refuses otherwise,
// before a copy fails at position 4096).
//
// The rest of the stream/ring family (resolve, reset, counters, stage/unstage) stays named
// aborts: they are the multi-slot streaming mode's page-table machinery, not the fully resident decode the
// canonical chain takes.  `kv_ring_restore` is ported because gate 5's wrap is the copy contract's test.
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        if (std::strcmp(shader_info(i).name, "kv_ring_table") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan kv_stream: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan kv_stream: shader 'kv_ring_table' is not in the embedded set\n");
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

// The per-block byte runs of the (up to four) pool arrays, as kv_stream.cu's runs_of.
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    uint64_t len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s, const char* what) {
    const uint64_t rows = uint64_t(s.n_head_kv) * uint64_t(s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes + scales, rotated q4_0 V
        const uint64_t codes = rows * uint64_t(s.head_dim);
        const uint64_t scales = rows * uint64_t(s.head_dim / KV_Q8_GROUP) * 2;
        const uint64_t v = rows * kv_q4_bytes_per_head(int(s.head_dim));
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_q);
        r.dst[0] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.k_q));
        r.src[1] = reinterpret_cast<const uint8_t*>(host.k_scale);
        r.dst[1] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.k_scale));
        r.src[2] = host.v_q4;
        r.dst[2] = const_cast<uint8_t*>(slots.v_q4);
        r.len[0] = codes;
        r.len[1] = scales;
        r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const uint64_t bytes = rows * kv_q4_bytes_per_head(int(s.head_dim));
        r.src[0] = host.k_q4;
        r.dst[0] = const_cast<uint8_t*>(slots.k_q4);
        r.src[1] = host.v_q4;
        r.dst[1] = const_cast<uint8_t*>(slots.v_q4);
        r.len[0] = bytes;
        r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const uint64_t codes = rows * uint64_t(s.head_dim);
        const uint64_t scales = rows * uint64_t(s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_q);
        r.dst[0] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.k_q));
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_q);
        r.dst[1] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.v_q));
        r.src[2] = reinterpret_cast<const uint8_t*>(host.k_scale);
        r.dst[2] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.k_scale));
        r.src[3] = reinterpret_cast<const uint8_t*>(host.v_scale);
        r.dst[3] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.v_scale));
        r.len[0] = codes;
        r.len[1] = codes;
        r.len[2] = scales;
        r.len[3] = scales;
        r.n = 4;
    } else {
        const uint64_t bytes = rows * uint64_t(s.head_dim) * 2;
        r.src[0] = reinterpret_cast<const uint8_t*>(host.k_pool);
        r.dst[0] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.k_pool));
        r.src[1] = reinterpret_cast<const uint8_t*>(host.v_pool);
        r.dst[1] = const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(slots.v_pool));
        r.len[0] = bytes;
        r.len[1] = bytes;
        r.n = 2;
    }
    for (int a = 0; a < r.n; ++a)
        need(r.src[a] != nullptr && r.dst[a] != nullptr, what, "a pool pointer is null for this format");
    return r;
}

}  // namespace

// kv_stream.cu:236
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    if (n_blocks <= 0) return;
    need(n_slots > 0, "kv_ring_table", "n_slots must be positive");
    need(uint64_t(n_blocks) <= 0xFFFFFFFFull, "kv_ring_table", "n_blocks exceeds a 32-bit table index");
    need(uint64_t(n_slots) <= 0xFFFFFFFFull, "kv_ring_table", "n_slots exceeds a 32-bit table entry");
    const uint64_t t = addr(page_table, "kv_ring_table");
    struct { int64_t n_blocks, n_slots; uint64_t table; } pc{n_blocks, n_slots, t};
    static_assert(sizeof pc == 24, "kv_ring_table.comp's push block");
    Grid g;
    g.x = 64;
    launched("kv_ring_table", dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g,
                                       Grid{256, 1, 1}));
}

// kv_stream.cu:241 - the host run loop, with this runtime's copy contract checked before the first copy.
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    need(b0 >= 0 && n_slots > 0, "kv_ring_restore", "b0 must be nonnegative and n_slots positive");
    const Runs r = runs_of(slots, host, fmt, s, "kv_ring_restore");
    for (int a = 0; a < r.n; ++a) {
        need((r.len[a] % 4) == 0, "kv_ring_restore", "a block's byte run is not a word multiple");
        need((uint64_t(s.n_head_kv) * uint64_t(s.page_size) * uint64_t(s.head_dim / KV_Q8_GROUP) * 2) % 16 == 0,
             "kv_ring_restore", "a block's scale run is not a multiple of 16 bytes");
    }
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots;
        const int64_t run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a) {
            const uint64_t bytes = uint64_t(run) * r.len[a];
            const uint64_t off = uint64_t(sl) * r.len[a];
            const uint64_t src_off = uint64_t(b) * r.len[a];
            const Error e = memcpy_async(r.dst[a] + off, r.src[a] + src_off, static_cast<size_t>(bytes),
                                         strata::gpu::kCopyDefault, (Stream) stream);
            if (e != kSuccess) {
                std::fprintf(stderr, "kv_ring_restore: copy failed (%d) at block %lld slot %lld\n", int(e),
                             (long long) b, (long long) sl);
                std::exit(1);
            }
        }
        b += run;
    }
}

}  // namespace strata::kernels

// ---- the streamed K/V (kv_stream.cu: reset, resolve, the copy, staging, the counters) --------------------------------
namespace strata::kernels {
namespace {

Pipeline named_pipe(const char* name) {
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan kv_stream: %s\n", err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "vulkan kv_stream: shader '%s' is not in the embedded set\n", name);
    std::exit(1);
}

// a pool array of the host copy: its device address (cudaHostAlloc's driver memory, gpu::vulkan::host_device_address),
// or device memory when the copy lives there
uint64_t host_addr(const void* p, const char* what) {
    uint64_t a = 0, room = 0;
    if (host_device_address(p, &a, &room) || device_address(p, &a)) {
        need((a % 16) == 0, what, "a host K/V array is not 16-byte aligned");
        return a;
    }
    need(false, what, "the host K/V copy is not driver-allocated pinned memory (cudaHostAlloc) or device memory: the copy "
                      "kernel cannot address it");
    return 0;
}

struct PcResolve {
    uint64_t page_table, slot_block, slot_stamp, slot_ref, ctl, miss_block, miss_slot;
    uint64_t ids, steps;
    int32_t n_q, cap, page_size, n_slots;
    int32_t n_blocks, pad;
};
static_assert(sizeof(PcResolve) == 96, "kv_stream.comp's resolve push block");
struct PcCopy {
    uint64_t ctl, miss_block, miss_slot;
    uint64_t src[4], dst[4];
    uint32_t len[4];
    int32_t n, pad;
};
static_assert(sizeof(PcCopy) == 112, "kv_stream.comp's copy push block");

constexpr int kRT = 1024;

void resolve_one(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt, const int32_t* ids,
                 const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s, void* stream, const char* what) {
    need(m.page_table && m.slot_block && m.slot_stamp && m.slot_ref && m.ctl && m.miss_block && m.miss_slot, what,
         "a map array is null");
    // a sweep step looks at kRT consecutive slots: with fewer slots two threads could take the same one (the CUDA guard)
    need(m.n_slots >= kRT, what, "fewer slots than the resolve workgroup (1024): the clock sweep would take a slot twice");
    need(m.n_slots <= 0x7fffffff && m.n_blocks <= 0x7fffffff && cap <= 0x7fffffff && n_q <= 0x7fffffff, what, "a count exceeds 32 bits");
    need((uint64_t(s.n_head_kv) * uint64_t(s.page_size) * uint64_t(s.head_dim / KV_Q8_GROUP) * 2) % 16 == 0, what,
         "a block's scale run must be a multiple of 16 bytes");
    PcResolve pr{addr(m.page_table, what), addr(m.slot_block, what), addr(m.slot_stamp, what), addr(m.slot_ref, what),
                 addr(m.ctl, what), addr(m.miss_block, what), addr(m.miss_slot, what), addr(ids, what), addr(steps, what),
                 int32_t(n_q), int32_t(cap), int32_t(s.page_size), int32_t(m.n_slots), int32_t(m.n_blocks), 0};
    launched(what, dispatch((Stream) stream, named_pipe("kv_stream_resolve"), &pr, sizeof pr, nullptr, 0, Grid{1, 1, 1},
                            Grid{kRT, 1, 1}));
    const Runs r = runs_of(slots, host, fmt, s, what);
    PcCopy pcp{};
    pcp.ctl = pr.ctl;
    pcp.miss_block = pr.miss_block;
    pcp.miss_slot = pr.miss_slot;
    for (int a = 0; a < r.n; ++a) {
        need((r.len[a] % 16) == 0 && r.len[a] <= 0xffffffffull, what, "a block's byte run is not a multiple of 16");
        pcp.src[a] = host_addr(r.src[a], what);
        pcp.dst[a] = addr(r.dst[a], what);
        need((pcp.dst[a] % 16) == 0, what, "a VRAM slot array is not 16-byte aligned");
        pcp.len[a] = uint32_t(r.len[a]);
    }
    pcp.n = r.n;
    launched(what, dispatch((Stream) stream, named_pipe("kv_stream_copy"), &pcp, sizeof pcp, nullptr, 0, Grid{96, 1, 1},
                            Grid{128, 1, 1}));
}

}  // namespace

// kv_stream.cu:268
void kv_stream_reset(const KvStreamMap& m, void* stream) {
    need(m.page_table && m.slot_block && m.slot_stamp && m.slot_ref && m.ctl, "kv_stream_reset", "a map array is null");
    struct { int64_t n_blocks, n_slots; uint64_t page_table, slot_block, slot_stamp, slot_ref, ctl; } pc{
        m.n_blocks, m.n_slots, addr(m.page_table, "kv_stream_reset"), addr(m.slot_block, "kv_stream_reset"),
        addr(m.slot_stamp, "kv_stream_reset"), addr(m.slot_ref, "kv_stream_reset"), addr(m.ctl, "kv_stream_reset")};
    static_assert(sizeof pc == 56, "kv_stream.comp's reset push block");
    launched("kv_stream_reset", dispatch((Stream) stream, named_pipe("kv_stream_reset"), &pc, sizeof pc, nullptr, 0,
                                         Grid{128, 1, 1}, Grid{256, 1, 1}));
}

// kv_stream.cu:273
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    resolve_one(m, slots, host, fmt, ids, steps, n_q, cap, s, stream, "kv_stream_resolve");
}

// kv_stream.cu:292 - the CUDA launches one block per group; here the groups resolve one after the other (each its own
// map, so the order changes nothing: a group touches only its map and its slots)
void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    need(g.ng <= kKvResolveMaxGroups, "kv_stream_resolve_groups", "more groups than kKvResolveMaxGroups");
    for (int i = 0; i < g.ng; ++i) {
        need(g.ntok[i] >= 1, "kv_stream_resolve_groups", "a group with no tokens");
        for (int j = 0; j < i; ++j)
            need(g.map[i].page_table != g.map[j].page_table && g.map[i].ctl != g.map[j].ctl, "kv_stream_resolve_groups",
                 "two groups share a KvStreamMap");
    }
    for (int i = 0; i < g.ng; ++i)
        resolve_one(g.map[i], g.slots[i], g.host[i], g.fmt[i], ids + (int64_t) g.first[i] * cap,
                    steps + (int64_t) g.first[i] * kStepCount, g.ntok[i], cap, s, stream, "kv_stream_resolve_groups");
}

// kv_stream.cu:353
void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s, "kv_stage_from_host");
    for (int a = 0; a < r.n; ++a)
        if (memcpy_async(r.dst[a], r.src[a], static_cast<size_t>(uint64_t(n_blocks) * r.len[a]), strata::gpu::kCopyDefault,
                         (Stream) stream) != kSuccess)
            need(false, "kv_stage_from_host", "a copy failed");
}

// kv_stream.cu:363
void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s, "kv_unstage_to_host");   // src: the host copy, dst: the staging pool
    for (int a = 0; a < r.n; ++a)
        if (memcpy_async(const_cast<uint8_t*>(r.src[a]) + uint64_t(b0) * r.len[a], r.dst[a] + uint64_t(b0) * r.len[a],
                         static_cast<size_t>(uint64_t(b1 - b0) * r.len[a]), strata::gpu::kCopyDefault, (Stream) stream) != kSuccess)
            need(false, "kv_unstage_to_host", "a copy failed");
}

// kv_stream.cu:373
KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || strata::gpu::memcpy_sync(c, m.ctl, sizeof(c), strata::gpu::kDeviceToHost) != kSuccess) return r;
    uint64_t u[3];
    std::memcpy(u, c + 4, sizeof u);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
