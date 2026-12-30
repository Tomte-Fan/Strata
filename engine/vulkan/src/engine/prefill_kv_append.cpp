// src/engine/prefill_kv_append.cpp - the prompt's KV append on Vulkan:
// prefill::kv_append over shaders/pf_kv_append.comp.
//
// kernels/prefill/kernels.cu's kv_append_kernel takes T consecutive cells of K and V - positions pos0..pos0+T-1 -
// into the paged pools, in whichever form the caller's pointers name: FP16 halves in `k_pool`/`v_pool`, or INT8
// codes in `k_q`/`v_q` with an FP16 scale per 64 values in `k_scale`/`v_scale`.  Both forms are one mode here; the
// arithmetic per value is the same as the decode append's (src/engine/kv_q8.cpp), which is what its CUDA comment
// records.
//
// A populated `KvHostPools` - KV streaming's host copy or the prompt path's staging pool - gets the cells too, in the
// identity layout (block b at page b), by a second dispatch of the same shader with its mode's bit 4 set.
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/kv_stream.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace strata::prefill {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using strata::kernels::KvHostPools;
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
        if (!p) {
            std::fprintf(stderr, "vulkan prefill kv: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill kv: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        refuse(what, "a pointer is not a 4-byte aligned device allocation (the codes and the halves are written as "
                     "whole 32-bit words, so a pool must be word-aligned)");
    }
    return a;
}

// an array of KV streaming's host copy (pinned driver memory, through its device address) or staging pool (device)
uint64_t host_addr(const void* p, const char* what) {
    uint64_t a = 0, room = 0;
    if ((host_device_address(p, &a, &room) || device_address(p, &a)) && (a % 4u) == 0) return a;
    refuse(what, "a K/V host copy array is not 4-byte aligned driver-allocated pinned memory or device memory");
}

struct PcKvAppend {
    int32_t mode;      // 0 = fp16 pools, 1 = int8 codes + scales
    int32_t kv_heads;  // 2
    int32_t dim;       // 256
    int32_t groups;    // dim / 64
    int64_t T, pos0, page_size;
    uint64_t k, v;
    uint64_t table;
    uint64_t pool_k, pool_v;
    uint64_t q_k, q_v;
    uint64_t s_k, s_v;
};
static_assert(sizeof(PcKvAppend) == 112, "pf_kv_append.comp's push block");

}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage, int64_t ld_kv,
               memory::KvFormat storage) {
    if (T <= 0) return;
    const char* what = "prefill/kv_append";
    // ld_kv: K and V as two halves of one wider row, from HIP's concatenated K/V read (prefill.cpp kv_cat_done), which this
    // backend's Gemm never takes; packed [T, 2, 256] rows only
    if (ld_kv != 0 && ld_kv != 512) refuse(what, "a K/V row stride of " + std::to_string(ld_kv) + " (packed rows only here)");
    if (page_table == nullptr || page_size <= 0) refuse(what, "the page table is null or the page size is not positive");
    if (K == nullptr || V == nullptr) refuse(what, "K or V is null");

    const bool f16 = k_pool != nullptr || v_pool != nullptr;
    if (f16 && (k_pool == nullptr || v_pool == nullptr)) refuse(what, "only one of the two FP16 pools is given");
    if (!f16 && (k_q == nullptr || v_q == nullptr || k_scale == nullptr || v_scale == nullptr))
        refuse(what, "neither an FP16 pool pair nor all four INT8 arrays are given");
    // `storage` (engine 0.2.37): the 16-bit pools hold FP16 or BF16 bits.  The decode and prompt attention here read
    // FP16, so BF16 is refused by name rather than written as FP16 under a BF16 label (a conversation snapshot would
    // then claim BF16 bits).  The INT8 branch ignores it, as kernels.cu does.
    if (f16 && storage == memory::KvFormat::Bf16)
        refuse(what, "--kv bf16 is not on the Vulkan engine (its attention reads FP16 K/V; use --kv fp16 or int8)");

    PcKvAppend pc{};
    pc.mode = f16 ? 0 : 1;
    pc.kv_heads = 2;   // the K/V rows are [T][2][256]
    pc.dim = 256;
    pc.groups = pc.dim / 64;
    pc.T = T;
    pc.pos0 = pos0;
    pc.page_size = page_size;
    pc.k = addr(K, what);
    pc.v = addr(V, what);
    pc.table = addr(page_table, what);
    if (f16) {
        pc.pool_k = addr(k_pool, what);
        pc.pool_v = addr(v_pool, what);
    } else {
        pc.q_k = addr(k_q, what);
        pc.q_v = addr(v_q, what);
        pc.s_k = addr(k_scale, what);
        pc.s_v = addr(v_scale, what);
    }

    // one workgroup a (token, kv head, K-or-V): 4 groups of 64 values, 256 threads
    Grid g;
    g.x = uint32_t(T);
    g.y = 2;
    g.z = 2;
    const Error e = dispatch((Stream) stream, module_pipe("pf_kv_append"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
    // KV streaming (kernels.cu): the host copy and the staging pool, identity layout, in the same form as the pools
    for (const KvHostPools* h : {host, stage}) {
        if (h == nullptr || !h->present()) continue;
        PcKvAppend hp = pc;
        hp.mode |= 4;
        if (f16) {
            if (!h->k_pool || !h->v_pool) refuse(what, "the FP16 host copy is incomplete");
            hp.pool_k = host_addr(h->k_pool, what);
            hp.pool_v = host_addr(h->v_pool, what);
        } else {
            if (!h->k_q || !h->v_q || !h->k_scale || !h->v_scale) refuse(what, "the INT8 host copy is incomplete");
            hp.q_k = host_addr(h->k_q, what);
            hp.q_v = host_addr(h->v_q, what);
            hp.s_k = host_addr(h->k_scale, what);
            hp.s_v = host_addr(h->v_scale, what);
        }
        const Error he = dispatch((Stream) stream, module_pipe("pf_kv_append"), &hp, sizeof hp, nullptr, 0, g, Grid{256, 1, 1});
        if (he != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(he)) + ")");
    }
}

}  // namespace strata::prefill
