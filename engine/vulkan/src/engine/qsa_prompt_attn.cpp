// src/engine/qsa_prompt_attn.cpp - the prompt's attention on Vulkan: kernels::qsa_prompt_attn_batch through
// shaders/qsa_prompt_attn.comp (one pass per query and KV head, an online softmax over the query's own cells; see there).
//
// It takes the pack's geometry - head_dim 256, 12 query heads a KV head - with fp16 or int8 pools.  For anything else
// (q4_0 or K8V4 pools, E4M3 bytes, another geometry) and with STRATA_VK_PROMPT_ATTN=0 it answers false and launches
// nothing; the caller (prefill.cpp) then loops qsa_decode_attn_batch as before.  qsa_prompt_attn_batch_gated (the
// output gate in the epilogue) stays false: the caller runs gate_attn after it (about 5 ms of a 4K prompt).
#include "strata/kernels/qsa_prompt_attn.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

struct PcPrompt {   // qsa_prompt_attn.comp's push block
    int32_t n_head_kv, page_size, cap, kv_mode, n_head;
    float scale;
    int32_t pad0, pad1;
    uint64_t q, kp, vp, ks, vs, table, ids, step, attn;
};
static_assert(sizeof(PcPrompt) == 104, "qsa_prompt_attn.comp's push block");

Pipeline pipe() {
    static bool tried = false;
    static Pipeline p = nullptr;
    if (tried) return p;
    tried = true;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "qsa_prompt_attn") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) std::fprintf(stderr, "vulkan qsa_prompt_attn: %s; the prompt keeps the decode attention\n", err.c_str());
        break;
    }
    return p;
}

bool addr_of(const void* p, uint64_t* a) { return p != nullptr && device_address(p, a) && (*a % 4) == 0; }

}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;   // nothing to attend over counts as handled
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_PROMPT_ATTN"); return !(e && e[0] == '0'); }();
    if (!on || s.head_dim != 256 || s.n_head_kv <= 0 || s.n_head != 12 * s.n_head_kv || cap <= 0 || cap > 0x7FFFFFFF ||
        n_q > 65535 || qsa_pools_fp8(pools) || pools.k_q4 != nullptr || pools.v_q4 != nullptr || pools.page_table == nullptr)
        return false;
    const bool i8 = pools.k_q != nullptr;
    if (i8 ? (pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr)
           : (pools.k_pool == nullptr || pools.v_pool == nullptr))
        return false;
    Pipeline p = pipe();
    if (p == nullptr) return false;
    PcPrompt pc{int32_t(s.n_head_kv), int32_t(s.page_size), int32_t(cap), i8 ? 1 : 0, int32_t(s.n_head),
                1.0f / std::sqrt(256.0f), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (!addr_of(q, &pc.q) || !addr_of(i8 ? (const void*) pools.k_q : pools.k_pool, &pc.kp) ||
        !addr_of(i8 ? (const void*) pools.v_q : pools.v_pool, &pc.vp) || !addr_of(pools.page_table, &pc.table) ||
        !addr_of(ids, &pc.ids) || !addr_of(steps, &pc.step) || !addr_of(attn, &pc.attn))
        return false;
    if (i8 && (!addr_of(pools.k_scale, &pc.ks) || !addr_of(pools.v_scale, &pc.vs))) return false;
    if (!i8 && ((pc.kp % 16) != 0)) return false;   // the fp16 K rows are read 16 bytes at a time
    if (i8 && ((pc.kp % 8) != 0)) return false;     // the int8 K rows 8 bytes at a time
    Grid g;
    g.x = uint32_t(n_q);
    g.y = uint32_t(s.n_head_kv);
    if (dispatch((Stream) stream, p, &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}) != kSuccess) {
        std::fprintf(stderr, "vulkan qsa_prompt_attn: dispatch failed\n");
        std::exit(1);
    }
    return true;
}

bool qsa_prompt_attn_batch_gated(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                                 const QsaShapes&, const float*, uint16_t*, int64_t, int64_t, void*) {
    return false;
}

}  // namespace strata::kernels
