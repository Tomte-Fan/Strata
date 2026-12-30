// src/engine/s2_expert.cpp - the expert-cache HIT path on Vulkan: the GPU half of `--expert-cache N`.
//
//   kernels/cuda/s2_expert_grouped.cu  moe_hit_grouped_s2 / _dev  shaders/s2_expert.comp modes 0-2
//   kernels/cuda/s2_expert_grouped.cu  moe_hit_select, moe_hit_add shaders/moe_hit.comp
//
// With `--expert-cache N` some of a layer's routed experts are resident in VRAM; `moe_hit_select` picks them on
// the device from a residency row, `moe_hit_grouped_s2` computes them from the streamed S2 blobs, and
// `moe_hit_add` adds the result into the CPU pool's `parts` at the router's slots.  The default is 0
// (`--expert-cache` off), so this is the opt-in path; nothing else changed.
//
// THE PATH TAKEN IS THE PER-ROW ONE.  s2_expert_grouped.cu has a "fast" pair kernel set (`gu_pair`, `down_pair`,
// the fused q8 producer) selected by `new_hit` when geometry, alignment and the scratch size allow.  Its own
// header records that every output is BITWISE the per-row kernels', so this port always takes the per-row
// kernels - the reference path, one warp a row - and says so rather than carrying a second transcription whose
// only difference is speed.
//
// `moe_grouped_s2` (the MTP draft layer's experts, grouped by `moe_group_resident`) runs the same per-row modes with
// the shader's `grouped` flag: each entry reads its group's blob, its token's activation and writes its ent_dst row.
//
// NOT PORTED, BY NAME: `moe_hit_grouped_s2_cpu_order` (the bitwise-CPU-order variant the pool uses when it wants
// the miss path's exact order), `moe_hit_select_multi` and `moe_hit_grouped_s2_multi` (the verify window's).
// They stay named aborts.
#include "strata/kernels/s2_expert_grouped.hpp"

#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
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

constexpr int H = (int) strata::core::kCompiledGeometry.n_embd;    // 2560
constexpr int FF = (int) strata::core::kCompiledGeometry.n_ff;     // 640
constexpr int WARPS = 8;                                           // 256 threads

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
            std::fprintf(stderr, "vulkan s2 expert: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan s2 expert: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "%s: a pointer is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

struct PcS2 {
    int32_t mode, n, tok_div, scaled, H, FF, grouped, pad1;
    uint64_t blob, slot, dst, x_q8, x_scale, gate_up, hq8, hscale, buf, count, blob_bytes, ent_tok;
};
static_assert(sizeof(PcS2) == 128, "s2_expert.comp's push block");

struct PcHit {
    int32_t mode, k, n_expert, cap, n_embd, pad0, pad1, pad2;
    uint64_t ids, res, slot, dst, count, parts, hit;
};
static_assert(sizeof(PcHit) == 88, "moe_hit.comp's push block");

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

void s2_dispatch(const PcS2& pc, uint32_t groups, const char* what, void* stream) {
    Grid g;
    g.x = groups;
    launched(what, dispatch((Stream) stream, module_pipe("s2_expert"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1}));
}

// s2_expert_grouped.cu:661 / :770, the per-row path
void hit_grouped(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                 const int32_t* d_count, int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch,
                 float* out, void* stream, const float* x_scales, int tok_div) {
    if (n_hits <= 0) return;
    const uint64_t gu_bytes = ((uint64_t) n_hits * (uint64_t) (2 * FF) * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) n_hits * (uint64_t) (FF / 32) * 34 + 15) & ~15ull;
    float* gate_up = (float*) scratch;
    uint8_t* h_q8_0 = (uint8_t*) scratch + gu_bytes;
    float* h_scales = (float*) ((uint8_t*) scratch + gu_bytes + q8_bytes);

    PcS2 pc{};
    pc.H = H;
    pc.FF = FF;
    pc.blob = addr(blob_base, "moe_hit_grouped_s2");
    pc.slot = addr(slot_index, "moe_hit_grouped_s2");
    pc.dst = addr(dst_index, "moe_hit_grouped_s2");
    pc.x_q8 = addr(x_q8_0, "moe_hit_grouped_s2");
    pc.x_scale = x_scales != nullptr ? addr(x_scales, "moe_hit_grouped_s2") : 0ull;
    pc.gate_up = addr(gate_up, "moe_hit_grouped_s2");
    pc.hq8 = addr(h_q8_0, "moe_hit_grouped_s2");
    pc.hscale = addr(h_scales, "moe_hit_grouped_s2");
    pc.buf = addr(out, "moe_hit_grouped_s2");
    pc.count = d_count != nullptr ? addr(d_count, "moe_hit_grouped_s2") : 0ull;
    pc.blob_bytes = uint64_t(blob_bytes);

    // 1. gate + up, gate-major
    pc.mode = 0;
    pc.n = int32_t(n_hits);
    pc.tok_div = tok_div;
    s2_dispatch(pc, uint32_t((n_hits * 2 * FF + WARPS - 1) / WARPS), "moe_hit_grouped_s2/gu", stream);

    // 2. silu(gate)*up and the intermediate's Q8_0 image
    pc.mode = 1;
    pc.n = int32_t(n_hits * FF);
    s2_dispatch(pc, uint32_t((n_hits * FF + 255) / 256), "moe_hit_grouped_s2/swiglu", stream);
    {
        PcS2 q{};
        q.mode = 3;
        q.n = int32_t(n_hits * (FF / 32));
        q.scaled = x_scales != nullptr ? 1 : 0;
        q.buf = pc.gate_up;
        q.hq8 = pc.hq8;
        q.hscale = x_scales != nullptr ? pc.hscale : 0ull;
        s2_dispatch(q, uint32_t((q.n + 7) / 8), "moe_hit_grouped_s2/q8_0", stream);
    }

    // 3. down into the router's slots
    pc.mode = 2;
    pc.n = int32_t(n_hits);
    pc.x_scale = x_scales != nullptr ? pc.hscale : 0ull;   // the intermediate's own fp32 scales
    s2_dispatch(pc, uint32_t((n_hits * H + WARPS - 1) / WARPS), "moe_hit_grouped_s2/down", stream);
}

}  // namespace

// s2_expert_grouped.cu:722
void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream) {
    if (k < 1 || k > 32) {
        std::fprintf(stderr, "moe_hit_select: k must be 1..32\n");
        std::exit(1);
    }
    const PcHit pc{0, k, n_expert, 0, 0, 0, 0, 0, addr(ids, "moe_hit_select"), addr(res_row, "moe_hit_select"),
                   addr(slot, "moe_hit_select"), addr(dst, "moe_hit_select"), addr(count, "moe_hit_select"), 0, 0};
    Grid g;
    g.x = 1;
    launched("moe_hit_select", dispatch((Stream) stream, module_pipe("moe_hit"), &pc, sizeof pc, nullptr, 0, g,
                                        Grid{256, 1, 1}));
}

// s2_expert_grouped.cu:1359
void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream) {
    if (cap <= 0) return;
    const PcHit pc{1, 0, 0, int(cap), int(n_embd), 0, 0, 0, 0, 0, 0, addr(dst, "moe_hit_add"), addr(count, "moe_hit_add"),
                   addr(parts, "moe_hit_add"), addr(hit_out, "moe_hit_add")};
    Grid g;
    g.x = uint32_t((n_embd + 255) / 256 < 8 ? (n_embd + 255) / 256 : 8);
    g.y = uint32_t(cap);
    launched("moe_hit_add", dispatch((Stream) stream, module_pipe("moe_hit"), &pc, sizeof pc, nullptr, 0, g,
                                     Grid{256, 1, 1}));
}

// s2_expert_grouped.cu:661
void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                        int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out,
                        void* stream, const float* x_scales) {
    hit_grouped(blob_base, slot_index, dst_index, nullptr, n_hits, blob_bytes, x_q8_0, scratch, out, stream, x_scales,
                0);
}

// s2_expert_grouped.cu:770
void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales) {
    hit_grouped(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, scratch, out, stream, x_scales, 0);
}


// s2_expert_grouped.cu: moe_grouped_s2 (grouped_s2_impl), the per-row modes over the groups' entries
void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const uint64_t gu_bytes = ((uint64_t) cap_entries * (uint64_t) (2 * FF) * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) cap_entries * (uint64_t) (FF / 32) * 34 + 15) & ~15ull;
    float* gate_up = (float*) scratch;
    uint8_t* h_q8_0 = (uint8_t*) scratch + gu_bytes;
    float* h_scales = (float*) ((uint8_t*) scratch + gu_bytes + q8_bytes);
    const char* who = "moe_grouped_s2";
    PcS2 pc{};
    pc.H = H;
    pc.FF = FF;
    pc.grouped = 1;
    pc.blob = addr(grp_ptr, who);
    pc.slot = addr(grp_start, who);
    pc.count = addr(n_groups, who);
    pc.dst = addr(ent_dst, who);
    pc.ent_tok = addr(ent_tok, who);
    pc.x_q8 = addr(x_q8_0, who);
    pc.x_scale = x_scales != nullptr ? addr(x_scales, who) : 0ull;
    pc.gate_up = addr(gate_up, who);
    pc.hq8 = addr(h_q8_0, who);
    pc.hscale = addr(h_scales, who);
    pc.buf = addr(out, who);
    pc.mode = 0;
    pc.n = int32_t(cap_entries);
    s2_dispatch(pc, uint32_t((cap_entries * 2 * FF + WARPS - 1) / WARPS), "moe_grouped_s2/gu", stream);
    pc.mode = 1;
    pc.n = int32_t(cap_entries * FF);
    s2_dispatch(pc, uint32_t((cap_entries * FF + 255) / 256), "moe_grouped_s2/swiglu", stream);
    {
        PcS2 q{};
        q.mode = 3;
        q.n = int32_t(cap_entries * (FF / 32));
        q.scaled = x_scales != nullptr ? 1 : 0;
        q.buf = pc.gate_up;
        q.hq8 = pc.hq8;
        q.hscale = x_scales != nullptr ? pc.hscale : 0ull;
        s2_dispatch(q, uint32_t((q.n + 7) / 8), "moe_grouped_s2/q8_0", stream);
    }
    pc.mode = 2;
    pc.n = int32_t(cap_entries);
    pc.x_scale = x_scales != nullptr ? pc.hscale : 0ull;
    s2_dispatch(pc, uint32_t((cap_entries * H + WARPS - 1) / WARPS), "moe_grouped_s2/down", stream);
}

}  // namespace strata::kernels
