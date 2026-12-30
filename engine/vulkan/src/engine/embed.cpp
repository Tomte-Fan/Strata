// src/engine/embed.cpp - the token-embedding gather/dequantizer on Vulkan (the seam after
// native_expert_grouped): iq_kernels.cu:5348 embed_type_supported, 5415 embed_rows_kernel (behind
// 5421 iq_embed_rows) and 5427 iq_dequant_f32.
//
// Both entry points are one launch of shaders/embed_rows.comp, the CUDA decomposition kept: a workgroup of 32
// threads per 256-value block, thread tid writing what dq_q6_k / dq_bf16 write.  `iq_embed_rows` gathers a row
// per token id; `iq_dequant_f32` is the same block decoder with the pointer already at the first block, which is
// what NativeEmbed::gather_one passes (`dev_ + token * row_`).
//
// Types: Q8_0 (8, Unsloth's UD packs), Q6_K (14), BF16 (30, --embd-gguf's one-tensor file) and the six i-quant formats this backend has
// kernels for (18 IQ3_XXS, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 42 Q2_0).  The flagship pack's
// token_embd is IQ4_XS.  The CUDA `embed_type_supported` is `is_iq(t) || t == 30 || t == 14`, i.e. every type
// its dq_dispatch has a dequantizer for; this backend answers for exactly the types embed_rows.comp dequantizes
// and says no to the rest, where NativeEmbed::load turns a no into "token_embd.weight is ... of a type without a
// GPU dequantizer".  An IQ2_XXS / IQ2_XS embed (16, 17 - not in any supported pack's census and with no dot
// here either), a trellis or an NVFP4 table is therefore a clean load error, not a shader that decodes zeros.
//
// The table may be pinned host memory (NativeEmbed keeps a mapped table there; the runtime binds the imported
// shadow) or a device allocation (STRATA_EMBED_VRAM=1, or the un-pinnable fallback).  Either way the kernel gets
// the allocation BASE as the descriptor binding and the row's byte offset in a push constant: a row of a packed
// table is 2100 B in, and a storage-buffer binding offset must meet minStorageBufferOffsetAlignment.
#include "strata/kernels/iq_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan embed: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan embed: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

void need(bool ok, const char* what, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s: %s\n", what, why);
        std::exit(1);
    }
}

// The push block, word for word embed_rows.comp's `layout(push_constant)` struct.
struct PcEmbed {
    int32_t ty, gather;
    uint32_t row_bytes;
    int32_t n_embd;
    uint32_t pad0, pad1;
    uint64_t table_off, tok_addr, out_addr;
};
static_assert(sizeof(PcEmbed) == 48, "embed_rows.comp's push block");

// The allocation base to bind and the table's byte offset inside it (pointer_base's contract).  Binding at
// offset 0 is what makes an interior row pointer legal for a storage buffer.
const void* bind_base(const void* p, uint64_t* off, const char* what) {
    const void* base = nullptr;
    need(buffer_base(p, &base, off), what, "the table is not a live device allocation or pinned host range");
    return base;
}

void launched(const char* what, Error e, const void* bound_base) {
    if (e == kSuccess) return;
    uint64_t dummy = 0;
    if (!device_address(bound_base, &dummy))
        std::fprintf(stderr,
                     "%s: dispatch failed (%d): the table is pinned host memory and this device did not import it "
                     "(VK_EXT_external_memory_host); STRATA_EMBED_VRAM=1 keeps the table in VRAM instead\n",
                     what, int(e));
    else
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

}  // namespace

// iq_kernels.cu:5348, answered for exactly the types shaders/embed_rows.comp dequantizes (see the file header).
bool embed_type_supported(int t) noexcept {
    return t == 8 || t == 13 || t == 14 || t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 30 || t == 42;
}

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) {
        std::fprintf(stderr, "iq_embed_rows: bad arguments\n");
        std::exit(1);
    }
    need(n_tok <= 65535, "iq_embed_rows", "n_tok exceeds the grid's y limit (65535)");
    need(row_bytes <= 0xFFFFFFFFull, "iq_embed_rows", "row_bytes does not fit the 32-bit push field");
    need(n_embd / 256 <= INT_MAX, "iq_embed_rows", "n_embd / 256 exceeds the int grid bound");

    uint64_t toff = 0;
    const void* base = bind_base(table, &toff, "iq_embed_rows");
    uint64_t ta = 0, oa = 0;
    need(device_address(tokens, &ta), "iq_embed_rows",
         "the token ids are not a live device allocation with a device address");
    need(device_address(out, &oa), "iq_embed_rows", "the output is not a live device allocation with a device address");
    need((ta % 4) == 0 && (oa % 4) == 0, "iq_embed_rows", "a device address is not 4-byte aligned");

    const PcEmbed pc{t, 1, static_cast<uint32_t>(row_bytes), static_cast<int32_t>(n_embd), 0, 0, toff, ta, oa};
    const void* binds[1] = {base};
    Grid g;
    g.x = static_cast<uint32_t>(n_embd / 256);
    g.y = static_cast<uint32_t>(n_tok);
    launched("iq_embed_rows",
             dispatch((Stream) stream, module_pipe("embed_rows"), &pc, sizeof pc, binds, 1, g, Grid{32, 1, 1}), base);
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) {
        std::fprintf(stderr, "iq_dequant_f32: bad arguments\n");
        std::exit(1);
    }
    if (n <= 0) return;
    need(n / 256 <= INT_MAX, "iq_dequant_f32", "n / 256 exceeds the int grid bound");

    uint64_t toff = 0;
    const void* base = bind_base(src, &toff, "iq_dequant_f32");
    uint64_t oa = 0;
    need(device_address(dst, &oa), "iq_dequant_f32", "the output is not a live device allocation with a device address");
    need((oa % 4) == 0, "iq_dequant_f32", "the output address is not 4-byte aligned");

    const PcEmbed pc{t, 0, 0, 0, 0, 0, toff, 0, oa};
    const void* binds[1] = {base};
    Grid g;
    g.x = static_cast<uint32_t>(n / 256);
    launched("iq_dequant_f32",
             dispatch((Stream) stream, module_pipe("embed_rows"), &pc, sizeof pc, binds, 1, g, Grid{32, 1, 1}), base);
}

}  // namespace strata::kernels
