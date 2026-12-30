// src/engine/mtp_small.cpp - the MTP draft layer's small kernels on Vulkan, over shaders/mtp_small.comp:
//
//   verify_kernels.cu      gather_rows, mtp_select
//   s2_expert_grouped.cu   moe_group_resident
//   native_qsa_indexer.cu  native_qsa_restore_spare (the q4_lite build)
//   elementwise.cu         copy_from_mapped_multi (as the CUDA's STRATA_MTP_MULTI_COPY=0 path: one copy a launch)
//
// Copies and integer bookkeeping: the gate is bitwise.  Host-mapped memory (mtp_select's out / out_p, the
// mapped side of copy_from_mapped_multi) has no device address on this runtime, so it is bound as a buffer.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "mtp_small") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan mtp small: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan mtp small: shader 'mtp_small' is not in the embedded set\n");
        std::exit(1);
    }
    return p;
}

struct PcMtp {
    int32_t mode, j, flags, k_per_tok, n;
    uint32_t row_w;
    uint64_t blob, a, b, c, d, e, f, g;
};
static_assert(sizeof(PcMtp) == 88, "mtp_small.comp's push block");

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "%s: a pointer is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

void run(const PcMtp& pc, uint32_t groups, const void* const* binds, uint32_t n_binds, const char* what, void* stream) {
    Grid g;
    g.x = groups;
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, binds, n_binds, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

}  // namespace

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    if (n <= 0) return;
    if (row_bytes % 4 != 0 || row_bytes / 4 > 0xffffffffll || n > 0x7fffffffll) {
        std::fprintf(stderr, "gather_rows: rows of %lld bytes (a whole number of 4-byte words) x %lld are not supported here\n",
                     (long long) row_bytes, (long long) n);
        std::exit(1);
    }
    PcMtp pc{};
    pc.mode = 0;
    pc.n = int32_t(n);
    pc.row_w = uint32_t(row_bytes / 4);
    pc.a = addr(src, "gather_rows");
    pc.b = addr(ids, "gather_rows");
    pc.c = addr(dst, "gather_rows");
    run(pc, 48 * 8, nullptr, 0, "gather_rows", stream);
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    PcMtp pc{};
    pc.mode = 1;
    pc.j = j;
    pc.row_w = uint32_t(R_stride);
    pc.a = addr(R_src, "mtp_select");
    pc.b = addr(ids, "mtp_select");
    pc.c = addr(row_dev, "mtp_select");
    pc.d = addr(R_dst, "mtp_select");
    pc.e = addr(tok_dst, "mtp_select");
    const bool with_p = probs != nullptr && out_p != nullptr;
    if (with_p) pc.f = addr(probs, "mtp_select");
    pc.flags = (out != nullptr ? 1 : 0) | (with_p ? 2 : 0);
    // a binding must always be valid: an absent one points at the row it never writes through (flags say so)
    const void* binds[2] = {out != nullptr ? (const void*) out : (const void*) tok_dst,
                            with_p ? (const void*) out_p : (const void*) tok_dst};
    run(pc, 1, binds, 2, "mtp_select", stream);
}

#if defined(STRATA_Q4_LITE)
// After a rejected draft the index row of the first unfinished block holds a key made from rejected tokens: the spare key goes back.
void native_qsa_restore_spare(const QsaIndexerLayers& layers, int count, int64_t row, void* stream) {
    if (!stream || count < 1 || count > QsaIndexerLayers::kMax || row < 0 || row > INT32_MAX / 4)
        throw std::invalid_argument("native QSA indexer: invalid spare row launch");
    for (int i = 0; i < count; i += 2) {
        PcMtp pc{};
        pc.mode = 3;
        pc.n = int32_t(row);
        pc.flags = count - i >= 2 ? 2 : 1;
        pc.a = addr(layers.dead[i], "qsa_restore_spare");
        pc.b = addr(layers.pooled[i], "qsa_restore_spare");
        pc.c = addr(layers.block_pos[i], "qsa_restore_spare");
        if (pc.flags == 2) {
            pc.d = addr(layers.dead[i + 1], "qsa_restore_spare");
            pc.e = addr(layers.pooled[i + 1], "qsa_restore_spare");
            pc.f = addr(layers.block_pos[i + 1], "qsa_restore_spare");
        }
        run(pc, 1, nullptr, 0, "qsa_restore_spare", stream);
    }
}
#endif

void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream) {
    if (n < 1 || n > 128) { std::fprintf(stderr, "moe_group_resident: n must be 1..128\n"); std::exit(1); }
    if (((uintptr_t) grp_ptr & 7) != 0) { std::fprintf(stderr, "moe_group_resident: grp_ptr must be 8-byte aligned\n"); std::exit(1); }
    PcMtp pc{};
    pc.mode = 2;
    pc.n = n;
    pc.k_per_tok = k_per_tok;
    pc.blob = uint64_t(blob);
    uint64_t b = 0;
    if (!device_address(base, &b)) {
        std::fprintf(stderr, "moe_group_resident: the experts are not a device allocation\n");
        std::exit(1);
    }
    pc.a = addr(ids, "moe_group_resident");
    pc.b = b;
    pc.c = addr(grp_ptr, "moe_group_resident");
    pc.d = addr(grp_start, "moe_group_resident");
    pc.e = addr(counts, "moe_group_resident");
    pc.f = addr(ent_dst, "moe_group_resident");
    pc.g = addr(ent_tok, "moe_group_resident");
    run(pc, 1, nullptr, 0, "moe_group_resident", stream);
}

// elementwise.cu: the CUDA's one-launch path packs up to 8 copies; its STRATA_MTP_MULTI_COPY=0 path (one launch a
// copy) is what this does, with the same choice of the float4 or the word kernel.
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > 8) { std::fprintf(stderr, "copy_from_mapped_multi: at most 8 copies\n"); std::exit(1); }
    for (int i = 0; i < n; ++i) {
        const MappedCopy& c = copies[i];
        if (c.words <= 0) continue;
        if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0)
            copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
        else
            copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
    }
}

}  // namespace strata::kernels
