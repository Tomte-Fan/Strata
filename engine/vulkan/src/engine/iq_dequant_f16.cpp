// src/engine/iq_dequant_f16.cpp - an IQ pack's expert blocks to FP16 on Vulkan (the prompt's expert
// path): kernels::iq_dequant_f16 and kernels::iq_dequant_gu_f16 over shaders/pf_iq_dequant.comp.
//
// iq_kernels.cu:5434 is the CUDA's own entry pair.  `iq_dequant_f16` dequantizes a flat run of 256-value
// superblocks (the down role) and may apply one `scale` to the converted values; `iq_dequant_gu_f16` dequantizes
// a role matrix - `per_row = n_embd/256` superblocks a row - into the INTERLEAVED gate/up layout the FP16 expert
// product reads (row 2r = gate, row 2r+1 = up), with `tail[0]`/`tail[1]` applied when the pack carries them.
//
// The formats are the ones this family's packs use, and the pack's own native_experts.txt names them per layer:
// IQ2_S (22) and IQ3_XXS (18) and IQ3_S (21) and IQ4_XS (23) for gate/up, IQ4_NL (20) and Q2_0 (42) for down.
// Any other type is refused by name rather than silently leaving the destination unwritten - which is what the
// CUDA's `is_iq` check exists to prevent (`iq_kernels.cu`'s own comment: "an unknown type used to leave dst
// unwritten, a wrong prompt and no error").
//
// The CODEBOOKS come from the generated quant header (strata-quant-common.h, the same file the CUDA's tables are
// generated into): iq2s_grid, iq3xxs_grid, iq3s_grid, ksigns_iq2xs and kmask_iq2xs are uploaded once into one
// device buffer whose layout the shader's header documents.
#include "strata/kernels/iq_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

// the table buffer's layout, byte for byte with pf_iq_dequant.comp's #defines
constexpr size_t kIq2sOff = 0, kIq3xxsOff = 8192, kIq3sOff = 9216, kSignsOff = 11264, kMasksOff = 11392;
constexpr size_t kTableBytes = 11408;

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "pf_iq_dequant") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan iq dequant: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan iq dequant: shader 'pf_iq_dequant' is not in the embedded set\n");
        std::exit(1);
    }
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) refuse(what, "a pointer is not a 4-byte aligned device allocation");
    return a;
}

// One device buffer with the five codebooks, filled from the generated header on first use.
uint64_t tables() {
    static strata::gpu::vulkan::PerCard<uint64_t> per_card;
    uint64_t& at = per_card.here();
    if (at != 0) return at;
    std::vector<uint8_t> t(kTableBytes, 0);
    std::memcpy(t.data() + kIq2sOff, iq2s_grid, sizeof(iq2s_grid));
    std::memcpy(t.data() + kIq3xxsOff, iq3xxs_grid, sizeof(iq3xxs_grid));
    std::memcpy(t.data() + kIq3sOff, iq3s_grid, sizeof(iq3s_grid));
    std::memcpy(t.data() + kSignsOff, ksigns_iq2xs, sizeof(ksigns_iq2xs));
    std::memcpy(t.data() + kMasksOff, kmask_iq2xs, sizeof(kmask_iq2xs));
    void* dev = nullptr;
    if (strata::gpu::malloc_device_raw(&dev, kTableBytes) != strata::gpu::kSuccess || dev == nullptr)
        refuse("iq dequant", "the codebook buffer could not be allocated");
    if (strata::gpu::memcpy_sync(dev, t.data(), kTableBytes, strata::gpu::kHostToDevice) != strata::gpu::kSuccess)
        refuse("iq dequant", "the codebooks could not be copied to the device");
    at = addr(dev, "iq dequant");
    return at;
}

// the formats this module carries (the pack's own set)
bool supported(int t) {
    return t == 18 || t == 20 || t == 21 || t == 22 || t == 23 || t == 42 || t == 12 || t == 13 || t == 14 || t == 10 || t == 11 || t == 8 || t == 7;
}

const char* type_name(int t) {
    switch (t) {
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 42: return "Q2_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 8: return "Q8_0";
        case 7: return "Q5_1";
        default: return "not an IQ format this port carries";
    }
}

struct PcIq {
    int32_t type;
    int32_t mode;   // 0 flat, 1 gate/up
    int32_t per_row;
    int32_t pad0;
    int64_t n;
    uint64_t src, src2, dst, tail, tables;
};
static_assert(sizeof(PcIq) == 64, "pf_iq_dequant.comp's push block");

}  // namespace

// iq_kernels.cu:5398 - the flat form (a role matrix's blocks in order)
void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    const char* what = "iq_dequant_f16";
    if (!supported(t))
        refuse(what, std::string("type ") + std::to_string(t) + " (" + type_name(t) +
                         ") is not ported; the prompt's expert formats are IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, "
                         "Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 and Q5_1");
    if (n <= 0) return;
    if (n % 256 != 0) refuse(what, "the value count is not a multiple of 256");
    PcIq pc{};
    pc.type = t;
    pc.mode = 0;
    pc.n = n;
    pc.src = addr(src, what);
    pc.dst = addr(dst, what);
    if (scale != nullptr) pc.tail = addr(scale, what);
    pc.tables = tables();
    Grid g;
    g.x = static_cast<uint32_t>(n / 256);
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{32, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

// iq_kernels.cu:5434 - gate and up, interleaved into rows 2r / 2r+1
void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* tail) {
    const char* what = "iq_dequant_gu_f16";
    if (!supported(t)) refuse(what, std::string("type ") + std::to_string(t) + " is not an IQ format this port carries");
    if (n_embd % 256 != 0) refuse(what, "n_embd is not a multiple of 256");
    const int64_t per_row = n_embd / 256;
    if (n_ff <= 0 || per_row <= 0) return;
    if (n_ff * per_row > 0x7FFFFFFFll) refuse(what, "the role matrix has more superblocks than the grid can hold");
    PcIq pc{};
    pc.type = t;
    pc.mode = 1;
    pc.per_row = static_cast<int32_t>(per_row);
    pc.src = addr(gate, what);
    pc.src2 = addr(up, what);
    pc.dst = addr(dst, what);
    if (tail != nullptr) pc.tail = addr(tail, what);
    pc.tables = tables();
    Grid g;
    g.x = static_cast<uint32_t>(n_ff * per_row);
    g.y = 2;
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{32, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

}  // namespace strata::kernels
