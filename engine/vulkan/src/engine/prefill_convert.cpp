// src/engine/prefill_convert.cpp - the small kernels of a prompt chunk on Vulkan:
// engine/src/prefill/kernels.cu's conversions, copies, gathers and the Strata Q2 blob dequantizer.
//
// Ported (each one shaders/pf_convert.comp, a mode a kernel):
//   to_f16, round_f16, to_bf16, copy_i32, copy_f32_wide, gather_rows16, split_q, sums_to_f16, f16_to_f32_wide,
//   fewrows_record, blob_dequant_f16.
//
// None of these is the prompt's cost: they are the images and copies around the GEMMs (`prefill::Gemm`, batch 2).
// They are here first because they are exact, independently gateable, and the GEMM cannot run without them.
//
// THE TWO FP16 CONVERSIONS ARE NOT ONE.  `to_f16` is `hf` (`__float2half_rn`: an overflow becomes inf), while
// `sums_to_f16` and the SwiGLU producers use `hf_sat` (finite values clamp to 65504 so a huge activation cannot
// become inf and then NaN in the down projection; a NaN stays a NaN).  tests/vk_prefill_test.cpp gates both, and
// the difference is observable at 70000.
//
// `to_bf16` writes `act16`, which is BF16 on this backend: its FP16 branch belongs to gfx103x's prompt path
// (`set_act_f16`, called from Prefill::init only where `prompt_f16()` holds) and the shader carries the BF16
// branch.  `ylo` is the low half of the 16-bit split (W.xn16 + W.xn16_lo), `bf16(x - f32(hi))`.
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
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
            std::fprintf(stderr, "vulkan prefill convert: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill convert: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a)) {
        std::fprintf(stderr, "prefill convert: %s: pointer %p is not a live device allocation\n", what, p);
        std::exit(1);
    }
    return a;
}

struct PcPf {
    int32_t mode, pad0;
    int64_t n, n2, n3;
    uint64_t x, y, lo;
};
static_assert(sizeof(PcPf) == 56, "pf_convert.comp's push block");

void run(int32_t mode, int64_t n, const void* x, void* y, const void* lo, int64_t n2, int64_t n3, uint32_t groups,
         const char* what, void* stream) {
    const PcPf pc{mode, 0, n, n2, n3, addr(x, what), y != nullptr ? addr(y, what) : 0ull,
                  lo != nullptr ? addr(lo, what) : 0ull};
    Grid g;
    g.x = groups == 0 ? 1 : groups;
    const Error e =
        dispatch((Stream) stream, module_pipe("pf_convert"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}


// A pure copy whose source or destination is HOST memory.  CUDA's copy kernels read/write mapped host memory
// directly (the engine hands them `m.ids`, `P.host_x` and the like); this backend's shaders cannot, so the same
// bytes move through the runtime's copy path instead - the kernel and the copy are both a straight copy, so the
// result is identical.  Returns false when BOTH sides are device memory (the kernel's case).
bool host_copy(void* dst, const void* src, int64_t bytes, void* stream) {
    uint64_t a = 0;
    const bool dst_dev = device_address(dst, &a);
    const bool src_dev = device_address(src, &a);
    if (dst_dev && src_dev) return false;
    if (stream != nullptr) {
        const gpu::Error e = gpu::stream_synchronize((Stream) stream);   // the record order this copy takes the place of
        if (e != kSuccess) {
            std::fprintf(stderr, "prefill convert: synchronising before a host copy failed (%d)\n", int(e));
            std::exit(1);
        }
    }
    if (dst_dev) {
        if (gpu::memcpy_sync(dst, src, size_t(bytes), gpu::kHostToDevice) != gpu::kSuccess) {
            std::fprintf(stderr, "prefill convert: host -> device copy failed\n");
            std::exit(1);
        }
    } else if (src_dev) {
        if (gpu::memcpy_sync(dst, src, size_t(bytes), gpu::kDeviceToHost) != gpu::kSuccess) {
            std::fprintf(stderr, "prefill convert: device -> host copy failed\n");
            std::exit(1);
        }
    } else {
        std::memcpy(dst, src, size_t(bytes));
    }
    return true;
}

uint32_t groups_for(int64_t count) {
    const int64_t b = (count + 255) / 256;
    return uint32_t(b <= 0 ? 1 : (b < 65535 ? b : 65535));   // grid-stride past this
}

}  // namespace

// kernels.cu:2899
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    run(0, n, x, y, nullptr, 0, 0, groups_for((n + 1) / 2), "prefill/to_f16", stream);
}

// kernels.cu:2904
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    run(1, n, x, y, nullptr, 0, 0, groups_for(n), "prefill/round_f16", stream);
}

// kernels.cu:2909
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    run(2, n, x, y, ylo, 0, 0, groups_for((n + 1) / 2), "prefill/to_bf16", stream);
}

// kernels.cu:3311
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (host_copy(dst, src, n * 4, stream)) return;
    run(3, n, src, dst, nullptr, 0, 0, groups_for(n), "prefill/copy_i32", stream);
}

// kernels.cu:3322
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (host_copy(dst, src, n * 4, stream)) return;
    run(4, n, src, dst, nullptr, 0, 0, groups_for(n), "prefill/copy_f32_wide", stream);
}

// kernels.cu:3335
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    if ((width % 8) != 0) {
        std::fprintf(stderr, "prefill/gather_rows16: width %lld is not a multiple of 8\n", (long long) width);
        std::exit(1);
    }
    // x = the source rows, y = the destination, lo = the row index array (the push has three pointers)
    run(5, n, x16, dst16, src, width, 0, groups_for(n * (width / 8)), "prefill/gather_rows16", stream);
}

// kernels.cu:2529
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    if (T <= 0) return;
    run(6, T, q_full, q, nullptr, 0, 0, groups_for(T * strata::core::kCompiledGeometry.n_head * 256), "prefill/split_q", stream);
}

// kernels.cu:3422
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    run(7, n, x, y, nullptr, 0, 0, groups_for((n + 1) / 2), "prefill/sums_to_f16", stream);
}

// kernels.cu:3427
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    run(8, n, src, dst, nullptr, 0, 0, groups_for(n), "prefill/f16_to_f32_wide", stream);
}

// kernels.cu:3292.  The blob is written as a VALUE (the record carries the device pointer), so it goes in the
// push block's overlay slot rather than being bound as a buffer.
void fewrows_record(void* rec, const void* blob, int ne, int o0, void* stream) {
    const PcPf pc{9, 0, ne, o0, 0, addr(rec, "fewrows_record"), uint64_t(reinterpret_cast<uintptr_t>(blob)), 0};
    Grid g;
    g.x = 1;
    const Error e =
        dispatch((Stream) stream, module_pipe("pf_convert"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "prefill/fewrows_record: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

// kernels.cu:3276
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    // one thread a code byte (four weights): 2*FF*(N/4) gate/up bytes, then N*(FF/4) down bytes
    constexpr int64_t N = strata::core::kCompiledGeometry.n_embd, FF = strata::core::kCompiledGeometry.n_ff;   // 2560, 640
    const int64_t total = (int64_t) 2 * FF * (N / 4) + N * (FF / 4);
    run(10, total, blob, gu16, down16, 0, 0, groups_for(total), "prefill/blob_dequant_f16", stream);
}

}  // namespace strata::prefill
