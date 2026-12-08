// src/engine/mmvq_il_policy.cpp - the interleaved int8 MMVQ family on Vulkan (the native decode chain):
// kernels::native_q8_1_il_bytes, native_q8_1_interleave, native_quantize_q8_1_il, native_mmvq_il and
// native_mmvq_il_supported.
//
// native_mmvq.cu has a NON-CUDA block for exactly these (`#else  // HIP: no interleaved path`, :3994) and its
// answers are the ones a build without the m16n8k32 int8 kernels must give:
//
//   native_q8_1_il_bytes      = native_q8_1_bytes(n_in, ncols) * 2      (the two images side by side)
//   native_mmvq_il_supported  = false                                   (so the callers take the bf16 path)
//   native_mmvq_il            = native_mmvq(...)                         (that path, by name)
//   native_q8_1_interleave    / native_quantize_q8_1_il  throw "CUDA only" - they are unreachable when
//                                                       `supported` is false, and the CUDA's own non-CUDA block
//                                                       refuses them rather than writing a wrong image
//
// `verify.cpp:1170` asks for the byte count while allocating its buffers (unconditionally), which is why this
// family is on the token loop's path even though no kernel of it runs here.
#include "strata/kernels/native_mmvq.hpp"

#include <cstddef>
#include <stdexcept>

namespace strata::kernels {

std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }

bool native_mmvq_il_supported(int, int, int) { return false; }

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* /*x_il*/, float* y, int n_in,
                    int n_out, int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}

void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}

}  // namespace strata::kernels
