// src/engine/gemm_host.cpp - the Gemm object's lifetime on Vulkan: the destructor, which has to exist because the
// token path declares a Gemm and lets it go out of scope (a one-token prompt never calls into it).
//
// The rest of the class is src/engine/prefill_gemm.cpp now: init / init_external / rebind /
// bf16 / f16 and the policy answers.  `native()` stays a named abort until the per-format BF16 dequantizers land.
//
// The destructor frees only what `init` allocated itself.  A caller-owned buffer (`init_external`, the prompt
// path's borrow from the expert cache) is not ours: every member is null-initialised by the default constructor,
// so a Gemm that never ran init frees nothing.
#include "strata/prefill/gemm.hpp"

#include "strata/gpu/runtime.hpp"

namespace strata::prefill {

Gemm::~Gemm() {
    if (!external_ && scratch_ != nullptr) (void) strata::gpu::free_device(scratch_);
    scratch_ = nullptr;
}

}  // namespace strata::prefill
