// src/engine/prefill_flags.cpp - the prompt path's switches, on the Vulkan backend: entry points that, on the HIP
// build, store into a device symbol or read one, and that the CUDA build defines as explicit no-ops (gemm.cu:122,
// 133, 605; kernels.cu:2856, 2868, 2879).  None of them touches a device on a CUDA card, and none does here.
//
// EVERY answer is the non-HIP (CUDA) branch's, verbatim, because that is the branch this backend is: the FP16
// range counters and the FP16 activation image do not exist, `prompt_f16` is false (the prompt's 16-bit GEMMs stay
// on the default route - on HIP it is rocBLAS tuning that turns it on), and `gemm_dequant_side` is false, which is
// also the HIP build's answer: the side dequant is a stream-and-event arrangement in gemm.cu with no analogue here.
// Nothing is switched on that a kernel would then have to honour.
//
// The prompt GEMM itself (Gemm::native / bf16 / f16, and the prefill kernels behind them) stays named aborts; these
// entry points only decide which of its routes would be asked for, and the abort names the kernel that is missing.
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

namespace strata::prefill {

// gemm.cu:661 - CUDA reads STRATA_DEQUANT_SIDE; this backend has no side dequant, which is the HIP answer (false).
bool gemm_dequant_side() { return false; }

// gemm.cu:605 - CUDA: false (the HIP branch is the one that resolves per card).  Unchanged here.
bool prompt_f16() { return false; }

// kernels.cu:2856 - CUDA: no-op, "the activation image is always BF16".
void set_act_f16(bool on) { (void) on; }

// kernels.cu:2868 - CUDA: no-op.
void set_f16_range(bool on) { (void) on; }

// gemm.cu:122 - CUDA: no-op.
void gemm_set_f16_range(bool on) { (void) on; }

// gemm.cu:133 / kernels.cu:2879 - CUDA: false, and the caller keeps its own reading of the range.
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
    (void) max_abs;
    (void) over;
    (void) reset;
    return false;
}
bool f16_range_read(float& max_abs, unsigned long long& over, bool reset) {
    (void) max_abs;
    (void) over;
    (void) reset;
    return false;
}

}  // namespace strata::prefill
