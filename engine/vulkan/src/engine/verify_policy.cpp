// src/engine/verify_policy.cpp - the verify window's capability answers (the native decode chain):
// kernels::argmax_rows_scratch_bytes, argmax_rows, argmax_rows_wanted, multi_block_head_ops, pdl_supported and
// pdl_scope.
//
// Each mirrors the engine's own non-CUDA statement of the same question:
//
//   argmax_rows_scratch_bytes  0        (verify_kernels.cu's non-CUDA block, :991)
//   argmax_rows                refuses by name - the multi-block row argmax is not built here, exactly as that
//                              block's own message says; `argmax_rows_wanted()` is false, so no caller reaches it
//   argmax_rows_wanted         false    (the row argmax takes the caller's own path)
//   multi_block_head_ops       false    (the head's ops run one block, the form that was ported)
//   pdl_supported              false    (programmatic dependent launch is a CUDA >= 11.8 stream feature)
//   pdl_scope                  0        (no launch scope without it)
//   native_expert_null_hits_*  none     (the kernels here keep no null-expert counter: the verifier's guard is off, as on Metal)
//   qsa_block_select_lsa       false    (STRATA_QSA_SELECT_H16's one-pass selection is not built: the prompt selects its blocks as ever)
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

uint64_t argmax_rows_scratch_bytes(int) { return 0; }

void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}

bool argmax_rows_wanted() { return false; }

bool multi_block_head_ops() { return false; }

// verify_kernels.cu:1808's own storage: a per-thread flag the verify window's recorder sets around a capture.
// (A plain `int pdl_scope()` here would carry the SAME mangled name - free functions do not mangle their return
// type - and the caller would write through a garbage reference: that was a real segfault, found by gdb at
// verify.cpp:1496.)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() { return false; }

uint32_t native_expert_null_hits_take() noexcept { return 0; }
#ifdef STRATA_Q4_LITE
volatile uint32_t* native_expert_null_hits_mapped(int) noexcept { return nullptr; }
#endif

bool qsa_block_select_lsa(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t, const QsaShapes&,
                          int32_t*, void*, int64_t, void*, uint64_t, int64_t) {
    return false;
}

}  // namespace strata::kernels
