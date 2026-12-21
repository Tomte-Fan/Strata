// src/engine/qsa_host.cpp - the QSA / KV host arithmetic the allocation path calls before any kernel runs
// (qsa.cu:699, qsa_decode_attn.cu:1212, kv_stream.cu:199, qsa_select.cu:3116 and 3791-3818).  Every function here is
// a store, a layout sum or an env read: none touches a device, so each is compiled instead of stubbed and answers
// what its CUDA original answers.  The kernels the answers size or switch stay named aborts until they are ported.
//
// The two questions that are NOT the CUDA build's answer, and why:
//
//   * qsa_topk_multi_scratch_ints is 0.  qsa_select.hpp:93 says exactly this for "a build without the multi-CTA
//     path: pass null" - CUDA returns 0 outside STRATA_EXPERIMENTAL_SM60, and a scratch of 0 ints means the caller
//     takes the plain select and builds no second graph (core/verify.cpp:200).  Nothing here reads that scratch.
//   * qsa_two_pass_on is false, with the one line two_pass::RequestStatus prints.  The two-pass scorer's readers
//     (qsa_two_pass_keys, the tp_* kernels) are CUDA kernels; answering the env variable's value would make the
//     program allocate the layout and then abort in a kernel that does not exist.  The switch is a request, and
//     qsa_two_pass_status.hpp exists so a request that cannot be honoured says so once (its own rule: HIP, Metal,
//     SYCL and older cards answer the same way).
#include "strata/kernels/qsa.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace strata::kernels {

// qsa.cu:699 - ONE PLACE COMPUTES ALL FOUR step words, so a caller cannot fill them inconsistently (n_kv, n_bid and
// width all derive from pos).  qsa_selection_width is the shared header's own inline, so this is the same width the
// CUDA build computes.
void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s) {
    if (host_step == nullptr) return;
    if (pos < 0) {
        std::fprintf(stderr, "qsa: qsa_step_fill: pos < 0\n");
        std::exit(1);
    }
    const int64_t n_kv = pos + 1;
    host_step[kStepPos] = (int32_t) pos;
    host_step[kStepNKv] = (int32_t) n_kv;
    host_step[kStepNBid] = (int32_t) (n_kv / s.idx_block);
    host_step[kStepWidth] = (int32_t) qsa_selection_width(n_kv, s);
}

// qsa_decode_attn.cu:1212 - partial accumulators (chunks x n_head x head_dim), then their maxima and sums, then 64
// floats of headroom.  HD is the compiled geometry's head_dim, exactly as the CUDA file defines it (the kernel
// rejects any other geometry at the call; sizing is still done with the compiled constant, not with s.head_dim), and
// CHUNK is the kernel's cells per block.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    constexpr int64_t kChunk = 64;   // qsa_decode_attn.cu:27
    const int64_t hd = (int64_t) strata::core::kCompiledGeometry.head_dim;
    const int64_t chunks = (cap + kChunk - 1) / kChunk;
    return (uint64_t) chunks * (uint64_t) s.n_head * (uint64_t) (hd + 2) + 64;
}

// kv_stream.cu:199 - one block (page) of K and V together, per format.  The per-head sizes are the shared headers'
// own inlines (kv_q4_bytes_per_head, kv_q8.hpp's group), so the four branches are the CUDA file's four branches.
uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                          : rows * (uint64_t) s.head_dim * 2 * 2;
}

// qsa_select.cu:3116 - 0 here for the reason in the header comment above (the CUDA non-SM60 branch, verbatim).
int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
    (void) nq;
    return 0;
}

// qsa_select.cu:3791 - the request, read once, answered where it cannot run (qsa_two_pass_status.hpp's own rule).
bool qsa_two_pass_on() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_TWO_PASS"));
    if (!status.requested()) return false;
    return status.on("this Vulkan backend");
}

// engine 0.2.37: STRATA_SELECT_F16_EXACT's mode (0 off).  The exact FP16 scorers are CUDA kernels, so the answer is 0,
// HIP's answer too, and a set switch says once that it is not used here.
int qsa_two_pass_f16_mode() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_F16_EXACT"), "STRATA_SELECT_F16_EXACT", true);
    if (status.requested()) (void) status.on("this Vulkan backend");
    return 0;
}

// qsa_select.cu:3799 - a diagnostic comparison against the plain select; the flag is read the same way.  False unless
// the env asks for it, and the two-pass path itself is off, so nothing runs even when it is true.
bool qsa_two_pass_check_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_TWO_PASS_CHECK");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

// qsa_select.cu:3806 - STRATA_SELECT_TWO_PASS_MIN (blocks), read once, default two_pass::kMinBlocksDefault.
int64_t qsa_two_pass_min_blocks() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_SELECT_TWO_PASS_MIN");
        const long long x = e ? std::atoll(e) : (long long) two_pass::kMinBlocksDefault;
        return (int64_t) (x < 0 ? 0 : x);
    }();
    return v;
}

// qsa_select.cu:3814 - the layout sum is header-only shared code (qsa_two_pass.hpp), so this is the same number.
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) {
    return two_pass::layout(nq_cap, max_blocks).total;
}

// qsa_pattn.cu:35 - "which prompt-attention score/value kernels run here".  Its only non-zero answer is 1, the
// sm_6x pair (STRATA_PATTN_SM60 + a STRATA_EXPERIMENTAL_SM60 build), and prompt QSA attention is out of the decode port's
// scope on every backend this one shares its outputs with.  So this build has no such kernels and says so the way
// the CUDA build does when it was compiled without them: one line, then the usual attention runs.
int pattn_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_PATTN_SM60");
        const int x = v != nullptr && *v != '\0' ? std::atoi(v) : 0;
        if (x == 0) return 0;
        std::fprintf(stderr,
                     "strata pattn: STRATA_PATTN_SM60 is set, but this build has no sm_6x kernels "
                     "(CUDA with STRATA_EXPERIMENTAL_SM60 only); the usual attention runs\n");
        return 0;
    }();
    return mode;
}

}  // namespace strata::kernels
