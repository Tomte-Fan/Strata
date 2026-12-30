// src/engine/mmvq.cpp - the dense GEMV seam on Vulkan: the single-column
// native_mmvq and its q8_1 activation quantizer, transcribed from engine/src/kernels/cuda/native_mmvq.cu:
//
//   native_quantize_q8_1_kernel (155, launched by 3094)   -> shaders/mmvq.comp mode 0
//   native_mmvq              (3562, the ncols == 1 body)  -> shaders/mmvq.comp mode 1
//   native_q8_1_bytes        (3089) and native_mmvq_weight_bytes (3533): host arithmetic, no launch
//   the packed-layout switches (2495, 2827, 2960, 2872, 2922, 3076): host policy, all answering no (below)
//
// Types.  native_mmvq_supported answers for exactly the formats this backend has a device-gated dot for AND the
// flagship pack's dense / shared-expert census uses:
//
//   8  Q8_0     ffn_down_shexp
//   12 Q4_K     attn_gate / attn_q / attn_qkv / attn_output / ssm_out / ffn_gate_shexp / ffn_up_shexp
//   13 Q5_K     the same roles plus attn_v
//   14 Q6_K     the same plus output.weight (the head)
//   20 IQ4_NL   ffn_down_shexp, per_layer_token_embd
//   23 IQ4_XS   the attention and shared-expert rows, token_embd
//
// Everything else says no, and a "no" keeps that tensor off the native path entirely (core/native_dense.cpp
// consults this before loading), so a pack with Q3_K (11), an IQ2_XXS / IQ2_XS (16, 17), an NVFP4 (40) or a
// trellis (144-149) dense projection gets a load that does not claim what it cannot run - rather than numbers
// from a kernel that was never ported.  Q4_0 (2) and Q5_1 (7) are also refused: the pack has neither, and their
// f32 dot tails do not reproduce the CUDA build's contraction (see tests/dense_host_dots.hpp).
//
// Multi-column calls run as one launch with grid.y = ncols (the stage-1 spec-decode shapes the CUDA kernels were
// written for); each column's dots, lane assignment and warp tree are the single-column ones, so column j is
// bitwise the single-column result, which is the property native_mmvq_multi_exact pins on the CUDA side.
//
// Argument checks throw (std::invalid_argument / std::runtime_error), as native_mmvq.cu throws, because
// core/layer.cpp's gemv_quantized catches and reports them by projection name; the seams that cannot report
// (the expert and embedding paths) abort with a message instead.
#include "strata/kernels/native_mmvq.hpp"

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

constexpr int kQ8K = 32;
constexpr int kQ81Bytes = 36;   // block_q8_1: half2 ds + 32 int8 codes

// Fmt<T> of native_mmvq.cu's SmallTraits plus the block shape: qk values per block, bytes per block, dot calls
// per block (ipb = qi / vdr, the qdot decomposition) and the iqs of call 0 (step = vdr).
struct FmtD {
    int qk, bytes, ipb, step;
};

bool fmt_of(int t, FmtD* f) {
    switch (t) {
        case 8: *f = {32, 34, 4, 2}; return true;      // Q8_0:  VDR 2, QI 8
        case 12: *f = {256, 144, 16, 2}; return true;  // Q4_K:  QR4_K 2, QI 32
        case 13: *f = {256, 176, 16, 2}; return true;  // Q5_K:  QR5_K 2, QI 32
        case 14: *f = {256, 210, 32, 1}; return true;  // Q6_K:  QR6_K 2, QI 32
        case 20: *f = {32, 18, 2, 2}; return true;     // IQ4_NL: VDR 2, QI 4
        case 23: *f = {256, 136, 8, 4}; return true;   // IQ4_XS: VDR 4, QI 32
        default: return false;
    }
}

Pipeline module_pipe(const char* name) {
    static thread_local std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) throw std::runtime_error("vulkan mmvq: " + err);
        break;
    }
    if (!p) throw std::runtime_error(std::string("vulkan mmvq: shader '") + name + "' is not in the embedded set");
    cache.emplace(name, p);
    return p;
}

uint64_t addr_of(const void* p, const char* what) {
    uint64_t a = 0;
    if (!p || !device_address(p, &a)) {
        throw std::invalid_argument(std::string("native MMVQ: ") + what +
                                    " is not a live device allocation with a device address");
    }
    if (a % 4) throw std::invalid_argument(std::string("native MMVQ: ") + what + " is not 4-byte aligned");
    return a;
}

void check_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null stream");
}

// The push block, word for word mmvq.comp's `layout(push_constant)` struct.
struct PcMmvq {
    int32_t mode, fmt, nb, ipb, step, n_in, n_out, ncols;
    uint32_t row_bytes, xbir;
    uint64_t o_addr, q_addr, w_addr;
};
static_assert(sizeof(PcMmvq) == 64, "mmvq.comp's push block");

// The extents mmvq.comp reads, checked ALWAYS (arithmetic on the geometry, not a diagnostic): a wrong format,
// a truncated weight blob or a `n_out` past the rows it has is a VM fault on the card with no message.  The
// shader indexes rows as `w_addr + row * row_bytes` for row < n_out and codes as 32 int8 a row, so the three
// buffers' sizes fall out of the push block's own fields.
void check_extents(const PcMmvq& pc, const void* weights, const void* x_q8_1, const void* y, int n_in, int n_out,
                   int ncols) {
    uint64_t rows = 0;
    if (!allocation_range(weights, nullptr, &rows)) {
        std::fprintf(stderr, "native MMVQ: the weights are not a device allocation or host import\n");
        std::exit(1);
    }
    const uint64_t w_need = uint64_t(pc.row_bytes) * uint64_t(pc.n_out);
    if (w_need > rows) {
        std::fprintf(stderr,
                     "native MMVQ: format %d needs %llu bytes of weights (%d rows x %u) but the allocation holds "
                     "%llu (%lld over)\n",
                     pc.fmt, (unsigned long long) w_need, pc.n_out, pc.row_bytes, (unsigned long long) rows,
                     (long long) (w_need - rows));
        std::exit(1);
    }
    uint64_t q_bytes = 0;
    if (!allocation_range(x_q8_1, nullptr, &q_bytes) || uint64_t(pc.xbir) * uint64_t(ncols) > q_bytes) {
        std::fprintf(stderr, "native MMVQ: the q8_1 activations are short (need %u per column)\n", pc.xbir);
        std::exit(1);
    }
    uint64_t y_bytes = 0;
    if (!allocation_range(y, nullptr, &y_bytes) || uint64_t(n_out) * uint64_t(ncols) * 4u > y_bytes) {
        std::fprintf(stderr, "native MMVQ: the output is short (need %d x %d floats)\n", n_out, ncols);
        std::exit(1);
    }
    (void) n_in;
}

// lds: mmvq_lds, the GEMV build that stages the activations in shared memory (mode 1, when they fit)
void run(Stream s, const PcMmvq& pc, uint32_t gx, uint32_t gy, bool lds = false) {
    Pipeline p = module_pipe(lds ? "mmvq_lds" : "mmvq");
    const Error e = dispatch(s, p, &pc, sizeof pc, nullptr, 0, Grid{gx, gy, 1}, Grid{256, 1, 1});
    if (e != kSuccess) throw std::runtime_error("native MMVQ launch: dispatch failed (" + std::to_string(int(e)) + ")");
}

}  // namespace

// native_mmvq.cu:3089
std::size_t native_q8_1_bytes(int n_in, int ncols) {
    if (n_in <= 0 || n_in % kQ8K != 0)
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    if (ncols < 1) throw std::invalid_argument("native MMVQ requires 1 <= ncols");
    return std::size_t(ncols) * std::size_t(n_in / kQ8K) * std::size_t(kQ81Bytes);
}

// native_mmvq.cu:3094 (native_quantize_q8_1_kernel): columns are contiguous and n_in is a multiple of 32, so
// ncols columns quantize as one vector of ncols * n_in elements - every 32-element block stays inside one column.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % kQ8K != 0)
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    if (ncols < 1) throw std::invalid_argument("native MMVQ requires 1 <= ncols");
    check_stream(stream);
    const int64_t n_total = int64_t(n_in) * int64_t(ncols);
    if (n_total > INT_MAX) throw std::invalid_argument("native MMVQ requires n_in * ncols <= INT_MAX");
    PcMmvq pc{};
    pc.mode = 0;
    pc.n_in = n_in;
    pc.ncols = ncols;
    pc.o_addr = addr_of(x, "the FP32 activations");
    pc.q_addr = addr_of(x_q8_1, "the q8_1 scratch");
    run((Stream) stream, pc, static_cast<uint32_t>((n_total + 255) / 256), 1);
}

// native_mmvq.cu:3108
void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    if (n_in <= 0 || n_in % kQ8K != 0)
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    if (ncols < 1) throw std::invalid_argument("native MMVQ requires 1 <= ncols");
    check_stream(stream);
    const int64_t n_total = int64_t(n_in) * int64_t(ncols);
    if (n_total > INT_MAX) throw std::invalid_argument("native MMVQ requires n_in * ncols <= INT_MAX");
    PcMmvq pc{};
    pc.mode = 2;
    pc.n_in = n_in;
    pc.ncols = ncols;
    pc.o_addr = addr_of(gate, "the gate activations");
    pc.w_addr = addr_of(up, "the up activations");
    pc.q_addr = addr_of(x_q8_1, "the q8_1 scratch");
    run((Stream) stream, pc, static_cast<uint32_t>((n_total + 255) / 256), 1);
}

// native_mmvq.cu:3150: the head's Q5_K read.  CUDA's body is exactly `native_quantize_q8_1` followed by
// `native_q5_k_mmvq`; the ported module's Q5_K dot IS `native_q5_k_mmvq`'s arithmetic (vk-mmvq gates it bitwise
// against the stored CUDA goldens), so this is the same two calls rather than a second kernel.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1, float* y, int n_in, int n_out,
                     int ncols, void* stream) {
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_mmvq(13, weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// native_mmvq.cu:3528, answered for this backend's gated set only (see the file header).
bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 8 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23;
}

// native_mmvq.cu:3533: the byte walk core/native_dense.cpp sizes its allocation with.
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    FmtD f{};
    if (!fmt_of(ggml_type, &f)) throw std::invalid_argument("unsupported native MMVQ GGML type");
    if (n_in <= 0 || n_in % f.qk != 0)
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / f.qk) * std::size_t(f.bytes);
    if (row_bytes > SIZE_MAX / std::size_t(n_out)) throw std::length_error("native MMVQ weight byte count overflows size_t");
    return row_bytes * std::size_t(n_out);
}

// native_mmvq.cu:3562, the ncols == 1 body (grid.y carries the columns, so a multi-column call is one launch
// whose every column is bitwise the single-column call - native_mmvq_multi_exact's property).
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 void* stream) {
    FmtD f{};
    if (!fmt_of(ggml_type, &f)) {
        throw std::invalid_argument("unsupported native MMVQ GGML type " + std::to_string(ggml_type) +
                                    " (this backend has no device-gated dot for it)");
    }
    if (n_in <= 0 || n_in % f.qk != 0)
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    if (ncols < 1 || ncols > 65535) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 65535");
    check_stream(stream);
    PcMmvq pc{};
    pc.mode = 1;
    pc.fmt = ggml_type;
    pc.nb = n_in / f.qk;
    pc.ipb = f.ipb;
    pc.step = f.step;
    pc.n_in = n_in;
    pc.n_out = n_out;
    pc.ncols = ncols;
    pc.row_bytes = static_cast<uint32_t>(std::size_t(n_in / f.qk) * std::size_t(f.bytes));
    pc.xbir = static_cast<uint32_t>(std::size_t(n_in / kQ8K) * kQ81Bytes);
    pc.o_addr = addr_of(y, "the output");
    pc.q_addr = addr_of(x_q8_1, "the q8_1 activations");
    pc.w_addr = addr_of(weights, "the weight rows");
    static const bool dbg = std::getenv("STRATA_VK_DEBUG_MMVQ") != nullptr;
    if (dbg) {
        uint64_t wbase = 0, wroom = 0, qbase = 0, qroom = 0, ybase = 0, yroom = 0;
        (void) allocation_range(weights, &wbase, &wroom);
        (void) allocation_range(x_q8_1, &qbase, &qroom);
        (void) allocation_range(y, &ybase, &yroom);
        std::fprintf(stderr,
                     "vk mmvq fmt %d n_in %d n_out %d ncols %d row_bytes %u xbir %u | w room %llu need %llu | q room "
                     "%llu need %llu | y room %llu need %llu\n",
                     pc.fmt, n_in, n_out, ncols, pc.row_bytes, pc.xbir, (unsigned long long) wroom,
                     (unsigned long long) (uint64_t(pc.row_bytes) * uint64_t(n_out)),
                     (unsigned long long) qroom, (unsigned long long) (uint64_t(pc.xbir) * uint64_t(ncols)),
                     (unsigned long long) yroom, (unsigned long long) (uint64_t(n_out) * uint64_t(ncols) * 4u));
    }
    check_extents(pc, weights, x_q8_1, y, n_in, n_out, ncols);
    // HIP's RDNA decode GEMV (mmvq_m* mode 3: rdna_mmvq.cu's rdna_q6k_kernel / rdna_kq_kernel with HIP's arithmetic) for
    // Q6_K, Q4_K, Q5_K and IQ4_XS at every column count, so a column of a verify window is bitwise the same column alone
    // (HIP itself takes Q4_K and Q5_K there only from 4 columns: STRATA_VK_RDNA_MMVQ=1 is that rule).  Measured on the
    // 7900 XTX, weights from DRAM, the sum over vk-bench-mmvq's 13 shapes at 1 / 2 / 4 / 6 / 8 columns: 221 / 251 / 361 /
    // 434 / 519 us against 297 / 288 / 501 / 600 / 742 for the transcription (HIP 0.1.75.2: 214 / 242 / 285 / 402 / 524).
    // STRATA_VK_RDNA_MMVQ=0 keeps the CUDA transcription (mode 1) for every call.
    static const int rdna_on = [] { const char* e = std::getenv("STRATA_VK_RDNA_MMVQ"); return e ? std::atoi(e) : 2; }();
    const bool rdna = rdna_on != 0 && ncols <= 8 && n_in % 256 == 0 &&
                      (ggml_type == 14 || ggml_type == 23 || ((ggml_type == 12 || ggml_type == 13) && (ncols >= 4 || rdna_on == 2)));
    if (rdna) pc.mode = 3;
    // otherwise 3..8 columns of Q6_K, Q4_K, Q5_K, IQ4_XS, IQ4_NL or Q8_0: every column in one workgroup, the weights read
    // once (mode 1 in mmvq_m*, each column bitwise its single call); STRATA_VK_MMVQ_MULTI=0 keeps the pairs
    static const bool multi_on = [] { const char* e = std::getenv("STRATA_VK_MMVQ_MULTI"); return !(e && e[0] == '0'); }();
    const bool multi_fmt = ggml_type == 14 || ggml_type == 12 || ggml_type == 13 || ggml_type == 23 || ggml_type == 20 || ggml_type == 8;
    if (rdna || (multi_on && multi_fmt && ncols >= 3 && ncols <= 8 && (pc.nb * pc.ipb) % 32 == 0)) {
        // the smallest column-count variant that holds ncols (its columns past ncols read the last one and are dropped)
        const char* mod = ncols <= 1 ? "mmvq_m1" : ncols <= 2 ? "mmvq_m2" : ncols <= 3 ? "mmvq_m3" : ncols <= 4 ? "mmvq_m4"
                        : ncols <= 5 ? "mmvq_m5" : ncols <= 6 ? "mmvq_m6" : "mmvq_multi";
        const Error e = dispatch((Stream) stream, module_pipe(mod), &pc, sizeof pc, nullptr, 0,
                                 Grid{static_cast<uint32_t>((n_out + 7) / 8), 1, 1}, Grid{256, 1, 1});
        if (e != kSuccess) throw std::runtime_error("native MMVQ launch: dispatch failed (" + std::to_string(int(e)) + ")");
        return;
    }
    // the columns go in pairs (mmvq.comp: grid.y = ceil(ncols / 2), the shader's same rule)
    const uint32_t gy = ncols >= 2 ? static_cast<uint32_t>((ncols + 1) / 2) : static_cast<uint32_t>(ncols);
    // mmvq_lds when the workgroup's columns (one, or a pair) fit its 16 KB of shared memory (mmvq.comp's IQ_Y_SHARED);
    // STRATA_VK_MMVQ_LDS=0 reads them from the global image always
    static const bool lds_on = [] { const char* e = std::getenv("STRATA_VK_MMVQ_LDS"); return !(e && e[0] == '0'); }();
    const bool lds = lds_on && uint64_t(ncols >= 2 ? 2 : 1) * pc.xbir <= 4096u * 4u;
    run((Stream) stream, pc, static_cast<uint32_t>((n_out + 7) / 8), gy, lds);
}

// ---- the packed-layout switches ---------------------------------------------------------------------------
//
// Three load-time repacks of a dense matrix live in the same CUDA file: Q8_0 into a qs plane plus a d plane (at
// a set of shapes measured on NVIDIA cards, 2611, or at any shape on the Pascal Q8-SM60 kernel), and Q6_K into
// ql / qh / scales / d planes (2960).  Each exists only to feed its own reader kernel, and none of those readers
// is ported here - so every switch answers no.  A "no" is the safe answer and the truthful one: the matrix stays
// in the GGUF layout, which is exactly what the native_mmvq transcription above reads, and nothing can be
// repacked into a layout this backend has no kernel for.  The rest of that machinery (native_q8_0_pack_host,
// native_q8_0_packed_register / _unregister, native_q6_k_pack) has no caller once these answer no, so those
// remain the named aborts of the generated set rather than dead transcriptions.
//
// These are host policy - an environment variable and shape arithmetic - so they are compiled, not stubbed, and
// a request is refused in one line instead of being ignored in silence.
namespace {

bool env_is_one(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
}

// native_mmvq.cu:2495 q8_sm60_on + 2827: STRATA_Q8_SM60=1 asks for the Pascal Q8_0 GEMV, STRATA_Q8_PACKED=1 for
// the packed layout of the exact kernels; both need a reader this backend does not have
bool q8_layout_requested() {
    static const bool any = [] {
        const bool packed = env_is_one("STRATA_Q8_PACKED"), sm60 = env_is_one("STRATA_Q8_SM60");
        if (packed || sm60)
            std::fprintf(stderr,
                         "strata q8 packed: STRATA_Q8_PACKED / STRATA_Q8_SM60 ask for a packed Q8_0 GEMV, which the "
                         "Vulkan backend does not port; Q8_0 keeps the GGUF layout on native_mmvq\n");
        return packed || sm60;
    }();
    return any;
}

// native_mmvq.cu:2956: STRATA_Q6_PACKED=1 asks for the plane-split Q6_K layout and its reader
bool q6_layout_requested() {
    static const bool any = [] {
        const bool v = env_is_one("STRATA_Q6_PACKED");
        if (v)
            std::fprintf(stderr,
                         "strata q6 packed: STRATA_Q6_PACKED asks for the packed Q6_K GEMV, which the Vulkan backend "
                         "does not port; Q6_K keeps the GGUF layout on native_mmvq\n");
        return v;
    }();
    return any;
}

}  // namespace

// native_mmvq.cu:2827
bool native_q8_0_packed_enabled() {
    q8_layout_requested();
    return false;
}

// native_mmvq.cu:2833: no packed reader exists here, so no shape is eligible - not even the ones the exact
// kernels were measured on, whose reader is native_q8_0_packed_kernel
bool native_q8_0_packed_eligible(int, int) { return false; }

// native_mmvq.cu:2872, 2845, 2922: each begins by asking q8_sm60_on(), which is off here, so CUDA's own body
// returns false without touching the card.  The same answers are written out rather than aborting, because the
// callers (a Q8_0 head, the MTP drafter's Q8_0 planes) run them unconditionally.
bool native_q8_0_sm60_pack(const void*, int, int, const char*) {
    q8_layout_requested();
    return false;
}
bool native_q8_0_sm60_pack_quiet(const void*, int, int, const char*) {
    q8_layout_requested();
    return false;
}
bool native_q8_0_sm60_pack_in_place(void*, int, int, const char*) {
    q8_layout_requested();
    return false;
}

// native_mmvq.cu:3076: CUDA releases the packed copy of a matrix it packed and returns at once for one it never
// did; nothing is ever packed here, so it is the early return.
void native_q8_0_sm60_release(const void*) {}

// native_mmvq.cu:2956
bool native_q6_k_packed_enabled() {
    q6_layout_requested();
    return false;
}

// native_mmvq.cu:3076: the same early return as native_q8_0_sm60_release - a matrix that was never packed has
// nothing to unpack, which is the state of every Q6_K matrix on this backend
void native_q6_k_unpack(const void*) {}


// iq_kernels.cu's quantize_q8_1_rows: the flat quantizer over n_rows rows of n_cols, which is this build's own
// column form of the same kernel (columns of n_in, one q8_1 block a 32 values).
void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_rows <= 0 || n_cols <= 0) return;
    if (n_rows > INT_MAX || n_cols > INT_MAX) throw std::invalid_argument("quantize_q8_1_rows: outside int32");
    native_quantize_q8_1(x, y, int(n_cols), int(n_rows), stream);
}

}  // namespace strata::kernels
