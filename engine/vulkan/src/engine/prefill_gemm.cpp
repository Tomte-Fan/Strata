// src/engine/prefill_gemm.cpp - the prompt's batched projection on Vulkan:
// prefill::Gemm, the object every projection of a chunk goes through.
//
//   prefill/gemm.cu  Gemm::init / init_external / rebind   -> this file (no BLAS handle: there is no BLAS here)
//   prefill/gemm.cu  Gemm::bf16 / f16                     -> shaders/pf_gemm.comp
//   prefill/gemm.cu  bf16_converts_x, bf16_hcd_exact       -> policy answers (false: no FP16 tensor cores, no
//                                                            hipBLASLt to reproduce)
//   prefill/gemm.cu  set_dequant_side                      -> refused (CUDA only)
//
// `native()` dequantizes the weight's GGUF blocks to FP16 in the scratch (kernels::dequant_f16) and runs the FP16
// product, as gemm.cu's default route does: its X is FP16.
//
// THE PRODUCT.  Y[T,N] = X[T,K] . W[N,K]^T with FP32 outputs, `beta` 0 replacing or 1 adding, and the strides the
// caller gives (ldy 0 = N, ldx 0 = K).  Where CUDA hands this to cuBLAS / hipBLASLt, this is a compute-shader tile
// product (shaders/pf_gemm.comp): 16 tokens x 64 columns a workgroup, the k axis in steps of 16, both tiles staged
// in shared memory and the k axis summed ascending in FP32.  Its rate is nowhere near a matrix core's and no timing
// is claimed; the summation order is defined HERE and gated against a double reference.
#include "strata/prefill/gemm.hpp"

#include "strata/kernels/dequant_bf16.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
#include <cmath>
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
    static std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan prefill gemm: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan prefill gemm: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "%s: a pointer is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

struct PcGemm {
    int32_t mode, T, N, K, ldy, ldx;
    float beta;
    int32_t flags;   // bit 0: 8-element vector loads; bit 1: the DOT shape (pf_gemm.comp)
    uint64_t x, w, y;
};

// STRATA_VK_PFGEMM_DOT: not set = the shape rule below, 0 = always the tile shape, 1 = always the dot shape (A/B).
int dot_switch() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_VK_PFGEMM_DOT");
        return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '0' ? 0 : 1);
    }();
    return v;
}
static_assert(sizeof(PcGemm) == 56, "pf_gemm.comp's push block");

// The FP16 product on the matrix cores (shaders/pf_gemm_cm.comp, VK_KHR_cooperative_matrix float16 x float16 ->
// float32): the module, or nullptr where it does not apply.  It needs the device's float16 16x16x16 subgroup
// matrices (runtime.cpp enables them only where the device lists them: RDNA3 / RDNA4, never RDNA2) and a module the
// driver built.  STRATA_VK_GEMM_CM: not set or 1 = use it where it applies, 0 = always pf_gemm.
// STRATA_VK_GEMM_CM_BN: 128 or 256, the tile's column count (pf_gemm_cm / pf_gemm_cm256).
struct CmGemm {
    Pipeline pipe = nullptr;
    uint32_t bn = 0;
};
const CmGemm& cm_gemm() {
    static const CmGemm g = [] {
        CmGemm r;
        const char* e = std::getenv("STRATA_VK_GEMM_CM");
        if ((e != nullptr && e[0] == '0') || !device_has_coopmat(false, true)) return r;
        const char* b = std::getenv("STRATA_VK_GEMM_CM_BN");
        const bool wide = b != nullptr && std::strcmp(b, "256") == 0;
        const char* name = wide ? "pf_gemm_cm256" : "pf_gemm_cm";
        for (int i = 0; i < shader_count(); ++i) {
            if (std::strcmp(shader_info(i).name, name) != 0) continue;
            std::string err;
            r.pipe = pipeline_module(i, err);
            if (r.pipe == nullptr) std::fprintf(stderr, "vulkan prefill gemm: %s (pf_gemm stays)\n", err.c_str());
            break;
        }
        r.bn = wide ? 256u : 128u;
        return r;
    }();
    return g;
}

void multiply(int32_t mode, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
              float beta, int64_t ldx, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (T > INT_MAX || N > INT_MAX || K > INT_MAX) {
        std::fprintf(stderr, "prefill gemm: T/N/K %lld/%lld/%lld exceed the int32 push fields\n", (long long) T,
                     (long long) N, (long long) K);
        std::exit(1);
    }
    if (beta != 0.0f && beta != 1.0f) {
        std::fprintf(stderr, "prefill gemm: beta %g is not 0 or 1\n", double(beta));
        std::exit(1);
    }
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
    if (ldy < N) {
        std::fprintf(stderr, "prefill gemm: ldy %lld is narrower than N %lld\n", (long long) ldy, (long long) N);
        std::exit(1);
    }
    const uint64_t xa = addr(X, "prefill gemm"), wa = addr(W, "prefill gemm");
    const int64_t ldx_eff = ldx > 0 ? ldx : K;
    const bool vec = K % 8 == 0 && ldx_eff % 8 == 0 && xa % 16 == 0 && wa % 16 == 0;
    // The shape: a tile grid of fewer than 160 workgroups (two an RX 6900 XT compute unit) leaves the card idle on a
    // long k, so such a product takes the dot shape (k split over the workgroup) when k is long enough to split.
    const int64_t tiles = ((N + 63) / 64) * ((T + 31) / 32);
    const int sw = dot_switch();
    const bool dot = sw == 1 || (sw == -1 && tiles < 160 && K >= 512);
    const PcGemm pc{mode, int32_t(T), int32_t(N), int32_t(K), int32_t(ldy), int32_t(ldx), beta,
                    (vec ? 1 : 0) | (dot ? 2 : 0), xa, wa, addr(Y, "prefill gemm")};
    // The matrix cores take a product of the tile shape with the vector loads' alignment (their 16-byte loads need it):
    // FP16 (mode 1), and BF16 (mode 0: the hyper-connection read, the router, the indexer) with its operands turned to
    // FP16 as they load - exact for the magnitudes FP16 holds as normal numbers (6.1e-5 .. 65504), which the normed
    // activations and the weights are in; STRATA_VK_GEMM_CM_BF16=0 keeps BF16 on pf_gemm.  Everything else, and every
    // device without float16 matrices, runs pf_gemm exactly as before.
    static const bool cm_bf16 = [] { const char* e = std::getenv("STRATA_VK_GEMM_CM_BF16"); return !(e && e[0] == '0'); }();
    const CmGemm& cm = (mode == 1 || (mode == 0 && cm_bf16)) && vec && !dot ? cm_gemm() : CmGemm{};
    Grid g;
    if (cm.pipe != nullptr) {
        g.x = uint32_t((uint64_t(N) + cm.bn - 1) / cm.bn);
        g.y = uint32_t((uint64_t(T) + 127) / 128);
    } else {
        g.x = dot ? uint32_t((uint64_t(N) + 3) / 4) : uint32_t((uint64_t(N) + 63) / 64);
        g.y = dot ? uint32_t((uint64_t(T) + 7) / 8) : uint32_t((uint64_t(T) + 31) / 32);
    }
    const Error e = dispatch((Stream) stream, cm.pipe != nullptr ? cm.pipe : module_pipe("pf_gemm"), &pc, sizeof pc,
                             nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "prefill gemm: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

}  // namespace

// the destructor is gemm_host.cpp's (it has nothing to free here: an owned scratch is the caller's behind init's
// own `init`... and `init` is this file's, so the free is here where the allocation is)

// gemm.cu:697
bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    (void) ws_bytes;
    if (stream == nullptr) {
        err = "prefill gemm: init_external needs a stream";
        return false;
    }
    if (scratch_elems < 0 || (scratch_elems > 0 && scratch == nullptr)) {
        err = "prefill gemm: a dequant scratch of " + std::to_string(scratch_elems) + " elements without a buffer";
        return false;
    }
    stream_ = stream;
    external_ = true;
    workspace_ = workspace;   // unused: no BLAS to give it to (kept so rebind/introspection agree)
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

// gemm.cu:722
void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    (void) ws_bytes;
    workspace_ = workspace;
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
}

// gemm.cu:736: the second dequant scratch is a CUDA-only scheduling trick (a side stream); nothing is launched
bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    if (scratch2 == nullptr) return true;   // the caller asked for none
    err = "STRATA_DEQUANT_SIDE is CUDA only (a side dequant stream): the weights dequantize in front of their GEMMs";
    return false;
}

// gemm.cu:768
bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    if (stream == nullptr) {
        err = "prefill gemm: init needs a stream";
        return false;
    }
    stream_ = stream;
    if (scratch_elems > 0) {
        void* p = nullptr;
        if (strata::gpu::malloc_device_raw(&p, (size_t) scratch_elems * 2) != kSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: the device refused it";
            return false;
        }
        scratch_ = static_cast<uint16_t*>(p);
    }
    scratch_elems_ = scratch_elems;
    return true;
}

// gemm.cu:938: hipBLASLt solution 1176/1177's bit-exact kernel; there is nothing here to reproduce
bool Gemm::bf16_hcd_exact(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t) { return false; }

// gemm.cu:1056: true where bf16() products run through FP16 tensor cores (Turing, STRATA_BF16_TC) - never here
bool Gemm::bf16_converts_x() const { return false; }

// gemm.cu:1067
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (x_f16) {
        std::fprintf(stderr,
                     "prefill gemm: an FP16 activation image for a BF16 product needs FP16 tensor cores "
                     "(bf16_converts_x is false on this backend)\n");
        std::exit(1);
    }
    multiply(0, X, W, Y, T, N, K, ldy, beta, ldx, stream_);
}

// gemm.cu:1650: dequantize the weight's blocks to FP16 in the scratch, in row chunks that fit it, then the FP16
// product per chunk.  X IS FP16 (the prompt's m.mixed_h / m.y_h / m.attn_h): until 2026-12-05 this dequantized to
// BF16 and read X as BF16, which made every native projection of a real prompt ~1e5 too large (STRATA_PF_TRACE,
// layer 0's attn_qkv) - the garbage first token of every Vulkan prompt.  The chunks are disjoint column ranges of Y, so `beta` applies to each of them and the
// result is the one-chunk product's.
void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx) {
    if (T <= 0 || N <= 0) return;
    // THE ROW STRIDE IS THE FULL MATRIX'S, resolved here: a chunk is a COLUMN slice of Y, so `ldy = 0` must mean
    // N (the whole width), not the chunk's n - bf16() would otherwise take the chunk's width and overlapping rows
    if (ldy <= 0) ldy = N;
    const int64_t rows = scratch_elems_ / K;
    if (scratch_ == nullptr || rows <= 0) {
        std::fprintf(stderr, "prefill gemm: the dequant scratch (%lld elements) cannot hold a row of K %lld\n",
                     (long long) scratch_elems_, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = (N - r0 < rows) ? N - r0 : rows;
        strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        multiply(1, X, scratch_, Y + r0, T, n, K, ldy, beta, ldx, stream_);   // f16() with X's stride
    }
}

// gemm.cu:1195
void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    multiply(1, X, W, Y, T, N, K, ldy, beta, 0, stream_);
}

}  // namespace strata::prefill
