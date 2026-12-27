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
#include "strata/core/geometry.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/prefill/vulkan_forms.hpp"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <string_view>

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
    Pipeline pipe_g = nullptr;   // pf_gemm_cmg (vk_cm_g_on), for a product of one k slice with K a multiple of 32
};
const CmGemm& cm_gemm() {
    static PerCardOnce<CmGemm> per_card;
    return per_card.get([] {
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
        if (r.pipe != nullptr && vk_cm_g_on()) {
            for (int i = 0; i < shader_count(); ++i) {
                if (std::strcmp(shader_info(i).name, "pf_gemm_cmg") != 0) continue;
                std::string err;
                r.pipe_g = pipeline_module(i, err);
                if (r.pipe_g == nullptr) std::fprintf(stderr, "vulkan prefill gemm: %s (pf_gemm_cm stays)\n", err.c_str());
                break;
            }
        }
        return r;
    });
}

// pf_gemm_big.comp: the TILE shape with a 128 x 128 tile (8 x 8 outputs a thread) on RDNA2 (gfx103x, no float16 matrices),
// for a product of 48 or more such tiles.  The same k order, so the same bits (vk-gemm's VK_GEMM_HASH: all 24 products alike).
// RX 6900 XT, vk-gemm's bench, ms pf_gemm -> pf_gemm_big: 3,999 tokens N 10,240 K 2,560 24.6 -> 12.1 (8.5 -> 17.3 TFLOP/s),
// N 6,144 K 2,560 14.5 -> 7.5, N 2,560 K 6,144 14.6 -> 8.6, N 8,192 K 2,048 15.7 -> 8.7, N 2,048 K 4,096 8.1 -> 5.3; 1,023 tokens
// N 10,240 6.5 -> 3.6, N 2,048 K 4,096 2.7 -> 1.9; 511 N 2,048 K 4,096 (64 tiles) 1.60 -> 1.19; 127 N 6,144 (48) 0.81 -> 0.70.
// Below 48 tiles a long k loses: 127 tokens N 2,560 K 6,144 (20) 0.82 -> 1.44, 255 N 2,048 K 4,096 (32) 0.98 -> 1.04.
// Its FP16 dot2 form (pf_gemm_big_d2: FP16 operands, VK_VALVE_shader_mixed_float_dot_product) is faster still, so from 32 tiles:
// RX 6900 XT, ms pf_gemm -> pf_gemm_big_d2: 127 tokens N 4,096 K 2,048 (32) 0.65 -> 0.44, N 8,192 (64) 1.02 -> 0.66; 255 N 2,048
// K 4,096 (32) 0.99 -> 0.70, N 2,560 K 6,144 (40) 1.40 -> 0.98; below: 127 N 2,560 K 6,144 (20) 0.81 -> 0.93, N 2,048 K 4,096
// (16) 0.56 -> 0.55.
// STRATA_VK_PFGEMM_BIG=0 keeps pf_gemm, =1 takes pf_gemm_big for every tile-shape product on any card without float16 matrices.
bool big_on(int64_t T, int64_t N, bool d2) {
    static const int sw = [] { const char* e = std::getenv("STRATA_VK_PFGEMM_BIG"); return e && *e ? std::atoi(e) : -1; }();
    const bool rdna2 = std::string_view(strata::gpu::vulkan::gfx_here()).substr(0, 6) == "gfx103";
    if (sw == 0) return false;
    if (sw == 1) return true;
    return rdna2 && ((N + 127) / 128) * ((T + 127) / 128) >= (d2 ? 32 : 48);
}

// Split k (pf_gemm_cm.comp's flags bits 8-15, pf_gemm_red.comp): in the Qwen4-35B-A3B build (q4_lite), a matrix-core product of
// fewer than 64 tiles over 64 or more k steps of 32 is cut into S slices of k, S = min(32, 128 / tiles, steps / 8), so the card
// gets ~128 workgroups; the partials go to a scratch of this stream's (32 MiB, made once) and pf_gemm_red adds them in order.
// STRATA_VK_CM_SPLIT=0 keeps one slice; other builds (not measured) too.
bool cm_split_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_VK_CM_SPLIT");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return std::string_view(strata::core::kGeometryName) == "q4_lite";
    }();
    return on;
}
constexpr size_t kSplitScratch = size_t(32) << 20;
void* split_scratch(void* stream) {
    static std::mutex mu;
    static PerCard<std::map<void*, void*>> per_stream_;
    auto& per_stream = per_stream_.here();   // never freed: a free beside a running prompt stalls the queues
    std::lock_guard<std::mutex> lk(mu);
    void*& p = per_stream[stream];
    if (p == nullptr && strata::gpu::malloc_device_raw(&p, kSplitScratch) != kSuccess) {
        std::fprintf(stderr, "prefill gemm: no device memory for the split-k scratch (%zu bytes)\n", kSplitScratch);
        std::exit(1);
    }
    return p;
}
struct PcRed {
    int32_t T, N, ldy, S;
    float beta;
    int32_t pad;
    uint64_t p, y;
};
static_assert(sizeof(PcRed) == 40, "pf_gemm_red.comp's push block");

// pf_gemm_big_d2 for BF16 products too (the hyper-connection read's down and up, the router, the QSA indexer): their
// operands are turned to FP16 as they go to shared memory - exact for the magnitudes FP16 holds as normal numbers, which
// the normed activations and the weights are in, as on the RX 7000 / 9000 matrix cores (STRATA_VK_GEMM_CM_BF16).
// RX 6900 XT, vk-gemm's VK_GEMM_BENCH_T 8192 with VK_GEMM_BENCH_BF16, ms FP32 -> dot2: N 320 K 10,240 (3 slices) 4.72 ->
// 3.55, N 512 K 2,560 1.80 -> 1.44; a 16K Flash-Next prompt 14.66-14.67 -> 14.18-14.20 s, 4K 3.77 -> 3.67 s.
// STRATA_VK_BF16_DOT2=0 keeps them on pf_gemm_big's FP32 form.
bool bf16_dot2() {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_BF16_DOT2"); return !(e && e[0] == '0'); }();
    return on;
}

// pf_gemm_big's split k (flags bits 8-15, grid z = the slice, pf_gemm_red adds the partials in slice order): a product
// of fewer than 320 tiles (two rounds of an RX 6900 XT's 160 workgroup slots) over a long k leaves most of the card idle,
// so its k is cut into S = min(8, 640 / tiles rounded up, k steps / 8) slices.  The prompt's hyper-connection down
// (N 320 K 10,240) on an RX 6900 XT, vk-gemm's VK_GEMM_BENCH_T with VK_GEMM_BENCH_BF16, ms: 8,192 tokens (192 tiles)
// 5.46 -> 4.62 at S 4, 4,017 tokens (96 tiles) 3.33 -> 2.27 at S 6; the router (N 512 K 2,560) 1.90 -> 1.75; N 48 and
// N 128 (64 tiles) 0.60 -> 0.47-0.55.  In the engine, a 16K Flash-Next prompt's down+silu 1,382-1,446 -> 1,144-1,146 ms.
// STRATA_VK_BIG_SPLIT=0 keeps one slice, =<S> takes S slices for every such product.
uint64_t big_split(uint64_t tiles, uint64_t nst, uint64_t tn) {
    static const int sw = [] { const char* e = std::getenv("STRATA_VK_BIG_SPLIT"); return e && *e ? std::atoi(e) : -1; }();
    if (sw == 0 || sw == 1 || tiles >= 320) return 1;
    uint64_t S = std::min<uint64_t>({sw > 1 ? uint64_t(sw) : std::min<uint64_t>(8, (640 + tiles - 1) / tiles), 32, nst / 8});
    while (S > 1 && S * tn * 4 > kSplitScratch) --S;
    return S < 1 ? 1 : S;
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
    // In the Qwen4-35B-A3B build (q4_lite) a device with float16 matrices (cm_gemm) keeps the dot shape only for a narrow
    // product (N < 64: the hyper-connection mix's 4 columns, the GDN alpha / beta's 32, the shared expert's gate); a wider
    // one (the router's 256, the hyper-connection down's 256 over K 8,192) goes to the matrix cores even with few tiles.
    // From 384 tokens: the matrix cores' tile is 128 tokens wide, so a shorter product gets too few workgroups (63 tokens,
    // N 256: two).  UD-Q4_K_XL, RX 9070 XT, ms: 961 tokens 395.7-396.0 -> 380.7-381.4 (and 796 -> 766 with the slower
    // kernels of 2026-12-16 morning), 384 tokens 337.6-339.0 -> 325.0-334.0; at 64 tokens it cost 10-12 ms, at 128 and
    // 256 about 4.  RX 7900 XTX, 961 tokens: 2,839-2,879 -> 2,933-2,934 tok/s; 3,965 tokens unchanged within the runs'
    // spread.  Other builds (not measured) keep the old rule.  STRATA_VK_CM_DOT_N=<n> sets the width from which a
    // product leaves the dot shape.
    static const int cm_dot_min_n = [] {
        const char* e = std::getenv("STRATA_VK_CM_DOT_N");
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
        return std::string_view(strata::core::kGeometryName) == "q4_lite" ? 64 : INT_MAX;
    }();
    static const bool cm_bf16 = [] { const char* e = std::getenv("STRATA_VK_GEMM_CM_BF16"); return !(e && e[0] == '0'); }();
    const bool cm_dev = (mode == 1 || (mode == 0 && cm_bf16)) && vec && cm_gemm().pipe != nullptr;
    // And a wide product (N 1,024 or more: the GDN in / z / out projections) leaves the dot shape at any length there: its
    // k split re-reads X for every 64 columns.  RX 9070 XT, vk-gemm's VK_GEMM_BENCH_T, ms dot -> the other shapes: N 2,048
    // K 4,096 at 127 tokens 0.73 -> 0.25, at 63 0.44 -> 0.24; N 4,096 K 2,048 at 63 0.47 -> 0.15; N 8,192 K 2,048 at 31
    // 0.45 -> 0.15 (the narrow ones stay: N 256 K 8,192 at 127 0.19 against 0.48).  STRATA_VK_CM_WIDE_N=<n> moves the width.
    static const int cm_wide_n = [] {
        const char* e = std::getenv("STRATA_VK_CM_WIDE_N");
        if (e != nullptr && e[0] != '\0') return std::atoi(e);
        return std::string_view(strata::core::kGeometryName) == "q4_lite" ? 1024 : INT_MAX;
    }();
    // With split k (cm_split_on) the narrow ones leave the dot shape from 32 tokens: vk-gemm's VK_GEMM_BENCH_T, RX 9070
    // XT, ms dot -> split: N 256 K 8,192 at 63 tokens 0.103 -> 0.043, 127 0.181 -> 0.047, 383 0.486 -> 0.087; N 256 K 2,048
    // at 127 0.057 -> 0.028, 383 0.163 -> 0.033; at 15 tokens the dot shape is as fast or faster (0.016 -> 0.023).
    const bool narrow_cm = N >= cm_dot_min_n && (T >= 384 || (cm_split_on() && T >= 32));
    // A product of at most 8 columns (the hyper-connection mix's 4, the 1-column gates) takes the dot shape at any length:
    // a tile spends nearly all its columns on nothing.  8,192 tokens, vk-gemm's VK_GEMM_BENCH_T with VK_GEMM_BENCH_BF16,
    // ms tile -> dot: RX 6900 XT N 4 K 10,240 2.06 -> 0.33, N 1 K 2,560 0.59 -> 0.065; RX 7900 XTX (matrix cores) 1.16 ->
    // 0.38, 0.32 -> 0.06.  N 48 stays on the tiles (0.60 -> 0.66 and 0.33 -> 0.58 as dot).  STRATA_VK_GEMM_THIN_N=<n>
    // moves the width (0: the old rule).
    static const int thin_n = [] {
        const char* e = std::getenv("STRATA_VK_GEMM_THIN_N");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : 8;
    }();
    const bool thin = N <= thin_n && K >= 512;
    const bool dot = sw == 1 || (sw == -1 && (thin || (tiles < 160 && K >= 512 && !(cm_dev && (narrow_cm || N >= cm_wide_n)))));
    const PcGemm pc{mode, int32_t(T), int32_t(N), int32_t(K), int32_t(ldy), int32_t(ldx), beta,
                    (vec ? 1 : 0) | (dot ? 2 : 0), xa, wa, addr(Y, "prefill gemm")};
    // The matrix cores take a product of the tile shape with the vector loads' alignment (their 16-byte loads need it):
    // FP16 (mode 1), and BF16 (mode 0: the hyper-connection read, the router, the indexer) with its operands turned to
    // FP16 as they load - exact for the magnitudes FP16 holds as normal numbers (6.1e-5 .. 65504), which the normed
    // activations and the weights are in; STRATA_VK_GEMM_CM_BF16=0 keeps BF16 on pf_gemm.  Everything else, and every
    // device without float16 matrices, runs pf_gemm exactly as before.
    const CmGemm& cm = (mode == 1 || (mode == 0 && cm_bf16)) && vec && !dot ? cm_gemm() : CmGemm{};
    Grid g;
    Pipeline cm_pipe = cm.pipe;
    if (cm.pipe != nullptr) {
        g.x = uint32_t((uint64_t(N) + cm.bn - 1) / cm.bn);
        g.y = uint32_t((uint64_t(T) + 127) / 128);
        const uint64_t wgs = uint64_t(g.x) * g.y, nst = (uint64_t(K) + 31) / 32;
        const bool split = cm_split_on() && wgs < 64 && nst >= 64;
        if (cm.pipe_g != nullptr && !split && K % 32 == 0) {   // pf_gemm_cmg: the same bits (see vk_cm_g_on)
            cm_pipe = cm.pipe_g;
            g.x = uint32_t((uint64_t(N) + 127) / 128);
        }
        if (split) {
            uint64_t S = std::min<uint64_t>({32, (128 + wgs - 1) / wgs, nst / 8});
            while (S > 1 && S * uint64_t(T) * uint64_t(N) * 4 > kSplitScratch) --S;
            if (S > 1) {
                void* scr = split_scratch(stream);
                PcGemm ps = pc;
                ps.ldy = int32_t(N);
                ps.beta = 0.0f;
                ps.flags |= int32_t(S) << 8;
                ps.y = addr(scr, "prefill gemm split");
                g.z = uint32_t(S);
                Error e = dispatch((Stream) stream, cm.pipe, &ps, sizeof ps, nullptr, 0, g, Grid{256, 1, 1});
                if (e == kSuccess) {
                    const PcRed pr{int32_t(T), int32_t(N), int32_t(ldy), int32_t(S), beta, 0, ps.y, pc.y};
                    Grid gr;
                    gr.x = uint32_t((uint64_t(T) * uint64_t(N) + 255) / 256);
                    e = dispatch((Stream) stream, module_pipe("pf_gemm_red"), &pr, sizeof pr, nullptr, 0, gr, Grid{256, 1, 1});
                }
                if (e != kSuccess) {
                    std::fprintf(stderr, "prefill gemm: split dispatch failed (%d)\n", int(e));
                    std::exit(1);
                }
                return;
            }
        }
    } else if (const bool d2 = (mode == 1 || (mode == 0 && bf16_dot2())) && strata::gpu::vulkan::device_has_mixed_dot2();
               !dot && big_on(T, N, d2)) {
        // FP16 operands take the dot2 form where the device has it (STRATA_VK_MIXDOT=0: never), and so do BF16 ones
        g.x = uint32_t((uint64_t(N) + 127) / 128);
        g.y = uint32_t((uint64_t(T) + 127) / 128);
        const uint64_t S = big_split(uint64_t(g.x) * g.y, (uint64_t(K) + 31) / 32, uint64_t(T) * uint64_t(N));
        Error e;
        if (S > 1) {
            PcGemm ps = pc;
            ps.ldy = int32_t(N);
            ps.beta = 0.0f;
            ps.flags |= int32_t(S) << 8;
            ps.y = addr(split_scratch(stream), "prefill gemm split");
            g.z = uint32_t(S);
            e = dispatch((Stream) stream, module_pipe(d2 ? "pf_gemm_big_d2" : "pf_gemm_big"), &ps, sizeof ps, nullptr, 0, g, Grid{256, 1, 1});
            if (e == kSuccess) {
                const PcRed pr{int32_t(T), int32_t(N), int32_t(ldy), int32_t(S), beta, 0, ps.y, pc.y};
                Grid gr;
                gr.x = uint32_t((uint64_t(T) * uint64_t(N) + 255) / 256);
                e = dispatch((Stream) stream, module_pipe("pf_gemm_red"), &pr, sizeof pr, nullptr, 0, gr, Grid{256, 1, 1});
            }
        } else {
            e = dispatch((Stream) stream, module_pipe(d2 ? "pf_gemm_big_d2" : "pf_gemm_big"), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
        }
        if (e != kSuccess) {
            std::fprintf(stderr, "prefill gemm: dispatch failed (%d)\n", int(e));
            std::exit(1);
        }
        return;
    } else {
        g.x = dot ? uint32_t((uint64_t(N) + 3) / 4) : uint32_t((uint64_t(N) + 63) / 64);
        g.y = dot ? uint32_t((uint64_t(T) + 7) / 8) : uint32_t((uint64_t(T) + 31) / 32);
    }
    const Error e = dispatch((Stream) stream, cm_pipe != nullptr ? cm_pipe : module_pipe("pf_gemm"), &pc, sizeof pc,
                             nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "prefill gemm: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

}  // namespace

// pf_gemm_cm.comp's CM_G modules (pf_gemm_cmg, pf_hcd_cmg) and pf_upmix_cm.comp's UPM_BF (pf_upmix_cmg): the same products
// with the same bits as pf_gemm_cm / pf_hcd_cm / pf_upmix_cm, their loads overlapping the matrix steps (the shaders say
// how).  For a product whose K is a multiple of 32, without split k.  STRATA_VK_GEMM_CMG=0 keeps the first kernels,
// =1 takes the new ones on any card with float16 matrices; not set: RX 7000 and RX 9000 (gfx11 / gfx12), where they were
// measured (2026-12-23, Flash-Next IQ3_S, logits of a 2,000- and a 16,058-token prompt the same bits either way):
//   RX 7900 XTX, a 16K prompt through the server (strata_bench, A B B A): 3,222-3,228 tok/s off, 3,419-3,433 on;
//   RX 9070 XT, the 16K prompt one-shot (A B B A): 4,839-4,885 ms off, 4,685-4,737 ms on.
// RX 6000 has no float16 matrices: pf_gemm_cm never runs there.
bool vk_cm_g_on() {
    static PerCardOnce<bool> per_card;
    return per_card.get([] {
        const char* e = std::getenv("STRATA_VK_GEMM_CMG");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        const std::string_view gfx(strata::gpu::vulkan::gfx_here());
        return gfx.substr(0, 5) == "gfx11" || gfx.substr(0, 5) == "gfx12";
    });
}

// the split-k scratch of `stream` (kSplitScratch bytes, made once, never freed) for prefill_hcd.cpp's product
void* vk_split_scratch(void* stream, size_t* bytes) {
    *bytes = kSplitScratch;
    return split_scratch(stream);
}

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

// gemm.cu:911: the stream the GEMMs and the dequant launch on (Prefill::set_compute_stream, a pipelined stage's own
// stream).  No BLAS handle to rebind here; the side stream is kept for introspection only (no side dequant on Vulkan).
void Gemm::set_stream(void* stream, void* side_override) {
    stream_ = stream;
    side_stream_override_ = side_override;
}

// gemm.cu:1452: the expert-stream cuBLAS handles (prefill.cpp ex_blas) are never made on this backend
// (make_f16_handle is CUDA's), so the cleanup only ever sees null ones
void Gemm::destroy_f16_handle(void* h) { (void) h; }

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
                  int64_t ldy, float beta, int64_t ldx, const uint16_t* X_bf16) {
    (void) X_bf16;   // the BF16 copy of X: HIP's R9700 read only (gdn_y_bf16 stays false on this backend); X is always FP16 here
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
