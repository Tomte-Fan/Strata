// ncvk_kernels.cpp - see ncvk_kernels.hpp.  Grids are the SYCL engine's: a SYCL nd_range of G work-items in groups of L is G / L
// work-groups here (the shaders' local sizes are the SYCL groups' sizes), and a SYCL range of n elements is a grid-stride loop.
#include "ncvk_kernels.hpp"

#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ncvk {
namespace {

namespace vk = strata::gpu::vulkan;

vk::Pipeline pipe(const char* name) {
    for (int i = 0; i < vk::shader_count(); ++i) {
        if (std::strcmp(vk::shader_info(i).name, name) != 0) continue;
        std::string err;
        vk::Pipeline p = vk::pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "ncvk: shader %s: %s\n", name, err.c_str());
            std::exit(1);
        }
        return p;
    }
    std::fprintf(stderr, "ncvk: shader '%s' is not in the embedded set\n", name);
    std::exit(1);
}

#define PIPE(var, name) static const vk::Pipeline var = pipe(name)

template <class PC>
void launch(Stream q, vk::Pipeline p, const PC& pc, uint32_t gx, uint32_t gy = 1) {
    static_assert(sizeof(PC) <= 128, "push constants are at most 128 bytes");
    if (gx == 0 || gy == 0) return;
    const strata::gpu::Error e = vk::dispatch(q, p, &pc, sizeof(PC), nullptr, 0, vk::Grid{gx, gy, 1}, vk::Grid{0, 1, 1});
    if (e != strata::gpu::kSuccess) {
        std::fprintf(stderr, "ncvk: dispatch failed (%s)\n", strata::gpu::error_string(e));
        std::exit(1);
    }
}

uint32_t cdiv(size_t a, size_t b) { return static_cast<uint32_t>((a + b - 1) / b); }
// work-groups of a grid-stride kernel over n elements (local size L): enough to fill the card, at most 65535
uint32_t stride_groups(size_t n, uint32_t L) { return static_cast<uint32_t>(std::max<size_t>(1, std::min<size_t>(cdiv(n, L), 8192))); }

uint8_t* g_div255 = nullptr;   // device: 256 floats, (float)((double)u / 255)
uint64_t g_e8p = 0, g_d255 = 0;

}  // namespace

uint64_t addr(const void* p) {
    uint64_t a = 0, room = 0;
    if (p == nullptr) return 0;
    if (vk::device_address(p, &a)) return a;
    if (vk::host_device_address(p, &a, &room)) return a;
    std::fprintf(stderr, "ncvk: %p is neither device memory nor pinned host memory with a device address\n", p);
    std::exit(1);
}

void init(const uint8_t* e8p_dev) {
    if (!g_div255) {
        float t[256];
        for (int i = 0; i < 256; ++i) t[i] = static_cast<float>(static_cast<double>(i) / 255.0);
        if (strata::gpu::malloc_device(&g_div255, sizeof t) != strata::gpu::kSuccess) { std::fprintf(stderr, "ncvk: allocation failed\n"); std::exit(1); }
        strata::gpu::memcpy_sync(g_div255, t, sizeof t, strata::gpu::kHostToDevice);
        g_d255 = addr(g_div255);
    }
    g_e8p = addr(e8p_dev);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
namespace {
// the one-row trunk GEMV (nc_gemv1.comp) when its shape fits: rows a subgroup by N (more subgroups for the small matrices)
// fm: 0 plain, 1 x rotated (FWHT-128) in the product, 2 relu2 then rotated
bool gemv1(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int fm = 0) {
    const bool fwht = fm != 0;
    static const bool off = std::getenv("NCVK_OLD_GEMV") != nullptr;
    static const int force_r = std::getenv("NCVK_G1R") ? std::atoi(std::getenv("NCVK_G1R")) : 0;
    const int E = code == C_S8R ? 16 : 8;
    if (off || (code != C_S8R && code != C_BF16) || K % (32 * E) != 0 || (fwht && K > 4096)) return false;
    // --bench-gemv past the Infinity Cache, RX 6900 XT and RX 7900 XTX: one row a subgroup with 4 steps of loads in flight is the best or
    // ties at every shape of the model (S8R 4096x4096: 78 -> 57 us on the 6900, 31 -> 21 us on the XTX; BF16 4096x4096 on the 6900 2x)
    int R = 1;
    if (force_r == 1 || force_r == 2 || force_r == 4) R = force_r;
    while (N % R) R >>= 1;
    static const int U = std::getenv("NCVK_G1U") ? std::atoi(std::getenv("NCVK_G1U")) : 4;
    const bool u4 = U == 4;
    static vk::Pipeline pp[2][3][2][5] = {};
    vk::Pipeline& p = pp[u4][fm][code == C_S8R][R];
    if (!p) p = pipe((std::string(fm == 2 ? "nc_g1fr_" : fm == 1 ? "nc_g1f_" : "nc_g1_") + std::to_string(code) + "_r" + std::to_string(R) + (u4 ? "_u4" : "")).c_str());
    struct { uint64_t W, X, Y; int32_t N, K; } pc{addr(W), addr(X), addr(Y), N, K};
    launch(q, p, pc, cdiv(static_cast<size_t>(N / R), 4));
    return true;
}
}  // namespace

bool gemv_rows(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    // the rows of a verify window: nc_gemv1m.comp, whose rows equal nc_gemv1.comp's one row of the default shape (one row a subgroup, 4 steps
    // of loads in flight); with NCVK_OLD_GEMV / NCVK_G1R / NCVK_G1U the decode step takes another shape, so the window does not either
    static const bool dflt = !std::getenv("NCVK_OLD_GEMV") && !std::getenv("NCVK_G1R") && (!std::getenv("NCVK_G1U") || std::atoi(std::getenv("NCVK_G1U")) == 4);
    const int E = code == C_S8R ? 16 : 8;
    if (!dflt || M < 2 || M > 8 || (code != C_S8R && code != C_BF16) || K % (32 * E) != 0) return false;
    // rows of W a subgroup: 4 from M = 4 rows, else 1 (NCVK_G1M_R=1|2|4|8 for every M).  Each row's sums are the same whatever R is; R only
    // changes how often a step's activations are read.  bench-window look4 p0, ms a window T = 2 / 4 / 8, R = 1 -> 2 -> 4, 2026-12-22:
    // RX 9070 XT 19.10 / 29.90 / 54.73 -> 19.20 / 29.42 / 49.89 -> 19.30 / 29.50 / 49.35; R = 4 -> 8 (another run): 20.52 / 29.75 / 49.47
    // -> 20.82 / 31.39 / 51.28
    // RX 7900 XTX (NAVI31), look4, 2-token items, ms a window R = 1 / 2 / 4, 2026-12-22: T3 13.18 / 13.83 / 14.92, T4 14.96 / 15.32 / 15.84,
    // T5 17.10 / 16.85 / 17.09, T6 19.47 / 18.51 / 18.74, T7 21.68 / 20.29 / 20.10, T8 24.21 / 21.33 / 21.69: 1 up to M = 4, then 2
    static const int gr_env = [] { const char* e = std::getenv("NCVK_G1M_R"); const int v = e ? std::atoi(e) : 0; return v == 1 || v == 2 || v == 4 || v == 8 ? v : 0; }();
    static const bool navi31 = [] {
        strata::gpu::DeviceProp dp{};
        const char* nm = strata::gpu::get_device_properties(&dp, 0) == strata::gpu::kSuccess ? dp.name : "";
        return std::strstr(nm, "NAVI31") != nullptr || std::strstr(nm, "7900") != nullptr;
    }();
    const int gr = gr_env ? gr_env : navi31 ? (M <= 4 ? 1 : 2) : (M >= 4 ? 4 : 1);
    static vk::Pipeline pp[4][2][9] = {};
    vk::Pipeline& p = pp[gr == 1 ? 0 : (gr == 2 ? 1 : (gr == 4 ? 2 : 3))][code == C_S8R][M];
    if (!p) p = pipe(("nc_g1m_" + std::to_string(code) + "_m" + std::to_string(M) + (gr > 1 ? "_r" + std::to_string(gr) : std::string())).c_str());
    struct { uint64_t W, X, Y; int32_t N, K; } pc{addr(W), addr(X), addr(Y), N, K};
    launch(q, p, pc, cdiv(static_cast<size_t>(N), 4 * gr));
    return true;
}

bool rows_q8_ok() {
    static const bool ok = vk::device_has_hw_dot4();
    return ok;
}

bool gemv_rows_q8(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M, uint8_t* xq, float* xs) {
    if (code != C_S8R || M < 2 || M > 8 || K % 512 != 0 || !xq || !xs || !rows_q8_ok()) return false;
    // rows of W a subgroup: 1 on the RX 7900 XTX, else 2 from 4 rows (NCVK_G1Q_R=1|2|4 for every M).  RX 7900 XTX, bench-window look4,
    // ms a window R = 1 / 2, 2026-12-22: T2 11.60 / 11.95, T4 13.96 / 14.26, T8 19.14 / 19.80
    static const int gr_env = [] { const char* e = std::getenv("NCVK_G1Q_R"); const int v = e ? std::atoi(e) : 0; return v == 1 || v == 2 || v == 4 ? v : 0; }();
    static const bool navi31 = [] {
        strata::gpu::DeviceProp dp{};
        const char* nm = strata::gpu::get_device_properties(&dp, 0) == strata::gpu::kSuccess ? dp.name : "";
        return std::strstr(nm, "NAVI31") != nullptr || std::strstr(nm, "7900") != nullptr;
    }();
    const int gr = gr_env ? gr_env : (navi31 || M < 4) ? 1 : 2;
    PIPE(pq, "nc_q8x");
    const uint32_t ng = static_cast<uint32_t>(static_cast<size_t>(M) * K / 16);
    struct { uint64_t X, Q, S; uint32_t ngroups, pad; } pcq{addr(X), addr(xq), addr(xs), ng, 0};
    launch(q, pq, pcq, cdiv(ng, 64));
    static vk::Pipeline pp[3][9] = {};
    vk::Pipeline& p = pp[gr == 1 ? 0 : gr == 2 ? 1 : 2][M];
    if (!p) p = pipe(("nc_g1q_m" + std::to_string(M) + "_r" + std::to_string(gr)).c_str());
    struct { uint64_t W, Q, S, Y; int32_t N, K; } pc{addr(W), addr(xq), addr(xs), addr(Y), N, K};
    launch(q, p, pc, cdiv(static_cast<size_t>(N), 4 * gr));
    return true;
}

bool gemv_fwht(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, bool relu2_first) {
    static const bool off = std::getenv("NCVK_NO_FUSED_FWHT") != nullptr;
    static const bool off_relu = std::getenv("NCVK_NO_FUSED_RELU") != nullptr;
    if (relu2_first && off_relu) return false;
    return !off && gemv1(q, code, W, N, K, X, Y, relu2_first ? 2 : 1);
}

bool gemv_fwht_shape(int code, int K, bool relu2_first) {
    // gemv_fwht's and gemv1's conditions for taking a one-row product (no launch)
    static const bool off = std::getenv("NCVK_NO_FUSED_FWHT") != nullptr || std::getenv("NCVK_OLD_GEMV") != nullptr;
    static const bool off_relu = std::getenv("NCVK_NO_FUSED_RELU") != nullptr;
    const int E = code == C_S8R ? 16 : 8;
    return !off && !(relu2_first && off_relu) && (code == C_S8R || code == C_BF16) && K % (32 * E) == 0 && K <= 4096;
}

void rot_rows_g1(Stream q, float* X, int M, int K, bool relu2_first) {
    PIPE(pr, "nc_g1rot");
    PIPE(prr, "nc_g1rot_r");
    struct { uint64_t X; int32_t K, pad; } pc{addr(X), K, 0};
    launch(q, relu2_first ? prr : pr, pc, cdiv(static_cast<size_t>(K / 128), 8), static_cast<uint32_t>(M));
}

void gemv(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M == 1 && gemv1(q, code, W, N, K, X, Y)) return;
    if (code == C_S8R) {
        struct { uint64_t W, X, Y; int32_t N, K, M0, Mcnt, mode, R; } pc{addr(W), addr(X), addr(Y), N, K, 0, 0, 0, 1};
        PIPE(ps, "nc_s8r");
        if (M == 1) {
            pc.R = N % 4 == 0 ? 4 : 1;
            launch(q, ps, pc, cdiv(static_cast<size_t>(N / pc.R), 4));
            return;
        }
        pc.mode = 1;
        for (int m0 = 0; m0 < M; m0 += 8) {
            pc.M0 = m0;
            pc.Mcnt = std::min(8, M - m0);
            launch(q, ps, pc, cdiv(static_cast<size_t>(N), 4));
        }
        return;
    }
    if (code == C_BF16 && M == 1 && K % 128 == 0) {
        struct { uint64_t W, X, Y; int32_t N, K, R, pad; } pc{addr(W), addr(X), addr(Y), N, K, N % 4 == 0 ? 4 : 1, 0};
        PIPE(pb, "nc_bf16m1");
        launch(q, pb, pc, cdiv(static_cast<size_t>(N / pc.R), 4));
        return;
    }
    static vk::Pipeline pg[32] = {};
    if (code < 0 || code >= 32 || !(code == C_BF16 || code == C_F32 || code == C_MXFP4 || (code >= 2 && code <= 8))) {
        std::fprintf(stderr, "ncvk: gemv of codec %d is not supported\n", code);
        std::exit(1);
    }
    if (!pg[code]) pg[code] = pipe(("nc_gemv_" + std::to_string(code)).c_str());
    struct { uint64_t W, X, Y, e8p, d255; int32_t N, K, M0, Mcnt; } pc{addr(W), addr(X), addr(Y), g_e8p, g_d255, N, K, 0, 0};
    for (int m0 = 0; m0 < M; m0 += 8) {
        pc.M0 = m0;
        pc.Mcnt = std::min(8, M - m0);
        launch(q, pg[code], pc, cdiv(static_cast<size_t>(N), 4));
    }
}

// the prompt GEMMs: on the matrix cores (nc_mm), else in FP16 dot2 (nc_mm_d2: RDNA2; NCVK_NO_MM_D2=1 leaves it off), else none (the
// tile paths: nc_grouped, nc_s8r)
static bool mm_cm() {
    static const bool c = vk::device_has_coopmat(false, true);
    return c;
}
bool mm_ok() {
    static const bool ok = !std::getenv("NCVK_NO_MM") && (mm_cm() || (vk::device_has_mixed_dot2() && !std::getenv("NCVK_NO_MM_D2")));
    return ok;
}
#define MMPIPE(var, suffix) static const vk::Pipeline var = pipe((std::string(mm_cm() ? "nc_mm_" : "nc_mm_d2_") + (suffix)).c_str())
namespace {
struct PcMm { uint64_t x, w, y, tiles, ymap, e8p, d255; int32_t T, N, K, ntiles; };
}
bool mm_dense(Stream q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int T) {
    if (!mm_ok() || T < 16 || K % 32 != 0 || (code != C_S8R && code != C_BF16)) return false;
    MMPIPE(p30, "d30");
    MMPIPE(p16, "d16");
    PcMm pc{addr(X), addr(W), addr(Y), 0, 0, g_e8p, g_d255, T, N, K, 0};
    launch(q, code == C_S8R ? p30 : p16, pc, cdiv(static_cast<size_t>(N), 128), cdiv(static_cast<size_t>(T), 128));
    return true;
}
int mm_bucket(int nrows) {
    // (rows of a grouped tile) 0: up to 16, 1: up to 32, 2: 64.  Matrix cores only; NCVK_MM_BUCKETS=0: always 64
    static const bool on = mm_cm() && (!std::getenv("NCVK_MM_BUCKETS") || std::atoi(std::getenv("NCVK_MM_BUCKETS")) != 0);
    return !on || nrows > 32 ? 2 : nrows > 16 ? 1 : 0;
}
void mm_grouped(Stream q, int code, int bucket, const Tile* tiles, int ntiles, int N, int K, const float* X, float* Y, const int32_t* ymap, bool xhalf) {
    if (ntiles <= 0) return;
    MMPIPE(p3, "g3");
    MMPIPE(p7, "g7");
    MMPIPE(p9, "g9");
    PcMm pc{addr(X), 0, addr(Y), addr(tiles), ymap ? addr(ymap) : 0, g_e8p, g_d255, xhalf ? 1 : 0, N, K, ntiles};
    vk::Pipeline p = code == C_E8P ? p7 : code == C_S3K ? p3 : code == C_MXFP4 ? p9 : nullptr;
    if (bucket < 2 && p) {
        static const vk::Pipeline s[2][3] = {{pipe("nc_mm_g3_r16"), pipe("nc_mm_g7_r16"), pipe("nc_mm_g9_r16")}, {pipe("nc_mm_g3_r32"), pipe("nc_mm_g7_r32"), pipe("nc_mm_g9_r32")}};
        p = s[bucket][code == C_S3K ? 0 : code == C_E8P ? 1 : 2];
    }
    if (!p) { std::fprintf(stderr, "ncvk: mm_grouped of codec %d\n", code); std::exit(1); }
    for (int t0 = 0; t0 < ntiles; t0 += 65535) {
        pc.tiles = addr(tiles + t0);
        pc.ntiles = std::min(65535, ntiles - t0);
        launch(q, p, pc, cdiv(static_cast<size_t>(N), 128), static_cast<uint32_t>(pc.ntiles));
    }
}

void gemm_grouped(Stream q, const Tile* tiles, int ntiles, int N, int K, const float* X, float* Y, const int32_t* ymap) {
    if (ntiles <= 0) return;
    struct { uint64_t tiles, X, Y, ymap, e8p, d255; int32_t ntiles, N, K, pad; } pc{addr(tiles), addr(X), addr(Y), addr(ymap), g_e8p, g_d255, ntiles, N, K, 0};
    PIPE(pp, "nc_grouped");
    launch(q, pp, pc, cdiv(static_cast<size_t>(ntiles) * N, 4));
}

namespace {
struct PcFwht { uint64_t X, src, flag; uint32_t nblocks, row_mask; int32_t blocks_per_row, mode, relu2, src_stride, half16 = 0, pad = 0; };
}
void fwht128(Stream q, float* X, size_t nblocks, uint32_t row_mask, int blocks_per_row, bool relu2) {
    PIPE(pf, "nc_fwht");
    PcFwht pc{addr(X), 0, 0, static_cast<uint32_t>(nblocks), row_mask, blocks_per_row, 0, relu2 ? 1 : 0, 0};
    launch(q, pf, pc, cdiv(nblocks, 4));
}
void fwht128_flagged(Stream q, float* X, int nrows, int blocks_per_row, const uint8_t* flag, bool relu2, bool half16) {
    PIPE(pf, "nc_fwht");
    const size_t nb = static_cast<size_t>(nrows) * blocks_per_row;
    PcFwht pc{addr(X), 0, addr(flag), static_cast<uint32_t>(nb), 0xFFFFFFFFu, blocks_per_row, 1, relu2 ? 1 : 0, 0, half16 ? 1 : 0};
    launch(q, pf, pc, cdiv(nb, 4));
}
void fwht128_flagged_src(Stream q, bool relu2, const float* src, size_t src_stride, float* X, int nrows, int blocks_per_row, const uint8_t* flag, int rows) {
    PIPE(pf, "nc_fwht");
    const size_t nb = static_cast<size_t>(nrows) * blocks_per_row;
    PcFwht pc{addr(X), addr(src), addr(flag), static_cast<uint32_t>(nb), rows == 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(rows), blocks_per_row, 2, relu2 ? 1 : 0,
              static_cast<int32_t>(src_stride)};
    launch(q, pf, pc, cdiv(nb, 4));
}

void gemv_multi(Stream q, const MultiItem* items, int nitems, int N, int K, int sel) {
    if (nitems <= 0) return;
    if (K % 256 != 0 || N % 4 != 0) { std::fprintf(stderr, "ncvk: gemv_multi needs K %% 256 == 0 and N %% 4 == 0 (N %d K %d)\n", N, K); std::exit(1); }
    if (sel != 0 && N % 32 != 0) { std::fprintf(stderr, "ncvk: gemv_multi with an item class needs N %% 32 == 0 (N %d)\n", N); std::exit(1); }
    struct { uint64_t items, e8p, d255; int32_t nitems, N, K, pad; } pc{addr(items), g_e8p, g_d255, nitems, N, K, (g_multi_lc ? 1 : 0) | (sel << 1)};
    static const bool old = std::getenv("NCVK_OLD_MULTI2") != nullptr;
    if ((!old || sel != 0) && N % 32 == 0) {  // nc_multi2: a subgroup per 4 rows, 32 rows a workgroup
        // k split over the workgroup's 8 subgroups, 4 rows a workgroup, from K 2048 (w2: K 4096, N 768; 4096 + 64 decode, ms a step:
        // RX 6900 XT 21.45 -> 20.1-20.6, RX 7900 XTX 11.90 -> 11.45-11.59; for w1 (K 768) it was slower).  NCVK_MULTI_KS_K sets the K.
        static const int ks_min_k = std::getenv("NCVK_MULTI_KS_K") ? std::atoi(std::getenv("NCVK_MULTI_KS_K")) : 2048;
        if (K >= ks_min_k) {
            PIPE(pks, "nc_multi2_ks");
            launch(q, pks, pc, static_cast<uint32_t>(N / 4), static_cast<uint32_t>(nitems));
            return;
        }
        PIPE(pm2, "nc_multi2");
        launch(q, pm2, pc, static_cast<uint32_t>(N / 32), static_cast<uint32_t>(nitems));
        return;
    }
    PIPE(pm, "nc_multi");
    launch(q, pm, pc, cdiv(static_cast<size_t>(nitems) * (N / 4), 4));
}

void copy_slabs(Stream q, const CopyEnt* ents, int n, uint32_t max_bytes) {
    PIPE(pc_, "nc_copy");
    // NCVK_COPY_WG: workgroups an entry, each looping over its 64 KiB pieces (0 = one a piece).  RX 9070 XT chat decode, hits-first order:
    // 4 -> 66.5 tok/s, 2 -> 66.1, 1 -> 65.1, 8 -> 64.3 (one a piece filled the cores and the products beside the copy waited)
    static const uint32_t wg = [] { const char* e = std::getenv("NCVK_COPY_WG"); return e ? static_cast<uint32_t>(std::atoi(e)) : 4u; }();
    struct { uint64_t e; } pc{addr(ents)};
    const uint32_t pieces = cdiv(max_bytes, 65536);
    launch(q, pc_, pc, wg ? std::min(wg, pieces) : pieces, static_cast<uint32_t>(n));
}

void wait_word(Stream q, const uint32_t* word, uint32_t value, uint32_t* err, bool atomic) {
    PIPE(pw_, "nc_wait");
    struct { uint64_t word, err; uint32_t value, max_iter, mode, pad; } pc{addr(word), addr(err), value, 20000000u, atomic ? 1u : 0u, 0};
    launch(q, pw_, pc, 1);
}

void moe_vprep(Stream q, int T, const int32_t* idx, const ExpDev* ed, MultiItem* items, const float* xrot, const float* xraw, float* h, float* eo, uint8_t* f1, uint8_t* f2,
               uint32_t* cnt, CopyEnt* ents, uint8_t* scr, uint32_t* scnt, uint32_t nscr, uint32_t scr_bytes, int32_t* hid, uint32_t hmoff) {
    PIPE(pp, "nc_moe_vprep");
    struct { uint64_t idx, dir, items, xrot, xraw, h, eo, f1, f2, cnt, ents, scr, scnt, hid; uint32_t nscr, scr_bytes, hmoff, pad; } pc{
        addr(idx), addr(ed), addr(items), addr(xrot), addr(xraw), addr(h), addr(eo), addr(f1), addr(f2), addr(cnt), ents ? addr(ents) : 0, scr ? addr(scr) : 0,
        scnt ? addr(scnt) : 0, hid ? addr(hid) : 0, nscr, scr_bytes, hmoff, 0};
    launch(q, pp, pc, static_cast<uint32_t>(T));
}

void moe_vdedup(Stream q, int T, const int32_t* idx, const ExpDev* ed, VItem* items, const float* xrot, const float* xraw, float* h, float* eo, uint8_t* f1, uint8_t* f2,
                uint32_t* cnt, CopyEnt* ents, uint8_t* scr, uint32_t* scnt, uint32_t nscr, uint32_t scr_bytes, int32_t* hist, int group, uint32_t tag) {
    PIPE(pp, "nc_moe_vdedup");
    if (T < 1 || T > 8) { std::fprintf(stderr, "ncvk: moe_vdedup takes 1..8 tokens (%d)\n", T); std::exit(1); }
    struct { uint64_t idx, dir, items, xrot, xraw, h, eo, f1, f2, cnt, ents, scr, scnt, hist; uint32_t nscr, scr_bytes, T, pad; } pc{
        addr(idx), addr(ed), addr(items), addr(xrot), addr(xraw), addr(h), addr(eo), addr(f1), addr(f2), addr(cnt), ents ? addr(ents) : 0, scr ? addr(scr) : 0,
        addr(scnt), hist ? addr(hist) : 0, nscr, scr_bytes, static_cast<uint32_t>(T) | (tag << 8), static_cast<uint32_t>(group)};
    launch(q, pp, pc, 1);
}

void gemv_multi_t(Stream q, const VItem* items, int nmax, const uint32_t* cntp, int N, int K, int sel, int ntok) {
    if (nmax <= 0) return;
    if (K % 256 != 0 || N % 32 != 0) { std::fprintf(stderr, "ncvk: gemv_multi_t needs K %% 256 == 0 and N %% 32 == 0 (N %d K %d)\n", N, K); std::exit(1); }
    struct { uint64_t items, e8p, d255, cntp; int32_t nitems, N, K, pad; } pc{addr(items), g_e8p, g_d255, addr(cntp), nmax, N, K, sel << 1};
    // the shape gemv_multi gives the decode step's items (nc_multi2 / nc_multi2_ks by K), so every row is the decode step's
    static const int ks_min_k = std::getenv("NCVK_MULTI_KS_K") ? std::atoi(std::getenv("NCVK_MULTI_KS_K")) : 2048;
    // (ntok: the most tokens an item holds; a build for 1 or 2 keeps fewer registers)
    if (K >= ks_min_k) {
        PIPE(pks, "nc_multi2t_ks");
        PIPE(pks2, "nc_multi2t_ks_n2");
        PIPE(pks1, "nc_multi2t_ks_n1");
        launch(q, ntok <= 1 ? pks1 : ntok == 2 ? pks2 : pks, pc, static_cast<uint32_t>(N / 4), static_cast<uint32_t>(nmax));
        return;
    }
    PIPE(pm2, "nc_multi2t");
    PIPE(pm22, "nc_multi2t_n2");
    PIPE(pm21, "nc_multi2t_n1");
    launch(q, ntok <= 1 ? pm21 : ntok == 2 ? pm22 : pm2, pc, static_cast<uint32_t>(N / 32), static_cast<uint32_t>(nmax));
}

void moe_prep_items(Stream q, const int32_t* idx, const ExpDev* ed, MultiItem* items, float* xin10, float* h10, float* eo, uint8_t* f1, uint8_t* f2, uint32_t* cnt,
                    const MissRing* ring, const float* xraw) {
    PIPE(pp, "nc_moe_prep");
    struct { uint64_t idx, dir, items, xin10, h10, eo, f1, f2, cnt, ents, scr, scnt, miss; uint32_t nscr, scr_bytes, tag, pad; uint64_t xraw; } pc{
        addr(idx), addr(ed), addr(items), addr(xin10), addr(h10), addr(eo), addr(f1), addr(f2), addr(cnt), 0, 0, 0, 0, 0, 0, 0, 0, addr(xraw)};
    if (ring) {
        pc.ents = addr(ring->ents);
        pc.scr = addr(ring->scr);
        pc.scnt = addr(ring->scnt);
        pc.miss = addr(ring->miss);
        pc.nscr = ring->nscr;
        pc.scr_bytes = ring->scr_bytes;
        pc.tag = ring->tag;
    }
    launch(q, pp, pc, 1);
}

// ---- elementwise -------------------------------------------------------------------------------------------------------------------------
namespace {
struct PcElem { uint64_t a, b, c; float w0, w1, w2, g0, g1, g2, s; uint32_t n; int32_t K, mode; };
void elem(Stream q, int mode, size_t n, const void* a, const void* b, const void* c, int K = 1, float s = 0.f, const float* w = nullptr, const float* g = nullptr) {
    PIPE(pe, "nc_elem");
    if (n == 0) return;
    if (n >= (1ull << 32)) { std::fprintf(stderr, "ncvk: elementwise pass over %zu elements\n", n); std::exit(1); }
    PcElem pc{addr(a), addr(b), addr(c), w ? w[0] : 0.f, w ? w[1] : 0.f, w ? w[2] : 0.f, g ? g[0] : 0.f, g ? g[1] : 0.f, g ? g[2] : 0.f, s,
              static_cast<uint32_t>(n), K, mode};
    launch(q, pe, pc, stride_groups(n, 256));
}
}  // namespace

void relu2(Stream q, float* x, size_t n) { elem(q, 0, n, x, nullptr, nullptr); }
void scale_inplace(Stream q, float* a, size_t n, float s) { elem(q, 1, n, a, nullptr, nullptr, 1, s); }
void add_out(Stream q, float* o, const float* a, const float* b, size_t n) { elem(q, 2, n, a, b, o); }
void add_inplace(Stream q, float* a, const float* b, size_t n) { elem(q, 3, n, a, b, nullptr); }
static void vis_el(Stream q, int mode, size_t n, float* a, const float* b, float* c, int wp) {
    PIPE(p, "nc_vis_el");
    struct { uint64_t a, b, c; uint32_t n; int32_t wp, mode; } pc{addr(a), b ? addr(b) : 0, c ? addr(c) : 0, static_cast<uint32_t>(n), wp, mode};
    launch(q, p, pc, stride_groups(n, 256));
}
void vis_rope(Stream q, float* t, const float* cs, int n, int wp) { vis_el(q, 0, static_cast<size_t>(n) * 1024, t, cs, nullptr, wp); }
void vis_swiglu(Stream q, float* a, const float* b, size_t n) { vis_el(q, 1, n, a, b, nullptr, 1); }
void vis_gelu(Stream q, float* a, size_t n) { vis_el(q, 2, n, a, nullptr, nullptr, 1); }
void vis_unfold(Stream q, const float* x, float* out, int nt, int wp) { vis_el(q, 3, static_cast<size_t>(nt) * 8192, const_cast<float*>(x), nullptr, out, wp); }
void vis_attn(Stream q, const float* qr, const float* k, const float* v, float* out, int n) {
    static const vk::Pipeline p = pipe(vk::device_has_mixed_dot2() ? "nc_vis_attn_d2" : "nc_vis_attn");
    struct { uint64_t q, k, v, o; int32_t n; float scale; } pc{addr(qr), addr(k), addr(v), addr(out), n, 0.08838834764831845f};  // 1 / sqrt(128)
    launch(q, p, pc, cdiv(static_cast<size_t>(n), 64), 16);
}
void spread3(Stream q, const float* emb, float* st, int T, int D) { elem(q, 4, static_cast<size_t>(T) * D, emb, st, nullptr, D); }
void wide_write(Stream q, const float* pre, const float* upd, float* out, float w0, float w1, float w2, float g0, float g1, float g2, int T, int D) {
    const float w[3] = {w0, w1, w2}, g[3] = {g0, g1, g2};
    elem(q, 5, static_cast<size_t>(T) * D, pre, upd, out, D, 0.f, w, g);
}
void replicate_row(Stream q, const float* x, float* y, int n, int K) { elem(q, 6, static_cast<size_t>(n) * K, x, y, nullptr, K); }
void gather_rows(Stream q, const float* src, const int32_t* rows, float* dst, int R, int K) { elem(q, 7, static_cast<size_t>(R) * K, src, rows, dst, K); }
void scatter_rows(Stream q, const float* src, const int32_t* pos, float* dst, int R, int K) { elem(q, 8, static_cast<size_t>(R) * K, src, pos, dst, K); }
void moe_combine(Stream q, const float* eo, const float* w, float* zr, int T) { elem(q, 9, static_cast<size_t>(T) * 768, eo, w, zr, 768); }

// ---- norms -------------------------------------------------------------------------------------------------------------------------------
namespace {
struct PcNorm { uint64_t x, w, b, out, out2; float a0, a1, a2, eps; int32_t D, mode; float w0 = 0, w1 = 0, w2 = 0, g0 = 0, g1 = 0, g2 = 0; };
}
void wide_read_rms(Stream q, const float* st, float a0, float a1, float a2, const float* nw, float* out, int T, int D, float eps) {
    PIPE(pn, "nc_norm");
    PcNorm pc{addr(st), addr(nw), 0, addr(out), 0, a0, a1, a2, eps, D, 0};
    launch(q, pn, pc, static_cast<uint32_t>(T));
}
bool wide_write_rms(Stream q, const float* pre, const float* upd, float* st_out, const float w[3], const float g[3], float a0, float a1, float a2, const float* nw,
                    float* out, int T, int D, float eps) {
    if (D > 4096 || D % 256 != 0) return false;
    PIPE(pn, "nc_norm");
    PcNorm pc{addr(pre), addr(nw), addr(upd), addr(out), addr(st_out), a0, a1, a2, eps, D, 4, w[0], w[1], w[2], g[0], g[1], g[2]};
    launch(q, pn, pc, static_cast<uint32_t>(T));
    return true;
}
void rms_rows(Stream q, const float* x, const float* w, float* out, int T, int D, float eps) {
    PIPE(pn, "nc_norm");
    PcNorm pc{addr(x), addr(w), 0, addr(out), 0, 0, 0, 0, eps, D, 1};
    launch(q, pn, pc, static_cast<uint32_t>(T));
}
void layernorm_rows(Stream q, const float* x, const float* w, const float* b, float* out, int T, int D, float eps) {
    PIPE(pn, "nc_norm");
    PcNorm pc{addr(x), addr(w), addr(b), addr(out), 0, 0, 0, 0, eps, D, 2};
    launch(q, pn, pc, static_cast<uint32_t>(T));
}
void moe_combine_rms1(Stream q, const float* eo, const float* w, float* zr, const float* nw, float* zn, float eps) {
    PIPE(pn, "nc_norm");
    PcNorm pc{addr(eo), addr(nw), addr(w), addr(zr), addr(zn), 0, 0, 0, eps, 768, 3};
    launch(q, pn, pc, 1);
}
void moe_combine_rms_rows(Stream q, const float* eo, const float* w, float* zr, const float* nw, float* zn, float eps, int T) {
    PIPE(pn, "nc_norm_r");
    PcNorm pc{addr(eo), addr(nw), addr(w), addr(zr), addr(zn), 0, 0, 0, eps, 768, 3};
    launch(q, pn, pc, static_cast<uint32_t>(T));
}

void embed_rows(Stream q, int code, const uint8_t* W, const int32_t* ids, float* out, int T, int K) {
    PIPE(pe, "nc_embed");
    const size_t n = static_cast<size_t>(T) * K;
    struct { uint64_t W, ids, out, e8p, d255; uint32_t n; int32_t K, code, pad; } pc{addr(W), addr(ids), addr(out), g_e8p, g_d255, static_cast<uint32_t>(n), K, code, 0};
    launch(q, pe, pc, stride_groups(n, 256));
}

// NCVK_PP_CM: the prompt's mixers on the matrix cores: 1 the sparse attention, 2 the GDP mixer in blocks of 16 tokens, 8 the indexer's scores
// (FP16 inside the products: close results, not the same bits), and with the same results 4 the conv and 16 the top 2,048 in fewer reads.
// All on (31) on the two cards with matrix cores it was measured on, 0 = off.  2026-12-30, prompt tok/s at 2,451 / 9,821 / 71,316 tokens:
// RX 9070 XT 2,600 -> 2,890, 2,540 -> 3,160, 2,120 -> 3,155; RX 7900 XTX 2,345 -> 2,590, 2,420 -> 2,840, 2,155 -> 2,795
// RX 6900 XT (no matrix cores: 4 and 16 only, the same results), 2027-01-01, at 9,821 / 22,643 / 71,316 tokens: 1,196 -> 1,200, 1,161 -> 1,170, 1,074 -> 1,113
int g_pp_cm = -1;
int pp_cm() {
    if (g_pp_cm < 0) {
        strata::gpu::DeviceProp dp{};
        const char* nm = strata::gpu::get_device_properties(&dp, 0) == strata::gpu::kSuccess ? dp.name : "";
        const char* e = std::getenv("NCVK_PP_CM");
        const int want = e ? std::atoi(e) : std::strstr(nm, "GFX1201") || std::strstr(nm, "9070") || std::strstr(nm, "7900 XTX") ? 31
                                              : std::strstr(nm, "NAVI21") || std::strstr(nm, "6900") ? 4 | 16 : 0;
        g_pp_cm = vk::device_has_coopmat(false, true) ? want : want & (4 | 16);   // (these two need no matrix cores)
    }
    return g_pp_cm;
}

// ---- GDP ---------------------------------------------------------------------------------------------------------------------------------
namespace {
struct PcGdp { uint64_t proj, prev, wc, co, Alog, dtb, qn, kn, beta, decay, S, out; int32_t T, C, proj_stride, mode; };
}
// the mixer takes its blocks of 16 tokens on the matrix cores (gdp_mix); gdp_conv writes their rows as halves then
static bool gdp_blocks(int T) { return (pp_cm() & 2) != 0 && T >= 128; }
void gdp_conv(Stream q, const float* proj, int proj_stride, float* prev, const uint16_t* wc_bf16, float* co, int T, int C) {
    PIPE(pg, "nc_gdp");
    PcGdp pc{addr(proj), addr(prev), addr(wc_bf16), addr(co), 0, 0, 0, 0, 0, 0, 0, 0, T, C, proj_stride, 0};
    if (T == 1) { launch(q, pg, pc, stride_groups(static_cast<size_t>(C), 64)); return; }
    pc.mode = gdp_blocks(T) ? 10 : pp_cm() & 4 ? 9 : 1;
    launch(q, pg, pc, stride_groups(static_cast<size_t>(T) * C / (pc.mode == 1 ? 1 : 64), 64));
    pc.mode = 2;
    launch(q, pg, pc, stride_groups(static_cast<size_t>(C), 64));
}
void gdp_prep(Stream q, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay, int T) {
    PIPE(pg, "nc_gdp");
    PcGdp pc{addr(proj), 0, 0, addr(co), addr(Alog), addr(dtb), addr(qn), addr(kn), addr(beta), addr(decay), 0, 0, T, 0, proj_stride, 3};
    if (T == 1) { launch(q, pg, pc, cdiv(96 + 6, 4)); return; }
    pc.mode = 4;
    launch(q, pg, pc, cdiv(static_cast<size_t>(T) * 96, 4));
    pc.mode = 5;
    launch(q, pg, pc, stride_groups(static_cast<size_t>(T) * 72, 64));
}
// the whole mixer of T prompt tokens after the conv: blocks of 16 tokens on the matrix cores (nc_gdp_wy.comp), the last T % 16 as before.
// kn (its T x 9216 floats) is the workspace, `sub` blocks a round
void gdp_mix(Stream q, float* S, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay,
             float* out, int T, int C) {
    int t0 = 0;
    if (gdp_blocks(T)) {
        PIPE(p1, "nc_gdp_wy1");
        PIPE(p2, "nc_gdp_wy2");
        static const int want = std::getenv("NCVK_WY_SUB") ? std::max(1, std::atoi(std::getenv("NCVK_WY_SUB"))) : 16;
        const int nb = T / 16, room = static_cast<int>(static_cast<size_t>(T) * 9216 * 4 / (24 * 45072)), sub = std::min(want, room);
        struct { uint64_t proj, co, Alog, dtb, S, out, ws; int32_t ps, C, b0, nb; } pc{addr(proj), addr(co), addr(Alog), addr(dtb), addr(S), addr(out), addr(kn), proj_stride, C, 0, 0};
        for (int b = 0; b < nb; b += sub) {
            pc.b0 = b;
            pc.nb = std::min(sub, nb - b);
            launch(q, p1, pc, 24, static_cast<uint32_t>(pc.nb));
            launch(q, p2, pc, 24, 4);
        }
        t0 = nb * 16;
        if (t0 == T) return;
    }
    const size_t o = static_cast<size_t>(t0);
    gdp_prep(q, co + o * C, proj + o * proj_stride, proj_stride, Alog, dtb, qn, kn, beta, decay, T - t0);
    gdp_scan(q, S, qn, kn, co + o * C, beta, decay, out + o * 1536, T - t0);
}
void gdp_scan(Stream q, float* S, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T) {
    PIPE(pg, "nc_gdp");
    PcGdp pc{0, 0, 0, addr(co), 0, 0, addr(qn), addr(kn), addr(beta), addr(decay), addr(S), addr(out), T, 0, 0, 6};
    launch(q, pg, pc, 24 * 64 / 4);
}
namespace {
struct PcGdpH { uint64_t proj, prev, wc, co, Alog, dtb, qn, kn, beta, decay, S, out; int32_t T, C, proj_stride, mode; uint64_t hist; };
}
void gdp_conv_hist(Stream q, const float* proj, int proj_stride, float* prev, float* prev_hist, const uint16_t* wc_bf16, float* co, int T, int C) {
    PIPE(pg, "nc_gdp_h");
    PcGdpH pc{addr(proj), addr(prev), addr(wc_bf16), addr(co), 0, 0, 0, 0, 0, 0, 0, 0, T, C, proj_stride, 8, addr(prev_hist)};
    launch(q, pg, pc, stride_groups(static_cast<size_t>(C), 64));
}
void gdp_scan_hist(Stream q, float* S, float* S_hist, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T) {
    PIPE(pg, "nc_gdp_h");
    PcGdpH pc{0, 0, 0, addr(co), 0, 0, addr(qn), addr(kn), addr(beta), addr(decay), addr(S), addr(out), T, 0, 0, 6, addr(S_hist)};
    launch(q, pg, pc, 24 * 64 / 4);
}

void gdp_post(Stream q, const float* out, const float* proj, int proj_stride, const float* onorm, float* u, int T) {
    PIPE(pg, "nc_gdp");
    PcGdp pc{addr(proj), 0, addr(onorm), 0, 0, 0, 0, 0, 0, 0, addr(out), addr(u), T, 0, proj_stride, 7};
    launch(q, pg, pc, cdiv(static_cast<size_t>(T) * 24, 4));
}

// ---- DSA ---------------------------------------------------------------------------------------------------------------------------------
void dsa_attn(Stream q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int T, int past) {
    struct { uint64_t q, K, V, sel, out; int32_t topk, past, a, b; } pc{addr(qv), addr(K), addr(V), addr(sel), addr(out), topk, past, 0, 0};
    // all 16 heads at once on the matrix cores (FP16 inside the products: close, not the same bits)
    if (pp_cm() & 1) { PIPE(pc1, "nc_dsa_attn_cm"); launch(q, pc1, pc, static_cast<uint32_t>(T)); return; }
    // heads a work-group (the same bits): NCVK_DSA_HG=1 | 2 | 4
    static const int hg = std::getenv("NCVK_DSA_HG") ? std::atoi(std::getenv("NCVK_DSA_HG")) : 2;
    if (hg == 4) { PIPE(p4, "nc_dsa_attn_h4"); launch(q, p4, pc, static_cast<uint32_t>(T) * 4); return; }
    if (hg == 2) { PIPE(p2, "nc_dsa_attn_h2"); launch(q, p2, pc, static_cast<uint32_t>(T) * 8); return; }
    PIPE(pa, "nc_dsa_attn");
    launch(q, pa, pc, static_cast<uint32_t>(T) * 16);
}
void dsa_attn_decode2(Stream q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
    PIPE(pd, "nc_dsa_dec");
    const int n = past + 1;
    const bool use_sel = n > topk;
    const int S = use_sel ? topk : n;
    const int ng1 = (S + 127) / 128, ng3 = (S + 63) / 64;
    struct { uint64_t q, K, V, sel, sc, part, out; int32_t S, use_sel, mode, nchunks; } pc{addr(qv), addr(K), addr(V), addr(sel), addr(sc), addr(part), addr(out), S, use_sel ? 1 : 0, 0, ng3};
    launch(q, pd, pc, static_cast<uint32_t>(ng1));
    pc.mode = 1;
    launch(q, pd, pc, 16);
    pc.mode = 2;
    launch(q, pd, pc, static_cast<uint32_t>(ng3));
    pc.mode = 3;
    launch(q, pd, pc, 16);
}
void dsa_attn_decode2_rows(Stream q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int past, int T, float* sc, float* part) {
    PIPE(pd, "nc_dsa_dec_r");
    const int nmax = past + T;  // the last row's keys: the most of any row
    const int S = nmax > topk ? topk : nmax;
    const int ng1 = (S + 127) / 128, ng3 = (S + 63) / 64;
    struct { uint64_t q, K, V, sel, sc, part, out; int32_t S, use_sel, mode, nchunks, past, topk; } pc{addr(qv), addr(K), addr(V), addr(sel), addr(sc), addr(part), addr(out), 0, 0, 0, 0, past, topk};
    const uint32_t gy = static_cast<uint32_t>(T);
    launch(q, pd, pc, static_cast<uint32_t>(ng1), gy);
    pc.mode = 1;
    launch(q, pd, pc, 16, gy);
    pc.mode = 2;
    launch(q, pd, pc, static_cast<uint32_t>(ng3), gy);
    pc.mode = 3;
    launch(q, pd, pc, 16, gy);
}
void dsa_scores(Stream q, const float* qi, const float* wi, const float* IK, float* scores, size_t stride, int T, int past) {
    PIPE(pi, "nc_dsa_idx");
    const int nmax = past + T;
    struct { uint64_t qi, wi, IK, scores, sel; uint32_t stride; int32_t past, k, mode, t0; } pc{addr(qi), addr(wi), addr(IK), addr(scores), 0, static_cast<uint32_t>(stride), past, 0, 0, 0};
    const uint32_t gx = cdiv(static_cast<size_t>(nmax) * 16, 1024);
    if ((pp_cm() & 8) && T >= 16) {
        PIPE(pc1, "nc_dsa_idx_cm");
        pc.k = T;
        launch(q, pc1, pc, cdiv(static_cast<size_t>(T), 16), cdiv(static_cast<size_t>(nmax), 256));
        return;
    }
    const char* te = std::getenv("NCVK_IDX_TILE");   // =0: a work-group a token (every key read once a token)
    if (T >= 8 && !(te && te[0] == '0')) {
        PIPE(pt, "nc_dsa_idx_t");
        pc.k = T;
        launch(q, pt, pc, gx, cdiv(static_cast<size_t>(T), 8));
        return;
    }
    for (int t0 = 0; t0 < T; t0 += 65535) {
        pc.t0 = t0;
        launch(q, pi, pc, gx, static_cast<uint32_t>(std::min(65535, T - t0)));
    }
}
void dsa_topk(Stream q, const float* scores, size_t stride, int32_t* sel, int T, int past, int k) {
    PIPE(pi, "nc_dsa_idx");
    // (RX 9070 XT, 1,024 tokens: 0.38 against 0.20 ms at 4,096 keys, 0.89 against 2.05 at 31,000, 2.0 against 16.2 at 71,000)
    static const int topk_from = std::getenv("NCVK_TOPK_FROM") ? std::atoi(std::getenv("NCVK_TOPK_FROM")) : 12288;
    if ((pp_cm() & 16) && T >= 16 && past + T >= topk_from && past + T <= 131072) {
        PIPE(pt, "nc_dsa_topk");
        struct { uint64_t scores, sel; uint32_t stride; int32_t past, k, pad; } pk{addr(scores), addr(sel), static_cast<uint32_t>(stride), past, k, 0};
        launch(q, pt, pk, static_cast<uint32_t>(T));
        return;
    }
    struct { uint64_t qi, wi, IK, scores, sel; uint32_t stride; int32_t past, k, mode, t0; } pc{0, 0, 0, addr(scores), addr(sel), static_cast<uint32_t>(stride), past, k, 1, 0};
    launch(q, pi, pc, static_cast<uint32_t>(T));
}

// ---- MoE router, argmax ------------------------------------------------------------------------------------------------------------------
void moe_route(Stream q, const float* logits, const float* bias, int32_t* idx, float* w, int T, float scale) {
    PIPE(pr, "nc_route");
    struct { uint64_t logits, bias, idx, w; float scale; int32_t mode, V, pad; } pc{addr(logits), addr(bias), addr(idx), addr(w), scale, 0, T, 0};
    launch(q, pr, pc, cdiv(static_cast<size_t>(T), 8));
}
void cand_rows(Stream q, const float* logits, int V, uint32_t* work, uint32_t* res, int rows, int top, int cap) {
    PIPE(pc_, "nc_cand");
    strata::gpu::memset_async(work, 0, static_cast<size_t>(rows) * 264 * 4, q);
    const uint32_t gx = (static_cast<uint32_t>(V) + 4095u) / 4096u;
    for (int mode = 0; mode < 4; ++mode) {
        struct { uint64_t logits, work, res; int32_t V, mode, top, cap; } pc{addr(logits), addr(work), addr(res), V, mode, top, cap};
        launch(q, pc_, pc, mode == 2 ? 1u : gx, static_cast<uint32_t>(rows));
    }
}

void argmax_rows(Stream q, const float* logits, int V, int32_t* out, int rows) {
    PIPE(pr, "nc_route");
    struct { uint64_t logits, bias, idx, w; float scale; int32_t mode, V, pad; } pc{addr(logits), 0, addr(out), 0, 0.f, 1, V, 0};
    launch(q, pr, pc, static_cast<uint32_t>(rows));
}

// ---- the DMTP-5 drafter --------------------------------------------------------------------------------------------------------------------
namespace {
struct PcMtp { uint64_t a, b, c, d, e, f, g; int32_t mode, N, K, pos, pos_lo, W, nsplit, n; float scale, eps; };
void mtp_launch(Stream q, const PcMtp& pc, uint32_t gx, uint32_t gy = 1) {
    PIPE(pm, "nc_mtp");
    launch(q, pm, pc, gx, gy);
}
}  // namespace
void mtp_router(Stream q, const float* logits, const float* bias, const uint8_t* mask, int32_t* idx, float* w, int N, int K, float scale) {
    PcMtp pc{addr(logits), addr(bias), mask ? addr(mask) : 0, addr(idx), addr(w), 0, 0, 0, N, K, 0, 0, 0, 0, 0, scale, 0.f};
    mtp_launch(q, pc, static_cast<uint32_t>(N));
}
void mtp_items(Stream q, const int32_t* idx, const ExpDev* dir, MultiItem* items, const float* zin, float* h, float* eo, int K, const float* zin_rot) {
    PcMtp pc{addr(idx), addr(dir), addr(items), addr(zin), addr(h), addr(eo), zin_rot ? addr(zin_rot) : 0, 1, 1, K, 0, 0, 0, 0, 0, 0.f, 0.f};
    mtp_launch(q, pc, 1);
}
void mtp_ring_append(Stream q, const float* k, const float* v, int8_t* kc, int8_t* vc, float* ks, float* vs, int pos, int N, int W) {
    PcMtp pc{addr(k), addr(v), addr(kc), addr(vc), addr(ks), addr(vs), 0, 2, N, 0, pos, 0, W, 0, 0, 0.f, 0.f};
    mtp_launch(q, pc, static_cast<uint32_t>(N));
}
void mtp_ring_attn(Stream q, const float* qv, const int8_t* kc, const int8_t* vc, const float* ks, const float* vs, int pos, int pos_lo, int N, int W, int nsplit,
                   float* split_o, float* split_ml, float* out) {
    nsplit = std::max(1, std::min(32, nsplit));
    PcMtp pc{addr(qv), addr(kc), addr(vc), addr(ks), addr(vs), addr(split_o), addr(split_ml), 3, N, 0, pos, pos_lo, W, nsplit, 0, 0.f, 0.f};
    mtp_launch(q, pc, static_cast<uint32_t>(nsplit), static_cast<uint32_t>(N));
    pc.mode = 4;
    pc.a = addr(out);
    pc.f = addr(split_o);
    pc.g = addr(split_ml);
    mtp_launch(q, pc, 16, static_cast<uint32_t>(N));
}
void mtp_combine_rms(Stream q, const float* eo, const float* w, float* zn, int N, int K, float eps) {
    PcMtp pc{addr(eo), addr(w), addr(zn), 0, 0, 0, 0, 5, N, K, 0, 0, 0, 0, 0, 0.f, eps};
    mtp_launch(q, pc, static_cast<uint32_t>(N));
}
void mtp_res3_rms(Stream q, const float* a, const float* b, const float* c, const float* w, float* out, int N, int H, float eps) {
    PcMtp pc{addr(a), addr(b), addr(c), addr(w), addr(out), 0, 0, 6, N, H, 0, 0, 0, 0, 0, 0.f, eps};
    mtp_launch(q, pc, static_cast<uint32_t>(N));
}
void mtp_head_top1(Stream q, const float* logits, const int32_t* map, int n, float* part, int G, MtpRes* res, int32_t* tok_out) {
    PcMtp pc{addr(logits), addr(part), 0, addr(map), 0, 0, 0, 7, 0, 0, 0, 0, 0, G, n, 0.f, 0.f};
    mtp_launch(q, pc, static_cast<uint32_t>(G));
    pc.mode = 8;
    pc.c = addr(res);
    pc.e = tok_out ? addr(tok_out) : 0;
    mtp_launch(q, pc, 1);
}

}  // namespace ncvk
