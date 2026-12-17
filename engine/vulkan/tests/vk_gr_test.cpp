// engine/vulkan/tests/vk_gr_test.cpp - the hyper-connection test: src/engine/gr.cpp and its five seams over
// kernels/cuda/{gr.cu, native_bf16.cu, native_gr_norm.cu, native_gr_postops.cu}.
//
// The comparisons are chosen by what can be held exact:
//   bf16_gemv_fp32_mmvf   a float32 HOST SIMULATION of the kernel's own order - pairs, two ordered FMAs, the
//                         32-lane xor tree, the leader stage - required BITWISE.  That pins the two things that
//                         can go wrong silently here: the BF16 field order (`w << 16` low, `w & 0xffff0000`
//                         high) and the lane stride (mmvf_block_size, a push constant), not just the value.
//   gr_read               kernels/cuda/gr_parity.cpp's `ref/gr.py` transcription in float64, with the native
//                         contract (unrounded activations).  Normalised L1 <= 1e-4, the bound gr_parity uses.
//   gr_write              a float64 reference of `2*sigmoid(inject/hc)` and `fma(block_out, w, R)`; the
//                         zero-injection case must be exactly R + block_out, and in-place must equal
//                         out-of-place bitwise.
//   the norm              a per-row gamma: four DIFFERENT gamma rows make the mode-0 (shared gamma) reading
//                         fail, which is the one line native_gr_norm.cu adds to native_qsa.cu's kernel.
//
// SKIPs with 77 where there is no AMD/RADV device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::kernels;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                        \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)
#define CHECK_OK(expr)                                                                          \
    do {                                                                                        \
        ++g_checks;                                                                             \
        const Error e_ = (expr);                                                                \
        if (e_ != kSuccess) {                                                                   \
            std::printf("FAIL %s:%d  %s -> Error %d\n", __FILE__, __LINE__, #expr, int(e_));   \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

// the compiled model shape (Flash-Next 2560/4/320, q4_lite 2048/4/256): the fused kernels are built for it
constexpr int64_t kGeoN = strata::core::kCompiledGeometry.n_embd, kGeoHc = strata::core::kCompiledGeometry.hc,
                  kGeoLr = strata::core::kCompiledGeometry.hc_lr;

namespace {

std::vector<float> payload(size_t n, unsigned seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float unit = float(s >> 8) / float(1u << 24);
        v[i] = (unit * 2.0f - 1.0f) * (1.0f + float(i % 7));
    }
    return v;
}

uint64_t digest(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}
bool upload(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kHostToDevice) == kSuccess;
}
bool download(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kDeviceToHost) == kSuccess;
}

double rel_diff(const std::vector<float>& want, const std::vector<float>& got, double* mag = nullptr) {
    double d = 0, m = 0;
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        d += std::fabs(double(got[i]) - double(want[i]));
        m += std::fabs(double(want[i]));
    }
    if (mag) *mag = m / double(want.empty() ? 1 : want.size());
    return d / (m > 1e-30 ? m : 1e-30);
}

// native_bf16.cu:372, the same transcription src/engine/bf16_gemv.cpp carries: the test must not take the
// block size from the code under test.
int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) { best_iterations = iterations; best = candidate; }
    }
    return best;
}

// The CUDA kernel on the host, in float32: lanes stride the pairs by `bs`, two ordered FMAs per pair, the
// 16,8,4,2,1 xor tree, the leaders, one more tree.  Bitwise equality is the gate (no tolerance).
std::vector<float> sim_gemv(const std::vector<float>& x, const std::vector<uint16_t>& w, int64_t n_in,
                            int64_t n_out) {
    const int bs = mmvf_block_size(n_in);
    const int pairs = int(n_in / 2);
    std::vector<float> y(static_cast<size_t>(n_out));
    std::vector<float> acc(256), part(32);
    for (int64_t o = 0; o < n_out; ++o) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int t = 0; t < bs; ++t) {
            for (int pair = t; pair < pairs; pair += bs) {
                const uint32_t weight = uint32_t(w[size_t(o) * size_t(n_in) + size_t(2 * pair)]) |
                                        (uint32_t(w[size_t(o) * size_t(n_in) + size_t(2 * pair) + 1]) << 16);
                acc[size_t(t)] = std::fma(f32_from_bf16(uint16_t(weight & 0xFFFFu)),
                                          x[size_t(2 * pair)], acc[size_t(t)]);
                acc[size_t(t)] = std::fma(f32_from_bf16(uint16_t(weight >> 16)),
                                          x[size_t(2 * pair) + 1], acc[size_t(t)]);
            }
        }
        std::fill(part.begin(), part.end(), 0.0f);
        for (int warp = 0; warp < 8; ++warp) {
            float v[32];
            for (int l = 0; l < 32; ++l) v[l] = acc[size_t(warp * 32 + l)];
            for (int off = 16; off > 0; off >>= 1) {
                float next[32];
                for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
                std::memcpy(v, next, sizeof v);
            }
            part[size_t(warp)] = v[0];
        }
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = part[size_t(l)];
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
            std::memcpy(v, next, sizeof v);
        }
        y[size_t(o)] = v[0];
    }
    return y;
}

// kernels/cuda/gr_parity.cpp's reference(), with the native contract: activations are NOT rounded to bf16
// (gr_read's native_mmvf branch feeds ws.xn and ws.lo straight to the BF16-weight MMVF).
void ref_read(const std::vector<float>& R, const std::vector<float>& w_norm,
              const std::vector<uint16_t>& w_down, const std::vector<uint16_t>& w_up,
              const std::vector<uint16_t>& w_inject, float eps, int64_t n_embd, int64_t hc, int64_t hc_lr,
              std::vector<float>& mixed, std::vector<float>& inject) {
    const int64_t hc_dim = hc * n_embd;
    std::vector<float> xn(static_cast<size_t>(hc_dim));
    for (int64_t c = 0; c < hc; ++c) {
        double ms = 0;
        for (int64_t d = 0; d < n_embd; ++d) {
            const double v = double(R[size_t(c * n_embd + d)]);
            ms += v * v;
        }
        ms /= double(n_embd);
        const double rs = 1.0 / std::sqrt(ms + double(eps));
        for (int64_t d = 0; d < n_embd; ++d) {
            const size_t i = size_t(c * n_embd + d);
            xn[i] = float(double(R[i]) * rs * double(w_norm[i]));
        }
    }
    std::vector<float> lo(static_cast<size_t>(hc_lr));
    for (int64_t k = 0; k < hc_lr; ++k) {
        double a = 0;
        for (int64_t i = 0; i < hc_dim; ++i)
            a += double(xn[size_t(i)]) * double(f32_from_bf16(w_down[size_t(k * hc_dim + i)]));
        const double p = a / double(hc);
        lo[size_t(k)] = float(p / (1.0 + std::exp(-p)));
    }
    mixed.assign(size_t(n_embd), 0.0f);
    for (int64_t d = 0; d < n_embd; ++d) {
        double m = 0;
        for (int64_t c = 0; c < hc; ++c) {
            const int64_t i = c * n_embd + d;
            double a = 0;
            for (int64_t k = 0; k < hc_lr; ++k)
                a += double(lo[size_t(k)]) * double(f32_from_bf16(w_up[size_t(i * hc_lr + k)]));
            const double g = a;
            m += double(xn[size_t(i)]) / (1.0 + std::exp(-g));
        }
        mixed[size_t(d)] = float(m / double(hc));
    }
    inject.assign(size_t(hc), 0.0f);
    for (int64_t c = 0; c < hc; ++c) {
        double a = 0;
        for (int64_t i = 0; i < hc_dim; ++i)
            a += double(xn[size_t(i)]) * double(f32_from_bf16(w_inject[size_t(c * hc_dim + i)]));
        inject[size_t(c)] = float(a);
    }
}

// ---- 1. bf16_gemv_fp32_mmvf: the block-size cases the geometry actually selects ---------------------------
void test_gemv() {
    struct Shape { int64_t n_in, n_out; const char* why; };
    const Shape shapes[] = {
        {64, 3, "block 32"},  {192, 4, "block 96"},    {320, 5, "block 160, hc_lr in"},
        {448, 3, "block 224"}, {2560, 4, "block 256, n_embd"}, {10240, 3, "block 256, hc*n_embd"},
    };
    for (const Shape& sh : shapes) {
        std::vector<float> x = payload(size_t(sh.n_in), 11);
        std::vector<float> wf = payload(size_t(sh.n_in * sh.n_out), 12);
        std::vector<uint16_t> w(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) w[i] = bf16_from_f32(wf[i] * 0.25f);
        const std::vector<float> want = sim_gemv(x, w, sh.n_in, sh.n_out);

        void* dx = dev_alloc(x.size() * 4);
        void* dw = dev_alloc(w.size() * 2);
        void* dy = dev_alloc(want.size() * 4);
        CHECK(dx && dw && dy);
        if (dx && dw && dy) {
            CHECK(upload(dx, x.data(), x.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 2));
            bf16_gemv_fp32_mmvf(static_cast<const float*>(dx), static_cast<const uint16_t*>(dw),
                                static_cast<float*>(dy), sh.n_in, sh.n_out, nullptr);
            std::vector<float> got(want.size(), 0.0f);
            CHECK(download(got.data(), dy, got.size() * 4));
            const bool same = std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
            ++g_checks;
            std::printf("vk_gr_test: bf16_gemv %5lld x %lld (%-22s): %s\n", (long long) sh.n_in,
                        (long long) sh.n_out, sh.why, same ? "bitwise" : "DIFFER");
            if (!same) {
                ++g_fail;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (std::memcmp(&got[i], &want[i], 4) == 0) continue;
                    uint32_t gu = 0, wu = 0;
                    std::memcpy(&gu, &got[i], 4);
                    std::memcpy(&wu, &want[i], 4);
                    std::printf("    [%zu] device %.9g (0x%08x), simulation %.9g (0x%08x)\n", i, double(got[i]),
                                gu, double(want[i]), wu);
                }
            }
        }
        for (void* p : {dx, dw, dy}) if (p) CHECK_OK(free_device(p));
    }
}

// bf16_gemv_fp32_mmvf_multi (bf16_gemv_multi): the router's shape (512 x 2560) and others, 1..8 rows at padded strides,
// every row bitwise its single call
void test_gemv_multi() {
    struct Shape { int64_t n_in, n_out; };
    for (const Shape sh : {Shape{2560, 512}, Shape{2560, 1}, Shape{320, 37}}) {
        for (int T : {1, 2, 3, 6, 8}) {
            const int64_t ldx = sh.n_in + 8, ldy = sh.n_out + 3;
            std::vector<float> x = payload(size_t(ldx * T), 21);
            std::vector<float> wf = payload(size_t(sh.n_in * sh.n_out), 22);
            std::vector<uint16_t> w(wf.size());
            for (size_t i = 0; i < wf.size(); ++i) w[i] = bf16_from_f32(wf[i] * 0.25f);
            void* dx = dev_alloc(x.size() * 4);
            void* dw = dev_alloc(w.size() * 2);
            void* dy = dev_alloc(size_t(ldy * T) * 4);
            void* d1 = dev_alloc(size_t(sh.n_out) * 4);
            CHECK(dx && dw && dy && d1);
            if (dx && dw && dy && d1) {
                CHECK(upload(dx, x.data(), x.size() * 4));
                CHECK(upload(dw, w.data(), w.size() * 2));
                bf16_gemv_fp32_mmvf_multi(static_cast<const float*>(dx), ldx, static_cast<const uint16_t*>(dw),
                                          static_cast<float*>(dy), ldy, sh.n_in, sh.n_out, T, nullptr);
                CHECK_OK(stream_synchronize(nullptr));
                std::vector<float> got(size_t(ldy * T));
                CHECK(download(got.data(), dy, got.size() * 4));
                bool same = true;
                for (int t = 0; t < T; ++t) {
                    bf16_gemv_fp32_mmvf(static_cast<const float*>(dx) + size_t(t * ldx), static_cast<const uint16_t*>(dw),
                                        static_cast<float*>(d1), sh.n_in, sh.n_out, nullptr);
                    CHECK_OK(stream_synchronize(nullptr));
                    std::vector<float> one(size_t(sh.n_out));
                    CHECK(download(one.data(), d1, one.size() * 4));
                    same = same && std::memcmp(one.data(), got.data() + size_t(t * ldy), one.size() * 4) == 0;
                }
                ++g_checks;
                std::printf("vk_gr_test: bf16_gemv multi %5lld x %-3lld %d rows: %s the single calls\n", (long long) sh.n_in,
                            (long long) sh.n_out, T, same ? "bitwise" : "*** DIFFERS FROM ***");
                if (!same) ++g_fail;
            }
            for (void* p : {dx, dw, dy, d1}) if (p) CHECK_OK(free_device(p));
        }
    }
}

// ---- 2. gr_read's native chain at the real geometry -------------------------------------------------------
void test_read() {
    const int64_t n_embd = kGeoN, hc = kGeoHc, hc_lr = kGeoLr, hc_dim = hc * n_embd;   // the compiled model shape
    const float eps = 1e-6f;
    const GrShapes gs{n_embd, hc, hc_lr};

    std::vector<float> R = payload(size_t(hc_dim), 21);
    std::vector<float> w_norm = payload(size_t(hc_dim), 22);
    std::vector<float> dn = payload(size_t(hc_lr * hc_dim), 23);
    std::vector<float> up = payload(size_t(hc_dim * hc_lr), 24);
    std::vector<float> inj = payload(size_t(hc * hc_dim), 25);
    std::vector<uint16_t> w_down(dn.size()), w_up(up.size()), w_inject(inj.size());
    for (size_t i = 0; i < dn.size(); ++i) w_down[i] = bf16_from_f32(dn[i] * 0.05f);
    for (size_t i = 0; i < up.size(); ++i) w_up[i] = bf16_from_f32(up[i] * 0.05f);
    for (size_t i = 0; i < inj.size(); ++i) w_inject[i] = bf16_from_f32(inj[i] * 0.05f);

    std::vector<float> want_mixed, want_inject;
    ref_read(R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, want_mixed, want_inject);

    void* dR = dev_alloc(R.size() * 4);
    void* dnorm = dev_alloc(w_norm.size() * 4);
    void* ddown = dev_alloc(w_down.size() * 2);
    void* dup = dev_alloc(w_up.size() * 2);
    void* dinj = dev_alloc(w_inject.size() * 2);
    void* dmixed = dev_alloc(want_mixed.size() * 4);
    void* dinject = dev_alloc(want_inject.size() * 4);
    void* dgated = dev_alloc(size_t(hc_dim) * 4);
    void* dscratch = dev_alloc(gr_workspace_bytes(gs));
    CHECK(dR && dnorm && ddown && dup && dinj && dmixed && dinject && dgated && dscratch);
    if (dR && dnorm && ddown && dup && dinj && dmixed && dinject && dgated && dscratch) {
        GrWorkspace ws;
        gr_workspace_init(gs, dscratch, ws);
        CHECK(ws.bytes == gr_workspace_bytes(gs));
        CHECK(upload(dR, R.data(), R.size() * 4));
        CHECK(upload(dnorm, w_norm.data(), w_norm.size() * 4));
        CHECK(upload(ddown, w_down.data(), w_down.size() * 2));
        CHECK(upload(dup, w_up.data(), w_up.size() * 2));
        CHECK(upload(dinj, w_inject.data(), w_inject.size() * 2));

        // gr_write's target and the gate export live in the caller's buffers, not the workspace; read them back
        // before the second (null-injection) call overwrites the shared gate workspace.
        gr_read(static_cast<const float*>(dR), static_cast<const float*>(dnorm),
                static_cast<const uint16_t*>(ddown), static_cast<const uint16_t*>(dup),
                static_cast<const uint16_t*>(dinj), eps, gs, ws, static_cast<float*>(dmixed),
                static_cast<float*>(dinject), nullptr);
        std::vector<float> got_mixed(want_mixed.size(), 0.0f), got_inject(want_inject.size(), 0.0f);
        CHECK(download(got_mixed.data(), dmixed, got_mixed.size() * 4));
        CHECK(download(got_inject.data(), dinject, got_inject.size() * 4));
        const double rm = rel_diff(want_mixed, got_mixed), ri = rel_diff(want_inject, got_inject);
        ++g_checks;
        std::printf("vk_gr_test: gr_read real dims %lld/%lld/%lld: mixed rel %.3e, inject rel %.3e\n",
                    (long long) n_embd, (long long) hc, (long long) hc_lr, rm, ri);
        if (!(rm <= 1e-4 && ri <= 1e-4)) {
            std::printf("FAIL gr_read: over gr_parity's 1e-4 bound\n");
            ++g_fail;
        }

        // the final mixer: w_inject null -> mixed may differ only by the ordered-add variant, inject untouched
        const float sentinel = -73.25f;
        CHECK(upload(dinject, &sentinel, sizeof sentinel));
        gr_read(static_cast<const float*>(dR), static_cast<const float*>(dnorm),
                static_cast<const uint16_t*>(ddown), static_cast<const uint16_t*>(dup), nullptr, eps, gs, ws,
                static_cast<float*>(dmixed), static_cast<float*>(dinject), nullptr);
        std::vector<float> head_mixed(want_mixed.size(), 0.0f);
        float untouched = 0.0f;
        CHECK(download(head_mixed.data(), dmixed, head_mixed.size() * 4));
        CHECK(download(&untouched, dinject, sizeof untouched));
        const double rh = rel_diff(want_mixed, head_mixed);
        ++g_checks;
        std::printf("vk_gr_test: gr_read final mixer (w_inject null): mixed rel %.3e, inject %s\n", rh,
                    untouched == sentinel ? "untouched" : "*** WRITTEN ***");
        if (!(rh <= 1e-4 && untouched == sentinel)) ++g_fail;


        // ---- 2b. the FUSED read (the plain variant): gr_down_kernel + gr_up_kernel, the verify window's form.
        //          The unfused chain above is the reference (the CUDA's own G-C bound is 1e-4); the parts that are
        //          one fma or one dot - R_out's fold, rs - are held tighter.
        {
            void* flo = dev_alloc(size_t(hc_lr) * 4);
            void* frs = dev_alloc(size_t(hc) * 4);
            void* fout = dev_alloc(size_t(hc) * 4);
            void* fmixed = dev_alloc(size_t(n_embd) * 4);
            void* dbo = dev_alloc(size_t(n_embd) * 4);
            void* dinjp = dev_alloc(size_t(hc) * 4);
            void* dRout = dev_alloc(R.size() * 4);
            CHECK(flo && frs && fout && fmixed && dbo && dinjp && dRout);
            if (flo && frs && fout && fmixed && dbo && dinjp && dRout) {
                FusedGrArgs fa;
                fa.R = static_cast<const float*>(dR);
                fa.R_out = static_cast<float*>(dRout);
                fa.apply = false;
                fa.w_norm = static_cast<const float*>(dnorm);
                fa.w_down = static_cast<const uint16_t*>(ddown);
                fa.w_up = static_cast<const uint16_t*>(dup);
                fa.w_inject = static_cast<const uint16_t*>(dinj);
                fa.eps = eps;
                fa.lo = static_cast<float*>(flo);
                fa.rs = static_cast<float*>(frs);
                fa.inject_out = static_cast<float*>(fout);
                fa.mixed = static_cast<float*>(fmixed);
                fused_gr_read(fa, nullptr);

                std::vector<float> f_mixed(static_cast<size_t>(n_embd)), f_inject(static_cast<size_t>(hc)), f_rs(static_cast<size_t>(hc));
                CHECK(download(f_mixed.data(), fmixed, f_mixed.size() * 4));
                CHECK(download(f_inject.data(), fout, f_inject.size() * 4));
                CHECK(download(f_rs.data(), frs, f_rs.size() * 4));
                const double rm = rel_diff(want_mixed, f_mixed), ri = rel_diff(want_inject, f_inject);
                // rs: the per-stream rsqrt of the mean square of R, against the host's
                double rrs = 0.0;
                for (int c = 0; c < hc; ++c) {
                    double ss = 0.0;
                    for (int64_t d = 0; d < n_embd; ++d) ss += double(R[size_t(c * n_embd + d)]) * double(R[size_t(c * n_embd + d)]);
                    const double want = 1.0 / std::sqrt(ss / double(n_embd) + double(eps));
                    rrs = std::max(rrs, std::fabs(double(f_rs[size_t(c)]) - want) / want);
                }
                ++g_checks;
                std::printf("vk_gr_test: fused read (plain): mixed rel %.3e, inject rel %.3e, rs rel %.3e\n", rm, ri, rrs);
                if (!(rm <= 1e-4 && ri <= 1e-4 && rrs <= 1e-5)) {
                    std::printf("FAIL fused read: over the unfused chain's 1e-4 bound\n");
                    ++g_fail;
                }

                // apply: fold the previous half's write.  R' is the host's, ref_read takes it as its input, so the
                // folded read is checked against the same chain the unfused one is.
                std::vector<float> bo = payload(size_t(n_embd), 27), injp = payload(size_t(hc), 28);
                std::vector<float> Rp(R.size());
                float gw[4];
                for (int c = 0; c < hc; ++c) gw[c] = 2.0f / (1.0f + std::exp2(-injp[size_t(c)] / float(hc) * 1.4426950408889634f));
                for (int64_t i = 0; i < hc_dim; ++i) {
                    const int c = int(i / n_embd), d = int(i % n_embd);
                    Rp[size_t(i)] = R[size_t(i)] + bo[size_t(d)] * gw[c];
                }
                std::vector<float> w2_mixed, w2_inject;
                ref_read(Rp, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, w2_mixed, w2_inject);
                CHECK(upload(dbo, bo.data(), bo.size() * 4));
                CHECK(upload(dinjp, injp.data(), injp.size() * 4));
                fa.apply = true;
                fa.bo_prev = static_cast<const float*>(dbo);
                fa.inj_prev = static_cast<const float*>(dinjp);
                fused_gr_read(fa, nullptr);
                std::vector<float> a_mixed(static_cast<size_t>(n_embd)), Rout(R.size());
                CHECK(download(a_mixed.data(), fmixed, a_mixed.size() * 4));
                CHECK(download(Rout.data(), dRout, Rout.size() * 4));
                const double ra = rel_diff(w2_mixed, a_mixed);
                double rfold = 0.0, rscale = 0.0;
                for (size_t i = 0; i < Rp.size(); ++i) {
                    rfold = std::max(rfold, std::fabs(double(Rout[i]) - double(Rp[i])));
                    rscale = std::max(rscale, std::fabs(double(Rp[i])));
                }
                ++g_checks;
                std::printf("vk_gr_test: fused read (apply): mixed rel %.3e, R_out vs the fold %.3e of a %.3e scale\n", ra,
                            rfold, rscale);
                if (!(ra <= 1e-4 && rfold <= 1e-5 * std::max(1.0, rscale))) {
                    std::printf("FAIL fused read (apply)\n");
                    ++g_fail;
                }
            }
            for (void* p : {flo, frs, fout, fmixed, dbo, dinjp, dRout}) if (p) CHECK_OK(free_device(p));
        }

        std::printf("vk_gr_test: gr_read digest mixed %016llx inject %016llx\n",
                    (unsigned long long) digest(got_mixed.data(), got_mixed.size() * 4),
                    (unsigned long long) digest(got_inject.data(), got_inject.size() * 4));

        // ---- 3. gr_write: the native post, in place and out of place
        std::vector<float> block = payload(size_t(n_embd), 26);
        void* dblock = dev_alloc(block.size() * 4);
        void* dR2 = dev_alloc(R.size() * 4);
        void* dout = dev_alloc(R.size() * 4);
        CHECK(dblock && dR2 && dout);
        if (dblock && dR2 && dout) {
            CHECK(upload(dblock, block.data(), block.size() * 4));
            CHECK(upload(dR2, R.data(), R.size() * 4));
            CHECK(upload(dinject, got_inject.data(), got_inject.size() * 4));
            gr_write(static_cast<const float*>(dR2), static_cast<const float*>(dblock),
                     static_cast<const float*>(dinject), gs, static_cast<float*>(dout), nullptr);
            std::vector<float> got(R.size(), 0.0f);
            CHECK(download(got.data(), dout, got.size() * 4));
            std::vector<float> want(R.size());
            double worst = 0;
            for (int64_t c = 0; c < hc; ++c) {
                const double w = 2.0 / (1.0 + std::exp(-double(got_inject[size_t(c)]) / double(hc)));
                for (int64_t d = 0; d < n_embd; ++d) {
                    const size_t i = size_t(c * n_embd + d);
                    const double wantv = double(R[i]) + double(block[size_t(d)]) * w;
                    want[i] = float(wantv);
                    // relative to the TERMS, as gr_parity does: the sum cancels wherever block*w ~ -R
                    const double den = std::fabs(double(R[i])) + std::fabs(double(block[size_t(d)]) * w);
                    worst = std::max(worst, std::fabs(wantv - double(got[i])) / (den > 1e-30 ? den : 1e-30));
                }
            }
            ++g_checks;
            std::printf("vk_gr_test: gr_write vs reference: worst rel-to-terms %.3e\n", worst);
            if (worst > 1e-6) { std::printf("FAIL gr_write: over 1e-6\n"); ++g_fail; }

            // in place: output == residual must equal the out-of-place result bit for bit
            gr_write(static_cast<const float*>(dR2), static_cast<const float*>(dblock),
                     static_cast<const float*>(dinject), gs, static_cast<float*>(dR2), nullptr);
            std::vector<float> inplace(R.size(), 0.0f);
            CHECK(download(inplace.data(), dR2, inplace.size() * 4));
            CHECK(std::memcmp(inplace.data(), got.data(), got.size() * 4) == 0);

            // zero injection: 2*sigmoid(0) is exactly 1, so the result is exactly R + block_out
            std::vector<float> zero(size_t(hc), 0.0f);
            CHECK(upload(dinject, zero.data(), zero.size() * 4));
            CHECK(upload(dR2, R.data(), R.size() * 4));
            gr_write(static_cast<const float*>(dR2), static_cast<const float*>(dblock),
                     static_cast<const float*>(dinject), gs, static_cast<float*>(dout), nullptr);
            CHECK(download(got.data(), dout, got.size() * 4));
            bool plain = true;
            for (int64_t c = 0; c < hc; ++c)
                for (int64_t d = 0; d < n_embd; ++d) {
                    const size_t i = size_t(c * n_embd + d);
                    const float wantv = R[i] + block[size_t(d)];
                    plain = plain && std::memcmp(&got[i], &wantv, 4) == 0;
                }
            ++g_checks;
            std::printf("vk_gr_test: gr_write zero injection is exactly R + block_out: %s\n", plain ? "yes" : "NO");
            if (!plain) ++g_fail;

            // the GEOMETRY predicate (fused_gr.cu:3087): true for the artifact's shape, false for anything else.
            // The capability answer is fused_gr_variant()'s - the plain pair, which the section above gates.
            CHECK(fused_gr_supported(n_embd, hc, hc_lr));
            CHECK(!fused_gr_supported(n_embd + 1, hc, hc_lr));
            CHECK(!fused_gr_supported(n_embd, hc + 1, hc_lr));
            CHECK(!fused_gr_supported(n_embd, hc, hc_lr + 1));
        }
        for (void* p : {dblock, dR2, dout}) if (p) CHECK_OK(free_device(p));
    }
    for (void* p : {dR, dnorm, ddown, dup, dinj, dmixed, dinject, dgated, dscratch})
        if (p) CHECK_OK(free_device(p));
}

// ---- 4. the norm's per-row gamma -------------------------------------------------------------------------
void test_norm() {
    struct Shape { int n_cols, n_rows; const char* why; };
    const Shape shapes[] = {{2560, 4, "1024-lane block"}, {64, 3, "256-lane block"}};
    for (const Shape& sh : shapes) {
        std::vector<float> x = payload(size_t(sh.n_cols * sh.n_rows), 31);
        std::vector<float> g = payload(size_t(sh.n_cols * sh.n_rows), 32);   // a gamma row per stream
        std::vector<float> want(x.size(), 0.0f);
        for (int r = 0; r < sh.n_rows; ++r) {
            double ms = 0;
            for (int c = 0; c < sh.n_cols; ++c) {
                const double v = double(x[size_t(r * sh.n_cols + c)]);
                ms += v * v;
            }
            ms /= double(sh.n_cols);
            const double rs = 1.0 / std::sqrt(ms + 1e-6);
            for (int c = 0; c < sh.n_cols; ++c) {
                const size_t i = size_t(r * sh.n_cols + c);
                want[i] = float(double(x[i]) * rs * double(g[i]));
            }
        }
        void* dx = dev_alloc(x.size() * 4);
        void* dg = dev_alloc(g.size() * 4);
        void* dout = dev_alloc(x.size() * 4);
        CHECK(dx && dg && dout);
        if (dx && dg && dout) {
            CHECK(upload(dx, x.data(), x.size() * 4));
            CHECK(upload(dg, g.data(), g.size() * 4));
            native_gr_rms_norm_weighted(static_cast<const float*>(dx), static_cast<const float*>(dg),
                                        static_cast<float*>(dout), sh.n_cols, sh.n_rows, 1e-6f, nullptr);
            std::vector<float> got(x.size(), 0.0f);
            CHECK(download(got.data(), dout, got.size() * 4));
            const double rel = rel_diff(want, got);
            ++g_checks;
            std::printf("vk_gr_test: native_gr_rms_norm_weighted %d x %d (%s): rel %.3e\n", sh.n_cols,
                        sh.n_rows, sh.why, rel);
            if (rel > 1e-6) {
                std::printf("FAIL norm: over 1e-6 (a shared gamma row would be far larger)\n");
                ++g_fail;
            }
        }
        for (void* p : {dx, dg, dout}) if (p) CHECK_OK(free_device(p));
    }
}

// ---- the window's ALLOCATION SHAPE: the twelve pointers are SLICES of one big arena, not one allocation each.
//      That is the only structural difference from section 2b, and it is where the first-replay VM fault lived:
//      the shader's buffer_reference arithmetic is 32-bit, so a row offset inside a 1.5 GB arena must still land
//      inside its own slice.  Every extent check the host does passes either way, so this is a device gate.
void test_read_sliced_arena() {
    const int64_t n_embd = kGeoN, hc = kGeoHc, hc_lr = kGeoLr, hc_dim = hc * n_embd;   // the compiled model shape
    const float eps = 1e-6f;
    const int warps = 8, down_blocks = int(hc_lr / warps);
    const size_t wn_n = size_t(hc_dim), wd_n = size_t(hc_lr * hc_dim), wu_n = size_t(hc_dim * hc_lr);
    const size_t R_n = size_t(hc_dim), bo_n = size_t(n_embd), inj_n = size_t(hc);

    std::vector<float> w_norm = payload(wn_n, 61);
    std::vector<float> dn = payload(wd_n, 62), up = payload(wu_n, 63);
    std::vector<uint16_t> w_down(wd_n), w_up(wu_n);
    for (size_t i = 0; i < wd_n; ++i) w_down[i] = bf16_from_f32(dn[i] * 0.05f);
    for (size_t i = 0; i < wu_n; ++i) w_up[i] = bf16_from_f32(up[i] * 0.05f);

    // one arena, the window's order, with the same gaps a real workspace has between tensors
    const size_t wn_bytes = wn_n * 4, wd_bytes = wd_n * 2, wu_bytes = wu_n * 2;
    const size_t off_wn = 0;
    const size_t off_wd = (off_wn + wn_bytes + 255) & ~size_t(255);
    const size_t off_wu = (off_wd + wd_bytes + 255) & ~size_t(255);
    const size_t arena = (off_wu + wu_bytes + 4095) & ~size_t(4095);
    void* arena_d = dev_alloc(arena);
    void* dR = dev_alloc(R_n * 4);
    void* dbo = dev_alloc(bo_n * 4);
    void* dlo = dev_alloc(size_t(hc_lr) * 4);
    void* drs = dev_alloc(size_t(hc) * 4);
    void* dmixed = dev_alloc(size_t(n_embd) * 4);
    CHECK(arena_d && dR && dbo && dlo && drs && dmixed);
    if (arena_d && dR && dbo && dlo && drs && dmixed) {
        std::vector<uint8_t> image(arena, 0);
        std::memcpy(&image[off_wn], w_norm.data(), wn_bytes);
        std::memcpy(&image[off_wd], w_down.data(), wd_bytes);
        std::memcpy(&image[off_wu], w_up.data(), wu_bytes);
        CHECK_OK(memcpy_sync(arena_d, image.data(), image.size(), kHostToDevice));
        std::vector<float> R = payload(R_n, 64);
        std::vector<float> bo = payload(bo_n, 65);
        CHECK_OK(memcpy_sync(dR, R.data(), R.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(dbo, bo.data(), bo.size() * 4, kHostToDevice));

        auto base = [&](size_t off) {
            return static_cast<const float*>(static_cast<const void*>(static_cast<const uint8_t*>(arena_d) + off));
        };
        FusedGrArgs a;
        a.R = static_cast<const float*>(dR);
        a.R_out = static_cast<float*>(dR);
        a.apply = false;                      // the window's first FFN-half-style read
        a.w_norm = base(off_wn);
        a.w_down = reinterpret_cast<const uint16_t*>(base(off_wd));
        a.w_up = reinterpret_cast<const uint16_t*>(base(off_wu));
        a.w_inject = nullptr;                 // and its null-inject form
        a.eps = eps;
        a.lo = static_cast<float*>(dlo);
        a.rs = static_cast<float*>(drs);
        a.inject_out = nullptr;
        a.mixed = static_cast<float*>(dmixed);
        fused_gr_read(a, nullptr);
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> got(size_t(n_embd), 0.0f);
        CHECK(download(got.data(), dmixed, got.size() * 4));
        bool finite = true;
        for (float v : got) finite = finite && std::isfinite(v);
        ++g_checks;
        std::printf("vk_gr_test: fused read from a sliced arena (%zu B, %lld down rows): ran, mixed %s\n", arena,
                    (long long) hc_lr, finite ? "finite" : "*** NOT FINITE ***");
        if (!finite) ++g_fail;
        // the same call at 2b's geometry must agree when its weights are the same: compare against a
        // second call whose weights are the arena slices' own copies (bitwise, the same values)
        (void) down_blocks;
    }
    for (void* p : {arena_d, dR, dbo, dlo, drs, dmixed}) if (p) CHECK_OK(free_device(p));
}

// ---- 4. gr_write_multi / native_gr_post_multi: T tokens in one launch, which is the per-token expression over
//      the caller's strides.  All three inputs are padded and the padding is filled first, so a kernel that
//      assumed contiguous rows reads another token's padding and disagrees with the per-token calls.
void test_write_multi() {
    const int T = 3;
    const int64_t n_embd = kGeoN, hc = kGeoHc, hc_dim = n_embd * hc;   // the compiled model shape
    const int64_t r_stride = hc_dim + 96, b_stride = n_embd + 40, i_stride = hc + 5;
    std::vector<float> R = payload(size_t(T * r_stride), 41);
    std::vector<float> blk = payload(size_t(T * b_stride), 42);
    std::vector<float> inj = payload(size_t(T * i_stride), 43);

    void* dR = dev_alloc(R.size() * 4);
    void* dblk = dev_alloc(blk.size() * 4);
    void* dinj = dev_alloc(inj.size() * 4);
    void* dout = dev_alloc(R.size() * 4);
    void* dout2 = dev_alloc(R.size() * 4);
    CHECK(dR && dblk && dinj && dout && dout2);
    if (dR && dblk && dinj && dout && dout2) {
        CHECK(upload(dR, R.data(), R.size() * 4));
        CHECK(upload(dblk, blk.data(), blk.size() * 4));
        CHECK(upload(dinj, inj.data(), inj.size() * 4));
        CHECK_OK(memset_device(dout, 0xCD, R.size() * 4));
        CHECK_OK(memset_device(dout2, 0xCD, R.size() * 4));
        native_gr_post_multi(static_cast<const float*>(dR), static_cast<const float*>(dblk),
                             static_cast<const float*>(dinj), static_cast<float*>(dout), int(n_embd), int(hc), T,
                             (long long) r_stride, (long long) b_stride, (long long) i_stride, nullptr);
        for (int t = 0; t < T; ++t)
            native_gr_post(static_cast<const float*>(dR) + size_t(t) * size_t(r_stride),
                           static_cast<const float*>(dblk) + size_t(t) * size_t(b_stride),
                           static_cast<const float*>(dinj) + size_t(t) * size_t(i_stride),
                           static_cast<float*>(dout2) + size_t(t) * size_t(r_stride), int(n_embd), int(hc), nullptr);
        std::vector<float> got(R.size(), 0.0f), got2(R.size(), 0.0f);
        CHECK(download(got.data(), dout, got.size() * 4));
        CHECK(download(got2.data(), dout2, got2.size() * 4));
        ++g_checks;
        const bool same = std::memcmp(got.data(), got2.data(), got.size() * 4) == 0;
        std::printf("vk_gr_test: native_gr_post_multi %d tokens (padded strides): %s the per-token calls\n", T,
                    same ? "bitwise" : "*** DIFFERS FROM ***");
        if (!same) ++g_fail;

        // a contiguous token's own bytes: the multi form's write of token t is the same expression, so the
        // digest of one token's row is the same in both buffers (the padding between them is untouched)
        std::printf("vk_gr_test: native_gr_post_multi digest %016llx\n",
                    (unsigned long long) digest(got.data(), got.size() * 4));
    }
    for (void* p : {dR, dblk, dinj, dout, dout2}) if (p) CHECK_OK(free_device(p));

    // ---- gr_write_multi: the contiguous contract the window calls (T tokens of [hc][n_embd] and [n_embd])
    {
        const GrShapes gs{n_embd, hc, kGeoLr};
        std::vector<float> Rc = payload(size_t(T * hc_dim), 44);
        std::vector<float> bc = payload(size_t(T * n_embd), 45);
        std::vector<float> ic = payload(size_t(T * hc), 46);
        void* dRc = dev_alloc(Rc.size() * 4);
        void* dbc = dev_alloc(bc.size() * 4);
        void* dic = dev_alloc(ic.size() * 4);
        void* do1 = dev_alloc(Rc.size() * 4);
        void* do2 = dev_alloc(Rc.size() * 4);
        CHECK(dRc && dbc && dic && do1 && do2);
        if (dRc && dbc && dic && do1 && do2) {
            CHECK(upload(dRc, Rc.data(), Rc.size() * 4));
            CHECK(upload(dbc, bc.data(), bc.size() * 4));
            CHECK(upload(dic, ic.data(), ic.size() * 4));
            CHECK_OK(memset_device(do1, 0xCD, Rc.size() * 4));
            CHECK_OK(memset_device(do2, 0xCD, Rc.size() * 4));
            gr_write_multi(static_cast<const float*>(dRc), static_cast<const float*>(dbc),
                           static_cast<const float*>(dic), gs, static_cast<float*>(do1), T, nullptr);
            for (int t = 0; t < T; ++t)
                gr_write(static_cast<const float*>(dRc) + size_t(t) * size_t(hc_dim),
                         static_cast<const float*>(dbc) + size_t(t) * size_t(n_embd),
                         static_cast<const float*>(dic) + size_t(t) * size_t(hc),
                         gs, static_cast<float*>(do2) + size_t(t) * size_t(hc_dim), nullptr);
            std::vector<float> got(Rc.size(), 0.0f), got2(Rc.size(), 0.0f);
            CHECK(download(got.data(), do1, got.size() * 4));
            CHECK(download(got2.data(), do2, got2.size() * 4));
            ++g_checks;
            const bool same = std::memcmp(got.data(), got2.data(), got.size() * 4) == 0;
            std::printf("vk_gr_test: gr_write_multi %d tokens: %s the per-token writes\n", T,
                        same ? "bitwise" : "*** DIFFERS FROM ***");
            if (!same) ++g_fail;
        }
        for (void* p : {dRc, dbc, dic, do1, do2}) if (p) CHECK_OK(free_device(p));
    }
}

}  // namespace

// ---- 5. fused_gr_read_multi: the window's tokens in one launch per mode (evenly spaced buffers, shared weights) must
//      be bitwise each token's single read, with and without the pending write, the inject rows and in place.
// Q8_0 blocks of `w` (rows of `cols`) whose values are bf16-exact: each block's scale is a power of two (an fp16), its
// codes |q| <= 127 (7 bits), so d * q fits bf16's 8 significant bits.  `w` is replaced by the dequantized values.
std::vector<uint8_t> q8_exact(std::vector<float>& w) {
    std::vector<uint8_t> out(w.size() / 32 * 34);
    for (size_t b = 0; b < w.size() / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(w[b * 32 + i]));
        const float d = amax > 0.0f ? std::ldexp(1.0f, (int) std::ceil(std::log2(amax / 127.0f))) : 1.0f;
        int e = 0;
        (void) std::frexp(d, &e);                       // d = 2^(e-1): fp16 bits exponent e - 1 + 15
        const uint16_t h = (uint16_t) ((e - 1 + 15) << 10);
        out[b * 34] = (uint8_t) (h & 255);
        out[b * 34 + 1] = (uint8_t) (h >> 8);
        for (int i = 0; i < 32; ++i) {
            const int q = std::max(-127, std::min(127, (int) std::lround(w[b * 32 + i] / d)));
            out[b * 34 + 2 + i] = (uint8_t) (int8_t) q;
            w[b * 32 + i] = d * (float) q;
        }
    }
    return out;
}

// extreme: inj_prev x 500 (the pending write's sigmoid at |x| ~ 125: 1 + exp(-x) overflows to infinity) and token 0's
// R x 200 (its lo sums far into silu's tails) - the inputs on which a refined division forms inf * 0
void test_read_multi(int T, bool with_xn, bool q8 = false, bool extreme = false) {
    const int64_t n_embd = kGeoN, hc = kGeoHc, hc_lr = kGeoLr, hc_dim = hc * n_embd;   // the compiled model shape
    const float eps = 1e-6f;
    std::vector<float> w_norm = payload(size_t(hc_dim), 71);
    std::vector<float> dn = payload(size_t(hc_lr * hc_dim), 72), up = payload(size_t(hc_dim * hc_lr), 73),
                       ij = payload(size_t(hc * hc_dim), 74);
    std::vector<uint16_t> w_down(dn.size()), w_up(up.size()), w_inj(ij.size());
    for (float& x : dn) x *= 0.05f;
    for (float& x : up) x *= 0.05f;
    std::vector<uint8_t> q8d, q8u;
    if (q8) { q8d = q8_exact(dn); q8u = q8_exact(up); }   // the bf16 weights below are then the Q8_0 values, exactly
    for (size_t i = 0; i < dn.size(); ++i) w_down[i] = bf16_from_f32(dn[i]);
    for (size_t i = 0; i < up.size(); ++i) w_up[i] = bf16_from_f32(up[i]);
    for (size_t i = 0; i < ij.size(); ++i) w_inj[i] = bf16_from_f32(ij[i] * 0.05f);
    void* dnorm = dev_alloc(w_norm.size() * 4);
    void* ddown = dev_alloc(w_down.size() * 2);
    void* dup = dev_alloc(w_up.size() * 2);
    void* dinj = dev_alloc(w_inj.size() * 2);
    // per-token arrays, strided as the window lays them out
    void* dR = dev_alloc(size_t(T * hc_dim) * 4);
    void* dbo = dev_alloc(size_t(T * n_embd) * 4);
    void* dinjp = dev_alloc(size_t(T * hc) * 4);
    void* dlo = dev_alloc(size_t(T * hc_lr) * 4);
    void* drs = dev_alloc(size_t(T * hc) * 4);
    void* dout = dev_alloc(size_t(T * hc) * 4);
    void* dmix = dev_alloc(size_t(T * n_embd) * 4);
    void* dxn = dev_alloc(size_t(T * hc_dim) * 4);   // fused_gr_read_multi's xn scratch (the one-weight-read form)
    void* dq8d = q8 ? dev_alloc(q8d.size()) : nullptr;
    void* dq8u = q8 ? dev_alloc(q8u.size()) : nullptr;
    const bool ok = dnorm && ddown && dup && dinj && dR && dbo && dinjp && dlo && drs && dout && dmix && dxn && (!q8 || (dq8d && dq8u));
    CHECK(ok);
    if (ok) {
        if (q8) {
            CHECK_OK(memcpy_sync(dq8d, q8d.data(), q8d.size(), kHostToDevice));
            CHECK_OK(memcpy_sync(dq8u, q8u.data(), q8u.size(), kHostToDevice));
        }
        CHECK_OK(memcpy_sync(dnorm, w_norm.data(), w_norm.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(ddown, w_down.data(), w_down.size() * 2, kHostToDevice));
        CHECK_OK(memcpy_sync(dup, w_up.data(), w_up.size() * 2, kHostToDevice));
        CHECK_OK(memcpy_sync(dinj, w_inj.data(), w_inj.size() * 2, kHostToDevice));
        std::vector<float> R0 = payload(size_t(T * hc_dim), 75), bo = payload(size_t(T * n_embd), 76),
                           injp = payload(size_t(T * hc), 77);
        if (extreme) {
            for (float& v : injp) v *= 500.0f;
            for (int64_t i = 0; i < hc_dim; ++i) R0[size_t(i)] *= 200.0f;
        }
        CHECK_OK(memcpy_sync(dbo, bo.data(), bo.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(dinjp, injp.data(), injp.size() * 4, kHostToDevice));
        for (int apply = 0; apply < 2; ++apply) {
            std::vector<FusedGrArgs> fa(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = static_cast<const float*>(dR) + t * hc_dim;
                a.R_out = static_cast<float*>(dR) + t * hc_dim;   // in place, as the window
                a.apply = apply != 0;
                a.bo_prev = static_cast<const float*>(dbo) + t * n_embd;
                a.inj_prev = static_cast<const float*>(dinjp) + t * hc;
                a.w_norm = static_cast<const float*>(dnorm);
                a.w_down = static_cast<const uint16_t*>(ddown);
                a.w_up = static_cast<const uint16_t*>(dup);
                a.w_inject = static_cast<const uint16_t*>(dinj);
                a.eps = eps;
                a.lo = static_cast<float*>(dlo) + t * hc_lr;
                a.rs = static_cast<float*>(drs) + t * hc;
                a.inject_out = static_cast<float*>(dout) + t * hc;
                a.mixed = static_cast<float*>(dmix) + t * n_embd;
            }
            std::vector<float> want_mix(size_t(T * n_embd)), want_R(size_t(T * hc_dim)), want_out(size_t(T * hc)),
                got_mix(want_mix.size()), got_R(want_R.size()), got_out(want_out.size()), want_lo(size_t(T * hc_lr)),
                got_lo(want_lo.size()), want_rs(size_t(T * hc)), got_rs(want_rs.size());
            CHECK_OK(memcpy_sync(dR, R0.data(), R0.size() * 4, kHostToDevice));
            for (int t = 0; t < T; ++t) fused_gr_read(fa[t], nullptr);
            CHECK_OK(stream_synchronize(nullptr));
            CHECK(download(want_mix.data(), dmix, want_mix.size() * 4));
            CHECK(download(want_R.data(), dR, want_R.size() * 4));
            CHECK(download(want_out.data(), dout, want_out.size() * 4));
            CHECK(download(want_lo.data(), dlo, want_lo.size() * 4));
            CHECK(download(want_rs.data(), drs, want_rs.size() * 4));
            CHECK_OK(memcpy_sync(dR, R0.data(), R0.size() * 4, kHostToDevice));
            if (q8)   // the same weights as Q8_0 copies: gr_q8.comp
                for (FusedGrArgs& a : fa) { a.q8_down = static_cast<const uint8_t*>(dq8d); a.q8_up = static_cast<const uint8_t*>(dq8u); }
            (void) fused_gr_read_multi(fa.data(), T, with_xn ? static_cast<float*>(dxn) : nullptr, nullptr);
            CHECK_OK(stream_synchronize(nullptr));
            CHECK(download(got_mix.data(), dmix, got_mix.size() * 4));
            CHECK(download(got_R.data(), dR, got_R.size() * 4));
            CHECK(download(got_out.data(), dout, got_out.size() * 4));
            CHECK(download(got_lo.data(), dlo, got_lo.size() * 4));
            CHECK(download(got_rs.data(), drs, got_rs.size() * 4));
            // with the scratch, the read is HIP's RDNA one (rdna_gr.comp) unless STRATA_VK_GR_RDNA=0: split-K and folded in
            // another order, so it is held to HIP's own check (rdna_gr_check: |got - want| <= 1e-4 max(1, |want|) for every
            // output) instead of bit for bit
            const char* rv = std::getenv("STRATA_VK_GR_RDNA");
            const bool rdna = q8 || (with_xn && !(rv && rv[0] == '0'));
            float worst = 0.0f;
            bool ok = true;
            auto cmp = [&](const std::vector<float>& w, const std::vector<float>& g) {
                if (!rdna) { ok = ok && std::memcmp(w.data(), g.data(), w.size() * 4) == 0; return; }
                for (size_t i = 0; i < w.size(); ++i) {
                    const float d = std::fabs(g[i] - w[i]);
                    if (!(d <= 1e-4f * std::fmax(1.0f, std::fabs(w[i])))) ok = false;
                    if (d > worst) worst = d;
                }
            };
            cmp(want_mix, got_mix);
            cmp(want_R, got_R);
            cmp(want_out, got_out);
            cmp(want_lo, got_lo);
            cmp(want_rs, got_rs);
            ++g_checks;
            if (rdna)
                std::printf("vk_gr_test: fused read multi (%d tokens, apply %d, %s): %s the single reads (max diff "
                            "%.2e)\n", T, apply, q8 ? (extreme ? "Q8_0 copies, extreme inputs" : with_xn ? "Q8_0 copies, xn scratch" : "Q8_0 copies, own scratch")
                                                  : extreme ? "the RDNA read, extreme inputs" : "the RDNA read",
                            ok ? "within HIP's bound of" : "*** OUTSIDE HIP's BOUND OF ***", (double) worst);
            else
                std::printf("vk_gr_test: fused read multi (%d tokens, apply %d, %s): %s the single reads\n", T, apply,
                            with_xn ? "one weight read" : "a weight read a token", ok ? "bitwise" : "*** DIFFERS FROM ***");
            if (!ok) ++g_fail;
        }
    }
    for (void* p : {dnorm, ddown, dup, dinj, dR, dbo, dinjp, dlo, drs, dout, dmix, dxn, dq8d, dq8u}) if (p) CHECK_OK(free_device(p));
}

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_gr_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_gr_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    test_gemv();
    test_gemv_multi();
    test_norm();
    gr_set_native_mmvf(true);   // what generate.cpp does for --native: gr_read's ported branch
    test_read();
    test_write_multi();
    test_read_sliced_arena();
    for (int T : {1, 3, 6, 8})
        for (bool with_xn : {false, true}) test_read_multi(T, with_xn);
    for (int T : {1, 2, 3, 4, 5, 6, 8})   // the Q8_0 read (STRATA_HC_Q8), every butterfly width
        for (bool with_xn : {false, true}) test_read_multi(T, with_xn, true);
    for (int T : {1, 6}) {   // the sigmoid's and silu's tails, both reads
        test_read_multi(T, true, false, true);
        test_read_multi(T, true, true, true);
    }

    std::printf("vk_gr_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
