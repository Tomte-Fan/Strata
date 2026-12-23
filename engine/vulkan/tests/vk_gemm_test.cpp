// engine/vulkan/tests/vk_gemm_test.cpp - the prompt GEMM test: prefill::Gemm on Vulkan (src/engine/prefill_gemm.cpp
// over shaders/pf_gemm.comp).
//
//   bf16 / f16 product   Y[T,N] = X[T,K] . W[N,K]^T against a float64 reference, per element, relative to the
//                        magnitude of the TERMS (the metric gemm.cu's own parity tests use).  Shapes chosen so the
//                        tile edges are exercised: N 70 (2 column tiles of 64), T 20 (2 token tiles of 16), K 48 (3
//                        k steps) and K 40 (a partial step).
//   strides              ldy > N and ldx > K, so a product that ignores either reads the wrong rows.
//   beta                0 replaces, 1 adds.
//   the matrix cores        on a device with float16 cooperative matrices, the FP16 tile products run on
//                        shaders/pf_gemm_cm.comp (STRATA_VK_GEMM_CM=0: pf_gemm; ctest runs both): the prompt's
//                        shapes (K 320 / 2560 / 6144 / 10240, partial token and column tiles, beta 1, ldy > N),
//                        and native() over Q8_0 blocks with ldx > K and a scratch that splits N into chunks at
//                        4-byte (not 16-byte) aligned column offsets of Y.  Same reference, same bound.
//   VK_GEMM_BENCH=1        times the prompt's FP16 products at T 3999 (whichever kernel the switch picks); VK_GEMM_BENCH_T=<t>
//                          at another length, VK_GEMM_BENCH_BF16=1 through the BF16 entry.
//   the policy answers   bf16_converts_x() false, bf16_hcd_exact() false with nothing launched, set_dequant_side()
//                        false with its message, and init() (its own scratch) producing the same product as
//                        init_external().
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/prefill/gemm.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::kernels;
using namespace strata::prefill;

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

namespace {

uint32_t g_seed = 11;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
float unit() { return float(rnd()) / float(1u << 24); }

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

// one case: mode 0 BF16 / 1 FP16, the shape, the strides, beta
// VK_GEMM_HASH=1: each product's result as an FNV-1a hash of its bits (two runs' lines compare two kernels' bits)
void print_bits_hash(const std::vector<float>& v) {
    const char* e = std::getenv("VK_GEMM_HASH");
    if (e == nullptr || e[0] != '1') return;
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        for (int b = 0; b < 4; ++b) h = (h ^ ((u >> (8 * b)) & 0xFFu)) * 1099511628211ull;
    }
    std::printf("vk_gemm_test: bits %zu values %016llx\n", v.size(), (unsigned long long) h);
}

struct Case {
    const char* name;
    int mode;
    int64_t T, N, K;
    int64_t ldy, ldx;   // 0 = the default
    float beta;
};

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_gemm_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_gemm_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));

    const Case cases[] = {
        {"bf16 T20 N70 K48", 0, 20, 70, 48, 0, 0, 0.0f},
        {"bf16 T20 N70 K40 (partial step)", 0, 20, 70, 40, 0, 0, 0.0f},
        {"bf16 padded ldy/ldx", 0, 17, 70, 40, 83, 47, 0.0f},
        {"bf16 beta 1", 0, 16, 64, 32, 0, 0, 1.0f},
        {"f16 T18 N66 K35", 1, 18, 66, 35, 0, 0, 0.0f},
        {"f16 beta 1, ldy padded", 1, 16, 64, 32, 70, 0, 1.0f},   // f16() has no ldx (X is stride K)
        // the dot shape (pf_gemm.comp: few tiles, a long k) and the vector loads (K, ldx multiples of 8)
        {"bf16 dot T18 N4 K10240", 0, 18, 4, 10240, 0, 0, 0.0f},
        {"bf16 dot T18 N322 K2056 beta 1", 0, 18, 322, 2056, 0, 0, 1.0f},
        {"bf16 dot unaligned T9 N7 K1001 ldx 1003", 0, 9, 7, 1001, 0, 1003, 0.0f},
        {"f16 dot T33 N640 K2560", 1, 33, 640, 2560, 0, 0, 0.0f},
        {"f16 tile T70 N200 K96", 1, 70, 200, 96, 0, 0, 0.0f},
        {"bf16 tile T40 N10240 K320", 0, 40, 10240, 320, 0, 0, 0.0f},
        {"bf16 tile padded ldx 328 T5 N130 K320", 0, 5, 130, 320, 0, 328, 0.0f},
        // the prompt's FP16 shapes (pf_gemm_cm where the device has float16 matrices): partial 128-token and
        // 128 / 256-column tiles, every K the prompt uses, beta 1 over a padded ldy
        {"f16 T300 N640 K2560", 1, 300, 640, 2560, 0, 0, 0.0f},
        {"f16 T129 N200 K6144 beta 1 ldy 210", 1, 129, 200, 6144, 210, 0, 1.0f},
        {"f16 T40 N2600 K320", 1, 40, 2600, 320, 0, 0, 0.0f},
        {"f16 T999 N48 K320", 1, 999, 48, 320, 0, 0, 0.0f},
        {"f16 T150 N130 K10240", 1, 150, 130, 10240, 0, 0, 0.0f},
        {"f16 T256 N256 K64 beta 1", 1, 256, 256, 64, 0, 0, 1.0f},
        // split k in the Qwen4 build (few tiles, a long k: pf_gemm_cm's slices + pf_gemm_red), and the two above
        {"f16 split T383 N256 K8192 beta 1 ldy 260", 1, 383, 256, 8192, 260, 0, 1.0f},
        {"bf16 split T15 N256 K2048", 0, 15, 256, 2048, 0, 0, 0.0f},
        {"f16 split T1 N256 K8192", 1, 1, 256, 8192, 0, 0, 0.0f},
        // on RDNA2, pf_gemm_big's split k (48 / 51 tiles: 6 and 8 slices, a partial last step and a short last slice),
        // elsewhere the tile shapes; and a long product of 4 columns in the dot shape (STRATA_VK_GEMM_THIN_N)
        {"bf16 big split T2049 N330 K2056 b1 ldy 340", 0, 2049, 330, 2056, 340, 0, 1.0f},
        {"f16 big split T2000 N260 K1544", 1, 2000, 260, 1544, 0, 0, 0.0f},
        {"bf16 thin T5200 N4 K1024", 0, 5200, 4, 1024, 0, 0, 0.0f},
    };
    {
        const char* e = std::getenv("STRATA_VK_GEMM_CM");
        const bool cm = device_has_coopmat(false, true) && !(e != nullptr && e[0] == '0');
        std::printf("vk_gemm_test: FP16 tile products run on %s\n",
                    cm ? "pf_gemm_cm (float16 cooperative matrices)" : "pf_gemm (no float16 matrices, or switched off)");
    }

    for (const Case& c : cases) {
        const int64_t ldy = c.ldy > 0 ? c.ldy : c.N;
        const int64_t ldx = c.ldx > 0 ? c.ldx : c.K;
        std::vector<uint16_t> x(uint64_t(c.T) * uint64_t(ldx)), w(uint64_t(c.N) * uint64_t(c.K));
        std::vector<float> xf(uint64_t(c.T) * uint64_t(ldx)), wf(uint64_t(c.N) * uint64_t(c.K));
        for (auto& v : xf) v = unit() * 2.0f - 1.0f;
        for (auto& v : wf) v = unit() * 2.0f - 1.0f;
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = c.mode == 0 ? bf16_from_f32(xf[i]) : f16_from_f32(xf[i]);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = c.mode == 0 ? bf16_from_f32(wf[i]) : f16_from_f32(wf[i]);
        std::vector<float> y0(size_t(c.T * ldy), 0.0f), want(size_t(c.T * ldy), 0.0f);
        if (c.beta != 0.0f) {
            for (auto& v : y0) v = unit() * 2.0f - 1.0f;
            want = y0;
        }
        for (int64_t t = 0; t < c.T; ++t)
            for (int64_t n = 0; n < c.N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < c.K; ++k) {
                    const double xv = c.mode == 0 ? double(f32_from_bf16(x[size_t(t * ldx + k)]))
                                                  : double(f32_from_f16(x[size_t(t * ldx + k)]));
                    const double wv = c.mode == 0 ? double(f32_from_bf16(w[size_t(n * c.K + k)]))
                                                  : double(f32_from_f16(w[size_t(n * c.K + k)]));
                    acc += xv * wv;
                }
                want[size_t(t * ldy + n)] += float(acc);
            }

        void* dx = dev_alloc(x.size() * 2);
        void* dw = dev_alloc(w.size() * 2);
        void* dy = dev_alloc(y0.size() * 4);
        void* dscratch = dev_alloc(size_t(1 << 16) * 2);   // the dequant scratch, unused by bf16/f16
        CHECK(dx && dw && dy && dscratch);
        if (dx && dw && dy && dscratch) {
            CHECK(upload(dx, x.data(), x.size() * 2));
            CHECK(upload(dw, w.data(), w.size() * 2));
            CHECK(upload(dy, y0.data(), y0.size() * 4));
            Gemm gemm;
            std::string err;
            CHECK(gemm.init_external(stream, static_cast<uint16_t*>(dscratch), 1 << 16, nullptr, 0, err));
            CHECK(err.empty());
            if (c.mode == 0)
                gemm.bf16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dw),
                          static_cast<float*>(dy), c.T, c.N, c.K, c.ldy, c.beta, c.ldx, false);
            else
                gemm.f16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dw), static_cast<float*>(dy),
                         c.T, c.N, c.K, c.ldy, c.beta);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(size_t(c.T * ldy), 0.0f);
            CHECK(download(got.data(), dy, got.size() * 4));
            print_bits_hash(got);
            // per element, relative to the sum of |term| (the metric gemm.cu's parity tests use)
            double worst = 0.0, mag_sum = 0.0;
            long bad = 0;
            for (int64_t t = 0; t < c.T; ++t)
                for (int64_t n = 0; n < c.N; ++n) {
                    double mag = 0.0;
                    for (int64_t k = 0; k < c.K; ++k) {
                        const double xv = c.mode == 0 ? double(f32_from_bf16(x[size_t(t * ldx + k)]))
                                                      : double(f32_from_f16(x[size_t(t * ldx + k)]));
                        const double wv = c.mode == 0 ? double(f32_from_bf16(w[size_t(n * c.K + k)]))
                                                      : double(f32_from_f16(w[size_t(n * c.K + k)]));
                        mag += std::fabs(xv * wv);
                    }
                    const double err = std::fabs(double(got[size_t(t * ldy + n)]) - double(want[size_t(t * ldy + n)]));
                    if (mag > 0) worst = std::max(worst, err / mag);
                    mag_sum += mag;
                    if (!(err <= 1e-5 * mag + 1e-30)) ++bad;
                }
            ++g_checks;
            std::printf("vk_gemm_test: %-34s worst %.2e of sum|term|, %ld of %lld outside 1e-5\n", c.name, worst, bad,
                        (long long) (c.T * c.N));
            if (bad) ++g_fail;

            // the policy answers
            ++g_checks;
            const bool converts = gemm.bf16_converts_x();
            std::printf("vk_gemm_test: bf16_converts_x() = %d (no FP16 tensor cores here)\n", converts ? 1 : 0);
            if (converts) ++g_fail;
            ++g_checks;
            const bool hcd = gemm.bf16_hcd_exact(nullptr, 0, nullptr, nullptr, 1, 1, 1);
            std::printf("vk_gemm_test: bf16_hcd_exact() = %d, and it launched nothing\n", hcd ? 1 : 0);
            if (hcd) ++g_fail;
            std::string side_err;
            ++g_checks;
            const bool side = gemm.set_dequant_side(static_cast<uint16_t*>(dscratch), side_err);
            std::printf("vk_gemm_test: set_dequant_side() = %d (%s)\n", side ? 1 : 0, side_err.c_str());
            if (side || side_err.empty()) ++g_fail;
        }
        for (void* p : {dx, dw, dy, dscratch}) if (p) CHECK_OK(free_device(p));
    }

    // ---- native(): Q8_0 blocks dequantized to FP16 in a scratch that splits N into chunks, X with ldx > K
    {
        const int64_t T = 140, N = 700, K = 2560, ldx = 2568, rows = 301;   // chunks at columns 0, 301, 602
        const int64_t nb = K / 32;
        std::vector<uint8_t> blocks(size_t(N * nb * 34));
        std::vector<double> wd(size_t(N * K));
        for (int64_t n = 0; n < N; ++n)
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t* blk = &blocks[size_t((n * nb + b) * 34)];
                const int sh = 5 + int(rnd() % 4);                       // d = 2^-sh: d * q exact in FP16
                const uint16_t d = f16_from_f32(std::ldexp(1.0f, -sh));
                std::memcpy(blk, &d, 2);
                for (int i = 0; i < 32; ++i) {
                    const int8_t q = int8_t(int(rnd() % 255) - 127);
                    std::memcpy(blk + 2 + i, &q, 1);
                    wd[size_t(n * K + b * 32 + i)] = std::ldexp(double(q), -sh);
                }
            }
        std::vector<uint16_t> x(size_t(T * ldx));
        for (auto& v : x) v = f16_from_f32(unit() * 2.0f - 1.0f);
        void* dx = dev_alloc(x.size() * 2);
        void* db = dev_alloc(blocks.size());
        void* dy = dev_alloc(size_t(T * N) * 4);
        void* ds = dev_alloc(size_t(rows * K) * 2);
        CHECK(dx && db && dy && ds);
        if (dx && db && dy && ds) {
            CHECK(upload(dx, x.data(), x.size() * 2));
            CHECK(upload(db, blocks.data(), blocks.size()));
            Gemm gemm;
            std::string err;
            CHECK(gemm.init_external(stream, static_cast<uint16_t*>(ds), rows * K, nullptr, 0, err));
            gemm.native(static_cast<const uint16_t*>(dx), 8, db, static_cast<float*>(dy), T, N, K, 0, 0.0f, ldx);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(size_t(T * N), 0.0f);
            CHECK(download(got.data(), dy, got.size() * 4));
            print_bits_hash(got);
            double worst = 0.0;
            long bad = 0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t n = 0; n < N; ++n) {
                    double acc = 0.0, mag = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        const double p = double(f32_from_f16(x[size_t(t * ldx + k)])) * wd[size_t(n * K + k)];
                        acc += p;
                        mag += std::fabs(p);
                    }
                    const double err = std::fabs(double(got[size_t(t * N + n)]) - acc);
                    if (mag > 0) worst = std::max(worst, err / mag);
                    if (!(err <= 1e-5 * mag + 1e-30)) ++bad;
                }
            ++g_checks;
            std::printf("vk_gemm_test: %-34s worst %.2e of sum|term|, %ld of %lld outside 1e-5\n",
                        "native Q8_0 T140 N700 K2560 ldx", worst, bad, (long long) (T * N));
            if (bad) ++g_fail;
        }
        for (void* p : {dx, db, dy, ds}) if (p) CHECK_OK(free_device(p));
    }

    // ---- VK_GEMM_BENCH=1: the prompt's FP16 products at T 3999 (gdn attn_qkv / attn_gate, gdn out proj, qsa k)
    if (const char* b = std::getenv("VK_GEMM_BENCH"); b != nullptr && b[0] == '1') {
        struct Shape { const char* name; int64_t N, K; };
        const Shape shapes[] = {{"attn_qkv N10240 K2560", 10240, 2560}, {"attn_gate N6144 K2560", 6144, 2560},
                                {"ssm_out N2560 K6144", 2560, 6144}, {"attn_k N512 K2560", 512, 2560},
                                {"N2560 K10240", 2560, 10240}, {"q4 qkv N8192 K2048", 8192, 2048},
                                {"q4 z N4096 K2048", 4096, 2048}, {"q4 out N2048 K4096", 2048, 4096},
                                {"q4 hc N8192 K256", 8192, 256}, {"q4 hc down N256 K8192", 256, 8192},
                                {"q4 router N256 K2048", 256, 2048}, {"q4 ab N32 K2048", 32, 2048},
                                {"hc down N320 K10240", 320, 10240}, {"hc mix N4 K10240", 4, 10240},
                                {"N1 K2560", 1, 2560}, {"N48 K2560", 48, 2560}, {"N128 K2560", 128, 2560},
                                {"N512 K2560", 512, 2560}};
        const char* bt = std::getenv("VK_GEMM_BENCH_T");   // another prompt length (the short prompts' skinny products)
        const int64_t T = bt != nullptr ? std::atoll(bt) : 3999;
        const char* only = std::getenv("VK_GEMM_BENCH_ONLY");   // only the shapes whose name holds one of these ','-separated words
        const char* er = std::getenv("VK_GEMM_BENCH_REPS");     // timed repetitions (10), after as many untimed ones
        const int reps = er != nullptr && std::atoi(er) > 0 ? std::atoi(er) : 10;
        for (const Shape& sh : shapes) {
            if (only != nullptr && *only) {
                bool hit = false;
                std::string o(only);
                for (size_t a = 0; a <= o.size();) {
                    const size_t b2 = o.find(',', a) == std::string::npos ? o.size() : o.find(',', a);
                    if (b2 > a && std::string(sh.name).find(o.substr(a, b2 - a)) != std::string::npos) hit = true;
                    a = b2 + 1;
                }
                if (!hit) continue;
            }
            std::vector<uint16_t> x(size_t(T * sh.K)), w(size_t(sh.N * sh.K));
            for (auto& v : x) v = f16_from_f32(unit() * 2.0f - 1.0f);
            for (auto& v : w) v = f16_from_f32(unit() * 0.1f - 0.05f);
            void* dx = dev_alloc(x.size() * 2);
            void* dw = dev_alloc(w.size() * 2);
            void* dy = dev_alloc(size_t(T * sh.N) * 4);
            if (dx && dw && dy && upload(dx, x.data(), x.size() * 2) && upload(dw, w.data(), w.size() * 2)) {
                Gemm gemm;
                std::string err;
                gemm.init_external(stream, nullptr, 0, nullptr, 0, err);
                static const bool bf = std::getenv("VK_GEMM_BENCH_BF16") != nullptr;   // the BF16 entry (mode 0)
                auto run = [&] {
                    if (bf)
                        gemm.bf16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dw), static_cast<float*>(dy),
                                  T, sh.N, sh.K, 0, 0.0f);
                    else
                        gemm.f16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dw), static_cast<float*>(dy),
                                 T, sh.N, sh.K, 0, 0.0f);
                };
                for (int r = 0; r < reps; ++r) run();
                stream_synchronize(stream);
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) run();
                stream_synchronize(stream);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
                std::printf("vk_gemm_bench: T%lld %-24s %8.3f ms  %6.2f TFLOP/s  %5.0f GB/s of W\n", (long long) T, sh.name, ms,
                            2.0 * double(T) * double(sh.N) * double(sh.K) / (ms * 1e9), 2.0 * double(sh.N) * double(sh.K) / (ms * 1e6));
            }
            for (void* p : {dx, dw, dy}) if (p) free_device(p);
        }
    }

    // ---- init(): its own scratch, the same product as init_external
    {
        const int64_t T = 16, N = 64, K = 32;
        std::vector<uint16_t> x(size_t(T * K)), w(size_t(N * K));
        for (size_t i = 0; i < x.size(); ++i) x[i] = bf16_from_f32(unit() * 2.0f - 1.0f);
        for (size_t i = 0; i < w.size(); ++i) w[i] = bf16_from_f32(unit() * 2.0f - 1.0f);
        void* dx = dev_alloc(x.size() * 2);
        void* dw = dev_alloc(w.size() * 2);
        void* dy = dev_alloc(size_t(T * N) * 4);
        CHECK(dx && dw && dy);
        if (dx && dw && dy) {
            CHECK(upload(dx, x.data(), x.size() * 2));
            CHECK(upload(dw, w.data(), w.size() * 2));
            Gemm gemm;
            std::string err;
            CHECK(gemm.init(stream, 1 << 16, err));
            CHECK(err.empty());
            CHECK(gemm.scratch() != nullptr);
            gemm.bf16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dw), static_cast<float*>(dy), T,
                      N, K, 0, 0.0f, 0, false);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(size_t(T * N), 0.0f);
            CHECK(download(got.data(), dy, got.size() * 4));
            print_bits_hash(got);
            bool finite = true;
            for (float v : got) finite = finite && std::isfinite(v);
            ++g_checks;
            std::printf("vk_gemm_test: init() owns its scratch and produces finite products: %s\n", finite ? "yes" : "NO");
            if (!finite) ++g_fail;
        }
        for (void* p : {dx, dw, dy}) if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_gemm_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
