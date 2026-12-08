// engine/vulkan/tests/vk_dequant_test.cpp - the prompt path's dequantizer test: native GGUF blocks to BF16
// (src/engine/dequant_bf16.cpp over shaders/pf_dequant.comp) and Gemm::native on top of it.
//
//   the six formats   Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS: a synthetic tensor of blocks (random code bytes, the
//                     scale fields forced finite) dequantized with `row0 = 0` and with a `row0` slice, BITWISE
//                     against a float32 transcription of dequant_bf16.cu's group32<>.
//   the policy        supported exactly for the six the pack's dense set has (and false for Q4_0/Q3_K/Q2_0)
//   dequant_f16       the same six with FP16 outputs (round to nearest even, CUDA's put<H16>), bitwise against the
//                     same transcription rounded to FP16, with the row0 slice too.
//   Gemm::native      a Q8_0 weight through `native` equals `dequant_f16` + `f16` bitwise (that is its definition:
//                     the prompt hands a native projection FP16 activations, as gemm.cu's default route reads
//                     them), and the product is within 1e-5 of sum|term| of a float64 reference.
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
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
#include "strata/kernels/dequant_bf16.hpp"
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

uint32_t g_seed = 21;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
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

const int kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

uint8_t b8(const uint8_t* p, size_t off) { return p[off]; }
float h2f(const uint8_t* p, size_t off) { return f32_from_f16(uint16_t(p[off] | (uint16_t(p[off + 1]) << 8))); }

// dequant_bf16.cu's scale_min_k4
void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// group32<TYPE>, in float32 with std::fma where the CUDA contracts
void ref_group(int type, const uint8_t* row, int gi, float* out) {
    if (type == 8) {
        const uint8_t* b = row + size_t(gi) * 34;
        const float d = h2f(b, 0);
        for (int j = 0; j < 32; ++j) out[j] = float(int8_t(b[2 + j])) * d;
    } else if (type == 20) {
        const uint8_t* b = row + size_t(gi) * 18;
        const float d = h2f(b, 0);
        for (int j = 0; j < 16; ++j) {
            out[j] = d * float(kIq4Nl[b[2 + j] & 0xf]);
            out[j + 16] = d * float(kIq4Nl[b[2 + j] >> 4]);
        }
    } else if (type == 12 || type == 13) {
        const size_t bb = type == 12 ? 144 : 176;
        const uint8_t* b = row + size_t(gi / 8) * bb;
        const int jj = gi % 8, j64 = jj / 2, hi = jj % 2;
        const float d = h2f(b, 0), dmin = h2f(b, 2);
        int sc = 0, m = 0;
        scale_min_k4(jj, b + 4, sc, m);
        const float d1 = d * float(sc), m1 = dmin * float(m);
        if (type == 12) {
            const uint8_t* q = b + 16 + 32 * j64;
            for (int l = 0; l < 32; ++l) {
                const int nib = hi ? (q[l] >> 4) : (q[l] & 0xF);
                out[l] = std::fma(d1, float(nib), -m1);
            }
        } else {
            const uint8_t* qh = b + 16;
            const uint8_t* ql = b + 48 + 32 * j64;
            const uint8_t u = uint8_t(1u << (2 * j64 + hi));
            for (int l = 0; l < 32; ++l) {
                const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
                const int q = nib + ((qh[l] & u) ? 16 : 0);
                out[l] = std::fma(d1, float(q), -m1);
            }
        }
    } else if (type == 14) {
        const uint8_t* b = row + size_t(gi / 8) * 210;
        const int jj = gi % 8, n = jj / 4, qu = jj % 4;   // the sub-group, as group32<> means it
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b, 208);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            out[l] = (d * float(sc[is + 2 * qu])) * float(q - 32);
        }
    } else if (type == 23) {
        const uint8_t* b = row + size_t(gi / 8) * 136;
        const int ib = gi % 8;
        const float d = h2f(b, 0);
        const uint16_t scales_h = uint16_t(b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            out[j] = dl * float(kIq4Nl[qs[j] & 0xf]);
            out[j + 16] = dl * float(kIq4Nl[qs[j] >> 4]);
        }
    }
}

struct Fmt {
    int type;
    const char* name;
    int be, bb;   // block elements / bytes
};

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_dequant_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_dequant_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));

    const Fmt fmts[] = {
        {8, "Q8_0", 32, 34},  {12, "Q4_K", 256, 144}, {13, "Q5_K", 256, 176},
        {14, "Q6_K", 256, 210}, {20, "IQ4_NL", 32, 18}, {23, "IQ4_XS", 256, 136},
    };
    const int64_t rows = 3;
    for (const Fmt& f : fmts) {
        const int64_t cols = f.be * 2, row_bytes = 2 * f.bb;
        std::vector<uint8_t> blocks(size_t(rows * row_bytes));
        for (auto& b : blocks) b = uint8_t(rnd());
        // the scale fields are fp16: force them finite (0.001..0.01)
        auto put_d = [&](size_t at) {
            const uint16_t bits = f16_from_f32(0.001f + float(rnd() % 100) * 1e-4f);
            blocks[at] = uint8_t(bits & 0xFF);
            blocks[at + 1] = uint8_t(bits >> 8);
        };
        for (int64_t r = 0; r < rows; ++r) {
            const size_t base = size_t(r * row_bytes);
            if (f.type == 8 || f.type == 20) {
                put_d(base);
            } else if (f.type == 12 || f.type == 13) {
                put_d(base);
                put_d(base + 2);
            } else if (f.type == 14) {
                put_d(base + 208);
            } else {
                put_d(base);   // IQ4_XS: d (scales_h/l are bytes and always finite)
            }
        }
        std::vector<uint16_t> want(size_t(rows * cols), 0), want16(size_t(rows * cols), 0);
        std::vector<float> group(32);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t g = 0; g < cols / 32; ++g) {
                ref_group(f.type, blocks.data() + size_t(r * row_bytes), int(g), group.data());
                for (int k = 0; k < 32; ++k) {
                    want[size_t(r * cols + g * 32 + k)] = bf16_from_f32(group[size_t(k)]);
                    want16[size_t(r * cols + g * 32 + k)] = f16_from_f32(group[size_t(k)]);
                }
            }

        void* dblk = dev_alloc(blocks.size());
        void* dout = dev_alloc(want.size() * 2);
        CHECK(dblk && dout);
        if (dblk && dout) {
            CHECK(upload(dblk, blocks.data(), blocks.size()));
            dequant_bf16(f.type, dblk, 0, rows, cols, static_cast<uint16_t*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got(want.size());
            CHECK(download(got.data(), dout, got.size() * 2));
            const bool ok = std::memcmp(got.data(), want.data(), want.size() * 2) == 0;
            ++g_checks;
            std::printf("vk_dequant_test: %-6s %lld x %lld bitwise: %s\n", f.name, (long long) rows, (long long) cols,
                        ok ? "yes" : "*** DIFFER ***");
            if (!ok) {
                ++g_fail;
                for (size_t i = 0; i < got.size(); ++i)
                    if (got[i] != want[i]) {
                        std::printf("   [%zu] got %04x want %04x\n", i, got[i], want[i]);
                        break;
                    }
            }
            // the row0 slice: rows 1..2 must equal the full run's rows 1..2
            std::vector<uint16_t> slice(size_t(2 * cols), 0);
            dequant_bf16(f.type, dblk, 1, 2, cols, static_cast<uint16_t*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            CHECK(download(slice.data(), dout, slice.size() * 2));
            ++g_checks;
            const bool sliced = std::memcmp(slice.data(), want.data() + size_t(cols), slice.size() * 2) == 0;
            std::printf("vk_dequant_test: %-6s row0 slice (1..2) matches: %s\n", f.name, sliced ? "yes" : "*** NO ***");
            if (!sliced) ++g_fail;
            // FP16 outputs: the whole tensor and the row0 slice
            dequant_f16(f.type, dblk, 0, rows, cols, static_cast<uint16_t*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            CHECK(download(got.data(), dout, got.size() * 2));
            const bool ok16 = std::memcmp(got.data(), want16.data(), want16.size() * 2) == 0;
            ++g_checks;
            std::printf("vk_dequant_test: %-6s FP16 %lld x %lld bitwise: %s\n", f.name, (long long) rows, (long long) cols,
                        ok16 ? "yes" : "*** DIFFER ***");
            if (!ok16) {
                ++g_fail;
                for (size_t i = 0; i < got.size(); ++i)
                    if (got[i] != want16[i]) {
                        std::printf("   [%zu] got %04x want %04x\n", i, got[i], want16[i]);
                        break;
                    }
            }
            dequant_f16(f.type, dblk, 1, 2, cols, static_cast<uint16_t*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            CHECK(download(slice.data(), dout, slice.size() * 2));
            ++g_checks;
            const bool sliced16 = std::memcmp(slice.data(), want16.data() + size_t(cols), slice.size() * 2) == 0;
            std::printf("vk_dequant_test: %-6s FP16 row0 slice (1..2) matches: %s\n", f.name, sliced16 ? "yes" : "*** NO ***");
            if (!sliced16) ++g_fail;
        }
        for (void* p : {dblk, dout}) if (p) CHECK_OK(free_device(p));
    }

    // ---- the policy answers
    for (int t : {8, 12, 13, 14, 20, 23}) CHECK(dequant_bf16_supported(t));
    for (int t : {2, 6, 7, 11, 42, 99}) CHECK(!dequant_bf16_supported(t));
    std::printf("vk_dequant_test: supported for exactly the pack's six dense formats\n");

    // ---- Gemm::native on a Q8_0 weight equals dequant_f16 + f16 (FP16 X), and the product is right
    {
        const int64_t T = 4, N = 8, K = 64;   // two Q8_0 blocks a row
        std::vector<uint8_t> wblocks(size_t(N * 2 * 34));
        for (auto& b : wblocks) b = uint8_t(rnd());
        for (int64_t r = 0; r < N; ++r) {
            const uint16_t bits = f16_from_f32(0.002f + float(rnd() % 50) * 1e-4f);
            wblocks[size_t(r * 68)] = uint8_t(bits & 0xFF);
            wblocks[size_t(r * 68) + 1] = uint8_t(bits >> 8);
        }
        std::vector<float> xf(size_t(T * K));
        for (auto& v : xf) v = float(rnd() % 2000) / 1000.0f - 1.0f;
        std::vector<uint16_t> x(size_t(T * K));
        for (size_t i = 0; i < x.size(); ++i) x[i] = f16_from_f32(xf[i]);
        // the host's dequantized weights, for the reference product
        std::vector<float> wd(size_t(N * K)), group(32);
        for (int64_t r = 0; r < N; ++r)
            for (int64_t g = 0; g < K / 32; ++g) {
                ref_group(8, wblocks.data() + size_t(r * 68), int(g), group.data());
                for (int k = 0; k < 32; ++k) wd[size_t(r * K + g * 32 + k)] = group[size_t(k)];
            }
        std::vector<float> want(size_t(T * N), 0.0f);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0;
                // the GEMM's weights ARE the FP16 image, so the reference rounds them too
                for (int64_t k = 0; k < K; ++k)
                    acc += double(f32_from_f16(x[size_t(t * K + k)])) *
                           double(f32_from_f16(f16_from_f32(wd[size_t(n * K + k)])));
                want[size_t(t * N + n)] = float(acc);
            }

        void* dx = dev_alloc(x.size() * 2);
        void* dw = dev_alloc(wblocks.size());
        void* dy1 = dev_alloc(want.size() * 4);
        void* dy2 = dev_alloc(want.size() * 4);
        void* dscratch = dev_alloc(size_t(K) * 2 * 4);   // room for 4 rows of K halves: two chunks of N = 8
        CHECK(dx && dw && dy1 && dy2 && dscratch);
        if (dx && dw && dy1 && dy2 && dscratch) {
            CHECK(upload(dx, x.data(), x.size() * 2));
            CHECK(upload(dw, wblocks.data(), wblocks.size()));
            Gemm gemm;
            std::string err;
            CHECK(gemm.init_external(stream, static_cast<uint16_t*>(dscratch), K * 4, nullptr, 0, err));
            gemm.native(static_cast<const uint16_t*>(dx), 8, dw, static_cast<float*>(dy1), T, N, K, 0, 0.0f, 0);
            CHECK_OK(stream_synchronize(stream));
            // the same by hand: dequantize the whole weight into a device image, then f16()
            void* dwbf = dev_alloc(size_t(N * K) * 2);
            CHECK(dwbf);
            if (dwbf) {
                dequant_f16(8, dw, 0, N, K, static_cast<uint16_t*>(dwbf), stream);
                gemm.f16(static_cast<const uint16_t*>(dx), static_cast<const uint16_t*>(dwbf),
                         static_cast<float*>(dy2), T, N, K, 0, 0.0f);
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> y1(want.size()), y2(want.size());
                CHECK(download(y1.data(), dy1, y1.size() * 4));
                CHECK(download(y2.data(), dy2, y2.size() * 4));
                ++g_checks;
                const bool same = std::memcmp(y1.data(), y2.data(), y1.size() * 4) == 0;
                std::printf("vk_dequant_test: Gemm::native == dequant_f16 + f16: %s\n", same ? "bitwise" : "*** DIFFER ***");
                if (!same) ++g_fail;
                double worst = 0.0;
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t n = 0; n < N; ++n) {
                        double mag = 0;
                        for (int64_t k = 0; k < K; ++k)
                            mag += std::fabs(double(f32_from_f16(x[size_t(t * K + k)])) *
                                             double(f32_from_f16(f16_from_f32(wd[size_t(n * K + k)]))));
                        const size_t at = size_t(t * N + n);
                        worst = std::max(worst, std::fabs(double(y1[at]) - double(want[at])) / (mag > 1e-30 ? mag : 1e-30));
                    }
                ++g_checks;
                std::printf("vk_dequant_test: Gemm::native product worst %.2e of sum|term|\n", worst);
                if (worst > 1e-5) ++g_fail;
                CHECK_OK(free_device(dwbf));
            }
        }
        for (void* p : {dx, dw, dy1, dy2, dscratch}) if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_dequant_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
