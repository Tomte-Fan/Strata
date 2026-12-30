// engine/vulkan/tests/vk_prefill_test.cpp - the prompt chunk test: the prompt chunk's small kernels
// (src/engine/prefill_convert.cpp over shaders/pf_convert.comp), each against its own host transcription.
//
//   to_f16 / sums_to_f16   the TWO FP16 rules, and they must be told apart: `hf` (an overflow becomes inf) for the
//                          images, `hf_sat` (finite values clamp to 65504, a NaN stays a NaN) for the SwiGLU
//                          products and FP16 GEMM inputs.  70000 and NaN are in the fixture for exactly that,
//                          and an odd element count exercises the word writer's tail.
//   round_f16              the value rounded to fp16 and left as f32
//   to_bf16 (+ ylo)        the BF16 image and the low half of the 16-bit split, both bitwise
//   copy_i32 / copy_f32_wide  flat copies, including a tail that is not a multiple of four
//   gather_rows16          a row permutation of whole bf16 rows
//   split_q                the first half of each 512-wide Q pair
//   f16_to_f32_wide        widening
//   fewrows_record         the record's bytes: the blob pointer as a value, the counts, the row ids
//   blob_dequant_f16       the Strata Q2 blob to fp16 rows: (code - 1) * d, bitwise
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/prefill/kernels.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::prefill;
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

namespace {

uint32_t g_seed = 7;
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

// hf_sat: what sums_to_f16 writes
uint16_t hf_sat(float v) {
    if (std::isnan(v)) return f16_from_f32(v);
    return f16_from_f32(std::min(65504.0f, std::max(-65504.0f, v)));
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_prefill_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_prefill_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));

    // ---- 1. the two FP16 rules, round_f16, to_bf16 (+ ylo)
    {
        const int64_t n = 5;   // odd on purpose: the word writer's last half must be preserved
        std::vector<float> x = {0.5f, -1.25f, 70000.0f, -70000.0f, std::numeric_limits<float>::quiet_NaN(), 3.0f,
                                0.0f, 0.0f};
        std::vector<uint16_t> want_hf(static_cast<size_t>(n), 0), want_sat(static_cast<size_t>(n), 0),
                                    want_bf(static_cast<size_t>(n), 0), want_lo(static_cast<size_t>(n), 0);
        std::vector<float> want_round(n, 0.0f);
        for (int64_t i = 0; i < n; ++i) {
            want_hf[size_t(i)] = f16_from_f32(x[size_t(i)]);
            want_sat[size_t(i)] = hf_sat(x[size_t(i)]);
            want_round[size_t(i)] = f32_from_f16(f16_from_f32(x[size_t(i)]));
            want_bf[size_t(i)] = bf16_from_f32(x[size_t(i)]);
            want_lo[size_t(i)] = bf16_from_f32(x[size_t(i)] - f32_from_bf16(want_bf[size_t(i)]));
        }
        void* dx = dev_alloc(size_t(n) * 4);
        void* dhf = dev_alloc(size_t(n) * 2);
        void* dsat = dev_alloc(size_t(n) * 2);
        void* dround = dev_alloc(size_t(n) * 4);
        void* dbf = dev_alloc(size_t(n) * 2);
        void* dlo = dev_alloc(size_t(n) * 2);
        CHECK(dx && dhf && dsat && dround && dbf && dlo);
        if (dx && dhf && dsat && dround && dbf && dlo) {
            CHECK(upload(dx, x.data(), size_t(n) * 4));
            // the tail half of the word writer: seed the buffers so a broken RMW shows
            std::vector<uint16_t> seed(static_cast<size_t>(n), 0xBEEF);
            CHECK(upload(dhf, seed.data(), size_t(n) * 2));
            CHECK(upload(dlo, seed.data(), size_t(n) * 2));
            to_f16(static_cast<const float*>(dx), static_cast<uint16_t*>(dhf), n, stream);
            sums_to_f16(static_cast<const float*>(dx), static_cast<uint16_t*>(dsat), n, stream);
            round_f16(static_cast<const float*>(dx), static_cast<float*>(dround), n, stream);
            to_bf16(static_cast<const float*>(dx), static_cast<uint16_t*>(dbf), n, stream,
                    static_cast<uint16_t*>(dlo));
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got_hf(static_cast<size_t>(n)), got_sat(static_cast<size_t>(n)),
                got_bf(static_cast<size_t>(n)), got_lo(static_cast<size_t>(n));
            std::vector<float> got_round(static_cast<size_t>(n));
            CHECK(download(got_hf.data(), dhf, size_t(n) * 2));
            CHECK(download(got_sat.data(), dsat, size_t(n) * 2));
            CHECK(download(got_round.data(), dround, size_t(n) * 4));
            CHECK(download(got_bf.data(), dbf, size_t(n) * 2));
            CHECK(download(got_lo.data(), dlo, size_t(n) * 2));
            ++g_checks;
            const bool hf = std::memcmp(got_hf.data(), want_hf.data(), size_t(n) * 2) == 0;
            const bool sat = std::memcmp(got_sat.data(), want_sat.data(), size_t(n) * 2) == 0;
            const bool round = std::memcmp(got_round.data(), want_round.data(), size_t(n) * 4) == 0;
            const bool bf = std::memcmp(got_bf.data(), want_bf.data(), size_t(n) * 2) == 0;
            const bool lo = std::memcmp(got_lo.data(), want_lo.data(), size_t(n) * 2) == 0;
            for (int64_t i = 0; i < n; ++i)
                if (got_hf[size_t(i)] != want_hf[size_t(i)] || std::memcmp(&got_round[size_t(i)], &want_round[size_t(i)], 4) != 0)
                    std::printf("   [%lld] x %.9g: f16 got %04x want %04x | round got %.9g want %.9g\n", (long long) i,
                                double(x[size_t(i)]), got_hf[size_t(i)], want_hf[size_t(i)], double(got_round[size_t(i)]),
                                double(want_round[size_t(i)]));
            std::printf("vk_prefill_test: to_f16 %s, sums_to_f16 %s, round_f16 %s, to_bf16 %s, ylo %s\n",
                        hf ? "bitwise" : "DIFFER", sat ? "bitwise" : "DIFFER", round ? "bitwise" : "DIFFER",
                        bf ? "bitwise" : "DIFFER", lo ? "bitwise" : "DIFFER");
            if (!hf || !sat || !round || !bf || !lo) ++g_fail;
            // the two rules must be observably different: 70000 is 0x7C00 (+inf) for one and 0x7BFF for the other
            ++g_checks;
            const bool differ = want_hf[2] == 0x7C00 && want_sat[2] == 0x7BFF;
            std::printf("vk_prefill_test: the two FP16 rules differ at 70000 (%04x vs %04x): %s\n", want_hf[2],
                        want_sat[2], differ ? "yes" : "*** NO ***");
            if (!differ) ++g_fail;
        }
        for (void* p : {dx, dhf, dsat, dround, dbf, dlo}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 2. copies with a tail that is not a multiple of four
    {
        const int64_t n = 10;
        std::vector<int32_t> i32(static_cast<size_t>(n));
        std::vector<float> f32(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            i32[size_t(i)] = int32_t(rnd()) - 1000;
            f32[size_t(i)] = unit() * 3.0f - 1.5f;
        }
        void* di = dev_alloc(size_t(n) * 4);
        void* di2 = dev_alloc(size_t(n) * 4);
        void* df = dev_alloc(size_t(n) * 4);
        void* df2 = dev_alloc(size_t(n) * 4);
        CHECK(di && di2 && df && df2);
        if (di && di2 && df && df2) {
            CHECK(upload(di, i32.data(), size_t(n) * 4));
            CHECK(upload(df, f32.data(), size_t(n) * 4));
            copy_i32(static_cast<int32_t*>(di2), static_cast<const int32_t*>(di), n, stream);
            copy_f32_wide(static_cast<float*>(df2), static_cast<const float*>(df), n, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<int32_t> gi(static_cast<size_t>(n));
            std::vector<float> gf(static_cast<size_t>(n));
            CHECK(download(gi.data(), di2, size_t(n) * 4));
            CHECK(download(gf.data(), df2, size_t(n) * 4));
            CHECK(std::memcmp(gi.data(), i32.data(), size_t(n) * 4) == 0);
            CHECK(std::memcmp(gf.data(), f32.data(), size_t(n) * 4) == 0);
            std::printf("vk_prefill_test: copy_i32 / copy_f32_wide bitwise (n = %lld, tail 2)\n", (long long) n);
        }
        for (void* p : {di, di2, df, df2}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 3. gather_rows16, split_q, f16_to_f32_wide
    {
        const int64_t rows = 3, width = 2560;   // bf16 a row
        std::vector<uint16_t> src(static_cast<size_t>(rows * width));
        for (auto& v : src) v = uint16_t(rnd());
        std::vector<int32_t> idx = {0, 2, 1};
        void* dsrc = dev_alloc(src.size() * 2);
        void* didx = dev_alloc(3 * 4);
        void* ddst = dev_alloc(src.size() * 2);
        CHECK(dsrc && didx && ddst);
        if (dsrc && didx && ddst) {
            CHECK(upload(dsrc, src.data(), src.size() * 2));
            CHECK(upload(didx, idx.data(), 12));
            gather_rows16(static_cast<const uint16_t*>(dsrc), static_cast<const int32_t*>(didx),
                          static_cast<uint16_t*>(ddst), rows, width, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got(src.size());
            CHECK(download(got.data(), ddst, got.size() * 2));
            CHECK(std::memcmp(got.data(), src.data() + 0 * width, size_t(width) * 2) == 0);
            CHECK(std::memcmp(got.data() + 1 * width, src.data() + 2 * width, size_t(width) * 2) == 0);
            CHECK(std::memcmp(got.data() + 2 * width, src.data() + 1 * width, size_t(width) * 2) == 0);
            std::printf("vk_prefill_test: gather_rows16: 3 rows permuted 0,2,1\n");
        }
        for (void* p : {dsrc, didx, ddst}) if (p) CHECK_OK(free_device(p));

        const int64_t T = 2;
        const int NH = (int) strata::core::kCompiledGeometry.n_head;   // the compiled query heads: 24, q4_lite 16
        std::vector<float> full(static_cast<size_t>(T * NH * 512));
        for (auto& v : full) v = unit() * 4.0f;
        std::vector<float> want(static_cast<size_t>(T * NH * 256), 0.0f);
        for (int64_t t = 0; t < T; ++t)
            for (int h = 0; h < NH; ++h)
                for (int d = 0; d < 256; ++d)
                    want[size_t((t * NH + h) * 256 + d)] = full[size_t((t * NH + h) * 512 + d)];
        void* dfull = dev_alloc(full.size() * 4);
        void* dq = dev_alloc(want.size() * 4);
        CHECK(dfull && dq);
        if (dfull && dq) {
            CHECK(upload(dfull, full.data(), full.size() * 4));
            split_q(static_cast<const float*>(dfull), static_cast<float*>(dq), T, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(want.size());
            CHECK(download(got.data(), dq, got.size() * 4));
            CHECK(std::memcmp(got.data(), want.data(), want.size() * 4) == 0);
            std::printf("vk_prefill_test: split_q bitwise\n");
        }
        for (void* p : {dfull, dq}) if (p) CHECK_OK(free_device(p));

        const int64_t n16 = 2560;
        std::vector<uint16_t> h(static_cast<size_t>(n16));
        for (auto& v : h) v = f16_from_f32(unit() * 1e4f - 5e3f);
        std::vector<float> wantf(static_cast<size_t>(n16));
        for (int64_t i = 0; i < n16; ++i) wantf[size_t(i)] = f32_from_f16(h[size_t(i)]);
        void* dh = dev_alloc(size_t(n16) * 2);
        void* df = dev_alloc(size_t(n16) * 4);
        CHECK(dh && df);
        if (dh && df) {
            CHECK(upload(dh, h.data(), size_t(n16) * 2));
            f16_to_f32_wide(static_cast<float*>(df), static_cast<const uint16_t*>(dh), n16, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(static_cast<size_t>(n16));
            CHECK(download(got.data(), df, size_t(n16) * 4));
            CHECK(std::memcmp(got.data(), wantf.data(), size_t(n16) * 4) == 0);
            std::printf("vk_prefill_test: f16_to_f32_wide bitwise\n");
        }
        for (void* p : {dh, df}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 4. fewrows_record: the record's own bytes
    {
        const int ne = 5, o0 = 100;
        void* drec = dev_alloc(8 + 4 * 4 + 32 * 4);
        CHECK(drec);
        if (drec) {
            fewrows_record(drec, reinterpret_cast<const void*>(uintptr_t(0x00007f1234567890ull)), ne, o0, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint8_t> got(8 + 4 * 4 + 32 * 4, 0xAA);
            CHECK(download(got.data(), drec, got.size()));
            uint64_t blob = 0;
            std::memcpy(&blob, got.data(), 8);
            int32_t r[3];
            std::memcpy(r, got.data() + 8, 12);
            bool ids = true;
            for (int i = 0; i < ne; ++i) {
                int32_t v = 0;
                std::memcpy(&v, got.data() + 8 + 16 + i * 4, 4);
                ids = ids && v == o0 + i;
            }
            ++g_checks;
            const bool ok = blob == 0x00007f1234567890ull && r[0] == 0 && r[1] == ne && r[2] == 1 && ids;
            std::printf("vk_prefill_test: fewrows_record: blob 0x%llx, counts %d/%d/%d, ids %s\n",
                        (unsigned long long) blob, r[0], r[1], r[2], ids ? "match" : "*** DIFFER ***");
            if (!ok) ++g_fail;
        }
        if (drec) CHECK_OK(free_device(drec));
    }

    // ---- 5. blob_dequant_f16 at the real geometry
    {
        const int N = (int) strata::core::kCompiledGeometry.n_embd, FFC = (int) strata::core::kCompiledGeometry.n_ff;
        const size_t BLOB = (size_t) 2 * FFC * (N / 4) + (size_t) N * (FFC / 4) +
                            (size_t) 2 * FFC * (N / 64) * 2 + (size_t) N * (FFC / 64) * 2;
        std::vector<uint8_t> raw(BLOB);
        for (size_t i = 0; i < (size_t) 2 * FFC * (N / 4) + (size_t) N * (FFC / 4); ++i) raw[i] = uint8_t(rnd());
        const size_t O_GU_SC = (size_t) 2 * FFC * (N / 4) + (size_t) N * (FFC / 4);
        const size_t O_D_SC = O_GU_SC + (size_t) 2 * FFC * (N / 64) * 2;
        auto put_scale = [&](size_t at) {
            const uint16_t bits = f16_from_f32(0.001f * float(1 + rnd() % 9));
            raw[at] = uint8_t(bits & 0xFF);
            raw[at + 1] = uint8_t(bits >> 8);
        };
        for (size_t r = 0; r < (size_t) 2 * FFC; ++r)
            for (size_t b = 0; b < (size_t) (N / 64); ++b) put_scale(O_GU_SC + (r * (N / 64) + b) * 2);
        for (size_t r = 0; r < (size_t) N; ++r)
            for (size_t b = 0; b < (size_t) (FFC / 64); ++b) put_scale(O_D_SC + (r * (FFC / 64) + b) * 2);

        std::vector<uint16_t> want_gu((size_t) 2 * FFC * N, 0), want_d((size_t) N * FFC, 0);
        for (size_t row = 0; row < (size_t) 2 * FFC; ++row)
            for (size_t byte = 0; byte < (size_t) (N / 4); ++byte) {
                const uint8_t c = raw[row * (N / 4) + byte];
                const size_t sp = O_GU_SC + (row * (N / 64) + (byte * 4) / 64) * 2;
                const float d = f32_from_f16(uint16_t(raw[sp] | (uint16_t(raw[sp + 1]) << 8)));
                for (int k = 0; k < 4; ++k)
                    want_gu[row * N + byte * 4 + size_t(k)] =
                        f16_from_f32(float(int((c >> (2 * k)) & 3) - 1) * d);
            }
        for (size_t row = 0; row < (size_t) N; ++row)
            for (size_t byte = 0; byte < (size_t) (FFC / 4); ++byte) {
                const uint8_t c = raw[(size_t) 2 * FFC * (N / 4) + row * (FFC / 4) + byte];
                const size_t sp = O_D_SC + (row * (FFC / 64) + (byte * 4) / 64) * 2;
                const float d = f32_from_f16(uint16_t(raw[sp] | (uint16_t(raw[sp + 1]) << 8)));
                for (int k = 0; k < 4; ++k)
                    want_d[row * FFC + byte * 4 + size_t(k)] =
                        f16_from_f32(float(int((c >> (2 * k)) & 3) - 1) * d);
            }

        void* dblob = dev_alloc(raw.size());
        void* dgu = dev_alloc(want_gu.size() * 2);
        void* dd = dev_alloc(want_d.size() * 2);
        CHECK(dblob && dgu && dd);
        if (dblob && dgu && dd) {
            CHECK(upload(dblob, raw.data(), raw.size()));
            blob_dequant_f16(static_cast<const uint8_t*>(dblob), static_cast<uint16_t*>(dgu),
                             static_cast<uint16_t*>(dd), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got_gu(want_gu.size()), got_d(want_d.size());
            CHECK(download(got_gu.data(), dgu, got_gu.size() * 2));
            CHECK(download(got_d.data(), dd, got_d.size() * 2));
            ++g_checks;
            const bool gu = std::memcmp(got_gu.data(), want_gu.data(), want_gu.size() * 2) == 0;
            const bool dn = std::memcmp(got_d.data(), want_d.data(), want_d.size() * 2) == 0;
            std::printf("vk_prefill_test: blob_dequant_f16: gate/up %s, down %s (%zu + %zu values)\n",
                        gu ? "bitwise" : "DIFFER", dn ? "bitwise" : "DIFFER", want_gu.size(), want_d.size());
            if (!gu || !dn) ++g_fail;
        }
        for (void* p : {dblob, dgu, dd}) if (p) CHECK_OK(free_device(p));
    }


    // ---- the rest of the QSA layer (batch 6): rms_rows, rope, rms_rope_rows, gate_attn
    //
    // The reductions are the device's own tree, so the references are float64 transcriptions of the EXPRESSION
    // and the gate is a tolerance: the sum's order differs by a few ulps (the norm's scale inherits it), and the
    // angles come from float `pow`/`cos`/`sin` on the device against libm's double here.
    {
        // rms_rows: three shapes, one of them with a padded row stride
        const int64_t rows = 7;
        for (const int64_t cols : {int64_t(768), int64_t(320), int64_t(128)}) {
            const int64_t ld = cols + 32;
            const float eps = 1e-6f;
            std::vector<float> x(static_cast<size_t>(rows * ld)), w(static_cast<size_t>(cols));
            for (auto& v : x) v = unit() * 2.0f - 1.0f;
            for (auto& v : w) v = unit() * 2.0f - 1.0f;
            std::vector<float> want(x);
            for (int64_t r = 0; r < rows; ++r) {
                double ss = 0.0;
                for (int64_t c = 0; c < cols; ++c) ss += double(x[size_t(r * ld + c)]) * double(x[size_t(r * ld + c)]);
                const double sc = 1.0 / std::sqrt(ss / double(cols) + double(eps));
                for (int64_t c = 0; c < cols; ++c)
                    want[size_t(r * ld + c)] = float(sc * double(x[size_t(r * ld + c)]) * double(w[size_t(c)]));
            }
            void* dx = dev_alloc(x.size() * 4);
            void* dw = dev_alloc(w.size() * 4);
            CHECK(dx && dw);
            if (dx && dw) {
                CHECK(upload(dx, x.data(), x.size() * 4));
                CHECK(upload(dw, w.data(), w.size() * 4));
                rms_rows(static_cast<float*>(dx), static_cast<const float*>(dw), rows, cols, ld, eps, stream);
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> got(x.size());
                CHECK(download(got.data(), dx, got.size() * 4));
                double worst = 0.0;
                size_t bad = 0;
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c) {
                        const size_t at = size_t(r * ld + c);
                        const double e = std::fabs(double(got[at]) - double(want[at])) / (std::fabs(double(want[at])) + 1e-7);
                        worst = std::max(worst, e);
                        if (e > 1e-6) ++bad;
                    }
                // the padding must be untouched
                bool pad = true;
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = cols; c < ld; ++c) pad = pad && got[size_t(r * ld + c)] == x[size_t(r * ld + c)];
                ++g_checks;
                std::printf("vk_prefill_test: rms_rows (cols %lld, ld %lld): worst rel %.2e, %zu over 1e-6, padding %s\n",
                            (long long) cols, (long long) ld, worst, bad, pad ? "untouched" : "*** WRITTEN ***");
                if (worst > 1e-6 || !pad) ++g_fail;
            }
            for (void* p : {dx, dw}) if (p) CHECK_OK(free_device(p));
        }

        // the angle the host reference uses: `theta_extrap = pos * pow(theta_scale, pair)` then the scaling
        auto angle = [](const RopeScaling& sc, double pos, int pair, double& c, double& s) {
            const RopeKernelArgs k = sc.kernel_args(64);
            const double theta_scale = std::pow(double((float) sc.freq_base), -2.0 / 64.0);
            const double theta_extrap = pos * std::pow(theta_scale, double(pair));
            double theta = double(k.freq_scale) * theta_extrap;
            double mscale = double(k.attn_factor);
            if (k.ext_factor != 0.0f) {
                const double lo = double(k.corr_low), hi = double(k.corr_high);
                const double y = (double(pair) - lo) / (hi - lo > 0.001 ? hi - lo : 0.001);
                const double ramp = 1.0 - std::min(1.0, std::max(0.0, y));
                theta = theta * (1.0 - ramp * double(k.ext_factor)) + theta_extrap * ramp * double(k.ext_factor);
                mscale *= 1.0 + 0.1 * std::log(1.0 / double(k.freq_scale));
            }
            c = std::cos(theta) * mscale;
            s = std::sin(theta) * mscale;
        };

        // rope: the analytic rotation, with no scaling and with a YaRN-ish one; 24 heads, a padded row stride
        for (int c = 0; c < 2; ++c) {
            // ld is the TOKEN's row stride (the CUDA's `x + t*ld + h*dim`), so it holds every head plus padding
            const int64_t T = 3, heads = 24, dim = 256, ld = heads * dim + 64, pos0 = 5;
            RopeScaling sc;
            if (c == 1) {
                sc.type = RopeScalingType::YaRN;   // factor 4: the angles squeeze, the ramp blends, mscale corrects
                sc.factor = 4.0;
                sc.ext_factor = 1.0;
            }
            std::vector<float> x(static_cast<size_t>(T * ld)), want, den(static_cast<size_t>(T * ld), 0.0f);
            for (auto& v : x) v = unit() * 2.0f - 1.0f;
            want = x;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < heads; ++h)
                    for (int pair = 0; pair < 32; ++pair) {
                        double cc, ss;
                        angle(sc, double(pos0 + t), pair, cc, ss);
                        const size_t at = size_t(t * ld + h * dim);
                        const double a = want[at + size_t(pair)], b = want[at + size_t(pair) + 32];
                        want[at + size_t(pair)] = float(a * cc - b * ss);
                        want[at + size_t(pair) + 32] = float(a * ss + b * cc);
                        // a rotation can cancel, so the denominator is the pair's own magnitude
                        const float d = float(std::fabs(a) + std::fabs(b)) + 1e-6f;
                        den[at + size_t(pair)] = d;
                        den[at + size_t(pair) + 32] = d;
                    }
            void* dx = dev_alloc(x.size() * 4);
            CHECK(dx);
            if (dx) {
                CHECK(upload(dx, x.data(), x.size() * 4));
                rope(static_cast<float*>(dx), T, heads, dim, ld, pos0, sc, stream);
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> got(x.size());
                CHECK(download(got.data(), dx, got.size() * 4));
                double worst = 0.0;
                for (size_t i = 0; i < got.size(); ++i)
                    worst = std::max(worst, std::fabs(double(got[i]) - double(want[i])) /
                                                (den[i] > 0.0f ? double(den[i]) : std::fabs(double(want[i])) + 1e-6));
                ++g_checks;
                std::printf("vk_prefill_test: rope (%s): worst rel %.2e\n", c == 0 ? "no scaling" : "YaRN", worst);
                if (worst > 1e-6) ++g_fail;
            }
            if (dx) CHECK_OK(free_device(dx));
        }

        // rms_rope_rows: the fused pair, 256 wide and 128 wide (the copy path), with the q|gate input stride
        for (const int64_t dim : {int64_t(256), int64_t(128)}) {
            const int64_t T = 3, heads = 24, in_hs = 2 * dim, in_ts = heads * in_hs, out_ts = heads * dim + 64;
            const float eps = 1e-6f;
            RopeScaling sc;
            std::vector<float> in(static_cast<size_t>(T * in_ts)), w(static_cast<size_t>(dim)),
                want(static_cast<size_t>(T * out_ts)), den(static_cast<size_t>(T * out_ts), 0.0f);
            for (auto& v : in) v = unit() * 2.0f - 1.0f;
            for (auto& v : w) v = unit() * 2.0f - 1.0f;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < heads; ++h) {
                    const size_t src = size_t(t * in_ts + h * in_hs);
                    double ss = 0.0;
                    for (int64_t d = 0; d < dim; ++d) ss += double(in[src + size_t(d)]) * double(in[src + size_t(d)]);
                    const double scl = 1.0 / std::sqrt(ss / double(dim) + double(eps));
                    std::vector<double> v(static_cast<size_t>(dim));
                    for (int64_t d = 0; d < dim; ++d) v[size_t(d)] = scl * double(in[src + size_t(d)]) * double(w[size_t(d)]);
                    const size_t dst = size_t(t * out_ts + h * dim);
                    for (int64_t d = 0; d < dim; ++d) want[dst + size_t(d)] = float(v[size_t(d)]);
                    for (int pair = 0; pair < 32; ++pair) {
                        double cc, ss2;
                        angle(sc, double(t), pair, cc, ss2);
                        const double a = v[size_t(pair)], b = v[size_t(pair) + 32];
                        want[dst + size_t(pair)] = float(a * cc - b * ss2);
                        want[dst + size_t(pair) + 32] = float(a * ss2 + b * cc);
                        den[dst + size_t(pair)] = float(std::fabs(a) + std::fabs(b)) + 1e-6f;
                        den[dst + size_t(pair) + 32] = den[dst + size_t(pair)];
                    }
                }
            void* din = dev_alloc(in.size() * 4);
            void* dout = dev_alloc(want.size() * 4);
            void* dw = dev_alloc(w.size() * 4);
            CHECK(din && dout && dw);
            if (din && dout && dw) {
                CHECK(upload(din, in.data(), in.size() * 4));
                CHECK(upload(dw, w.data(), w.size() * 4));
                CHECK_OK(memset_device(dout, 0xCD, want.size() * 4));
                rms_rope_rows(static_cast<const float*>(din), in_ts, in_hs, static_cast<float*>(dout), out_ts,
                              static_cast<const float*>(dw), T, heads, dim, eps, 0, sc, stream);
                CHECK_OK(stream_synchronize(stream));
                std::vector<float> got(want.size());
                CHECK(download(got.data(), dout, got.size() * 4));
                double worst = 0.0;
                bool pad = true;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t h = 0; h < heads; ++h)
                        for (int64_t d = 0; d < dim; ++d) {
                            const size_t at = size_t(t * out_ts + h * dim + d);
                            worst = std::max(worst, std::fabs(double(got[at]) - double(want[at])) /
                                                       (den[at] > 0.0f ? double(den[at])
                                                                       : std::fabs(double(want[at])) + 1e-6));
                        }
                    for (int64_t d = heads * dim; d < out_ts; ++d) {
                        const unsigned char* raw = reinterpret_cast<const unsigned char*>(got.data() + t * out_ts + d);
                        pad = pad && raw[0] == 0xCD && raw[1] == 0xCD && raw[2] == 0xCD && raw[3] == 0xCD;
                    }
                }
                ++g_checks;
                std::printf("vk_prefill_test: rms_rope_rows (dim %lld): worst rel %.2e, padding %s\n",
                            (long long) dim, worst, pad ? "untouched" : "*** WRITTEN ***");
                if (worst > 1e-6 || !pad) ++g_fail;
                // the other form (STRATA_VK_RMS_ROPE_SG: a subgroup a row, or a block a row): the same bits
                const char* was = std::getenv("STRATA_VK_RMS_ROPE_SG");
                const bool sg_now = !(was != nullptr && was[0] == '0');
                setenv("STRATA_VK_RMS_ROPE_SG", sg_now ? "0" : "1", 1);
                CHECK_OK(memset_device(dout, 0xCD, want.size() * 4));
                rms_rope_rows(static_cast<const float*>(din), in_ts, in_hs, static_cast<float*>(dout), out_ts,
                              static_cast<const float*>(dw), T, heads, dim, eps, 0, sc, stream);
                CHECK_OK(stream_synchronize(stream));
                if (was) setenv("STRATA_VK_RMS_ROPE_SG", was, 1); else unsetenv("STRATA_VK_RMS_ROPE_SG");
                std::vector<float> got2(want.size());
                CHECK(download(got2.data(), dout, got2.size() * 4));
                const bool same = std::memcmp(got.data(), got2.data(), got.size() * 4) == 0;
                ++g_checks;
                std::printf("vk_prefill_test: rms_rope_rows (dim %lld): a subgroup a row against a block a row: %s\n",
                            (long long) dim, same ? "bitwise" : "*** DIFFERENT ***");
                if (!same) ++g_fail;
            }
            for (void* p : {din, dout, dw}) if (p) CHECK_OK(free_device(p));
        }

        // gate_attn: attn * sigmoid(gate half) to fp16 words, a padded row stride
        {
            const int64_t T = 2, heads = strata::core::kCompiledGeometry.n_head, dim = 256, ld16 = heads * dim + 64;   // gate_attn is built for the compiled heads
            std::vector<float> attn(static_cast<size_t>(T * heads * dim)), qf(static_cast<size_t>(T * heads * 2 * dim));
            for (auto& v : attn) v = unit() * 2.0f - 1.0f;
            for (auto& v : qf) v = unit() * 4.0f - 2.0f;
            std::vector<uint16_t> want(static_cast<size_t>(T * ld16), 0xCDCD);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < heads; ++h)
                    for (int64_t d = 0; d < dim; ++d) {
                        const double a = double(attn[size_t((t * heads + h) * dim + d)]);
                        const double g = double(qf[size_t((t * heads + h) * 2 * dim + dim + d)]);
                        want[size_t(t * ld16 + h * dim + d)] = hf_sat(float(a * (1.0 / (1.0 + std::exp(-g)))));
                    }
            void* da = dev_alloc(attn.size() * 4);
            void* dq = dev_alloc(qf.size() * 4);
            void* d16 = dev_alloc(static_cast<size_t>(T * ld16) * 2);
            CHECK(da && dq && d16);
            if (da && dq && d16) {
                CHECK(upload(da, attn.data(), attn.size() * 4));
                CHECK(upload(dq, qf.data(), qf.size() * 4));
                CHECK(upload(d16, want.data(), want.size() * 2));
                gate_attn(static_cast<const float*>(da), static_cast<const float*>(dq), static_cast<uint16_t*>(d16), T,
                          stream, ld16);
                CHECK_OK(stream_synchronize(stream));
                std::vector<uint16_t> got(want.size());
                CHECK(download(got.data(), d16, got.size() * 2));
                size_t exact = 0, total = 0;
                double worst = 0.0;
                bool pad = true;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t h = 0; h < heads; ++h)
                        for (int64_t d = 0; d < dim; ++d) {
                            const size_t at = size_t(t * ld16 + h * dim + d);
                            const double gotf = double(f32_from_f16(got[at]));
                            const double wantf = double(f32_from_f16(want[at]));
                            worst = std::max(worst, std::fabs(gotf - wantf) / (std::fabs(wantf) + 1e-3));
                            if (got[at] == want[at]) ++exact;
                            ++total;
                        }
                    for (int64_t d = heads * dim; d < ld16; ++d) pad = pad && got[size_t(t * ld16 + d)] == 0xCDCD;
                }
                ++g_checks;
                std::printf("vk_prefill_test: gate_attn: %zu of %zu halves identical, worst %.2e (fp16's own), "
                            "padding %s\n", exact, total, worst, pad ? "untouched" : "*** WRITTEN ***");
                // one ulp of fp16 is ~1e-3 relative: the device's expf and libm's exp differ in the last bit
                if (worst > 1e-3 || !pad) ++g_fail;
            }
            for (void* p : {da, dq, d16}) if (p) CHECK_OK(free_device(p));
        }
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_prefill_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
