// engine/vulkan/tests/vk_ple_test.cpp - the PLE test: src/engine/ple.cpp over native_ple_postops.cu and ple.cu.
//
// Four comparisons:
//   native_ple_postops   the three per-stream norms, the signed-sqrt gate, the broadcast and the dilated conv at
//                        2560/4/320 against a float64 host transcription, including `result == hidden` and the
//                        query/normalized alias the block itself uses
//   ple_block (copies)    the block's plumbing - scratch carve, the pinned postops, every exported intermediate -
//                        with pre_key/pre_value standing in for the projections
//   ple_block (legacy)    the default value projection (ple.cu's to_bf16 + double-accumulated BF16 GEMV) against
//                        a float64 dot, which also pins `--native-bf16-extra`'s alternative absence
//   ple_history_advance   the strided per-channel shift, bitwise (it is copies)
//   ple_iq4nl_dequant     the table row expansion, bitwise against the same nibble split
//
// SKIPs with 77 where there is no AMD/RADV device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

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

bool within(const char* what, const std::vector<float>& want, const std::vector<float>& got, double tol) {
    const double rel = rel_diff(want, got);
    ++g_checks;
    std::printf("vk_ple_test: %s: rel %.3e\n", what, rel);
    if (rel > tol) {
        std::printf("FAIL %s: rel %.3e over %.3e\n", what, rel, tol);
        for (size_t i = 0; i < want.size() && i < got.size(); ++i)
            if (std::fabs(double(want[i]) - double(got[i])) > 1e-6 * (1.0 + std::fabs(double(want[i]))))
                std::printf("    [%zu] device %.9g, reference %.9g\n", i, double(got[i]), double(want[i]));
        ++g_fail;
        return false;
    }
    return true;
}

// The three per-stream norms (native_gr_norm.cu, gamma row per stream), the gate, the broadcast, the conv and the
// residual, in double.  `normed` is what the conv and the residual consume.
void ref_postops(const std::vector<float>& key_in, const std::vector<float>& hidden,
                 const std::vector<float>& value, const std::vector<float>& history,
                 const std::vector<float>& norm_key, const std::vector<float>& norm_query,
                 const std::vector<float>& norm_conv, const std::vector<uint16_t>& convw,
                 std::vector<float>& key_out, std::vector<float>& gate, std::vector<float>& gated,
                 std::vector<float>& normalized, std::vector<float>& conv, std::vector<float>& result) {
    const int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM;
    auto rms = [&](const std::vector<float>& x, const std::vector<float>& g, std::vector<float>& out) {
        out.assign(size_t(D), 0.0f);
        for (int c = 0; c < H; ++c) {
            double ms = 0;
            for (int d = 0; d < N; ++d) {
                const double v = double(x[size_t(c * N + d)]);
                ms += v * v;
            }
            ms /= double(N);
            const double rs = 1.0 / std::sqrt(ms + double(NG_RMS_EPS));
            for (int d = 0; d < N; ++d) {
                const size_t i = size_t(c * N + d);
                out[i] = float(double(x[i]) * rs * double(g[i]));
            }
        }
    };
    std::vector<float> query;
    rms(key_in, norm_key, key_out);
    rms(hidden, norm_query, query);
    gate.assign(size_t(H), 0.0f);
    for (int c = 0; c < H; ++c) {
        double acc = 0;
        for (int d = 0; d < N; ++d) acc += double(key_out[size_t(c * N + d)]) * double(query[size_t(c * N + d)]);
        const double s = acc / std::sqrt(double(N));
        const double mag = std::sqrt(std::max(std::fabs(s), 1e-6));
        const double sign = (s > 0) - (s < 0);
        gate[size_t(c)] = float(1.0 / (1.0 + std::exp(-(sign * mag))));
    }
    gated.assign(size_t(D), 0.0f);
    for (int i = 0; i < D; ++i) gated[size_t(i)] = float(double(value[size_t(i % N)]) * double(gate[size_t(i / N)]));
    rms(gated, norm_conv, normalized);
    conv.assign(size_t(D), 0.0f);
    result.assign(size_t(D), 0.0f);
    for (int c = 0; c < D; ++c) {
        double sum = 0;
        for (int k = 0; k < 4; ++k) {
            const double x = k == 3 ? double(normalized[size_t(c)]) : double(history[size_t(c) * NG_HIST + 3 * k]);
            const double w = double(f32_from_f16(convw[size_t(c) * 4 + k]));
            const double term = x * w;
            sum = k == 0 ? term : sum + term;
        }
        const float activation = float(sum / (1.0 + std::exp(-sum)));
        conv[size_t(c)] = activation;
        result[size_t(c)] = float(double(hidden[size_t(c)]) + (double(gated[size_t(c)]) + double(activation)));
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_ple_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_ple_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    const int N = NG_N_EMBD, H = NG_HC, D = NG_HC_DIM;
    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    ple_set_native_postops(true);   // what generate.cpp does for --native; the legacy postops are refused
    CHECK(!ple_native_bf16_enabled());   // --native does not set --native-bf16-extra: the legacy value path runs

    std::vector<float> key_in = payload(size_t(D), 41);
    std::vector<float> hidden = payload(size_t(D), 42);
    std::vector<float> value = payload(size_t(N), 43);
    std::vector<float> history = payload(size_t(NG_HIST * D), 44);
    std::vector<float> norm_key = payload(size_t(D), 45);
    std::vector<float> norm_query = payload(size_t(D), 46);
    std::vector<float> norm_conv = payload(size_t(D), 47);
    std::vector<float> convf = payload(size_t(PLE_CONV_KERNEL * D), 48);
    std::vector<uint16_t> convw(convf.size());
    for (size_t i = 0; i < convf.size(); ++i) convw[i] = f16_from_f32(convf[i] * 0.25f);

    std::vector<float> want_key, want_gate, want_gated, want_norm, want_conv, want_result;
    ref_postops(key_in, hidden, value, history, norm_key, norm_query, norm_conv, convw, want_key, want_gate,
                want_gated, want_norm, want_conv, want_result);

    // ---- 1. ple_block with pre_key / pre_value: the plumbing and the pinned postops
    {
        PleWeights w;
        w.norm_key = static_cast<const float*>(nullptr);
        std::vector<float> pre_key = payload(size_t(D), 49);
        std::vector<float> pre_value = payload(size_t(N), 50);
        void* dpre_key = dev_alloc(pre_key.size() * 4);
        void* dpre_value = dev_alloc(pre_value.size() * 4);
        void* dhidden = dev_alloc(hidden.size() * 4);
        void* dhist = dev_alloc(history.size() * 4);
        void* dnk = dev_alloc(norm_key.size() * 4);
        void* dnq = dev_alloc(norm_query.size() * 4);
        void* dnc = dev_alloc(norm_conv.size() * 4);
        void* dconvw = dev_alloc(convw.size() * 2);
        void* dscratch = dev_alloc(ple_block_scratch_bytes());
        void* dkey = dev_alloc(size_t(D) * 4);
        void* dgate = dev_alloc(size_t(H) * 4);
        void* dgated = dev_alloc(size_t(D) * 4);
        void* dnorm = dev_alloc(size_t(D) * 4);
        void* dconvout = dev_alloc(size_t(D) * 4);
        void* demb = dev_alloc(size_t(N) * 4);
        CHECK(dpre_key && dpre_value && dhidden && dhist && dnk && dnq && dnc && dconvw && dscratch && dkey &&
              dgate && dgated && dnorm && dconvout && demb);
        if (dpre_key && dpre_value && dhidden && dhist && dnk && dnq && dnc && dconvw && dscratch && dkey &&
            dgate && dgated && dnorm && dconvout && demb) {
            w.norm_key = static_cast<const float*>(dnk);
            w.norm_query = static_cast<const float*>(dnq);
            w.norm_conv = static_cast<const float*>(dnc);
            w.conv1d_f16 = static_cast<const uint16_t*>(dconvw);
            w.pre_key = static_cast<const float*>(dpre_key);
            w.pre_value = static_cast<const float*>(dpre_value);
            CHECK(upload(dpre_key, pre_key.data(), pre_key.size() * 4));
            CHECK(upload(dpre_value, pre_value.data(), pre_value.size() * 4));
            CHECK(upload(dhidden, hidden.data(), hidden.size() * 4));
            CHECK(upload(dhist, history.data(), history.size() * 4));
            CHECK(upload(dnk, norm_key.data(), norm_key.size() * 4));
            CHECK(upload(dnq, norm_query.data(), norm_query.size() * 4));
            CHECK(upload(dnc, norm_conv.data(), norm_conv.size() * 4));
            CHECK(upload(dconvw, convw.data(), convw.size() * 2));
            CHECK(upload(demb, value.data(), value.size() * 4));   // emb is unused on this path
            PleOut out;
            out.key = static_cast<float*>(dkey);
            out.gate = static_cast<float*>(dgate);
            out.gated = static_cast<float*>(dgated);
            out.normalized = static_cast<float*>(dnorm);
            out.conv = static_cast<float*>(dconvout);
            out.result = static_cast<float*>(dhidden);   // the layer's alias: result is the residual, in place
            ple_block(static_cast<const float*>(demb), static_cast<const float*>(dhidden),
                      static_cast<const float*>(dhist), w, out, dscratch, stream);
            CHECK_OK(stream_synchronize(stream));

            std::vector<float> got_key(static_cast<size_t>(D)), got_gate(static_cast<size_t>(H)),
                got_gated(static_cast<size_t>(D)), got_norm(static_cast<size_t>(D)),
                got_conv(static_cast<size_t>(D)), got_result(static_cast<size_t>(D));
            CHECK(download(got_key.data(), dkey, got_key.size() * 4));
            CHECK(download(got_gate.data(), dgate, got_gate.size() * 4));
            CHECK(download(got_gated.data(), dgated, got_gated.size() * 4));
            CHECK(download(got_norm.data(), dnorm, got_norm.size() * 4));
            CHECK(download(got_conv.data(), dconvout, got_conv.size() * 4));
            CHECK(download(got_result.data(), dhidden, got_result.size() * 4));

            // the reference runs on the SAME pre_key/pre_value the block copied
            std::vector<float> rkey, rgate, rgated, rnorm, rconv, rresult;
            ref_postops(pre_key, hidden, pre_value, history, norm_key, norm_query, norm_conv, convw, rkey, rgate,
                        rgated, rnorm, rconv, rresult);
            within("ple_block key (pre_key copy + norm)", rkey, got_key, 1e-6);
            within("ple_block gate", rgate, got_gate, 1e-6);
            within("ple_block gated", rgated, got_gated, 1e-6);
            within("ple_block normalized", rnorm, got_norm, 1e-6);
            within("ple_block conv", rconv, got_conv, 1e-6);
            within("ple_block result", rresult, got_result, 1e-6);
            std::printf("vk_ple_test: ple_block digest result %016llx\n",
                        (unsigned long long) digest(got_result.data(), got_result.size() * 4));

            // the history shift: copies, so bitwise
            std::vector<float> hist_ref = history;
            for (int c = 0; c < D; ++c) {
                float* column = hist_ref.data() + size_t(c) * NG_HIST;
                for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
                column[NG_HIST - 1] = got_norm[size_t(c)];
            }
            ple_history_advance(static_cast<float*>(dhist), static_cast<const float*>(dnorm), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got_hist(history.size());
            CHECK(download(got_hist.data(), dhist, got_hist.size() * 4));
            CHECK(std::memcmp(got_hist.data(), hist_ref.data(), got_hist.size() * 4) == 0);
        }
        for (void* p : {dpre_key, dpre_value, dhidden, dhist, dnk, dnq, dnc, dconvw, dscratch, dkey, dgate, dgated,
                        dnorm, dconvout, demb})
            if (p) CHECK_OK(free_device(p));
    }

    // ---- 2. ple_block's legacy value projection: to_bf16 + the double-accumulated BF16 GEMV
    {
        std::vector<float> valf = payload(size_t(N * N), 51);
        std::vector<uint16_t> valbf(valf.size());
        for (size_t i = 0; i < valf.size(); ++i) valbf[i] = bf16_from_f32(valf[i] * 0.02f);
        std::vector<float> pre_key = payload(size_t(D), 52);
        std::vector<float> emb = payload(size_t(N), 53);

        void* dval_bf = dev_alloc(valbf.size() * 2);
        void* dpre_key = dev_alloc(pre_key.size() * 4);
        void* demb = dev_alloc(emb.size() * 4);
        void* dhidden = dev_alloc(hidden.size() * 4);
        void* dhist = dev_alloc(history.size() * 4);
        void* dnk = dev_alloc(norm_key.size() * 4);
        void* dnq = dev_alloc(norm_query.size() * 4);
        void* dnc = dev_alloc(norm_conv.size() * 4);
        void* dconvw = dev_alloc(convw.size() * 2);
        void* dscratch = dev_alloc(ple_block_scratch_bytes());
        void* dresult_out = dev_alloc(size_t(D) * 4);
        CHECK(dval_bf && dpre_key && demb && dhidden && dhist && dnk && dnq && dnc && dconvw && dscratch &&
              dresult_out);
        if (dval_bf && dpre_key && demb && dhidden && dhist && dnk && dnq && dnc && dconvw && dscratch &&
            dresult_out) {
            PleWeights w;
            w.norm_key = static_cast<const float*>(dnk);
            w.norm_query = static_cast<const float*>(dnq);
            w.norm_conv = static_cast<const float*>(dnc);
            w.conv1d_f16 = static_cast<const uint16_t*>(dconvw);
            w.pre_key = static_cast<const float*>(dpre_key);
            w.value_bf16 = static_cast<const uint16_t*>(dval_bf);
            CHECK(upload(dval_bf, valbf.data(), valbf.size() * 2));
            CHECK(upload(dpre_key, pre_key.data(), pre_key.size() * 4));
            CHECK(upload(demb, emb.data(), emb.size() * 4));
            CHECK(upload(dhidden, hidden.data(), hidden.size() * 4));
            CHECK(upload(dhist, history.data(), history.size() * 4));
            CHECK(upload(dnk, norm_key.data(), norm_key.size() * 4));
            CHECK(upload(dnq, norm_query.data(), norm_query.size() * 4));
            CHECK(upload(dnc, norm_conv.data(), norm_conv.size() * 4));
            CHECK(upload(dconvw, convw.data(), convw.size() * 2));
            PleOut out;
            out.result = static_cast<float*>(dresult_out);
            ple_block(static_cast<const float*>(demb), static_cast<const float*>(dhidden),
                      static_cast<const float*>(dhist), w, out, dscratch, stream);
            CHECK_OK(stream_synchronize(stream));

            // the reference value projection: both operands bf16-valued, summed in double, in order
            std::vector<float> want_value(size_t(N), 0.0f);
            for (int o = 0; o < N; ++o) {
                double acc = 0;
                for (int i = 0; i < N; ++i)
                    acc += double(f32_from_bf16(bf16_from_f32(emb[size_t(i)]))) *
                           double(f32_from_bf16(valbf[size_t(o) * N + i]));
                want_value[size_t(o)] = float(acc);
            }
            std::vector<float> want_key, want_gate, want_gated, want_norm, want_conv, want_res;
            ref_postops(pre_key, hidden, want_value, history, norm_key, norm_query, norm_conv, convw, want_key,
                        want_gate, want_gated, want_norm, want_conv, want_res);
            std::vector<float> got_result(static_cast<size_t>(D));
            CHECK(download(got_result.data(), dresult_out, got_result.size() * 4));
            within("ple_block legacy value projection -> result", want_res, got_result, 1e-6);
            std::printf("vk_ple_test: legacy value digest result %016llx\n",
                        (unsigned long long) digest(got_result.data(), got_result.size() * 4));
        }
        for (void* p : {dval_bf, dpre_key, demb, dhidden, dhist, dnk, dnq, dnc, dconvw, dscratch, dresult_out})
            if (p) CHECK_OK(free_device(p));
    }

    // ---- 3. ple_iq4nl_dequant: the nibble split and the F16 scale, bitwise
    {
        const int64_t rows = 7;
        std::vector<uint8_t> raw(size_t(rows) * PLE_ROW_BYTES);
        std::vector<float> scale(size_t(rows) * PLE_HEAD_DIM / 32);
        uint32_t s = 91;
        for (size_t i = 0; i < raw.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            raw[i] = uint8_t(s >> 24);
        }
        // make every block scale a normal F16 (bytes 0..1 of each 18-byte block)
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                const uint16_t bits = f16_from_f32(0.001f * float(b + 1));
                raw[size_t(r) * PLE_ROW_BYTES + size_t(b) * 18] = uint8_t(bits & 0xFF);
                raw[size_t(r) * PLE_ROW_BYTES + size_t(b) * 18 + 1] = uint8_t(bits >> 8);
                scale[size_t(r) * (PLE_HEAD_DIM / 32) + size_t(b)] = f32_from_f16(bits);
            }
        const int32_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::vector<float> want(size_t(rows) * PLE_HEAD_DIM, 0.0f);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                const uint8_t* blk = raw.data() + size_t(r) * PLE_ROW_BYTES + size_t(b) * 18;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t q = blk[2 + (j & 15)];
                    const uint32_t code = j < 16 ? uint32_t(q & 15) : uint32_t(q >> 4);
                    want[size_t(r) * PLE_HEAD_DIM + size_t(b) * 32 + size_t(j)] =
                        scale[size_t(r) * (PLE_HEAD_DIM / 32) + size_t(b)] * float(kIq4Nl[code]);
                }
            }
        void* draw = dev_alloc(raw.size());
        void* dout = dev_alloc(want.size() * 4);
        CHECK(draw && dout);
        if (draw && dout) {
            CHECK(upload(draw, raw.data(), raw.size()));
            ple_iq4nl_dequant(static_cast<const uint8_t*>(draw), rows, static_cast<float*>(dout), stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(want.size(), 0.0f);
            CHECK(download(got.data(), dout, got.size() * 4));
            ++g_checks;
            const bool same = std::memcmp(got.data(), want.data(), want.size() * 4) == 0;
            std::printf("vk_ple_test: ple_iq4nl_dequant %lld rows: %s\n", (long long) rows,
                        same ? "bitwise" : "DIFFER");
            if (!same) {
                for (size_t i = 0; i < got.size(); ++i)
                    if (std::memcmp(&got[i], &want[i], 4) != 0) {
                        std::printf("    [%zu] device %.9g, reference %.9g\n", i, double(got[i]), double(want[i]));
                        break;
                    }
                ++g_fail;
            }
        }
        for (void* p : {draw, dout}) if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_ple_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
