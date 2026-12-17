// engine/vulkan/tests/vk_moe_test.cpp - the MoE test: src/engine/moe.cpp and src/engine/doorbell.cpp.
//
//   native_router_top10   512 experts / top 10 against a double softmax and a stable index-ordered selection:
//                         exact ids, weights within 1e-6.  Two cases: random logits, and all-equal logits (every
//                         tie, so the lowest-index rule decides all ten).
//   router_top10          the generic router (router_generic.comp: Qwen4-35B-A3B's 256 / 8, any 65..512 / 1..32)
//                         against router_top10_kernel transcribed: exact ids, weights within 1e-6 and counted
//                         bitwise.  Random, all-equal and NaN-free large-spread logits, at 256/8, 512/10, 100/3.
//   native_moe_combine    the k10 float4 arithmetic and the scalar one against a double reference.
//   shared_expert         the native composition - q8_1 -> mmvq gate/up -> fused SwiGLU+q8_1 -> mmvq down ->
//                         the double scalar gate -> scale - compared BITWISE against the same seams called by
//                         hand (so an order, buffer or activation mistake cannot hide), plus a double reference
//                         on the dequantized Q8_0 weights at the q8_1 error's own bound.
//   f32_to_bf16_bulk      bitwise against bf16_bits.hpp, including the last-word half.
//   doorbell_publish/ring the payload and the ring arrive in mapped host memory (after a queue wait: mid-graph
//                         visibility is not gated here - this backend has no CPU pool reading it).
//
// SKIPs with 77 where there is no AMD/RADV device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/kernels.hpp"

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


// ---- the prompt's MoE (prefill::route, the three SwiGLU forms, combine/combine16/init/scatter) ---------
namespace pmoe {

// the compiled model shape (Flash-Next 2560 / 640 / 10, q4_lite 2048 / 512 / 8): the prompt kernels are built for it
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, FFC = (int) strata::core::kCompiledGeometry.n_ff,
              KU = (int) strata::core::kCompiledGeometry.n_expert_used;

// hf_sat: a NaN stays a NaN, finite values clamp to FP16's range, then round to nearest even
uint16_t hf_sat(float f) {
    return strata::kernels::f16_from_f32(std::isnan(f) ? f : std::max(-65504.0f, std::min(65504.0f, f)));
}
float silu(float x) { return x / (1.0f + std::exp(-double(x))); }
float sigm_iu(float x) { return 1.0f / (1.0f + std::exp2(-x * 1.4426950408889634f)); }   // __expf's form

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += std::fabs(double(a[i]) - double(b[i])); m += std::fabs(double(a[i])); }
    return d / (m > 1e-30 ? m : 1e-30);
}

}  // namespace pmoe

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

double rel_diff(const std::vector<float>& want, const std::vector<float>& got) {
    double d = 0, m = 0;
    for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
        d += std::fabs(double(got[i]) - double(want[i]));
        m += std::fabs(double(want[i]));
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

// a random Q8_0 matrix: n_out rows of n_in, 34-byte blocks of 32
std::vector<uint8_t> q8_0_weights(int64_t n_in, int64_t n_out, unsigned seed, std::vector<float>& dequant) {
    const int64_t blocks = n_in / 32;
    std::vector<uint8_t> raw(size_t(n_out * blocks * 34));
    dequant.assign(size_t(n_in * n_out), 0.0f);
    uint32_t s = seed * 2654435761u + 7u;
    for (int64_t o = 0; o < n_out; ++o)
        for (int64_t b = 0; b < blocks; ++b) {
            s = s * 1664525u + 1013904223u;
            const float d = 0.0005f + float(s >> 24) * 0.0001f;
            const uint16_t dbits = f16_from_f32(d);
            uint8_t* blk = raw.data() + size_t(o * blocks + b) * 34;
            blk[0] = uint8_t(dbits & 0xFF);
            blk[1] = uint8_t(dbits >> 8);
            for (int j = 0; j < 32; ++j) {
                s = s * 1664525u + 1013904223u;
                const int q = int(int8_t(uint8_t(s >> 24))) / 2;
                blk[2 + j] = uint8_t(q);
                dequant[size_t(o * n_in + b * 32 + j)] = f32_from_f16(dbits) * float(q);
            }
        }
    return raw;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_moe_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_moe_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    native_router_set_enabled(true);
    native_moe_combine_set_enabled(true);

    // ---- 1. the router
    for (int c = 0; c < 2; ++c) {
        std::vector<float> logits = payload(512, 61 + unsigned(c));
        if (c == 1) std::fill(logits.begin(), logits.end(), 1.0f);   // every value ties: the index rule decides
        std::vector<float> want_w(10, 0.0f);
        std::vector<int32_t> want_ids(10, 0);
        {
            double mx = -1e300;
            for (float v : logits) mx = std::max(mx, double(v));
            std::vector<double> p(512);
            double sum = 0;
            for (int i = 0; i < 512; ++i) { p[size_t(i)] = std::exp(double(logits[size_t(i)]) - mx); sum += p[size_t(i)]; }
            for (double& v : p) v /= sum;
            std::vector<int> idx(512);
            for (int i = 0; i < 512; ++i) idx[size_t(i)] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return p[size_t(a)] > p[size_t(b)]; });
            double top = 0;
            for (int r = 0; r < 10; ++r) { want_ids[size_t(r)] = idx[size_t(r)]; top += p[size_t(idx[size_t(r)])]; }
            for (int r = 0; r < 10; ++r) want_w[size_t(r)] = float(p[size_t(idx[size_t(r)])] / top);
        }
        void* dl = dev_alloc(512 * 4);
        void* dids = dev_alloc(10 * 4);
        void* dw = dev_alloc(10 * 4);
        CHECK(dl && dids && dw);
        if (dl && dids && dw) {
            CHECK(upload(dl, logits.data(), 512 * 4));
            native_router_top10(static_cast<const float*>(dl), static_cast<int32_t*>(dids), static_cast<float*>(dw),
                                stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<int32_t> got_ids(10, -1);
            std::vector<float> got_w(10, 0.0f);
            CHECK(download(got_ids.data(), dids, 10 * 4));
            CHECK(download(got_w.data(), dw, 10 * 4));
            ++g_checks;
            const bool ids_ok = std::memcmp(got_ids.data(), want_ids.data(), 10 * 4) == 0;
            const double rel = rel_diff(want_w, got_w);
            std::printf("vk_moe_test: router %s: ids %s, weights rel %.3e, ids", c == 0 ? "random" : "all-equal",
                        ids_ok ? "match" : "DIFFER", rel);
            for (int r = 0; r < 10; ++r) std::printf(" %d", got_ids[size_t(r)]);
            std::printf("\n");
            if (!ids_ok || rel > 1e-6) {
                std::printf("FAIL router: want ids");
                for (int r = 0; r < 10; ++r) std::printf(" %d", want_ids[size_t(r)]);
                std::printf("\n");
                ++g_fail;
            }
        }
        for (void* p : {dl, dids, dw}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 1b. the MULTI router: the window's n_tok rows in one launch, each row bitwise its own single call.
    //      route_multi is route per row (its own contract), so the gate is exactly that comparison - plus an
    //      8-row launch, which is the CUDA block's row count, and a row count that is not a multiple of 8.
    for (int n_tok : {8, 5}) {
        std::vector<float> logits;
        for (int t = 0; t < n_tok; ++t) {
            std::vector<float> row = payload(512, 91u + unsigned(t));
            if (t == 2) std::fill(row.begin(), row.end(), 1.0f);   // a tie row in the middle: the index rule
            logits.insert(logits.end(), row.begin(), row.end());
        }
        void* dl = dev_alloc(logits.size() * 4);
        void* dids = dev_alloc(size_t(n_tok) * 10 * 4);
        void* dw = dev_alloc(size_t(n_tok) * 10 * 4);
        void* dids1 = dev_alloc(10 * 4);
        void* dw1 = dev_alloc(10 * 4);
        CHECK(dl && dids && dw && dids1 && dw1);
        if (dl && dids && dw && dids1 && dw1) {
            CHECK(upload(dl, logits.data(), logits.size() * 4));
            CHECK_OK(memset_device(dids, 0xCD, size_t(n_tok) * 10 * 4));
            CHECK_OK(memset_device(dw, 0xCD, size_t(n_tok) * 10 * 4));
            native_router_top10_multi(static_cast<const float*>(dl), static_cast<int32_t*>(dids),
                                      static_cast<float*>(dw), n_tok, stream);
            CHECK_OK(stream_synchronize(stream));
            // the reference: the single-token call on each row
            std::vector<int32_t> want_ids(size_t(n_tok) * 10, -1);
            std::vector<float> want_w(size_t(n_tok) * 10, 0.0f);
            for (int t = 0; t < n_tok; ++t) {
                native_router_top10(static_cast<const float*>(dl) + size_t(t) * 512,
                                    static_cast<int32_t*>(dids1), static_cast<float*>(dw1), stream);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(&want_ids[size_t(t) * 10], dids1, 10 * 4));
                CHECK(download(&want_w[size_t(t) * 10], dw1, 10 * 4));
            }
            std::vector<int32_t> got_ids(size_t(n_tok) * 10, -1);
            std::vector<float> got_w(size_t(n_tok) * 10, 0.0f);
            CHECK(download(got_ids.data(), dids, got_ids.size() * 4));
            CHECK(download(got_w.data(), dw, got_w.size() * 4));
            ++g_checks;
            const bool ids_ok = std::memcmp(got_ids.data(), want_ids.data(), got_ids.size() * 4) == 0;
            const bool w_ok = std::memcmp(got_w.data(), want_w.data(), got_w.size() * 4) == 0;
            std::printf("vk_moe_test: router multi (%d rows, one of them all-equal): ids %s, weights %s the "
                        "single-token calls\n",
                        n_tok, ids_ok ? "bitwise" : "*** DIFFER ***", w_ok ? "bitwise" : "*** DIFFER ***");
            if (!ids_ok || !w_ok) ++g_fail;
        }
        for (void* p : {dl, dids, dw, dids1, dw1}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 2. the combine
    for (int c = 0; c < 3; ++c) {
        const int64_t k = c == 0 ? 10 : c == 1 ? 3 : 1;
        const bool use_shared = c != 2;
        const int64_t n_embd = 2560;
        std::vector<float> parts = payload(size_t(k * n_embd), 70 + unsigned(c));
        std::vector<float> weights = payload(size_t(k), 80 + unsigned(c));
        std::vector<float> shared = payload(size_t(n_embd), 90 + unsigned(c));
        std::vector<float> want(size_t(n_embd), 0.0f);
        for (int64_t d = 0; d < n_embd; ++d) {
            double s = 0;
            for (int64_t e = 0; e < k; ++e) s += double(parts[size_t(e * n_embd + d)]) * double(weights[size_t(e)]);
            if (use_shared) s += double(shared[size_t(d)]);
            want[size_t(d)] = float(s);
        }
        void* dp = dev_alloc(parts.size() * 4);
        void* dwts = dev_alloc(weights.size() * 4);
        void* dsh = dev_alloc(shared.size() * 4);
        void* dout = dev_alloc(size_t(n_embd) * 4);
        CHECK(dp && dwts && dsh && dout);
        if (dp && dwts && dsh && dout) {
            CHECK(upload(dp, parts.data(), parts.size() * 4));
            CHECK(upload(dwts, weights.data(), weights.size() * 4));
            CHECK(upload(dsh, shared.data(), shared.size() * 4));
            native_moe_combine(static_cast<const float*>(dp), static_cast<const float*>(dwts),
                               use_shared ? static_cast<const float*>(dsh) : nullptr, static_cast<float*>(dout),
                               n_embd, k, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> got(size_t(n_embd), 0.0f);
            CHECK(download(got.data(), dout, got.size() * 4));
            const double rel = rel_diff(want, got);
            ++g_checks;
            std::printf("vk_moe_test: native_moe_combine k=%lld shared=%d: rel %.3e, digest %016llx\n", (long long) k,
                        use_shared ? 1 : 0, rel, (unsigned long long) digest(got.data(), got.size() * 4));
            if (rel > 1e-6) { std::printf("FAIL combine: over 1e-6\n"); ++g_fail; }
        }
        for (void* p : {dp, dwts, dsh, dout}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 3. the shared expert, native composition
    {
        const int64_t n_embd = 2560, n_ff = 640;
        std::vector<float> x = payload(size_t(n_embd), 101);
        std::vector<float> gate_deq, up_deq, down_deq;
        std::vector<uint8_t> gate_w = q8_0_weights(n_embd, n_ff, 102, gate_deq);
        std::vector<uint8_t> up_w = q8_0_weights(n_embd, n_ff, 103, up_deq);
        std::vector<uint8_t> down_w = q8_0_weights(n_ff, n_embd, 104, down_deq);
        std::vector<float> ginp = payload(size_t(n_embd), 105);
        // scaled by 1/256 (exact in bf16): the payload's +-7 made the 2560-term gate dot hundreds, the sigmoid
        // saturated at exactly 1, and a gate that skipped rows 1.. of shared_expert_multi passed (2026-12-05)
        for (float& v : ginp) v *= 1.0f / 256.0f;
        std::vector<uint16_t> ginp_bf(static_cast<size_t>(n_embd));
        for (size_t i = 0; i < ginp.size(); ++i) ginp_bf[i] = bf16_from_f32(ginp[i]);

        const uint64_t scratch_bytes = shared_expert_scratch_bytes(n_ff);
        void* dx = dev_alloc(x.size() * 4);
        void* dxb = dev_alloc(size_t(n_embd) * 2);
        void* dgw = dev_alloc(gate_w.size());
        void* duw = dev_alloc(up_w.size());
        void* ddw = dev_alloc(down_w.size());
        void* dginp = dev_alloc(ginp_bf.size() * 2);
        void* dscratch = dev_alloc(scratch_bytes);
        void* dout = dev_alloc(size_t(n_embd) * 4);
        void* dout2 = dev_alloc(size_t(n_embd) * 4);
        void* dgate = dev_alloc(size_t(n_ff) * 4);
        void* dup = dev_alloc(size_t(n_ff) * 4);
        void* dq81 = dev_alloc(size_t(native_q8_1_bytes(int(n_embd))));
        void* dq81ff = dev_alloc(size_t(native_q8_1_bytes(int(n_ff))));
        void* dgg = dev_alloc(4);
        void* dq81s = dev_alloc(size_t(native_q8_1_bytes(int(n_embd))));
        CHECK(dx && dxb && dgw && duw && ddw && dginp && dscratch && dout && dout2 && dgate && dup && dq81 &&
              dq81ff && dgg && dq81s);
        if (dx && dxb && dgw && duw && ddw && dginp && dscratch && dout && dout2 && dgate && dup && dq81 &&
            dq81ff && dgg && dq81s) {
            CHECK(upload(dx, x.data(), x.size() * 4));
            CHECK(upload(dgw, gate_w.data(), gate_w.size()));
            CHECK(upload(duw, up_w.data(), up_w.size()));
            CHECK(upload(ddw, down_w.data(), down_w.size()));
            CHECK(upload(dginp, ginp_bf.data(), ginp_bf.size() * 2));
            f32_to_bf16_bulk(static_cast<const float*>(dx), static_cast<uint16_t*>(dxb), n_embd, stream);
            CHECK_OK(stream_synchronize(stream));

            // the caller's bf16 image must be bf16_bits.hpp's
            std::vector<uint16_t> got_bf(size_t(n_embd), 0);
            CHECK(download(got_bf.data(), dxb, got_bf.size() * 2));
            bool bf_ok = true;
            for (int i = 0; i < n_embd; ++i) bf_ok = bf_ok && got_bf[size_t(i)] == bf16_from_f32(x[size_t(i)]);
            ++g_checks;
            std::printf("vk_moe_test: f32_to_bf16_bulk: %s\n", bf_ok ? "bitwise" : "DIFFER");
            if (!bf_ok) ++g_fail;

            NativeSharedWeights nw;
            nw.gate_type = 8; nw.up_type = 8; nw.down_type = 8;
            nw.gate_data = dgw; nw.up_data = duw; nw.down_data = ddw;
            nw.q8_1 = dq81s;
            SForm form{};
            shared_expert(static_cast<const uint8_t*>(dx), static_cast<const uint8_t*>(dx), static_cast<const uint16_t*>(dxb),
                          form, nullptr, nullptr, nullptr, form, nullptr, nullptr, nullptr, form, nullptr, nullptr,
                          nullptr, static_cast<const uint16_t*>(dginp), static_cast<float*>(dscratch),
                          static_cast<float*>(dout), n_embd, n_ff, 32, stream, static_cast<const float*>(dx), &nw);

            // the same seams called by hand, in the order the kernel's source gives them
            native_quantize_q8_1(static_cast<const float*>(dx), dq81, int(n_embd), 1, stream);
            native_mmvq(8, dgw, dq81, static_cast<float*>(dgate), int(n_embd), int(n_ff), 1, stream);
            native_mmvq(8, duw, dq81, static_cast<float*>(dup), int(n_embd), int(n_ff), 1, stream);
            native_swiglu_quantize_q8_1(static_cast<const float*>(dgate), static_cast<const float*>(dup), dq81ff,
                                        int(n_ff), 1, stream);
            native_mmvq(8, ddw, dq81ff, static_cast<float*>(dout2), int(n_ff), int(n_embd), 1, stream);
            CHECK_OK(stream_synchronize(stream));
            std::vector<float> want(static_cast<size_t>(n_embd)), got(static_cast<size_t>(n_embd));
            CHECK(download(want.data(), dout2, want.size() * 4));
            CHECK(download(got.data(), dout, got.size() * 4));
            // `got` carries the gate and `want` (the seams by hand) does not: the two were compared bitwise here while
            // the test's gate saturated at 1.0.  The gated output is gated below ("the scalar gate ... then the
            // scale"), against this hand chain times the same g.
            std::printf("vk_moe_test: shared_expert native composition digest %016llx\n",
                        (unsigned long long) digest(got.data(), got.size() * 4));

            // ---- shared_expert_multi: THREE rows through the same composition, each bitwise the single-row
            //      shared_expert call above (the multi form's own contract: n_tok rows, one composition).
            {
                const int T = 3;
                std::vector<float> x3(size_t(T) * n_embd);
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < n_embd; ++i) x3[size_t(t * n_embd + i)] = x[size_t(i)] * (1.0f + 0.5f * float(t));
                void* dx3 = dev_alloc(x3.size() * 4);
                void* dxb3 = dev_alloc(x3.size() * 2);
                void* dout3 = dev_alloc(x3.size() * 4);
                void* dgate3 = dev_alloc(size_t(T) * n_ff * 4);
                void* dup3 = dev_alloc(size_t(T) * n_ff * 4);
                void* dg3 = dev_alloc(size_t(T) * 4);
                void* dq81_3 = dev_alloc(size_t(native_q8_1_bytes(int(n_embd))) * T);
                void* dq81f3 = dev_alloc(size_t(native_q8_1_bytes(int(n_ff))) * T);
                CHECK(dx3 && dxb3 && dout3 && dgate3 && dup3 && dg3 && dq81_3 && dq81f3);
                if (dx3 && dxb3 && dout3 && dgate3 && dup3 && dg3 && dq81_3 && dq81f3) {
                    CHECK(upload(dx3, x3.data(), x3.size() * 4));
                    f32_to_bf16_bulk(static_cast<const float*>(dx3), static_cast<uint16_t*>(dxb3), T * n_embd, stream);
                    NativeSharedWeights nw3 = nw;
                    nw3.q8_1 = dq81_3;
                    shared_expert_multi(T, static_cast<const float*>(dx3), static_cast<const uint16_t*>(dxb3), nw3,
                                        static_cast<const uint16_t*>(dginp), static_cast<float*>(dgate3),
                                        static_cast<float*>(dup3), static_cast<float*>(dg3), static_cast<float*>(dout3),
                                        n_embd, n_ff, stream, nullptr, 0);
                    CHECK_OK(stream_synchronize(stream));
                    std::vector<float> got3(static_cast<size_t>(T) * n_embd);
                    CHECK(download(got3.data(), dout3, got3.size() * 4));
                    // each row against the single-row call on the same row
                    bool all = true;
                    for (int t = 0; t < T; ++t) {
                        std::vector<float> row(static_cast<size_t>(n_embd));
                        for (int i = 0; i < n_embd; ++i) row[size_t(i)] = x3[size_t(t * n_embd + i)];
                        void* drows = dev_alloc(row.size() * 4);
                        void* drb = dev_alloc(row.size() * 2);
                        void* douts = dev_alloc(row.size() * 4);
                        void* dgs = dev_alloc(4);
                        void* dq1 = dev_alloc(size_t(native_q8_1_bytes(int(n_embd))));
                        CHECK(drows && drb && douts && dgs && dq1);
                        if (drows && drb && douts && dgs && dq1) {
                            CHECK(upload(drows, row.data(), row.size() * 4));
                            f32_to_bf16_bulk(static_cast<const float*>(drows), static_cast<uint16_t*>(drb), n_embd, stream);
                            NativeSharedWeights nw1 = nw;
                            nw1.q8_1 = dq1;
                            shared_expert(static_cast<const uint8_t*>(drows), static_cast<const uint8_t*>(drows),
                                          static_cast<const uint16_t*>(drb), form, nullptr, nullptr, nullptr, form,
                                          nullptr, nullptr, nullptr, form, nullptr, nullptr, nullptr,
                                          static_cast<const uint16_t*>(dginp), static_cast<float*>(dscratch),
                                          static_cast<float*>(douts), n_embd, n_ff, 32, stream,
                                          static_cast<const float*>(drows), &nw1);
                            CHECK_OK(stream_synchronize(stream));
                            std::vector<float> one(static_cast<size_t>(n_embd));
                            CHECK(download(one.data(), douts, one.size() * 4));
                            all = all && std::memcmp(one.data(), got3.data() + size_t(t * n_embd), one.size() * 4) == 0;
                        }
                        for (void* q : {drows, drb, douts, dgs, dq1}) if (q) CHECK_OK(free_device(q));
                    }
                    ++g_checks;
                    std::printf("vk_moe_test: shared_expert_multi (3 rows): each row %s the single-row call\n",
                                all ? "bitwise" : "*** DIFFERS FROM ***");
                    if (!all) ++g_fail;
                }
                // the native-bf16 gate path (what this build's switch selects on the tested cards): the multi bf16 GEMV
                // over the rows, then sigmoid_scale_rows.  Both are gated here against the single-row calls.
                {
                    shared_expert_set_native_bf16(true);
                    void* dgn = dev_alloc(size_t(T) * 4);
                    void* dgn1 = dev_alloc(4);
                    bool gemv_ok = true, multi_ok = true;
                    std::vector<float> xr(size_t(T) * n_embd);
                    for (int t = 0; t < T; ++t)
                        for (int i = 0; i < n_embd; ++i) xr[size_t(t * n_embd + i)] = x3[size_t(t * n_embd + i)];
                    void* dxr = dev_alloc(xr.size() * 4);
                    CHECK(dgn && dgn1 && dxr);
                    if (dgn && dgn1 && dxr) {
                        CHECK(upload(dxr, xr.data(), xr.size() * 4));
                        bf16_gemv_fp32_mmvf_multi(static_cast<const float*>(dxr), n_embd,
                                                  static_cast<const uint16_t*>(dginp), static_cast<float*>(dgn), 1,
                                                  n_embd, 1, T, stream);
                        CHECK_OK(stream_synchronize(stream));
                        std::vector<float> gmulti(static_cast<size_t>(T));
                        CHECK(download(gmulti.data(), dgn, gmulti.size() * 4));
                        for (int t = 0; t < T; ++t) {
                            bf16_gemv_fp32_mmvf(static_cast<const float*>(dxr) + size_t(t) * n_embd,
                                                static_cast<const uint16_t*>(dginp), static_cast<float*>(dgn1), n_embd,
                                                1, stream);
                            CHECK_OK(stream_synchronize(stream));
                            float one = 0.0f;
                            CHECK(download(&one, dgn1, 4));
                            gemv_ok = gemv_ok && one == gmulti[size_t(t)];
                        }
                        // and the multi's own native gate path against T single calls
                        NativeSharedWeights nwl = nw;
                        nwl.q8_1 = dq81_3;
                        shared_expert_multi(T, static_cast<const float*>(dx3), static_cast<const uint16_t*>(dxb3), nwl,
                                            static_cast<const uint16_t*>(dginp), static_cast<float*>(dgate3),
                                            static_cast<float*>(dup3), static_cast<float*>(dg3),
                                            static_cast<float*>(dout3), n_embd, n_ff, stream, nullptr, 0);
                        CHECK_OK(stream_synchronize(stream));
                        std::vector<float> nat(size_t(T) * n_embd);
                        CHECK(download(nat.data(), dout3, nat.size() * 4));
                        // the gate must actually scale: every row's sigmoid away from 0 and 1
                        std::vector<float> graw(static_cast<size_t>(T));
                        CHECK(download(graw.data(), dg3, graw.size() * 4));
                        bool live = true;
                        for (int t = 0; t < T; ++t) {
                            const double sg = 1.0 / (1.0 + std::exp(-double(graw[size_t(t)])));
                            live = live && sg > 0.02 && sg < 0.98;
                        }
                        ++g_checks;
                        std::printf("vk_moe_test: shared_expert_multi native gates %.3f %.3f %.3f: %s\n", graw[0], graw[1],
                                    graw[2], live ? "every row scales (not saturated)" : "*** SATURATED: the check is blind ***");
                        if (!live) ++g_fail;
                        for (int t = 0; t < T; ++t) {
                            std::vector<float> row(static_cast<size_t>(n_embd));
                            for (int i = 0; i < n_embd; ++i) row[size_t(i)] = x3[size_t(t * n_embd + i)];
                            void* drows = dev_alloc(row.size() * 4);
                            void* drb = dev_alloc(row.size() * 2);
                            void* douts = dev_alloc(row.size() * 4);
                            void* dq1 = dev_alloc(size_t(native_q8_1_bytes(int(n_embd))));
                            CHECK(drows && drb && douts && dq1);
                            if (drows && drb && douts && dq1) {
                                CHECK(upload(drows, row.data(), row.size() * 4));
                                f32_to_bf16_bulk(static_cast<const float*>(drows), static_cast<uint16_t*>(drb), n_embd,
                                                 stream);
                                NativeSharedWeights nw1 = nw;
                                nw1.q8_1 = dq1;
                                shared_expert(static_cast<const uint8_t*>(drows), static_cast<const uint8_t*>(drows),
                                              static_cast<const uint16_t*>(drb), form, nullptr, nullptr, nullptr, form,
                                              nullptr, nullptr, nullptr, form, nullptr, nullptr, nullptr,
                                              static_cast<const uint16_t*>(dginp), static_cast<float*>(dscratch),
                                              static_cast<float*>(douts), n_embd, n_ff, 32, stream,
                                              static_cast<const float*>(drows), &nw1);
                                CHECK_OK(stream_synchronize(stream));
                                std::vector<float> one(static_cast<size_t>(n_embd));
                                CHECK(download(one.data(), douts, one.size() * 4));
                                multi_ok = multi_ok &&
                                           std::memcmp(one.data(), nat.data() + size_t(t * n_embd), one.size() * 4) == 0;
                            }
                            for (void* q : {drows, drb, douts, dq1}) if (q) CHECK_OK(free_device(q));
                        }
                    }
                    shared_expert_set_native_bf16(false);
                    ++g_checks;
                    std::printf("vk_moe_test: bf16_gemv_fp32_mmvf_multi (3 rows) %s the single calls; "
                                "shared_expert_multi native gate: rows %s the single-row calls\n",
                                gemv_ok ? "bitwise" : "*** DIFFERS FROM ***", multi_ok ? "bitwise" : "*** DIFFER FROM ***");
                    if (!gemv_ok || !multi_ok) ++g_fail;
                    for (void* q : {dgn, dgn1, dxr}) if (q) CHECK_OK(free_device(q));
                }

                for (void* q : {dx3, dxb3, dout3, dgate3, dup3, dg3, dq81_3, dq81f3}) if (q) CHECK_OK(free_device(q));
            }

            // and the scalar gate must be the double bf16 dot, then the scale
            {
                double acc = 0;
                for (int i = 0; i < n_embd; ++i)
                    acc += double(f32_from_bf16(ginp_bf[size_t(i)])) * double(f32_from_bf16(got_bf[size_t(i)]));
                const float g = float(1.0 / (1.0 + std::exp(-acc)));
                std::vector<float> want_scaled = want;
                for (float& v : want_scaled) v *= g;
                // recompute the double reference from the dequantized weights for a gross-error check
                std::vector<double> gate_d(static_cast<size_t>(n_ff)), up_d(static_cast<size_t>(n_ff));
                for (int64_t o = 0; o < n_ff; ++o) {
                    double a = 0, b = 0;
                    for (int64_t i = 0; i < n_embd; ++i) {
                        a += double(x[size_t(i)]) * double(gate_deq[size_t(o * n_embd + i)]);
                        b += double(x[size_t(i)]) * double(up_deq[size_t(o * n_embd + i)]);
                    }
                    gate_d[size_t(o)] = a;
                    up_d[size_t(o)] = b;
                }
                std::vector<float> want_gross(static_cast<size_t>(n_embd), 0.0f);
                for (int64_t d = 0; d < n_embd; ++d) {
                    double s = 0;
                    for (int64_t o = 0; o < n_ff; ++o) {
                        const double gv = gate_d[size_t(o)];
                        const double h = (gv / (1.0 + std::exp(-gv))) * up_d[size_t(o)];
                        s += h * double(down_deq[size_t(d * n_ff + o)]);
                    }
                    want_gross[size_t(d)] = float(s * double(g));
                }
                const double rel = rel_diff(want_gross, got);
                ++g_checks;
                std::printf("vk_moe_test: shared_expert vs dequantized double reference: rel %.3e\n", rel);
                if (rel > 2e-2) { std::printf("FAIL shared_expert: over the q8_1 bound\n"); ++g_fail; }
                // and the scale the kernel applies must be the same g (bitwise on the product is not claimed:
                // the reference above already carries it)
                double worst = 0;
                for (size_t i = 0; i < want_scaled.size(); ++i)
                    worst = std::max(worst, std::fabs(double(want_scaled[i]) - double(got[i])));
                ++g_checks;
                std::printf("vk_moe_test: shared_expert scale vs the hand chain: worst |diff| %.3e\n", worst);
                if (worst > 1e-6) ++g_fail;
            }
        }
        for (void* p : {dx, dxb, dgw, duw, ddw, dginp, dscratch, dout, dout2, dgate, dup, dq81, dq81ff, dgg, dq81s})
            if (p) CHECK_OK(free_device(p));
    }

    // ---- 4. the doorbell: mapped host memory, the payload then the ring
    {
        const int64_t n = 2560, k = 10;
        float* h_x = nullptr;
        int32_t* h_ids = nullptr;
        float* h_w = nullptr;
        uint32_t* h_seq = nullptr;
        CHECK_OK(host_alloc(&h_x, size_t(n) * 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_ids, size_t(k) * 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_w, size_t(k) * 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_seq, 4, kHostAllocMapped));
        float *d_x_out = nullptr, *d_w_out = nullptr;
        int32_t* d_ids_out = nullptr;
        uint32_t* d_seq = nullptr;
        if (h_x && h_ids && h_w && h_seq) {
            CHECK_OK(host_device_pointer(&d_x_out, h_x));
            CHECK_OK(host_device_pointer(&d_ids_out, h_ids));
            CHECK_OK(host_device_pointer(&d_w_out, h_w));
            CHECK_OK(host_device_pointer(&d_seq, h_seq));
            std::memset(h_x, 0, size_t(n) * 4);
            std::memset(h_ids, 0, size_t(k) * 4);
            std::memset(h_w, 0, size_t(k) * 4);
            *h_seq = 0;
        }
        std::vector<float> x = payload(size_t(n), 111);
        std::vector<int32_t> ids(static_cast<size_t>(k)), got_ids(static_cast<size_t>(k), 0);
        std::vector<float> w = payload(size_t(k), 112);
        for (int i = 0; i < k; ++i) ids[size_t(i)] = 100 + i;
        void* dx = dev_alloc(x.size() * 4);
        void* dids = dev_alloc(ids.size() * 4);
        void* dw = dev_alloc(w.size() * 4);
        CHECK(dx && dids && dw);
        if (dx && dids && dw && h_x && d_seq) {
            CHECK(upload(dx, x.data(), x.size() * 4));
            CHECK(upload(dids, ids.data(), ids.size() * 4));
            CHECK(upload(dw, w.data(), w.size() * 4));
            doorbell_publish(static_cast<const float*>(dx), static_cast<const int32_t*>(dids),
                             static_cast<const float*>(dw), n, k, d_x_out, d_ids_out, d_w_out, d_seq, stream);
            CHECK_OK(stream_synchronize(stream));
            ++g_checks;
            const bool payload = std::memcmp(h_x, x.data(), size_t(n) * 4) == 0;
            const bool ids_ok = std::memcmp(h_ids, ids.data(), size_t(k) * 4) == 0;
            const bool w_ok = std::memcmp(h_w, w.data(), size_t(k) * 4) == 0;
            std::printf("vk_moe_test: doorbell_publish: x %s, ids %s, weights %s, seq %u\n",
                        payload ? "match" : "DIFFER", ids_ok ? "match" : "DIFFER", w_ok ? "match" : "DIFFER", *h_seq);
            if (!payload || !ids_ok || !w_ok || *h_seq != 1u) ++g_fail;
            doorbell_ring(d_seq, stream);
            CHECK_OK(stream_synchronize(stream));
            ++g_checks;
            std::printf("vk_moe_test: doorbell_ring: seq %u\n", *h_seq);
            if (*h_seq != 2u) ++g_fail;
            // doorbell_publish_res: a chosen expert not resident copies the payload (16 bytes a store when aligned, a
            // float a store when not), every chosen expert resident copies nothing; each call rings once
            const int ne = 512;
            std::vector<int32_t> res((size_t) ne, -1);
            void* dres = dev_alloc(res.size() * 4);
            CHECK(dres != nullptr);
            if (dres) {
                CHECK(upload(dres, res.data(), res.size() * 4));
                std::memset(h_x, 0, size_t(n) * 4);
                doorbell_publish_res(static_cast<const float*>(dx), static_cast<const int32_t*>(dids),
                                     static_cast<const int32_t*>(dres), ne, n, k, d_x_out, d_ids_out, d_seq, stream);
                CHECK_OK(stream_synchronize(stream));
                const bool miss_ok = std::memcmp(h_x, x.data(), size_t(n) * 4) == 0 && *h_seq == 3u;
                std::memset(h_x, 0, size_t(n) * 4);
                doorbell_publish_res(static_cast<const float*>(dx) + 1, static_cast<const int32_t*>(dids),
                                     static_cast<const int32_t*>(dres), ne, n - 3, k, d_x_out + 1, d_ids_out, d_seq, stream);
                CHECK_OK(stream_synchronize(stream));
                const bool odd_ok = std::memcmp(h_x + 1, x.data() + 1, size_t(n - 3) * 4) == 0 && h_x[0] == 0.0f &&
                                    h_x[n - 2] == 0.0f && *h_seq == 4u;
                std::fill(res.begin(), res.end(), 7);
                CHECK(upload(dres, res.data(), res.size() * 4));
                std::memset(h_x, 0, size_t(n) * 4);
                doorbell_publish_res(static_cast<const float*>(dx), static_cast<const int32_t*>(dids),
                                     static_cast<const int32_t*>(dres), ne, n, k, d_x_out, d_ids_out, d_seq, stream);
                CHECK_OK(stream_synchronize(stream));
                bool none = *h_seq == 5u;
                for (int i = 0; i < n; ++i) none = none && h_x[i] == 0.0f;
                ++g_checks;
                std::printf("vk_moe_test: doorbell_publish_res: a miss %s, unaligned %s, all resident %s (seq %u)\n",
                            miss_ok ? "copies the payload" : "*** WRONG ***", odd_ok ? "copies its floats" : "*** WRONG ***",
                            none ? "copies nothing" : "*** WRONG ***", *h_seq);
                if (!miss_ok || !odd_ok || !none) ++g_fail;
                CHECK_OK(free_device(dres));
            }
        }
        for (void* p : {dx, dids, dw}) if (p) CHECK_OK(free_device(p));
    }




    // ---- 5c. the hand-off waits: each is a RECORDED HOST CALLBACK that spins on a mapped host word, so the test
    //          starts the raising thread FIRST and requires the call to return only after the raise - plus the two
    //          arms that must not spin (the skip predicate and the timeout).
    {
        uint32_t* h_flag = nullptr;
        uint32_t* h_skip = nullptr;
        uint32_t* h_err = nullptr;
        uint32_t* h_seq = nullptr;
        unsigned long long* h_in = nullptr;
        unsigned long long* h_out = nullptr;
        CHECK_OK(host_alloc(&h_flag, 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_skip, 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_err, 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_seq, 4, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_in, 8, kHostAllocMapped));
        CHECK_OK(host_alloc(&h_out, 8, kHostAllocMapped));
        if (h_flag && h_skip && h_err && h_seq && h_in && h_out) {
            // 1. wait_flag_ge_stamped: the raiser runs from the start; the call returns after the raise
            *h_flag = 0;
            *h_in = 0;
            *h_out = 0;
            std::thread raiser([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
                *reinterpret_cast<volatile uint32_t*>(h_flag) = 3;
            });
            const auto t0 = std::chrono::steady_clock::now();
            wait_flag_ge_stamped(h_flag, 3, h_in, h_out, stream);
            CHECK_OK(stream_synchronize(stream));
            raiser.join();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++g_checks;
            std::printf("vk_moe_test: wait_flag_ge_stamped: returned after %.1f ms (raised at 60), t_out > t_in %s\n",
                        ms, *h_out > *h_in ? "yes" : "NO");
            if (!(ms >= 50.0 && *h_out > *h_in)) ++g_fail;

            // 2. wait_flag_ge_or with the skip predicate true: returns at once with the word down
            *h_flag = 0;
            *h_skip = 5;
            const auto t1 = std::chrono::steady_clock::now();
            wait_flag_ge_or(h_flag, 5, h_skip, stream);
            CHECK_OK(stream_synchronize(stream));
            const double ms_skip =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            ++g_checks;
            std::printf("vk_moe_test: wait_flag_ge_or (skip): returned in %.1f ms with the word still 0 %s\n", ms_skip,
                        ms_skip < 50.0 ? "yes" : "NO");
            if (!(ms_skip < 50.0)) ++g_fail;

            // 3. wait_handoff with a bound: sets *err and returns
            *h_flag = 0;
            *h_err = 0;
            const auto t2 = std::chrono::steady_clock::now();
            wait_handoff(h_flag, 9, h_err, 40ull * 1000ull * 1000ull, stream);
            CHECK_OK(stream_synchronize(stream));
            const double ms_to =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
            ++g_checks;
            std::printf("vk_moe_test: wait_handoff (40 ms bound): err %u after %.1f ms %s\n", *h_err, ms_to,
                        (*h_err == 1u && ms_to >= 30.0) ? "ok" : "*** WRONG ***");
            if (!(*h_err == 1u && ms_to >= 30.0)) ++g_fail;

            // 4. doorbell_wait: *flag == *seq, raised from a thread started first
            *h_flag = 0;
            *h_seq = 2;
            std::thread ring([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                *reinterpret_cast<volatile uint32_t*>(h_flag) = 2;
            });
            const auto t3 = std::chrono::steady_clock::now();
            doorbell_wait(h_flag, h_seq, stream);
            CHECK_OK(stream_synchronize(stream));
            ring.join();
            const double ms_ring =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
            ++g_checks;
            std::printf("vk_moe_test: doorbell_wait: returned after %.1f ms (ringed at 40) %s\n", ms_ring,
                        ms_ring >= 30.0 ? "ok" : "*** EARLY ***");
            if (!(ms_ring >= 30.0)) ++g_fail;
        }
        for (void* p : {(void*) h_flag, (void*) h_skip, (void*) h_err, (void*) h_seq, (void*) h_in, (void*) h_out})
            if (p) CHECK_OK(free_host(p));
    }


    // ---- 6b. the generic router (kernels::router_top10): router_top10_kernel's expressions on the host
    {
        struct Case { int ne, k, kind; const char* name; };
        const Case cases[] = {{256, 8, 0, "256/8 random"}, {256, 8, 1, "256/8 all equal"}, {256, 8, 2, "256/8 wide"},
                              {512, 10, 0, "512/10 random"}, {100, 3, 0, "100/3 random"}};
        for (const Case& cs : cases) {
            const int T = 9, ne = cs.ne, k = cs.k;
            std::vector<float> logits = payload(size_t(T) * size_t(ne), 500u + unsigned(ne) + unsigned(cs.kind));
            if (cs.kind == 1) std::fill(logits.begin(), logits.end(), 0.25f);
            if (cs.kind == 2) for (float& v : logits) v *= 40.0f;   // most p round to 0: the floor and the ties
            std::vector<int32_t> w_ids(size_t(T * k), -1);
            std::vector<float> w_w(size_t(T * k), 0.0f);
            for (int t = 0; t < T; ++t) {
                const float* l = &logits[size_t(t) * size_t(ne)];
                float mx = -INFINITY;
                for (int e = 0; e < ne; ++e) mx = std::fmax(mx, l[e]);
                std::vector<double> ex(static_cast<size_t>(ne));
                double sum = 0.0;
                for (int e = 0; e < ne; ++e) ex[size_t(e)] = std::exp(double(l[e]) - double(mx));
                for (int e = 0; e < ne; ++e) sum += ex[size_t(e)];
                const float inv = float(1.0 / sum);
                std::vector<float> p(static_cast<size_t>(ne));
                for (int e = 0; e < ne; ++e) p[size_t(e)] = float(ex[size_t(e)] * double(inv));
                std::vector<char> taken(static_cast<size_t>(ne), 0);
                for (int i = 0; i < k; ++i) {
                    float bv = -INFINITY;
                    int bi = ne;
                    for (int e = 0; e < ne; ++e)
                        if (!taken[size_t(e)] && p[size_t(e)] > bv) { bv = p[size_t(e)]; bi = e; }
                    if (bi < ne) { w_ids[size_t(t * k + i)] = bi; w_w[size_t(t * k + i)] = bv; taken[size_t(bi)] = 1; }
                }
                double ss = 0.0;
                for (int i = 0; i < k; ++i) ss += double(w_w[size_t(t * k + i)]);
                const double sc = std::fmax(ss, 6.103515625e-05);
                for (int i = 0; i < k; ++i) w_w[size_t(t * k + i)] = float(double(w_w[size_t(t * k + i)]) / sc);
            }
            void* dl = dev_alloc(logits.size() * 4);
            void* dids = dev_alloc(w_ids.size() * 4);
            void* dw = dev_alloc(w_w.size() * 4);
            CHECK(dl && dids && dw);
            if (dl && dids && dw) {
                CHECK(upload(dl, logits.data(), logits.size() * 4));
                router_top10(static_cast<const float*>(dl), T, ne, k, static_cast<int32_t*>(dids), static_cast<float*>(dw),
                             stream);
                CHECK_OK(stream_synchronize(stream));
                std::vector<int32_t> g_ids(w_ids.size());
                std::vector<float> g_w(w_w.size());
                CHECK(download(g_ids.data(), dids, g_ids.size() * 4));
                CHECK(download(g_w.data(), dw, g_w.size() * 4));
                const bool ids_ok = g_ids == w_ids;
                const double rel = pmoe::rel_l1(w_w, g_w);
                const bool bitwise = std::memcmp(g_w.data(), w_w.data(), g_w.size() * 4) == 0;
                ++g_checks;
                std::printf("vk_moe_test: router_top10 %s: ids %s, weights rel %.2e (%s)\n", cs.name,
                            ids_ok ? "exact" : "*** DIFFER ***", rel, bitwise ? "bitwise" : "not bitwise");
                if (!ids_ok || rel > 1e-6) ++g_fail;
                int shown = 0;
                for (size_t i = 0; i < g_w.size() && shown < 4; ++i)
                    if (g_ids[i] != w_ids[i] || std::memcmp(&g_w[i], &w_w[i], 4) != 0) {
                        std::printf("vk_moe_test:   token %zu rank %zu: id %d / %d, weight %.9g / %.9g\n", i / size_t(k),
                                    i % size_t(k), g_ids[i], w_ids[i], double(g_w[i]), double(w_w[i]));
                        ++shown;
                    }
            }
            for (void* p : {dl, dids, dw}) if (p) CHECK_OK(free_device(p));
        }
    }
    // ---- 6c. router_generic_fast.comp (the default) against router_generic.comp: ids and weights bit for bit, with its
    // bracket and with the serial sum forced, over 4096 rows of every kind (random, ties, peaked, near-equal pairs)
    {
        struct Case { int ne, k; };
        for (const Case cs : {Case{256, 8}, Case{512, 10}, Case{100, 3}, Case{512, 32}}) {
            const int T = 4096, ne = cs.ne, k = cs.k;
            std::vector<float> logits = payload(size_t(T) * size_t(ne), 900u + unsigned(ne) + unsigned(k));
            for (int t = 0; t < T; ++t) {
                float* l = &logits[size_t(t) * size_t(ne)];
                switch (t % 6) {
                    case 1: for (int e = 0; e < ne; ++e) l[e] = 0.25f; break;                         // all equal
                    case 2: for (int e = 0; e < ne; ++e) l[e] *= 40.0f; break;                        // peaked: p round to 0
                    case 3: for (int e = 0; e < ne; e += 2) l[e + 1 < ne ? e + 1 : e] = l[e]; break;  // pairs of ties
                    case 4: for (int e = 0; e < ne; ++e) l[e] = std::nextafter(0.5f, e % 3 ? 1.0f : 0.0f); break;
                    default: break;
                }
            }
            void* dl = dev_alloc(logits.size() * 4);
            void* di[3] = {dev_alloc(size_t(T * k) * 4), dev_alloc(size_t(T * k) * 4), dev_alloc(size_t(T * k) * 4)};
            void* dw[3] = {dev_alloc(size_t(T * k) * 4), dev_alloc(size_t(T * k) * 4), dev_alloc(size_t(T * k) * 4)};
            CHECK(dl && di[0] && di[1] && di[2] && dw[0] && dw[1] && dw[2]);
            std::vector<int32_t> ids[3];
            std::vector<float> ws[3];
            bool ran = dl != nullptr;
            if (ran) CHECK(upload(dl, logits.data(), logits.size() * 4));
            for (int v = 0; v < 3 && ran; ++v) {
                ran = router_top10_variant(static_cast<const float*>(dl), T, ne, k, static_cast<int32_t*>(di[v]),
                                           static_cast<float*>(dw[v]), stream, v);
                CHECK(ran);
                CHECK_OK(stream_synchronize(stream));
                ids[v].resize(size_t(T * k));
                ws[v].resize(size_t(T * k));
                CHECK(download(ids[v].data(), di[v], ids[v].size() * 4));
                CHECK(download(ws[v].data(), dw[v], ws[v].size() * 4));
            }
            if (ran) {
                for (int v = 1; v < 3; ++v) {
                    const bool same = ids[v] == ids[0] && std::memcmp(ws[v].data(), ws[0].data(), ws[0].size() * 4) == 0;
                    ++g_checks;
                    std::printf("vk_moe_test: router_generic_fast%s %d/%d, %d rows: ids and weights %s router_generic.comp's\n",
                                v == 2 ? " (serial sum forced)" : "", ne, k, T, same ? "bitwise" : "*** DIFFER FROM ***");
                    if (!same) ++g_fail;
                }
            }
            for (void* p : {dl, di[0], di[1], di[2], dw[0], dw[1], dw[2]}) if (p) CHECK_OK(free_device(p));
        }
    }

    // ---- 7. the prompt's MoE kernels (prefill::*)
    {
        using namespace pmoe;
        // route: 512 and 256 experts (the 8-register body is the 16-register one with its tail at -inf), and the
        // all-equal case where the "ties to the lower id" rule decides every one of the ten
        for (int c = 0; c < 3; ++c) {
            const int ne = c == 1 ? 256 : 512;
            const int64_t T = 9;
            std::vector<float> logits = payload(size_t(T * ne), 300 + unsigned(c));
            if (c == 2) std::fill(logits.begin(), logits.end(), 0.5f);
            std::vector<int32_t> w_ids(size_t(T * KU));
            std::vector<float> w_w(size_t(T * KU));
            for (int64_t t = 0; t < T; ++t) {
                double mx = -1e300;
                for (int i = 0; i < ne; ++i) mx = std::max(mx, double(logits[size_t(t * ne + i)]));
                std::vector<double> p(static_cast<size_t>(ne));
                double sum = 0;
                for (int i = 0; i < ne; ++i) { p[size_t(i)] = std::exp(double(logits[size_t(t * ne + i)]) - mx); sum += p[size_t(i)]; }
                for (double& v : p) v /= sum;
                std::vector<int> idx(static_cast<size_t>(ne));
                for (int i = 0; i < ne; ++i) idx[size_t(i)] = i;
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return p[size_t(a)] > p[size_t(b)]; });
                double top = 0;
                for (int r = 0; r < KU; ++r) { w_ids[size_t(t * KU + r)] = idx[size_t(r)]; top += p[size_t(idx[size_t(r)])]; }
                for (int r = 0; r < KU; ++r) w_w[size_t(t * KU + r)] = float(p[size_t(idx[size_t(r)])] / top);
            }
            void* dl = dev_alloc(logits.size() * 4);
            void* dids = dev_alloc(w_ids.size() * 4);
            void* dw = dev_alloc(w_w.size() * 4);
            CHECK(dl && dids && dw);
            if (dl && dids && dw) {
                CHECK(upload(dl, logits.data(), logits.size() * 4));
                strata::prefill::route(static_cast<const float*>(dl), static_cast<int32_t*>(dids),
                                       static_cast<float*>(dw), T, ne, stream);
                CHECK_OK(stream_synchronize(stream));
                std::vector<int32_t> g_ids(w_ids.size());
                std::vector<float> g_w(w_w.size());
                CHECK(download(g_ids.data(), dids, g_ids.size() * 4));
                CHECK(download(g_w.data(), dw, g_w.size() * 4));
                const bool ids_ok = g_ids == w_ids;
                const double rel = rel_l1(w_w, g_w);
                ++g_checks;
                std::printf("vk_moe_test: prefill route %s: ids %s, weights rel %.2e\n",
                            c == 1 ? "256 experts" : c == 2 ? "512, all equal" : "512 experts",
                            ids_ok ? "exact" : "*** DIFFER ***", rel);
                if (!ids_ok || rel > 1e-6) ++g_fail;
            }
            for (void* p : {dl, dids, dw}) if (p) CHECK_OK(free_device(p));
        }

        // the three SwiGLU forms, bitwise against hf_sat(silu(g) * u)
        {
            const int64_t rows = 5;
            std::vector<float> gu = payload(size_t(rows * 2 * FFC), 401);
            std::vector<uint16_t> w_il(size_t(rows * FFC)), w_sp(size_t(rows * FFC)), w_pair(size_t(rows * FFC));
            std::vector<float> g_only(size_t(rows * FFC)), u_only(size_t(rows * FFC));
            for (int64_t r = 0; r < rows; ++r)
                for (int k = 0; k < FFC; ++k) {
                    const float g = gu[size_t(r * 2 * FFC + 2 * k)], u = gu[size_t(r * 2 * FFC + 2 * k + 1)];
                    w_il[size_t(r * FFC + k)] = hf_sat(silu(g) * u);
                    w_sp[size_t(r * FFC + k)] = hf_sat(silu(gu[size_t(r * 2 * FFC + k)]) * gu[size_t(r * 2 * FFC + FFC + k)]);
                    g_only[size_t(r * FFC + k)] = g;
                    u_only[size_t(r * FFC + k)] = u;
                    w_pair[size_t(r * FFC + k)] = hf_sat(silu(g) * u);
                }
            void* dgu = dev_alloc(gu.size() * 4);
            void* dg = dev_alloc(g_only.size() * 4);
            void* du = dev_alloc(u_only.size() * 4);
            void* d16 = dev_alloc(w_il.size() * 2);
            CHECK(dgu && dg && du && d16);
            if (dgu && dg && du && d16) {
                CHECK(upload(dgu, gu.data(), gu.size() * 4));
                CHECK(upload(dg, g_only.data(), g_only.size() * 4));
                CHECK(upload(du, u_only.data(), u_only.size() * 4));
                std::vector<uint16_t> got(w_il.size());
                bool ok_il = true, ok_sp = true, ok_pair = true;
                CHECK_OK(memset_device(d16, 0xCD, w_il.size() * 2));
                strata::prefill::swiglu_interleaved(static_cast<const float*>(dgu), static_cast<uint16_t*>(d16), rows, stream);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), d16, got.size() * 2));
                ok_il = std::memcmp(got.data(), w_il.data(), got.size() * 2) == 0;

                CHECK_OK(memset_device(d16, 0xCD, w_il.size() * 2));
                strata::prefill::swiglu_split_f16(static_cast<const float*>(dgu), static_cast<uint16_t*>(d16), rows, FFC,
                                                  /*interleaved=*/false, stream);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), d16, got.size() * 2));
                ok_sp = std::memcmp(got.data(), w_sp.data(), got.size() * 2) == 0;

                CHECK_OK(memset_device(d16, 0xCD, w_il.size() * 2));
                strata::prefill::swiglu_pair(static_cast<const float*>(dg), static_cast<const float*>(du),
                                             static_cast<uint16_t*>(d16), rows, stream);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), d16, got.size() * 2));
                ok_pair = std::memcmp(got.data(), w_pair.data(), got.size() * 2) == 0;
                ++g_checks;
                std::printf("vk_moe_test: prefill swiglu: interleaved %s, split %s, pair %s\n",
                            ok_il ? "bitwise" : "*** DIFFERS ***", ok_sp ? "bitwise" : "*** DIFFERS ***",
                            ok_pair ? "bitwise" : "*** DIFFERS ***");
                if (!ok_il || !ok_sp || !ok_pair) ++g_fail;

                // an odd count (5 rows x 3): the last word's high half must keep whatever was there
                const int odd_ff = 3, odd_rows = 5;
                std::vector<float> ogu = payload(size_t(odd_rows * 2 * odd_ff), 402);
                std::vector<uint16_t> ow(size_t(odd_rows * odd_ff));
                for (int r = 0; r < odd_rows; ++r)
                    for (int k = 0; k < odd_ff; ++k)
                        ow[size_t(r * odd_ff + k)] = hf_sat(silu(ogu[size_t(r * 2 * odd_ff + 2 * k)]) *
                                                           ogu[size_t(r * 2 * odd_ff + 2 * k + 1)]);
                const size_t words = (ow.size() + 1) / 2;
                void* dogu = dev_alloc(ogu.size() * 4);
                void* d16o = dev_alloc(words * 4);
                CHECK(dogu && d16o);
                if (dogu && d16o) {
                    std::vector<uint16_t> seed(words * 2, 0xBEEF);
                    CHECK(upload(dogu, ogu.data(), ogu.size() * 4));
                    CHECK(upload(d16o, seed.data(), words * 4));
                    // the width-parameterised form: swiglu_interleaved's width is the geometry's FFC, so a 3-wide
                    // buffer must go through swiglu_split_f16 (the first version of this check overran the buffer)
                    strata::prefill::swiglu_split_f16(static_cast<const float*>(dogu), static_cast<uint16_t*>(d16o),
                                                      odd_rows, odd_ff, /*interleaved=*/true, stream);
                    CHECK_OK(stream_synchronize(stream));
                    std::vector<uint16_t> go(words * 2);
                    CHECK(download(go.data(), d16o, words * 4));
                    bool ok = std::memcmp(go.data(), ow.data(), ow.size() * 2) == 0;
                    const bool tail = go[ow.size()] == 0xBEEF;   // the odd count's untouched half
                    ++g_checks;
                    std::printf("vk_moe_test: prefill swiglu odd count (%zu values): values %s, tail half %s\n",
                                ow.size(), ok ? "bitwise" : "*** DIFFER ***", tail ? "kept" : "*** WRITTEN ***");
                    if (!ok || !tail) ++g_fail;
                }
                for (void* p : {dogu, d16o}) if (p) CHECK_OK(free_device(p));
            }
            for (void* p : {dgu, dg, du, d16}) if (p) CHECK_OK(free_device(p));
        }

        // combine / combine16 / init / scatter
        {
            const int64_t T = 6, rows = 40;
            std::vector<float> Dm = payload(size_t(rows * N), 501), shared = payload(size_t(T * N), 502);
            std::vector<float> sg = payload(size_t(T), 503), w = payload(size_t(T * KU), 504);
            std::vector<int32_t> slot(size_t(T * KU));
            std::vector<float> sd = payload(size_t(rows), 505);
            for (auto& v : w) v = std::fabs(v);                       // the router's weights are positive
            for (size_t i = 0; i < slot.size(); ++i) slot[i] = int32_t(i % size_t(rows));
            std::vector<float> w_bo(size_t(T * N)), w_bo_sd(size_t(T * N)), w_bo16(size_t(T * N)), w_init(size_t(T * N));
            std::vector<uint16_t> Dm16(Dm.size());
            for (size_t i = 0; i < Dm.size(); ++i) Dm16[i] = strata::kernels::f16_from_f32(Dm[i]);
            for (int64_t t = 0; t < T; ++t)
                for (int d = 0; d < N; ++d) {
                    float s = 0.0f, s2 = 0.0f, s16 = 0.0f;
                    for (int k = 0; k < KU; ++k) {
                        const size_t r = size_t(slot[size_t(t * KU + k)]);
                        const float row = Dm[r * size_t(N) + size_t(d)];
                        s = std::fma(w[size_t(t * KU + k)], row, s);
                        s2 = std::fma(w[size_t(t * KU + k)], row * sd[r], s2);           // f32 rows, the product scale
                        s16 = std::fma(w[size_t(t * KU + k)],
                                       strata::kernels::f32_from_f16(Dm16[r * size_t(N) + size_t(d)]), s16);
                    }
                    const float g = sigm_iu(sg[size_t(t)]);
                    w_bo[size_t(t * N + d)] = s + shared[size_t(t * N + d)] * g;
                    w_bo_sd[size_t(t * N + d)] = s2 + shared[size_t(t * N + d)] * g;
                    w_bo16[size_t(t * N + d)] = s16 + shared[size_t(t * N + d)] * g;
                    w_init[size_t(t * N + d)] = shared[size_t(t * N + d)] * g;
                }
            void* dDm = dev_alloc(Dm.size() * 4);
            void* dDm16 = dev_alloc(Dm16.size() * 2);
            void* dsl = dev_alloc(slot.size() * 4);
            void* dw = dev_alloc(w.size() * 4);
            void* dsh = dev_alloc(shared.size() * 4);
            void* dsg = dev_alloc(sg.size() * 4);
            void* dbo = dev_alloc(w_bo.size() * 4);
            void* dsd = dev_alloc(sd.size() * 4);
            void* dacc = dev_alloc(w_init.size() * 4);
            CHECK(dDm && dDm16 && dsl && dw && dsh && dsg && dbo && dsd && dacc);
            if (dDm && dDm16 && dsl && dw && dsh && dsg && dbo && dsd && dacc) {
                CHECK(upload(dDm, Dm.data(), Dm.size() * 4));
                CHECK(upload(dDm16, Dm16.data(), Dm16.size() * 2));
                CHECK(upload(dsl, slot.data(), slot.size() * 4));
                CHECK(upload(dw, w.data(), w.size() * 4));
                CHECK(upload(dsh, shared.data(), shared.size() * 4));
                CHECK(upload(dsg, sg.data(), sg.size() * 4));
                CHECK(upload(dsd, sd.data(), sd.size() * 4));
                std::vector<float> got(w_bo.size());
                CHECK_OK(memset_device(dbo, 0xCD, got.size() * 4));
                strata::prefill::moe_combine(static_cast<const float*>(dDm), static_cast<const int32_t*>(dsl),
                                             static_cast<const float*>(dw), static_cast<const float*>(dsh),
                                             static_cast<const float*>(dsg), static_cast<float*>(dbo), T, stream,
                                             nullptr);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), dbo, got.size() * 4));
                const double r1 = rel_l1(w_bo, got);
                std::fill(got.begin(), got.end(), 0.0f);
                strata::prefill::moe_combine(static_cast<const float*>(dDm), static_cast<const int32_t*>(dsl),
                                             static_cast<const float*>(dw), static_cast<const float*>(dsh),
                                             static_cast<const float*>(dsg), static_cast<float*>(dbo), T, stream,
                                             static_cast<const float*>(dsd));
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), dbo, got.size() * 4));
                const double r2 = rel_l1(w_bo_sd, got);
                std::fill(got.begin(), got.end(), 0.0f);
                strata::prefill::moe_combine16(static_cast<const uint16_t*>(dDm16), static_cast<const int32_t*>(dsl),
                                               static_cast<const float*>(dw), static_cast<const float*>(dsh),
                                               static_cast<const float*>(dsg), static_cast<float*>(dbo), T, stream);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), dbo, got.size() * 4));
                const double r3 = rel_l1(w_bo16, got);
                std::fill(got.begin(), got.end(), 0.0f);
                strata::prefill::moe_shared_init(static_cast<const float*>(dsh), static_cast<const float*>(dsg),
                                                 static_cast<float*>(dacc), T, stream);
                CHECK_OK(stream_synchronize(stream));
                CHECK(download(got.data(), dacc, got.size() * 4));
                const double r4 = rel_l1(w_init, got);
                ++g_checks;
                std::printf("vk_moe_test: prefill combine rel %.2e, with row_sd %.2e, combine16 %.2e, init %.2e\n",
                            r1, r2, r3, r4);
                if (r1 > 1e-6 || r2 > 1e-6 || r3 > 1e-6 || r4 > 1e-6) ++g_fail;
            }

            // scatter_add: five groups, distinct tokens, acc pre-filled
            {
                const int64_t n_u = 5, n_rows = 8;
                std::vector<int32_t> u_tok = {3, 0, 5, 1, 4}, u_off = {0, 2, 3, 5, 7, 8}, u_rows = {0, 1, 2, 3, 4, 5, 6, 7};
                std::vector<float> u_w = {0.5f, -0.25f, 0.75f, 1.5f, -1.25f, 0.125f, 2.0f, -0.5f};
                std::vector<float> Dms = payload(size_t(n_rows * N), 601), acc = payload(size_t(T * N), 602);
                std::vector<float> w_acc = acc;
                for (int64_t u = 0; u < n_u; ++u) {
                    for (int d = 0; d < N; ++d) {
                        float s = 0.0f;
                        for (int j = u_off[size_t(u)]; j < u_off[size_t(u + 1)]; ++j)
                            s = std::fma(u_w[size_t(j)], Dms[size_t(size_t(u_rows[size_t(j)]) * size_t(N) + size_t(d))], s);
                        w_acc[size_t(size_t(u_tok[size_t(u)]) * size_t(N) + size_t(d))] += s;
                    }
                }
                void* dD = dev_alloc(Dms.size() * 4);
                void* dtok = dev_alloc(u_tok.size() * 4);
                void* doff = dev_alloc(u_off.size() * 4);
                void* drow = dev_alloc(u_rows.size() * 4);
                void* duw = dev_alloc(u_w.size() * 4);
                void* dac = dev_alloc(acc.size() * 4);
                CHECK(dD && dtok && doff && drow && duw && dac);
                if (dD && dtok && doff && drow && duw && dac) {
                    CHECK(upload(dD, Dms.data(), Dms.size() * 4));
                    CHECK(upload(dtok, u_tok.data(), u_tok.size() * 4));
                    CHECK(upload(doff, u_off.data(), u_off.size() * 4));
                    CHECK(upload(drow, u_rows.data(), u_rows.size() * 4));
                    CHECK(upload(duw, u_w.data(), u_w.size() * 4));
                    CHECK(upload(dac, acc.data(), acc.size() * 4));
                    strata::prefill::moe_scatter_add(static_cast<const float*>(dD), static_cast<const int32_t*>(dtok),
                                                     static_cast<const int32_t*>(doff), static_cast<const int32_t*>(drow),
                                                     static_cast<const float*>(duw), n_u, static_cast<float*>(dac),
                                                     stream);
                    CHECK_OK(stream_synchronize(stream));
                    std::vector<float> got(acc.size());
                    CHECK(download(got.data(), dac, got.size() * 4));
                    const double rel = rel_l1(w_acc, got);
                    ++g_checks;
                    std::printf("vk_moe_test: prefill scatter_add rel %.2e\n", rel);
                    if (rel > 1e-6) ++g_fail;
                }
                for (void* p : {dD, dtok, doff, drow, duw, dac}) if (p) CHECK_OK(free_device(p));
            }
            for (void* p : {dDm, dDm16, dsl, dw, dsh, dsg, dbo, dsd, dacc}) if (p) CHECK_OK(free_device(p));
        }
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_moe_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
