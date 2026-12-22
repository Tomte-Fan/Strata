// vk-bench-fused: GPU time of the prompt path's fused experts (fused::group + experts_native: iq_mmq_h11's modes 2
// and 3) at a prompt chunk's shapes, and a hash of their outputs (H and Dm) so two builds can be compared bit for bit.
//
//   vk-bench-fused TOKENS GU_TYPE D_TYPE [REPS] [PER_LAUNCH]
//
// Distinct random blobs for all 512 experts (bytes & 0x3F: finite FP16 scales), random activations, k = 10 distinct
// experts a token with a skew toward a few hot ones (as a real routing), the launches PER_LAUNCH experts each (the
// prompt walk's batch: a third of the staging ring, 128 by default).  Prints the GPU time of the products per call
// (min and median over REPS), and FNV-1a hashes of H's q8_1 rows and Dm's rows.  BENCH_EMBD / BENCH_FF: other shapes.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

using namespace strata::gpu;
namespace fused = strata::prefill::fused;

static void* dev(size_t bytes) {
    void* p = nullptr;
    if (malloc_device_raw(&p, std::max<size_t>(bytes, 256)) != kSuccess) {
        std::printf("vk-bench-fused: no device memory for %zu bytes\n", bytes);
        std::exit(1);
    }
    return p;
}

static uint64_t fnv(const unsigned char* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: vk-bench-fused TOKENS GU_TYPE D_TYPE [REPS] [PER_LAUNCH]\n");
        return 2;
    }
    const int tokens = std::atoi(argv[1]), gu_t = std::atoi(argv[2]), d_t = std::atoi(argv[3]);
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    const int per = argc > 5 ? std::min(std::atoi(argv[5]), fused::kMaxBatch) : 128;
    const int n_embd = std::getenv("BENCH_EMBD") ? std::atoi(std::getenv("BENCH_EMBD")) : 2560;
    const int n_ff = std::getenv("BENCH_FF") ? std::atoi(std::getenv("BENCH_FF")) : 640;
    const int NE = 512, K = 10;
    void* probe = nullptr;
    if (malloc_device_raw(&probe, 256) != kSuccess) {
        std::printf("vk-bench-fused: no Vulkan device\n");
        return 77;
    }
    free_device(probe);
    if (!fused::native_supported(gu_t, d_t)) {
        std::printf("vk-bench-fused: pair %d / %d not on the fused kernels here\n", gu_t, d_t);
        return 77;
    }
    const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(gu_t, d_t, n_embd, n_ff);
    std::mt19937 rng(12345u);
    const int64_t n = (int64_t) tokens * K;
    std::vector<int32_t> ids((size_t) n);
    for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < K; ++j) {
            int32_t e;
            bool dup;
            do {
                e = (rng() % 8 == 0) ? int32_t(rng() % 32) : int32_t(rng() % NE);
                dup = false;
                for (int q = 0; q < j; ++q) dup = dup || ids[(size_t) t * K + q] == e;
            } while (dup);
            ids[(size_t) t * K + j] = e;
        }
    std::vector<unsigned char> hb((size_t) NE * L.bytes);
    for (auto& b : hb) b = (unsigned char) (rng() & 0x3F);
    std::vector<float> hx((size_t) tokens * n_embd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : hx) v = nd(rng);
    void* blobs = dev(hb.size());
    memcpy_sync(blobs, hb.data(), hb.size(), kHostToDevice);
    void* dx = dev(hx.size() * 4);
    memcpy_sync(dx, hx.data(), hx.size() * 4, kHostToDevice);
    void* dids = dev((size_t) n * 4);
    memcpy_sync(dids, ids.data(), (size_t) n * 4, kHostToDevice);
    void* xa = dev(fused::act_bytes(tokens, n_embd));
    void* scratch = dev(fused::group_bytes(n, NE));
    void* slot = dev((size_t) n * 4);
    void* src = dev((size_t) n * 4);
    const size_t hbytes = fused::act_bytes(n, n_ff);
    void* ha = dev(hbytes);
    void* dm = dev((size_t) n * n_embd * 4);
    Stream s = nullptr;
    stream_create(&s, 0);
    fused::quantize_act_native((const float*) dx, tokens, n_embd, xa, s);
    fused::group((const int32_t*) dids, n, K, NE, scratch, (int32_t*) slot, (int32_t*) src, s);
    const fused::NativeGeom g{gu_t, d_t, L.gu_row, L.d_row, L.up_off, L.down_off};
    auto call = [&] {
        for (int e0 = 0; e0 < NE; e0 += per) {
            fused::Batch b;
            b.e0 = e0;
            b.e1 = std::min(NE, e0 + per);
            for (int e = b.e0; e < b.e1; ++e) b.blob[e - b.e0] = (const uint8_t*) blobs + (size_t) e * L.bytes;
            fused::experts_native(b, g, NE, n, scratch, xa, (const int32_t*) src, ha, (float*) dm, s);
        }
    };
    fused::want_dm_f16(std::getenv("BENCH_DM16") != nullptr);   // BENCH_DM16: Dm's rows as FP16 (STRATA_PF_DM16's form)
    call();   // warm (pipelines)
    stream_synchronize(s);
    Event a = nullptr, z = nullptr;
    event_create(&a);
    event_create(&z);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        event_record(a, s);
        call();
        event_record(z, s);
        stream_synchronize(s);
        float t = 0;
        event_elapsed_ms(&t, a, z);
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    // the rows in (token, k) pair order: the grouping's row order within an expert is not fixed (atomics), slot is
    std::vector<unsigned char> h0(hbytes), d0((size_t) n * n_embd * 4), hh(hbytes), hd((size_t) n * n_embd * 4);
    std::vector<int32_t> hslot((size_t) n);
    memcpy_sync(h0.data(), ha, h0.size(), kDeviceToHost);
    memcpy_sync(d0.data(), dm, d0.size(), kDeviceToHost);
    memcpy_sync(hslot.data(), slot, (size_t) n * 4, kDeviceToHost);
    const size_t hrow = hbytes / (size_t) n, drow = (size_t) n_embd * 4;
    for (int64_t i = 0; i < n; ++i) {
        std::memcpy(&hh[(size_t) i * hrow], &h0[(size_t) hslot[(size_t) i] * hrow], hrow);
        std::memcpy(&hd[(size_t) i * drow], &d0[(size_t) hslot[(size_t) i] * drow], drow);
    }
    const double flop = 2.0 * (double) n * ((double) n_embd * 2 * n_ff + (double) n_ff * n_embd);
    std::printf("vk-bench-fused: gu %d down %d, %d tokens x %d, %d a launch: min %.3f ms median %.3f ms (%.1f TFLOP/s); "
                "hash H %016llx Dm %016llx\n",
                gu_t, d_t, tokens, K, per, ms.front(), ms[ms.size() / 2], flop / (ms.front() * 1e-3) / 1e12,
                (unsigned long long) fnv(hh.data(), hh.size()), (unsigned long long) fnv(hd.data(), hd.size()));
    stream_destroy(s);
    for (void* p : {blobs, dx, dids, xa, scratch, slot, src, ha, dm}) free_device(p);
    return 0;
}
