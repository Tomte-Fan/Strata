// engine/vulkan/tests/vk_qdot_test.cpp - the i-quant dot test: the shaders/iq_dots.comp module
// against the stored CUDA reference digests of engine/src/split/tools/qdot_golden.txt.
//
// The inputs are drawn again here from the file's fixed seeds - qdot_golden.cuh's make_inputs ported to
// plain C++ (std::mt19937 in the identical draw order, an IEEE round-to-nearest-even f32->f16 replacing
// __float2half) - so every weight byte and activation byte reproduces the CUDA run's.  The input digest of
// each format (FNV-1a 64 over the weight bytes, then the q8_1 blocks) must equal the stored one: that
// proves the inputs match BEFORE any dot is judged.  Then the dots run on the device, one thread per dot
// in the golden decomposition (dot e = weight block e/per, iqs = vdr*(e%per)), and the digest of each
// 4096-dot group's float bits must equal the stored CUDA digest - bit for bit, not to a tolerance.  The
// file's digests came from qdot.cuh's dots, themselves checked bit for bit against ggml-cuda's vecdotq.cuh
// when the file was written (--write-golden refuses otherwise).
//
// Strata's Q2_0 (type 42) has no golden line - qdot.cuh does not carry it - so it is gated against a host
// transcription of the same CUDA source (iq_kernels.cu:90-108) with native little-endian loads: device vs
// host must agree bit for bit on every dot.  Both sides implement __byte_perm as PTX's prmt default mode
// (selector bit 3 replicates the picked byte's sign); the random inputs put the int16 qs reads in the
// negative range where bit 3 fires on the top selector nibble, which production weights (nibbles 0..3)
// never reach.  This gate pins shader-vs-host agreement; the CUDA-hardware reading of prmt is static
// analysis, not a measurement.
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "dense_host_dots.hpp"
#include "iq_host_dots.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;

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

// FNV-1a 64, the golden file's digest (qdot_golden.cuh fnv1a64).
static uint64_t fnv1a64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char* b = (const unsigned char*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// The f16 helpers, prmt / dp4a and the host dots live in iq_host_dots.hpp: the same reference the grouped
// test uses (transcribed from src/split/src/qdot.cuh, the source of the stored digests).
using namespace iqhost;

// ---- make_inputs (qdot_golden.cuh) ported ------------------------------------------------------------------
// The draw order IS the contract: one rng() a weight byte, then one per block for the d half (the file's
// h16 = {0}), then per q8_1 block 32 qs draws, then s, then d (s before d, as g++ drew them when the
// digests were written).  Both vectors carry 16 zero bytes of tail padding for the shader's word reads
// past the last block; the input digest runs over the unpadded sizes.
struct Inputs {
    std::vector<uint8_t> w;
    std::vector<uint8_t> y;                     // 36 B q8_1 blocks: d@0, s@2, qs@4
};

static Inputs make_inputs(int B, int nblocks, int yblocks, unsigned seed, const int* h16 = nullptr, int nh16 = 0) {
    std::mt19937 rng(seed);
    Inputs in;
    in.w.resize(size_t(nblocks) * B);
    for (auto& c : in.w) c = (unsigned char) rng();
    // qdot_golden.cuh's formats(): one finite half per listed byte offset, a block at a time (Q4_0/Q8_0/the i-quants
    // {0}, Q4_K/Q5_K {0, 2} = d and dmin, Q6_K {208})
    if (!h16) { static const int zero = 0; h16 = &zero; nh16 = 1; }
    for (int k = 0; k < nblocks; ++k)
        for (int j = 0; j < nh16; ++j) {
            const uint16_t h = (uint16_t) f32_to_f16((float) ((int) (rng() % 2001) - 1000) / 400.0f);
            std::memcpy(&in.w[size_t(k) * B + (size_t) h16[j]], &h, 2);
        }
    in.y.resize(size_t(yblocks) * 36, 0);
    for (int k = 0; k < yblocks; ++k) {
        uint8_t* blk = &in.y[size_t(k) * 36];
        for (int i = 0; i < 32; ++i) blk[4 + i] = (uint8_t) (int) (rng() % 255u - 127u);
        const float s = (float) ((int) (rng() % 200u) - 100);
        const float d = (float) (rng() % 1000u) / 500.0f;
        const uint16_t hd = (uint16_t) f32_to_f16(d), hs = (uint16_t) f32_to_f16(s);
        std::memcpy(blk + 0, &hd, 2);           // ds low half = d, high half = s (make_half2)
        std::memcpy(blk + 2, &hs, 2);
    }
    return in;
}

// ---- the stored CUDA digests (qdot_golden.txt, family cuda, the six formats the pack's experts use) ----
struct Fmt {
    const char* name;
    int id;                                     // the shader's push-constant format id (Strata type id)
    int B, nblocks, qk, per, vdr;
    unsigned seed;
    int ngroups;
    const int* h16;                             // the fp16 byte offsets qdot_golden.cuh draws per block
    int nh16;
    uint64_t in_digest;
    uint64_t out[32];                           // the group digests, file order
};
static const Fmt kFormats[] = {
    {"IQ4_NL", 20, 18, 32768, 32, 2, 2, 7, 16, nullptr, 0, 0xcf6a17d7de4a4932ull,
     {0x2b8a10a705fe2723ull, 0x17c787ea36d4d922ull, 0xbb7d7a9400ed150dull, 0xe7c56de3cda18e58ull,
      0xeb159c7e5343814eull, 0x8e9db8ca02c4dffeull, 0x5c24704ed13479caull, 0x2a3d2ba11b0d69c5ull,
      0x0647da80428d7b32ull, 0xce4b2fb871981778ull, 0xa7f2ff5352da1075ull, 0x1d182b90d97abdccull,
      0xb02a0e26a252a74bull, 0x0f4b0323642b84ebull, 0x88de9b2ef53c00f4ull, 0x6da4698d4f484f8aull}},
    {"IQ4_XS", 23, 136, 4096, 256, 8, 4, 8, 8, nullptr, 0, 0x7ddada4f1d35d60bull,
     {0x22538c765e66d6c6ull, 0x33befb53ef134350ull, 0x8da5e73008edbbbcull, 0xe4083e8ef9ebfd7cull,
      0x1e1522ef8f5144e8ull, 0x2d4e10d16782c0d6ull, 0x26e8c334922c0dadull, 0x1471ec7ee602a4e5ull}},
    {"IQ3_S", 21, 110, 4096, 256, 8, 2, 9, 8, nullptr, 0, 0x4cfabf483a4b5f80ull,
     {0x0326921591e91bcfull, 0x2899f0165625f42cull, 0x57faefd424bab5b6ull, 0xbaf75dede03cee7dull,
      0x363bfd4e5fcb72a8ull, 0xcc8e95b82dddb2b3ull, 0x7af5d40318492d9cull, 0xb466cc7dbd95ed42ull}},
    {"IQ3_XXS", 18, 98, 4096, 256, 8, 2, 10, 8, nullptr, 0, 0x4719005cba844795ull,
     {0xfaa38560ce986025ull, 0x2eda8c80b7cbbc6cull, 0x0ee9eda3d207aa1aull, 0xc5627b90b4650d9bull,
      0x9dd72e117519d78dull, 0xed85f948da6b086aull, 0xe21add473c5e859eull, 0xd3bb4a62659be1b8ull}},
    {"IQ2_S", 22, 82, 4096, 256, 8, 2, 11, 8, nullptr, 0, 0xd2dd05d2539f69baull,
     {0xb00252dd39116951ull, 0xe1be9ddf972c1900ull, 0x7d379814072f7595ull, 0xc314158164d2e952ull,
      0x5304faefe9ec463full, 0x3cc04d1bbd87317aull, 0x417f38472dae15e3ull, 0x84d10a31a2ebe405ull}},
    // the dense formats (native_mmvq's weights), qdot_golden.cuh formats() Q8_0/Q4_K/Q5_K/Q6_K
    {"Q8_0", 8, 34, 32768, 32, 4, 2, 3, 32, nullptr, 0, 0xfb3179333cdf9025ull,
     {0xbb69db58716f7d2dull, 0x0183d6beb0a32a5aull, 0xdc3e2231312fce0bull, 0xdedd35c5ec51ffa3ull,
      0x535d7ca918027b7full, 0xd6980f523537eb29ull, 0xb02d3a7500c72bb4ull, 0x35a3245d0e6561efull,
      0x54c8c4b0959e72b9ull, 0x0c200d6911abcf78ull, 0x3aa267e6ecf3bb67ull, 0x776645dfb6b46412ull,
      0xba08031872d6bfebull, 0x86ff16769117d8daull, 0x96e7bb9dc469e6f7ull, 0x2e0e4d9470849922ull,
      0x7c270bf5fa90e78cull, 0x54b44dc228325c33ull, 0x33edd651330dec94ull, 0xdc6d611e8ced9a99ull,
      0x028fa49796ecc899ull, 0xf7851432ed894790ull, 0xf314d5b0ccac8f45ull, 0x6f2853286f978286ull,
      0x3ef4e96062ba04d3ull, 0x6060982825bb953eull, 0xd4cbebf0ee2461bfull, 0x2c68ee71cf0866d8ull,
      0xedad45653e0c5ad8ull, 0xb2c368b9c4996387ull, 0xbd0819a85ec0339aull, 0x5cc7e81ba55fefaaull}},
    {"Q4_K", 12, 144, 4096, 256, 16, 2, 4, 16, nullptr, 2, 0x8e00419f20cf808eull,
     {0x8e9fa0b66d349d04ull, 0x7d866c903a2ba042ull, 0xf05194346f1edae2ull, 0x6a612235bb64a3a0ull,
      0x6e73f31f388c9d0dull, 0x8a23d78929f001ffull, 0x77ae819db5cf9445ull, 0x40aea64edddcd21cull,
      0xca05afbf3ee9840dull, 0x5d5a23ac3ad6be9eull, 0x4844b878757dad09ull, 0x30732e49df28e564ull,
      0xee800cbb3aeb2335ull, 0x7fba0e43d0d0fa41ull, 0x278711c1f95eddd2ull, 0x4b762cb79aa9191aull}},
    {"Q5_K", 13, 176, 4096, 256, 16, 2, 5, 16, nullptr, 2, 0x96be7dab555d3f8bull,
     {0x22293df560ee2dc3ull, 0xbba5b7e73d7e8f32ull, 0x1cc3093de3cbd277ull, 0xd5255c84f55bc386ull,
      0xd4e5ed7704155f29ull, 0x1ccf9a267ba9ed71ull, 0xfc0b0bc53c6afdd8ull, 0xb36651f6c7081cd8ull,
      0xf2bba916f949cc59ull, 0xa6a5646570930787ull, 0x97714888116f158dull, 0x64fb0db06207afe0ull,
      0x2a5cb51afe391d4eull, 0x84e56506a9780d1aull, 0xed41e7d16abe85f3ull, 0x458d76283885a302ull}},
    {"Q6_K", 14, 210, 4096, 256, 32, 1, 6, 32, nullptr, 1, 0x484dd58bc9672408ull,
     {0x1e8a20862639c445ull, 0xd6fe8f764406cc80ull, 0x2e09a08f7c32d932ull, 0x9c86cd6faeb56ca3ull,
      0xc943ed2c9cae383cull, 0xb06b75fd6dd83b82ull, 0xb9c68b53ef25c8adull, 0xf8232240ebbe061bull,
      0xabf82f95f99c66f3ull, 0x35b014d009e32384ull, 0x928e16a525710b69ull, 0x3a4092a64b783b0full,
      0x1156210e8553dc1eull, 0x74111ec27396e1e9ull, 0x9046caff13b742b2ull, 0x548e225f114a49deull,
      0x56b0ac2d1cfcadd5ull, 0x3f394f8b72628165ull, 0x15df5fca86eeba98ull, 0xe7d753173dbdcb34ull,
      0xb6ccc12390621fcdull, 0x6e32b8f6ddae93a8ull, 0x77b986d561422b98ull, 0x78beb325d363e865ull,
      0x7944eb4a350212ffull, 0xafe32be61ba6a47dull, 0x23aab0d4e571fb03ull, 0xe3dd89b880511e86ull,
      0x6563a60c7b7f7f08ull, 0x3e7b9c72c0db012cull, 0x4b2effd8ef9e6b48ull, 0x931871b870760653ull}},
};

// ---- the device run -----------------------------------------------------------------------------------------
struct Pc {
    int32_t fmt, per, vdr, nblocks;             // the shader's push block, word for word
    uint64_t w_addr, y_addr;                    // VkDeviceAddresses (the shader dereferences them)
};

static int shader_index(const char* base) {
    // STRATA_TEST_DOT4=1: the module's hardware-dot4 build (the one the expert kernels run where the device has it)
    const bool want4 = std::getenv("STRATA_TEST_DOT4") != nullptr;
    for (int i = 0; i < shader_count(); ++i)
        if (std::strcmp(shader_info(i).base, base) == 0 && shader_info(i).dot4_variant == want4) return i;
    return -1;
}

static uint32_t bits_of(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}

// one dot of a format on the host, with the given float combination (the dump mode's second opinion)
static float host_dot(const Fmt& f, const Inputs& in, int e, dense_host::Combine comb) {
    const int kbx = e / f.per, iqs = f.vdr * (e % f.per);
    switch (f.id) {
        case 8: return dense_host::dot_q8_0(in.w.data(), 0, in.y.data(), 0, kbx, iqs, comb);
        case 12: return dense_host::dot_q4_k(in.w.data(), 0, in.y.data(), 0, kbx, iqs, comb);
        case 13: return dense_host::dot_q5_k(in.w.data(), 0, in.y.data(), 0, kbx, iqs, comb);
        default: return dense_host::dot_q6_k(in.w.data(), 0, in.y.data(), 0, kbx, iqs, comb);
    }
}

// the shader's run: one dot per (kbx, iqs) of the format's decomposition
static std::vector<float> run_format(const Pipeline& p, const Fmt& f, Inputs& in) {
    in.w.resize(in.w.size() + 16, 0);           // tail padding: the shader reads whole words
    in.y.resize(in.y.size() + 16, 0);
    void* dw = nullptr;
    void* dy = nullptr;
    void* dd = nullptr;
    const int ndots = f.nblocks * f.per;
    std::vector<float> dots;
    CHECK_OK(malloc_device_raw(&dw, in.w.size()));
    CHECK_OK(malloc_device_raw(&dy, in.y.size()));
    CHECK_OK(malloc_device_raw(&dd, (size_t) ndots * 4));
    CHECK_OK(memcpy_sync(dw, in.w.data(), in.w.size(), kHostToDevice));
    CHECK_OK(memcpy_sync(dy, in.y.data(), in.y.size(), kHostToDevice));
    uint64_t wa = 0, ya = 0;
    if (!device_address(dw, &wa) || !device_address(dy, &ya)) {
        std::printf("FAIL device_address\n");
        free_device(dw); free_device(dy); free_device(dd);
        return dots;
    }
    const Pc pc{f.id, f.per, f.vdr, f.nblocks, wa, ya};
    const void* binds[1] = {dd};
    const Error e = dispatch(nullptr, p, &pc, sizeof pc, binds, 1, Grid{(uint32_t) ((ndots + 255) / 256), 1, 1},
                             Grid{256, 1, 1});
    if (e == kSuccess) CHECK_OK(stream_synchronize(nullptr));
    if (e == kSuccess) {
        dots.resize((size_t) ndots);
        CHECK_OK(memcpy_sync(dots.data(), dd, (size_t) ndots * 4, kDeviceToHost));
    } else {
        std::printf("FAIL dispatch -> Error %d\n", int(e));
    }
    free_device(dw);
    free_device(dy);
    free_device(dd);
    return dots;
}

// the fp16 byte offsets qdot_golden.cuh draws per block, by format id
static const int* h16_for(const Fmt& f, int& nh) {
    static const int kH16Q6K[1] = {208};
    static const int kH16DM[2] = {0, 2};
    nh = f.nh16;
    if (f.nh16 == 0) return nullptr;
    return f.id == 14 ? kH16Q6K : kH16DM;
}

// --host: run the five dense formats through tests/dense_host_dots.hpp and report which float combination
// reproduces the stored digests.  No device: this separates "the shader diverges" from "the transcription does".
static int host_mode() {
    for (const Fmt& f : kFormats) {
        if (f.id != 8 && f.id != 12 && f.id != 13 && f.id != 14) continue;
        int nh = 0;
        const int* h16 = h16_for(f, nh);
        Inputs in = make_inputs(f.B, f.nblocks, f.nblocks * (f.qk / 32), f.seed, h16, nh);
        in.w.resize(in.w.size() + 16, 0);
        in.y.resize(in.y.size() + 16, 0);
        const int ndots = f.nblocks * f.per;
        for (int comb = 0; comb < 2; ++comb) {
            std::vector<float> dots((size_t) ndots);
            for (int e = 0; e < ndots; ++e) {
                const int kbx = e / f.per, iqs = f.vdr * (e % f.per);
                switch (f.id) {
                    case 8: dots[e] = dense_host::dot_q8_0(in.w.data(), 0, in.y.data(), 0, kbx, iqs, dense_host::Combine(comb)); break;
                    case 12: dots[e] = dense_host::dot_q4_k(in.w.data(), 0, in.y.data(), 0, kbx, iqs, dense_host::Combine(comb)); break;
                    case 13: dots[e] = dense_host::dot_q5_k(in.w.data(), 0, in.y.data(), 0, kbx, iqs, dense_host::Combine(comb)); break;
                    default: dots[e] = dense_host::dot_q6_k(in.w.data(), 0, in.y.data(), 0, kbx, iqs, dense_host::Combine(comb)); break;
                }
            }
            int bad = 0;
            for (int g = 0; g < f.ngroups; ++g) {
                const uint64_t d = fnv1a64(dots.data() + (size_t) g * 4096, 4096 * 4);
                if (d != f.out[g]) ++bad;
            }
            std::printf("host %-5s %-5s groups %d/%d match\n", f.name,
                        comb == 0 ? "plain" : "fma", f.ngroups - bad, f.ngroups);
        }
    }
    return 0;
}

// --dump <format>: device dots against the host transcription, dot by dot, with the float tail's inputs.  The
// first five mismatches of each variant are printed with the block's d/m/s halves so the rounding in question
// can be reproduced by hand.
static int dump_mode(const char* name) {
    const Fmt* f = nullptr;
    for (const Fmt& x : kFormats) if (std::strcmp(x.name, name) == 0) f = &x;
    if (!f) { std::printf("no such format: %s\n", name); return 1; }
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) { std::printf("SKIP (no device)\n"); return 77; }
    const int idx = shader_index("iq_dots");
    std::string err;
    const Pipeline p = pipeline_module(idx, err);
    if (!p) { std::printf("FAIL pipeline_module: %s\n", err.c_str()); return 1; }
    int nh = 0;
    const int* h16 = h16_for(*f, nh);
    Inputs in = make_inputs(f->B, f->nblocks, f->nblocks * (f->qk / 32), f->seed, h16, f->nh16);
    const std::vector<float> dots = run_format(p, *f, in);
    if (dots.empty()) return 1;
    for (int comb = 0; comb < 2; ++comb) {
        int bad = 0;
        for (int e = 0; e < (int) dots.size(); ++e) {
            const float h = host_dot(*f, in, e, dense_host::Combine(comb));
            if (std::memcmp(&h, &dots[(size_t) e], 4) != 0) {
                if (bad < 5) {
                    uint32_t hb = 0, db = 0;
                    std::memcpy(&hb, &h, 4);
                    std::memcpy(&db, &dots[(size_t) e], 4);
                    std::printf("  %-9s e %6d (kbx %5d iqs %2d) dev %08x host %08x\n",
                                comb == 0 ? "plain" : "fma", e, e / f->per,
                                f->vdr * (e % f->per), db, hb);
                }
                ++bad;
            }
        }
        std::printf("%-5s %-5s mismatching dots %d/%d\n", f->name, comb == 0 ? "plain" : "fma",
                    bad, (int) dots.size());
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--host") == 0) return host_mode();
    if (argc > 2 && std::strcmp(argv[1], "--dump") == 0) return dump_mode(argv[2]);
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_qdot_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_qdot_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    const int idx = shader_index("iq_dots");
    if (idx < 0) {
        std::printf("FAIL iq_dots is not in the embedded shader set\n");
        return 1;
    }
    std::string err;
    const Pipeline p = pipeline_module(idx, err);
    if (!p) {
        std::printf("FAIL pipeline_module(iq_dots): %s\n", err.c_str());
        return 1;
    }

    // ---- 1. the five golden formats: digests must equal the CUDA file's -----------------------------------
    for (const Fmt& f : kFormats) {
        int nh = 0;
        const int* h16 = h16_for(f, nh);
        Inputs in = make_inputs(f.B, f.nblocks, f.nblocks * (f.qk / 32), f.seed, h16, f.nh16);
        const uint64_t ind = fnv1a64(in.y.data(), in.y.size(), fnv1a64(in.w.data(), in.w.size()));
        if (ind != f.in_digest) {
            std::printf("FAIL %s input digest %016llx != stored %016llx (inputs do not reproduce the CUDA run)\n",
                        f.name, (unsigned long long) ind, (unsigned long long) f.in_digest);
            ++g_fail;
            continue;
        }
        ++g_checks;
        const std::vector<float> dots = run_format(p, f, in);
        if (dots.empty()) { ++g_fail; continue; }

        int bad = 0;
        for (int g = 0; g < f.ngroups; ++g) {
            const size_t g0 = (size_t) g * 4096;
            const uint64_t d = fnv1a64(dots.data() + g0, 4096 * 4);
            ++g_checks;
            if (d != f.out[g]) {
                ++bad;
                std::printf("FAIL %s group %d digest %016llx != cuda %016llx\n", f.name, g,
                            (unsigned long long) d, (unsigned long long) f.out[g]);
            }
        }
        if (bad) ++g_fail;
        std::printf("vk_qdot_test: %-8s %d dots, %2d groups, in-digest match, %s\n", f.name, (int) dots.size(), f.ngroups,
                    bad ? "DIGEST MISMATCH" : "all bit-exact vs cuda golden");
    }

    // ---- 2. Q2_0 (no golden line): device vs the host transcription of the same CUDA source ----------------
    {
        const int nblocks = 4096;
        Inputs in = make_inputs(18, nblocks, nblocks * 2, 12);
        in.w.resize(in.w.size() + 16, 0);
        in.y.resize(in.y.size() + 16, 0);
        const int ndots = nblocks * 2;          // per = 2, vdr = 1
        void* dw = nullptr;
        void* dy = nullptr;
        void* dd = nullptr;
        CHECK_OK(malloc_device_raw(&dw, in.w.size()));
        CHECK_OK(malloc_device_raw(&dy, in.y.size()));
        CHECK_OK(malloc_device_raw(&dd, (size_t) ndots * 4));
        CHECK_OK(memcpy_sync(dw, in.w.data(), in.w.size(), kHostToDevice));
        CHECK_OK(memcpy_sync(dy, in.y.data(), in.y.size(), kHostToDevice));
        uint64_t wa = 0, ya = 0;
        CHECK(device_address(dw, &wa) && device_address(dy, &ya));
        const Pc pc{42, 2, 1, nblocks, wa, ya};
        const void* binds[1] = {dd};
        CHECK_OK(dispatch(nullptr, p, &pc, sizeof pc, binds, 1, Grid{(uint32_t) ((ndots + 255) / 256), 1, 1},
                          Grid{256, 1, 1}));
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> dots((size_t) ndots);
        CHECK_OK(memcpy_sync(dots.data(), dd, (size_t) ndots * 4, kDeviceToHost));
        free_device(dw);
        free_device(dy);
        free_device(dd);

        int bad = 0, shown = 0;
        for (int e = 0; e < ndots; ++e) {
            const float want = dot_q2_0(in.w.data(), in.y.data(), e / 2, e % 2);
            uint32_t a, b;
            std::memcpy(&a, &dots[(size_t) e], 4);
            std::memcpy(&b, &want, 4);
            ++g_checks;
            if (a != b) {
                ++bad;
                if (shown++ < 8)
                    std::printf("FAIL q2_0 dot %d: device %08x != host %08x\n", e, a, b);
            }
        }
        if (bad) ++g_fail;
        std::printf("vk_qdot_test: %-8s %d dots vs host transcription: %s\n", "Q2_0", ndots,
                    bad ? "MISMATCH" : "all bit-exact");
    }

    // ---- 3. Q5_1 (the experts' Fmt<7>, iq_kernels.cu:521; the golden line is qdot.cuh's other form): device vs host
    {
        const int nblocks = 4096;
        static const int h16q51[2] = {0, 2};   // d and m
        Inputs in = make_inputs(24, nblocks, nblocks, 13, h16q51, 2);
        in.w.resize(in.w.size() + 16, 0);
        in.y.resize(in.y.size() + 16, 0);
        const int ndots = nblocks * 2;          // per = 2, vdr = 2
        void* dw = nullptr;
        void* dy = nullptr;
        void* dd = nullptr;
        CHECK_OK(malloc_device_raw(&dw, in.w.size()));
        CHECK_OK(malloc_device_raw(&dy, in.y.size()));
        CHECK_OK(malloc_device_raw(&dd, (size_t) ndots * 4));
        CHECK_OK(memcpy_sync(dw, in.w.data(), in.w.size(), kHostToDevice));
        CHECK_OK(memcpy_sync(dy, in.y.data(), in.y.size(), kHostToDevice));
        uint64_t wa = 0, ya = 0;
        CHECK(device_address(dw, &wa) && device_address(dy, &ya));
        const Pc pc{7, 2, 2, nblocks, wa, ya};
        const void* binds[1] = {dd};
        CHECK_OK(dispatch(nullptr, p, &pc, sizeof pc, binds, 1, Grid{(uint32_t) ((ndots + 255) / 256), 1, 1},
                          Grid{256, 1, 1}));
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> dots((size_t) ndots);
        CHECK_OK(memcpy_sync(dots.data(), dd, (size_t) ndots * 4, kDeviceToHost));
        free_device(dw);
        free_device(dy);
        free_device(dd);
        int bad = 0, shown = 0;
        for (int e = 0; e < ndots; ++e) {
            const float want = iqhost::dot_q5_1(in.w.data(), in.y.data(), e / 2, 2 * (e % 2));
            uint32_t a, b;
            std::memcpy(&a, &dots[(size_t) e], 4);
            std::memcpy(&b, &want, 4);
            ++g_checks;
            if (a != b) {
                ++bad;
                if (shown++ < 6) {
                    std::printf("FAIL q5_1 dot %d: device %08x (%g) != host %08x (%g); block", e, a, dots[(size_t) e], b, want);
                    for (int k = 0; k < 24; ++k) std::printf(" %02x", in.w[(size_t) (e / 2) * 24 + k]);
                    std::printf("\n");
                }
            }
        }
        if (bad) ++g_fail;
        std::printf("vk_qdot_test: %-8s %d dots vs host transcription: %s (%d differ)\n", "Q5_1", ndots,
                    bad ? "MISMATCH" : "all bit-exact", bad);
    }

    std::printf("vk_qdot_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
