// engine/vulkan/tests/vk_kv_test.cpp - the int8 KV cache test: src/engine/kv_q8.cpp (shaders/kv_q8.comp)
// against a host transcription of kernels/cuda/kv_q8.cu.
//
// What is checked, and why each one is a gate rather than a smoke:
//   1. append + read back, at the pack's geometry (2 KV heads, head_dim 256, page_size 4) and at the two
//      nearby shapes the shader also serves (page_size 1; head_dim 128).  Every code byte and every scale
//      half-word is compared BITWISE against the host transcription of the writer: max |x| over 64 values,
//      scale = f16(amax/127), quantize against the STORED scale, RNE, clamp.  The conversion is the engine's
//      own f16_bits.hpp, not a second implementation.
//   2. append in dispatch A and gather in dispatch B, the pair the canonical decode step makes - first on a
//      stream, then again captured into a graph and replayed.  The chiplet-coherence trap the expert port found (NAVI31
//      reading stale data between recorded commands) is exactly a producer and a consumer in separate
//      dispatches, so fusing them would not test it.
//   3. page arithmetic: kv_block_bytes (already ported, qsa_host.cpp) against the bytes the writer actually
//      produced, so the sizer and the writer cannot drift.
//   4. a digest of the device bytes is printed.  Run this binary on two cards with identical inputs;
//      the two digests are the cross-card byte comparison.  Both chips select the same int8 dot twin, so a
//      difference would be a bug, not a variant choice.
//   5. the pool's and the scratch's canary bytes are checked: a write past the block or past the selected
//      width is caught here rather than by a later decode step.
//   6. the verify window's multi-cell append (kv_append_q8_steps) is T tokens in one launch, compared bitwise with T single
//      calls, through a captured graph, and with one non-resident page so exactly those tokens write nothing.
//
// The host reference is the CUDA formula, written with the same float operations.  CUDA's __float2int_rn is
// round-to-nearest-even; std::nearbyint with the default rounding mode is that operation.
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/f16_bits.hpp"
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

namespace {

constexpr uint8_t kCanary = 0xA5;

// deterministic, finite, signed; every value has a magnitude of 1..7 (the model's activations are O(1)).
// `mul` puts the two fp16 scale regimes in reach: 3e-8 makes amax/127 underflow to a zero, 3e-6 lands in the
// half-subnormal range, where the scale is a nonzero subnormal and the codes are still ~127.
void fill_cur(std::vector<float>& v, unsigned seed, float mul) {
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0; i < v.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float unit = float(s >> 8) / float(1u << 24);
        v[i] = (unit * 2.0f - 1.0f) * (1.0f + float(i % 7)) * mul;
    }
}

// ---- the host transcription of kv_q8.cu ---------------------------------------------------------------

struct Pools {
    std::vector<int8_t> k_q, v_q;            // (rows, head_dim)
    std::vector<uint16_t> k_scale, v_scale;  // (rows, groups)
    size_t rows = 0, groups = 0, head_dim = 0;

    void reset(const QsaShapes& s, int pages) {
        rows = size_t(pages) * size_t(s.n_head_kv) * size_t(s.page_size);
        groups = size_t(s.head_dim) / KV_Q8_GROUP;
        head_dim = size_t(s.head_dim);
        k_q.assign(rows * head_dim, int8_t(0));
        v_q.assign(rows * head_dim, int8_t(0));
        k_scale.assign(rows * groups, uint16_t(0));
        v_scale.assign(rows * groups, uint16_t(0));
    }
};

// kv_q8.cu's kv_append_q8_kernel, one cell.
void ref_append(Pools& p, const QsaShapes& s, const std::vector<int32_t>& table, int pos,
                const std::vector<float>& kcur, const std::vector<float>& vcur) {
    const int page = table[size_t(pos) / size_t(s.page_size)];
    if (page < 0) return;
    const int groups = int(s.head_dim / KV_Q8_GROUP);
    for (int is_v = 0; is_v < 2; ++is_v) {
        const std::vector<float>& cur = is_v ? vcur : kcur;
        for (int h = 0; h < int(s.n_head_kv); ++h) {
            const size_t row = (size_t(page) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.page_size) +
                               size_t(pos) % size_t(s.page_size);
            for (int g = 0; g < groups; ++g) {
                const size_t base = size_t(h) * size_t(s.head_dim) + size_t(g) * KV_Q8_GROUP;
                float amax = 0.0f;
                for (int t = 0; t < KV_Q8_GROUP; ++t) amax = std::fmax(amax, std::fabs(cur[base + size_t(t)]));
                const uint16_t sbits = f16_from_f32(amax / 127.0f);
                const float sf = f32_from_f16(sbits);
                (is_v ? p.v_scale : p.k_scale)[row * size_t(groups) + size_t(g)] = sbits;
                for (int t = 0; t < KV_Q8_GROUP; ++t) {
                    int q = 0;
                    if (sf > 0.0f) {
                        q = int(std::nearbyint(cur[base + size_t(t)] / sf));   // __float2int_rn
                        q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    }
                    (is_v ? p.v_q : p.k_q)[row * size_t(s.head_dim) + size_t(g) * KV_Q8_GROUP + size_t(t)] =
                        int8_t(q);
                }
            }
        }
    }
}

// kv_q8.cu's kv_gather_q8_kernel, the selected cells only.
void ref_gather(const Pools& p, const QsaShapes& s, const std::vector<int32_t>& table,
                const std::vector<int32_t>& ids, int n_ids, std::vector<uint16_t>& k_out,
                std::vector<uint16_t>& v_out) {
    const int groups = int(s.head_dim / KV_Q8_GROUP);
    const int per = int(s.head_dim / 4);
    for (int id = 0; id < n_ids; ++id) {
        const int cell = ids[size_t(id)];
        const int page = table[size_t(cell) / size_t(s.page_size)];
        for (int h = 0; h < int(s.n_head_kv); ++h) {
            const size_t row = (size_t(page) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.page_size) +
                               size_t(cell) % size_t(s.page_size);
            for (int q4 = 0; q4 < per; ++q4) {
                const int d = q4 * 4;
                const size_t sc = row * size_t(groups) + size_t(d) / KV_Q8_GROUP;
                const float ks = f32_from_f16(p.k_scale[sc]);
                const float vs = f32_from_f16(p.v_scale[sc]);
                for (int j = 0; j < 4; ++j) {
                    const size_t dst = (size_t(id) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.head_dim) +
                                       size_t(d + j);
                    k_out[dst] = f16_from_f32(float(p.k_q[row * size_t(s.head_dim) + size_t(d + j)]) * ks);
                    v_out[dst] = f16_from_f32(float(p.v_q[row * size_t(s.head_dim) + size_t(d + j)]) * vs);
                }
            }
        }
    }
}

// ---- q4_0 and the Hadamard rotation (kv_q4.cu) -------------------------------------------------------------

// fwht256_kernel's warp: 1/16 first, the low five index bits across 32 lanes, the high three across the eight
// registers.  The lane exchange is CUDA's `__shfl_xor_sync` pairing, step for step.
void ref_fwht256(float* row) {
    float v[8][32];
    for (int i = 0; i < 8; ++i)
        for (int l = 0; l < 32; ++l) v[i][l] = row[i * 32 + l] * 0.0625f;
    for (int h = 1; h < 32; h <<= 1) {
        float nv[8][32];
        for (int i = 0; i < 8; ++i)
            for (int l = 0; l < 32; ++l) {
                const float self = v[i][l], other = v[i][l ^ h];
                nv[i][l] = (l & h) == 0 ? self + other : other - self;
            }
        std::memcpy(v, nv, sizeof v);
    }
    for (int h = 32; h < 256; h <<= 1) {
        const int step = h / 32;
        for (int j = 0; j < 8; j += 2 * step)
            for (int k = 0; k < step; ++k)
                for (int l = 0; l < 32; ++l) {
                    const float a = v[j + k][l], b = v[j + k + step][l];
                    v[j + k][l] = a + b;
                    v[j + k + step][l] = a - b;
                }
    }
    for (int i = 0; i < 8; ++i)
        for (int l = 0; l < 32; ++l) row[i * 32 + l] = v[i][l];
}

// q4_group (kv_q4.cu:75): the tie-broken (largest |x|, then largest value) amax butterfly over 32 simulated
// lanes, d = mval / -8, q = trunc(fma(x, 1/d, 8.5)) clamped, and the nibble pair for lane j < 16.
void ref_q4_group(const float* x, uint16_t* d_bits, uint8_t* codes) {
    float amax[32], mval[32];
    for (int l = 0; l < 32; ++l) { amax[l] = std::fabs(x[l]); mval[l] = x[l]; }
    for (int o = 16; o > 0; o >>= 1) {
        float na[32], nm[32];
        for (int l = 0; l < 32; ++l) {
            const float a = amax[l ^ o], v = mval[l ^ o];
            if (a > amax[l] || (a == amax[l] && v > mval[l])) { na[l] = a; nm[l] = v; }
            else { na[l] = amax[l]; nm[l] = mval[l]; }
        }
        std::memcpy(amax, na, sizeof amax);
        std::memcpy(mval, nm, sizeof mval);
    }
    const float d = mval[0] / -8.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int l = 0; l < 32; ++l) {
        int q = int(std::fmaf(x[l], inv, 8.5f));   // __float2int_rz: truncation
        codes[l] = uint8_t(q < 0 ? 0 : (q > 15 ? 15 : q));
    }
    *d_bits = f16_from_f32(d);
}

struct PoolsQ4 {
    std::vector<uint8_t> k, v;   // [page][kv_head][page_size][head_dim/32] blocks of 18 bytes
    size_t rows = 0, per_row = 0;
    void reset(const QsaShapes& s, int pages) {
        rows = size_t(pages) * size_t(s.n_head_kv) * size_t(s.page_size);
        per_row = size_t(s.head_dim / QK4_0) * sizeof(block_q4_0);
        k.assign(rows * per_row, 0);
        v.assign(rows * per_row, 0);
    }
};

void ref_append_q4(PoolsQ4& p, const QsaShapes& s, const std::vector<int32_t>& table, int pos,
                   const std::vector<float>& kcur, const std::vector<float>& vcur) {
    const int page = table[size_t(pos) / size_t(s.page_size)];
    if (page < 0) return;
    const int blocks = int(s.head_dim / QK4_0);
    for (int is_v = 0; is_v < 2; ++is_v) {
        const std::vector<float>& cur = is_v ? vcur : kcur;
        for (int h = 0; h < int(s.n_head_kv); ++h) {
            const size_t row = (size_t(page) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.page_size) +
                               size_t(pos) % size_t(s.page_size);
            for (int b = 0; b < blocks; ++b) {
                float x[32];
                for (int t = 0; t < 32; ++t) x[t] = cur[size_t(h) * size_t(s.head_dim) + size_t(b) * 32 + size_t(t)];
                uint16_t dbits = 0;
                uint8_t codes[32];
                ref_q4_group(x, &dbits, codes);
                const size_t base = row * p.per_row + size_t(b) * sizeof(block_q4_0);
                (is_v ? p.v : p.k)[base + 0] = uint8_t(dbits & 0xFFu);
                (is_v ? p.v : p.k)[base + 1] = uint8_t(dbits >> 8);
                for (int j = 0; j < 16; ++j)
                    (is_v ? p.v : p.k)[base + 2 + size_t(j)] = uint8_t(codes[j] | (codes[j + 16] << 4));
            }
        }
    }
}

void ref_gather_q4(const PoolsQ4& p, const QsaShapes& s, const std::vector<int32_t>& table,
                   const std::vector<int32_t>& ids, int n_ids, std::vector<uint16_t>& k_out,
                   std::vector<uint16_t>& v_out) {
    const int blocks = int(s.head_dim / QK4_0);
    for (int id = 0; id < n_ids; ++id) {
        const int cell = ids[size_t(id)];
        const int page = table[size_t(cell) / size_t(s.page_size)];
        for (int h = 0; h < int(s.n_head_kv); ++h) {
            const size_t row = (size_t(page) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.page_size) +
                               size_t(cell) % size_t(s.page_size);
            for (int b = 0; b < blocks; ++b) {
                const size_t base = row * p.per_row + size_t(b) * sizeof(block_q4_0);
                const float kd = f32_from_f16(uint16_t(p.k[base] | (p.k[base + 1] << 8)));
                const float vd = f32_from_f16(uint16_t(p.v[base] | (p.v[base + 1] << 8)));
                for (int t = 0; t < 32; ++t) {
                    const size_t byte = base + 2 + size_t(t < 16 ? t : t - 16);
                    const int kq = int(t < 16 ? (p.k[byte] & 0x0F) : (p.k[byte] >> 4)) - 8;
                    const int vq = int(t < 16 ? (p.v[byte] & 0x0F) : (p.v[byte] >> 4)) - 8;
                    const size_t dst = (size_t(id) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.head_dim) +
                                       size_t(b) * 32 + size_t(t);
                    k_out[dst] = f16_from_f32(float(kq) * kd);
                    v_out[dst] = f16_from_f32(float(vq) * vd);
                }
            }
        }
    }
}

// ---- device plumbing ----------------------------------------------------------------------------------

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    if (malloc_device_raw(&p, bytes) != kSuccess) return nullptr;
    return p;
}

bool upload(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kHostToDevice) == kSuccess;
}

bool download(void* dst, const void* src, size_t bytes) {
    return memcpy_sync(dst, src, bytes, kDeviceToHost) == kSuccess;
}

// compare bytes and name the first difference
bool same_bytes(const char* what, const uint8_t* got, const uint8_t* expect, size_t n) {
    ++g_checks;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] == expect[i]) continue;
        std::printf("FAIL %s: byte %zu is 0x%02x, reference 0x%02x\n", what, i, unsigned(got[i]),
                    unsigned(expect[i]));
        ++g_fail;
        return false;
    }
    return true;
}

bool is_canary(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i] != kCanary) return false;
    return true;
}

// FNV-1a, printed for the cross-card comparison (gate 4)
uint64_t digest(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Device {
    void* k_q = nullptr;
    void* v_q = nullptr;
    void* k_scale = nullptr;
    void* v_scale = nullptr;
    void* table = nullptr;
    void* step = nullptr;
    void* ids = nullptr;
    void* kcur = nullptr;
    void* vcur = nullptr;
    void* k_scratch = nullptr;
    void* v_scratch = nullptr;
    size_t k_bytes = 0, v_bytes = 0, ks_bytes = 0, vs_bytes = 0, ksc_bytes = 0, vsc_bytes = 0;

    ~Device() {
        for (void* p : {k_q, v_q, k_scale, v_scale, table, step, ids, kcur, vcur, k_scratch, v_scratch})
            if (p) (void) free_device(p);
    }
};

// one geometry: write every cell, then run append+gather twice (direct, and the same pair as a graph)
void run_case(const char* name, QsaShapes s, int pages, const std::vector<int32_t>& table, unsigned seed) {
    const int cells = pages * int(s.page_size);
    const int groups = int(s.head_dim / KV_Q8_GROUP);
    const size_t nvk = size_t(s.n_head_kv) * size_t(s.head_dim);

    Device d;
    d.k_bytes = size_t(pages) * size_t(s.n_head_kv) * size_t(s.page_size) * size_t(s.head_dim);
    d.v_bytes = d.k_bytes;
    d.ks_bytes = size_t(pages) * size_t(s.n_head_kv) * size_t(s.page_size) * size_t(groups) * 2;
    d.vs_bytes = d.ks_bytes;
    d.k_q = dev_alloc(d.k_bytes + 64);
    d.v_q = dev_alloc(d.v_bytes + 64);
    d.k_scale = dev_alloc(d.ks_bytes + 64);
    d.v_scale = dev_alloc(d.vs_bytes + 64);
    d.table = dev_alloc(table.size() * 4);
    d.step = dev_alloc(qsa_step_bytes());
    d.kcur = dev_alloc(nvk * 4);
    d.vcur = dev_alloc(nvk * 4);
    CHECK(d.k_q && d.v_q && d.k_scale && d.v_scale && d.table && d.step && d.kcur && d.vcur);
    if (!(d.k_q && d.v_q && d.k_scale && d.v_scale && d.table && d.step && d.kcur && d.vcur)) return;

    // poison the pools (and the 64-byte canary after each), then write every cell
    CHECK_OK(memset_device(d.k_q, kCanary, d.k_bytes + 64));
    CHECK_OK(memset_device(d.v_q, kCanary, d.v_bytes + 64));
    CHECK_OK(memset_device(d.k_scale, kCanary, d.ks_bytes + 64));
    CHECK_OK(memset_device(d.v_scale, kCanary, d.vs_bytes + 64));
    CHECK(upload(d.table, table.data(), table.size() * 4));

    Pools ref;
    ref.reset(s, pages);
    std::vector<float> kcur(nvk), vcur(nvk);
    int32_t host_step[kStepCount] = {};
    for (int pos = 0; pos < cells; ++pos) {
        const float kmul = pos == cells - 1 ? 3e-8f : (pos == cells - 2 ? 3e-6f : 1.0f);
        fill_cur(kcur, seed + unsigned(pos) * 2u + 1u, kmul);
        fill_cur(vcur, seed + unsigned(pos) * 2u + 2u, 1.0f);
        if (pos == cells - 1)   // one all-zero block: amax == 0, sf == 0, every code 0
            for (size_t i = 0; i < size_t(s.head_dim); ++i) kcur[i] = 0.0f;
        qsa_step_fill(host_step, pos, s);
        CHECK(upload(d.step, host_step, qsa_step_bytes()));
        CHECK(upload(d.kcur, kcur.data(), nvk * 4));
        CHECK(upload(d.vcur, vcur.data(), nvk * 4));
        kv_append_q8_step(static_cast<int8_t*>(d.k_q), static_cast<int8_t*>(d.v_q),
                          static_cast<uint16_t*>(d.k_scale), static_cast<uint16_t*>(d.v_scale),
                          static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.step),
                          static_cast<const float*>(d.kcur), static_cast<const float*>(d.vcur), s, nullptr,
                          nullptr);   // the engine's default: no KV streaming host mirror
        ref_append(ref, s, table, pos, kcur, vcur);
    }

    // gate 1: the whole pool, bitwise, plus the canaries.  The digests below are of the DEVICE bytes.
    std::vector<uint8_t> got(d.k_bytes + 64), want(d.k_bytes + 64, 0);
    std::memcpy(want.data(), ref.k_q.data(), ref.k_q.size());
    CHECK(download(got.data(), d.k_q, got.size()));
    char what[160];
    std::snprintf(what, sizeof what, "%s append K codes", name);
    same_bytes(what, got.data(), want.data(), d.k_bytes);
    CHECK(is_canary(got.data() + d.k_bytes, 64));
    const uint64_t dig_kq = digest(got.data(), d.k_bytes);

    want.assign(d.v_bytes + 64, 0);
    std::memcpy(want.data(), ref.v_q.data(), ref.v_q.size());
    CHECK(download(got.data(), d.v_q, got.size()));
    std::snprintf(what, sizeof what, "%s append V codes", name);
    same_bytes(what, got.data(), want.data(), d.v_bytes);
    CHECK(is_canary(got.data() + d.v_bytes, 64));
    const uint64_t dig_vq = digest(got.data(), d.v_bytes);

    want.assign(d.ks_bytes + 64, 0);
    std::memcpy(want.data(), ref.k_scale.data(), ref.k_scale.size() * 2);
    CHECK(download(got.data(), d.k_scale, d.ks_bytes + 64));
    std::snprintf(what, sizeof what, "%s append K scales", name);
    same_bytes(what, got.data(), want.data(), d.ks_bytes);
    CHECK(is_canary(got.data() + d.ks_bytes, 64));
    const uint64_t dig_ks = digest(got.data(), d.ks_bytes);

    want.assign(d.vs_bytes + 64, 0);
    std::memcpy(want.data(), ref.v_scale.data(), ref.v_scale.size() * 2);
    CHECK(download(got.data(), d.v_scale, d.vs_bytes + 64));
    std::snprintf(what, sizeof what, "%s append V scales", name);
    same_bytes(what, got.data(), want.data(), d.vs_bytes);
    CHECK(is_canary(got.data() + d.vs_bytes, 64));
    const uint64_t dig_vs = digest(got.data(), d.vs_bytes);

    // gate 3: the sizer and the writer agree.  kv_block_bytes is one page of K and V together.
    const uint64_t per_page = kv_block_bytes(s, kKvInt8);
    CHECK(per_page == uint64_t(s.n_head_kv) * uint64_t(s.page_size) *
                            (uint64_t(s.head_dim) * 2 + uint64_t(groups) * 4));
    CHECK(per_page * uint64_t(pages) == uint64_t(d.k_bytes + d.v_bytes + d.ks_bytes + d.vs_bytes));

    // ---- gate 2: append and gather as two dispatches, then the same pair captured ----
    // A real decode step has ONE step buffer: pos = width - 1, n_kv = width, gather reads step[kStepWidth].
    std::vector<int32_t> ids;
    for (int c = 0; c < cells; ++c)
        if (c % 3 != 1 || c >= cells - 4) ids.push_back(c);
    if (int(ids.size()) > cells - 2) ids.resize(size_t(cells - 2));   // a width below the capacity
    const int n_ids = int(ids.size());
    qsa_step_fill(host_step, n_ids - 1, s);
    CHECK(upload(d.step, host_step, qsa_step_bytes()));
    // the step's pos is width - 1, so the append node re-writes THAT cell: put the cell's own K/V back in the
    // staging buffers (the loop above left the last cell's data there)
    fill_cur(vcur, seed + unsigned(n_ids - 1) * 2u + 2u, 1.0f);
    fill_cur(kcur, seed + unsigned(n_ids - 1) * 2u + 1u,
             n_ids - 1 == cells - 1 ? 3e-8f : (n_ids - 1 == cells - 2 ? 3e-6f : 1.0f));
    CHECK(upload(d.kcur, kcur.data(), nvk * 4));
    CHECK(upload(d.vcur, vcur.data(), nvk * 4));

    const size_t scratch_halves = size_t(cells) * size_t(s.n_head_kv) * size_t(s.head_dim);
    // what the width-sized launch writes; everything after it in the capacity-sized buffer stays poison
    const size_t written = size_t(n_ids) * size_t(s.n_head_kv) * size_t(s.head_dim) * 2;
    d.ksc_bytes = scratch_halves * 2;
    d.vsc_bytes = d.ksc_bytes;
    d.k_scratch = dev_alloc(d.ksc_bytes + 64);
    d.v_scratch = dev_alloc(d.vsc_bytes + 64);
    d.ids = dev_alloc(ids.size() * 4);
    CHECK(d.k_scratch && d.v_scratch && d.ids);
    if (!(d.k_scratch && d.v_scratch && d.ids)) return;
    CHECK(upload(d.ids, ids.data(), ids.size() * 4));

    std::vector<uint16_t> want_k(scratch_halves, 0), want_v(scratch_halves, 0);
    ref_gather(ref, s, table, ids, n_ids, want_k, want_v);

    auto poison_scratch = [&] {
        CHECK_OK(memset_device(d.k_scratch, kCanary, d.ksc_bytes + 64));
        CHECK_OK(memset_device(d.v_scratch, kCanary, d.vsc_bytes + 64));
    };
    auto read_scratch = [&](std::vector<uint8_t>& k, std::vector<uint8_t>& v) {
        k.assign(d.ksc_bytes + 64, 0);
        v.assign(d.vsc_bytes + 64, 0);
        CHECK(download(k.data(), d.k_scratch, k.size()));
        CHECK(download(v.data(), d.v_scratch, v.size()));
    };
    auto check_scratch = [&](const char* label, const std::vector<uint8_t>& k, const std::vector<uint8_t>& v) {
        std::vector<uint8_t> wk(scratch_halves * 2, 0), wv(scratch_halves * 2, 0);
        std::memcpy(wk.data(), want_k.data(), want_k.size() * 2);
        std::memcpy(wv.data(), want_v.data(), want_v.size() * 2);
        char w1[160], w2[160];
        std::snprintf(w1, sizeof w1, "%s gather K (%s)", name, label);
        std::snprintf(w2, sizeof w2, "%s gather V (%s)", name, label);
        same_bytes(w1, k.data(), wk.data(), written);
        same_bytes(w2, v.data(), wv.data(), written);
        // beyond the width the capacity-sized launch must write nothing (the selected tail stays poison)
        CHECK(is_canary(k.data() + written, d.ksc_bytes + 64 - written));
        CHECK(is_canary(v.data() + written, d.vsc_bytes + 64 - written));
    };

    Stream run = nullptr;
    CHECK_OK(stream_create(&run, 0));
    poison_scratch();
    kv_append_q8_step(static_cast<int8_t*>(d.k_q), static_cast<int8_t*>(d.v_q),
                      static_cast<uint16_t*>(d.k_scale), static_cast<uint16_t*>(d.v_scale),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.step),
                      static_cast<const float*>(d.kcur), static_cast<const float*>(d.vcur), s, run, nullptr);
    kv_gather_q8_step(static_cast<const int8_t*>(d.k_q), static_cast<const int8_t*>(d.v_q),
                      static_cast<const uint16_t*>(d.k_scale), static_cast<const uint16_t*>(d.v_scale),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.ids),
                      static_cast<const int32_t*>(d.step), cells, s,
                      static_cast<uint16_t*>(d.k_scratch), static_cast<uint16_t*>(d.v_scratch), run);
    CHECK_OK(stream_synchronize(run));

    std::vector<uint8_t> direct_k, direct_v;
    read_scratch(direct_k, direct_v);
    check_scratch("direct", direct_k, direct_v);

    // the same pair as a graph: append in node 0, gather in node 1; replayed after the scratch is poisoned.
    // The step buffer is uploaded OUTSIDE the capture (a decode step writes it once per token, before the
    // graph launch), so the replay reads width - 1 for both nodes.
    Stream cap = nullptr;
    CHECK_OK(stream_create(&cap, 0));
    CHECK_OK(begin_capture(cap));
    kv_append_q8_step(static_cast<int8_t*>(d.k_q), static_cast<int8_t*>(d.v_q),
                      static_cast<uint16_t*>(d.k_scale), static_cast<uint16_t*>(d.v_scale),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.step),
                      static_cast<const float*>(d.kcur), static_cast<const float*>(d.vcur), s, cap, nullptr);
    kv_gather_q8_step(static_cast<const int8_t*>(d.k_q), static_cast<const int8_t*>(d.v_q),
                      static_cast<const uint16_t*>(d.k_scale), static_cast<const uint16_t*>(d.v_scale),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.ids),
                      static_cast<const int32_t*>(d.step), cells, s,
                      static_cast<uint16_t*>(d.k_scratch), static_cast<uint16_t*>(d.v_scratch), cap);
    Graph g = nullptr;
    CHECK_OK(end_capture(cap, &g));
    size_t nodes = 0;
    CHECK_OK(graph_node_count(g, &nodes));
    CHECK(nodes == 2);
    GraphExec x = nullptr;
    CHECK_OK(graph_instantiate(&x, g));
    CHECK_OK(graph_upload(x, nullptr));
    poison_scratch();
    CHECK_OK(graph_launch(x, cap));
    CHECK_OK(stream_synchronize(cap));
    std::vector<uint8_t> graph_k, graph_v;
    read_scratch(graph_k, graph_v);
    check_scratch("graph", graph_k, graph_v);
    // the replay must produce the same bytes as the direct pair, not merely a plausible result
    CHECK(graph_k.size() == direct_k.size() && std::memcmp(graph_k.data(), direct_k.data(), direct_k.size()) == 0);
    CHECK(graph_v.size() == direct_v.size() && std::memcmp(graph_v.data(), direct_v.data(), direct_v.size()) == 0);

    CHECK_OK(graph_exec_destroy(x));
    CHECK_OK(graph_destroy(g));
    CHECK_OK(stream_destroy(cap));
    CHECK_OK(stream_destroy(run));

    // gate 4: the digest to compare across two cards (the device bytes, not the reference)
    std::printf("vk_kv_test: %s digest codes K %016llx V %016llx scales K %016llx V %016llx scratch K %016llx V %016llx\n",
                name, (unsigned long long) dig_kq, (unsigned long long) dig_vq,
                (unsigned long long) dig_ks, (unsigned long long) dig_vs,
                (unsigned long long) digest(direct_k.data(), written),
                (unsigned long long) digest(direct_v.data(), written));
}

// one q4_0 geometry: write every cell, check the packed bytes and their canaries, then gather a subset twice
void run_q4_case(const char* name, QsaShapes s, int pages, const std::vector<int32_t>& table, unsigned seed) {
    const int cells = pages * int(s.page_size);
    const int blocks = int(s.head_dim / QK4_0);
    const size_t nvk = size_t(s.n_head_kv) * size_t(s.head_dim);
    const size_t per_row = size_t(blocks) * sizeof(block_q4_0);
    const size_t bytes = size_t(pages) * size_t(s.n_head_kv) * size_t(s.page_size) * per_row;

    Device d;   // the q4 pools ride k_q/v_q; the rest of the record is shared with the q8 case
    d.k_bytes = bytes;
    d.v_bytes = bytes;
    d.k_q = dev_alloc(bytes + 64);
    d.v_q = dev_alloc(bytes + 64);
    d.table = dev_alloc(table.size() * 4);
    d.step = dev_alloc(qsa_step_bytes());
    d.kcur = dev_alloc(nvk * 4);
    d.vcur = dev_alloc(nvk * 4);
    CHECK(d.k_q && d.v_q && d.table && d.step && d.kcur && d.vcur);
    if (!(d.k_q && d.v_q && d.table && d.step && d.kcur && d.vcur)) return;

    CHECK_OK(memset_device(d.k_q, kCanary, bytes + 64));
    CHECK_OK(memset_device(d.v_q, kCanary, bytes + 64));
    CHECK(upload(d.table, table.data(), table.size() * 4));

    PoolsQ4 ref;
    ref.reset(s, pages);
    std::vector<float> kcur(nvk), vcur(nvk);
    int32_t host_step[kStepCount] = {};
    for (int pos = 0; pos < cells; ++pos) {
        const float kmul = pos == cells - 1 ? 3e-8f : (pos == cells - 2 ? 3e-6f : 1.0f);
        fill_cur(kcur, seed + unsigned(pos) * 2u + 1u, kmul);
        fill_cur(vcur, seed + unsigned(pos) * 2u + 2u, 1.0f);
        if (pos == cells - 1)   // one all-zero block: d == 0, every code 8 (the block's zero)
            for (size_t i = 0; i < size_t(32); ++i) kcur[i] = 0.0f;
        qsa_step_fill(host_step, pos, s);
        CHECK(upload(d.step, host_step, qsa_step_bytes()));
        CHECK(upload(d.kcur, kcur.data(), nvk * 4));
        CHECK(upload(d.vcur, vcur.data(), nvk * 4));
        kv_append_q4_step(static_cast<uint8_t*>(d.k_q), static_cast<uint8_t*>(d.v_q),
                          static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.step),
                          static_cast<const float*>(d.kcur), static_cast<const float*>(d.vcur), s, nullptr, nullptr);
        ref_append_q4(ref, s, table, pos, kcur, vcur);
    }

    // gate 1 for the q4 blocks: every packed byte, bitwise, plus the canaries
    std::vector<uint8_t> got(bytes + 64), want(bytes + 64, 0);
    std::memcpy(want.data(), ref.k.data(), ref.k.size());
    CHECK(download(got.data(), d.k_q, got.size()));
    char what[160];
    std::snprintf(what, sizeof what, "%s q4 append K blocks", name);
    same_bytes(what, got.data(), want.data(), bytes);
    CHECK(is_canary(got.data() + bytes, 64));
    const uint64_t dig_kq = digest(got.data(), bytes);

    want.assign(bytes + 64, 0);
    std::memcpy(want.data(), ref.v.data(), ref.v.size());
    CHECK(download(got.data(), d.v_q, got.size()));
    std::snprintf(what, sizeof what, "%s q4 append V blocks", name);
    same_bytes(what, got.data(), want.data(), bytes);
    CHECK(is_canary(got.data() + bytes, 64));
    const uint64_t dig_vq = digest(got.data(), bytes);

    // gate 3: one page of K and V is kv_block_bytes, and that is what the writer produced
    CHECK(kv_block_bytes(s, kKvQ4) == 2 * size_t(s.n_head_kv) * size_t(s.page_size) * per_row);
    CHECK(kv_block_bytes(s, kKvQ4) * uint64_t(pages) == uint64_t(2 * bytes));

    // gate 2: the pair as two dispatches, then the same pair as a captured graph
    std::vector<int32_t> ids;
    for (int c = 0; c < cells; ++c)
        if (c % 3 != 1 || c >= cells - 4) ids.push_back(c);
    if (int(ids.size()) > cells - 2) ids.resize(size_t(cells - 2));
    const int n_ids = int(ids.size());
    qsa_step_fill(host_step, n_ids - 1, s);
    CHECK(upload(d.step, host_step, qsa_step_bytes()));
    const float kmul = n_ids - 1 == cells - 1 ? 3e-8f : (n_ids - 1 == cells - 2 ? 3e-6f : 1.0f);
    fill_cur(kcur, seed + unsigned(n_ids - 1) * 2u + 1u, kmul);
    fill_cur(vcur, seed + unsigned(n_ids - 1) * 2u + 2u, 1.0f);
    CHECK(upload(d.kcur, kcur.data(), nvk * 4));
    CHECK(upload(d.vcur, vcur.data(), nvk * 4));

    const size_t scratch_halves = size_t(cells) * size_t(s.n_head_kv) * size_t(s.head_dim);
    const size_t written = size_t(n_ids) * size_t(s.n_head_kv) * size_t(s.head_dim) * 2;
    d.ksc_bytes = scratch_halves * 2;
    d.vsc_bytes = d.ksc_bytes;
    d.k_scratch = dev_alloc(d.ksc_bytes + 64);
    d.v_scratch = dev_alloc(d.vsc_bytes + 64);
    d.ids = dev_alloc(ids.size() * 4);
    CHECK(d.k_scratch && d.v_scratch && d.ids);
    if (!(d.k_scratch && d.v_scratch && d.ids)) return;
    CHECK(upload(d.ids, ids.data(), ids.size() * 4));

    std::vector<uint16_t> want_k(scratch_halves, 0), want_v(scratch_halves, 0);
    ref_gather_q4(ref, s, table, ids, n_ids, want_k, want_v);

    auto poison_scratch = [&] {
        CHECK_OK(memset_device(d.k_scratch, kCanary, d.ksc_bytes + 64));
        CHECK_OK(memset_device(d.v_scratch, kCanary, d.vsc_bytes + 64));
    };
    auto read_scratch = [&](std::vector<uint8_t>& k, std::vector<uint8_t>& v) {
        k.assign(d.ksc_bytes + 64, 0);
        v.assign(d.vsc_bytes + 64, 0);
        CHECK(download(k.data(), d.k_scratch, k.size()));
        CHECK(download(v.data(), d.v_scratch, v.size()));
    };
    auto check_scratch = [&](const char* label, const std::vector<uint8_t>& k, const std::vector<uint8_t>& v) {
        std::vector<uint8_t> wk(scratch_halves * 2, 0), wv(scratch_halves * 2, 0);
        std::memcpy(wk.data(), want_k.data(), want_k.size() * 2);
        std::memcpy(wv.data(), want_v.data(), want_v.size() * 2);
        char w1[160], w2[160];
        std::snprintf(w1, sizeof w1, "%s q4 gather K (%s)", name, label);
        std::snprintf(w2, sizeof w2, "%s q4 gather V (%s)", name, label);
        same_bytes(w1, k.data(), wk.data(), written);
        same_bytes(w2, v.data(), wv.data(), written);
        CHECK(is_canary(k.data() + written, d.ksc_bytes + 64 - written));
        CHECK(is_canary(v.data() + written, d.vsc_bytes + 64 - written));
    };

    Stream run = nullptr;
    CHECK_OK(stream_create(&run, 0));
    poison_scratch();
    kv_append_q4_step(static_cast<uint8_t*>(d.k_q), static_cast<uint8_t*>(d.v_q),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.step),
                      static_cast<const float*>(d.kcur), static_cast<const float*>(d.vcur), s, run, nullptr);
    kv_gather_q4_step(static_cast<const uint8_t*>(d.k_q), static_cast<const uint8_t*>(d.v_q),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.ids),
                      static_cast<const int32_t*>(d.step), cells, s,
                      static_cast<uint16_t*>(d.k_scratch), static_cast<uint16_t*>(d.v_scratch), run);
    CHECK_OK(stream_synchronize(run));

    std::vector<uint8_t> direct_k, direct_v;
    read_scratch(direct_k, direct_v);
    check_scratch("direct", direct_k, direct_v);

    Stream cap = nullptr;
    CHECK_OK(stream_create(&cap, 0));
    CHECK_OK(begin_capture(cap));
    kv_append_q4_step(static_cast<uint8_t*>(d.k_q), static_cast<uint8_t*>(d.v_q),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.step),
                      static_cast<const float*>(d.kcur), static_cast<const float*>(d.vcur), s, cap, nullptr);
    kv_gather_q4_step(static_cast<const uint8_t*>(d.k_q), static_cast<const uint8_t*>(d.v_q),
                      static_cast<const int32_t*>(d.table), static_cast<const int32_t*>(d.ids),
                      static_cast<const int32_t*>(d.step), cells, s,
                      static_cast<uint16_t*>(d.k_scratch), static_cast<uint16_t*>(d.v_scratch), cap);
    Graph g = nullptr;
    CHECK_OK(end_capture(cap, &g));
    size_t nodes = 0;
    CHECK_OK(graph_node_count(g, &nodes));
    CHECK(nodes == 2);
    GraphExec x = nullptr;
    CHECK_OK(graph_instantiate(&x, g));
    CHECK_OK(graph_upload(x, nullptr));
    poison_scratch();
    CHECK_OK(graph_launch(x, cap));
    CHECK_OK(stream_synchronize(cap));
    std::vector<uint8_t> graph_k, graph_v;
    read_scratch(graph_k, graph_v);
    check_scratch("graph", graph_k, graph_v);
    CHECK(graph_k.size() == direct_k.size() && std::memcmp(graph_k.data(), direct_k.data(), direct_k.size()) == 0);
    CHECK(graph_v.size() == direct_v.size() && std::memcmp(graph_v.data(), direct_v.data(), direct_v.size()) == 0);

    CHECK_OK(graph_exec_destroy(x));
    CHECK_OK(graph_destroy(g));
    CHECK_OK(stream_destroy(cap));
    CHECK_OK(stream_destroy(run));

    std::printf("vk_kv_test: %s digest q4 K %016llx V %016llx scratch K %016llx V %016llx\n", name,
                (unsigned long long) dig_kq, (unsigned long long) dig_vq,
                (unsigned long long) digest(direct_k.data(), written),
                (unsigned long long) digest(direct_v.data(), written));
}

// fwht256_cuda: bitwise against the warp transcription, out of place and in place, plus its self-inverse
// property (the transform is orthonormal; applying it twice returns the input to rounding)
void run_fwht_case() {
    const int rows = 3;
    std::vector<float> src(rows * 256, 0.0f);
    fill_cur(src, 77, 1.0f);
    std::vector<float> expect = src;
    for (int r = 0; r < rows; ++r) ref_fwht256(&expect[size_t(r) * 256]);

    void* dsrc = dev_alloc(src.size() * 4);
    void* ddst = dev_alloc(src.size() * 4);
    CHECK(dsrc && ddst);
    if (dsrc && ddst) {
        CHECK(upload(dsrc, src.data(), src.size() * 4));
        fwht256_cuda(static_cast<const float*>(dsrc), static_cast<float*>(ddst), rows, nullptr);
        std::vector<uint8_t> got(src.size() * 4), want(src.size() * 4);
        std::memcpy(want.data(), expect.data(), want.size());
        CHECK(download(got.data(), ddst, got.size()));
        same_bytes("fwht256 (out of place)", got.data(), want.data(), got.size());

        CHECK(upload(dsrc, src.data(), src.size() * 4));
        fwht256_cuda(static_cast<const float*>(dsrc), static_cast<float*>(dsrc), rows, nullptr);
        CHECK(download(got.data(), dsrc, got.size()));
        same_bytes("fwht256 (in place)", got.data(), want.data(), got.size());

        // H is orthonormal (scale 1/16), so H(H(x)) = x up to the transform's own rounding
        fwht256_cuda(static_cast<const float*>(dsrc), static_cast<float*>(dsrc), rows, nullptr);
        CHECK(download(got.data(), dsrc, got.size()));
        const float* back = reinterpret_cast<const float*>(got.data());
        float worst = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) worst = std::fmax(worst, std::fabs(back[i] - src[i]));
        CHECK(worst <= 1e-4f * 8.0f);
        std::printf("vk_kv_test: fwht256 round trip: worst |H(H(x)) - x| = %.3g\n", double(worst));
    }
    if (dsrc) CHECK_OK(free_device(dsrc));
    if (ddst) CHECK_OK(free_device(ddst));
}

// ---- gate 5: the ring's wrap ---------------------------------------------------------------------------

// kv_ring_table + kv_ring_restore across the ring's end, then a gather that reads both sides of the wrap.
// The pool is small here (n_slots = 4): the point is the run loop and the block->slot mapping, and the gather
// that consumes it.  The >16 GiB capacity run follows below and is skipped unless the card has the room.
void run_ring_gate(const QsaShapes& s) {
    const int n_slots = 4, n_blocks = 12;
    const int nh = int(s.n_head_kv), hd = int(s.head_dim), ps = int(s.page_size);
    const int groups = hd / KV_Q8_GROUP;
    const size_t codes = size_t(nh) * size_t(ps) * size_t(hd);       // bytes per block, one code array
    const size_t scales = size_t(nh) * size_t(ps) * size_t(groups);  // uint16 per block, one scale array
    CHECK(kv_block_bytes(s, kKvInt8) == 2 * codes + 2 * scales * 2);

    std::vector<int8_t> hk(size_t(n_blocks) * codes), hv(size_t(n_blocks) * codes);
    std::vector<uint16_t> hks(size_t(n_blocks) * scales), hvs(size_t(n_blocks) * scales);
    for (int b = 0; b < n_blocks; ++b) {
        for (size_t i = 0; i < codes; ++i) {
            hk[size_t(b) * codes + i] = int8_t(((unsigned(b) * 37u + unsigned(i) * 3u) & 0x7Fu) - 40);
            hv[size_t(b) * codes + i] = int8_t(((unsigned(b) * 53u + unsigned(i) * 5u) & 0x7Fu) - 40);
        }
        for (size_t i = 0; i < scales; ++i) {
            hks[size_t(b) * scales + i] = f16_from_f32(0.01f + 0.001f * float((b + int(i)) % 7));
            hvs[size_t(b) * scales + i] = f16_from_f32(0.02f + 0.001f * float((b + int(i)) % 5));
        }
    }

    void* dk = dev_alloc(size_t(n_slots) * codes);
    void* dv = dev_alloc(size_t(n_slots) * codes);
    void* dks = dev_alloc(size_t(n_slots) * scales * 2);
    void* dvs = dev_alloc(size_t(n_slots) * scales * 2);
    void* dtable = dev_alloc(size_t(n_blocks) * 4);
    CHECK(dk && dv && dks && dvs && dtable);
    if (dk && dv && dks && dvs && dtable) {
        std::vector<int32_t> table(size_t(n_blocks), -1);
        CHECK(upload(dtable, table.data(), table.size() * 4));
        kv_ring_table(static_cast<int32_t*>(dtable), n_blocks, n_slots, nullptr);
        CHECK(download(table.data(), dtable, table.size() * 4));
        bool tab_ok = true;
        for (int b = 0; b < n_blocks; ++b) tab_ok = tab_ok && table[size_t(b)] == b % n_slots;
        CHECK(tab_ok);

        const QsaAttnPools slots{nullptr, nullptr, static_cast<const int8_t*>(dk), static_cast<const int8_t*>(dv),
                                 static_cast<const uint16_t*>(dks), static_cast<const uint16_t*>(dvs), nullptr,
                                 nullptr, static_cast<const int32_t*>(dtable)};
        KvHostPools host;
        host.k_q = hk.data();
        host.v_q = hv.data();
        host.k_scale = hks.data();
        host.v_scale = hvs.data();
        // blocks 5..10, so the second run starts at slot 1 and stops at the ring's end before wrapping
        kv_ring_restore(slots, host, kKvInt8, 5, 11, n_slots, s, nullptr);

        // the device's slots now hold the LAST restored block per slot; build the same slot-indexed reference
        Pools ref;
        ref.reset(s, n_slots);
        for (int b = 5; b <= 10; ++b) {
            const int slot = b % n_slots;
            std::memcpy(ref.k_q.data() + size_t(slot) * codes, hk.data() + size_t(b) * codes, codes);
            std::memcpy(ref.v_q.data() + size_t(slot) * codes, hv.data() + size_t(b) * codes, codes);
            std::memcpy(ref.k_scale.data() + size_t(slot) * scales, hks.data() + size_t(b) * scales, scales * 2);
            std::memcpy(ref.v_scale.data() + size_t(slot) * scales, hvs.data() + size_t(b) * scales, scales * 2);
        }

        // a 16-cell window ending at cell 43: cells 28..43 are blocks 7..10, i.e. both sides of the wrap
        void* dstep = dev_alloc(qsa_step_bytes());
        void* dids = dev_alloc(16 * 4);
        CHECK(dstep && dids);
        if (dstep && dids) {
            int32_t step[kStepCount] = {};
            qsa_step_fill(step, 43, s);
            CHECK(upload(dstep, step, qsa_step_bytes()));
            window_ids(static_cast<int32_t*>(dstep), 1, 16, static_cast<int32_t*>(dids), 16, nullptr);
            CHECK(download(step, dstep, qsa_step_bytes()));
            std::vector<int32_t> ids(16, -1);
            CHECK(download(ids.data(), dids, ids.size() * 4));
            bool ids_ok = step[kStepWidth] == 16;
            for (int j = 0; j < 16; ++j) ids_ok = ids_ok && ids[size_t(j)] == 28 + j;
            CHECK(ids_ok);

            const size_t cap = 16;
            void* kscr = dev_alloc(cap * size_t(nh) * size_t(hd) * 2);
            void* vscr = dev_alloc(cap * size_t(nh) * size_t(hd) * 2);
            CHECK(kscr && vscr);
            if (kscr && vscr) {
                kv_gather_q8_step(static_cast<const int8_t*>(dk), static_cast<const int8_t*>(dv),
                                  static_cast<const uint16_t*>(dks), static_cast<const uint16_t*>(dvs),
                                  static_cast<const int32_t*>(dtable), static_cast<const int32_t*>(dids),
                                  static_cast<const int32_t*>(dstep), int64_t(cap), s,
                                  static_cast<uint16_t*>(kscr), static_cast<uint16_t*>(vscr), nullptr);
                std::vector<uint16_t> want_k(cap * size_t(nh) * size_t(hd), 0), want_v(want_k.size(), 0);
                ref_gather(ref, s, table, ids, 16, want_k, want_v);
                std::vector<uint8_t> got_k(want_k.size() * 2), got_v(want_v.size() * 2), want_kb(got_k.size()),
                    want_vb(got_v.size());
                std::memcpy(want_kb.data(), want_k.data(), want_kb.size());
                std::memcpy(want_vb.data(), want_v.data(), want_vb.size());
                CHECK(download(got_k.data(), kscr, got_k.size()));
                CHECK(download(got_v.data(), vscr, got_v.size()));
                same_bytes("ring gather K across the wrap", got_k.data(), want_kb.data(), got_k.size());
                same_bytes("ring gather V across the wrap", got_v.data(), want_vb.data(), got_v.size());
            }
            if (kscr) CHECK_OK(free_device(kscr));
            if (vscr) CHECK_OK(free_device(vscr));
        }
        if (dstep) CHECK_OK(free_device(dstep));
        if (dids) CHECK_OK(free_device(dids));
    }
    for (void* p : {dk, dv, dks, dvs, dtable})
        if (p) CHECK_OK(free_device(p));
}

// A 16 GiB capacity: a ring whose slot pool cannot fit on the 6900.  The pool is too large for the
// gathe's 32-bit element index, so this part checks the copy contract and the wrap - restore three blocks
// across the ring's end and read the slots back - while the gather above already proved the mapping.  Skipped
// with a recorded reason when the card (or the host) cannot hold it.
void run_ring_giant(const QsaShapes& s) {
    DeviceProp prop{};
    if (get_device_properties(&prop, 0) != kSuccess) return;
    const double gib = 1024.0 * 1024.0 * 1024.0;
    if (double(prop.totalGlobalMem) < 20.0 * gib) {
        std::printf("vk_kv_test: ring wrap >16 GiB: SKIP (device total %.1f GiB < 20 GiB)\n",
                    double(prop.totalGlobalMem) / gib);
        return;
    }
#if !defined(__linux__)
    std::printf("vk_kv_test: ring wrap >16 GiB: SKIP (host mmap unavailable)\n");
#else
    const int nh = int(s.n_head_kv), hd = int(s.head_dim), ps = int(s.page_size);
    const int groups = hd / KV_Q8_GROUP;
    const size_t codes = size_t(nh) * size_t(ps) * size_t(hd), scales = size_t(nh) * size_t(ps) * size_t(groups);
    const uint64_t per_page = kv_block_bytes(s, kKvInt8);
    const int64_t n_slots = int64_t((16ull << 30) / per_page) + 1024;   // > 16 GiB of slots
    const int64_t n_blocks = n_slots + 2;
    std::printf("vk_kv_test: ring wrap >16 GiB: %lld slots, %.2f GiB of slot pools\n", (long long) n_slots,
                double(n_slots) * double(per_page) / gib);

    void* dk = dev_alloc(size_t(n_slots) * codes);
    void* dv = dev_alloc(size_t(n_slots) * codes);
    void* dks = dev_alloc(size_t(n_slots) * scales * 2);
    void* dvs = dev_alloc(size_t(n_slots) * scales * 2);
    void* dtable = dev_alloc(size_t(n_blocks) * 4);
    if (!dk || !dv || !dks || !dvs || !dtable) {
        std::printf("vk_kv_test: ring wrap >16 GiB: SKIP (slot pool allocation failed - VRAM in use)\n");
        for (void* p : {dk, dv, dks, dvs, dtable})
            if (p) (void) free_device(p);
        return;
    }

    auto mapzero = [](size_t bytes) -> void* {
        void* m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        return m == MAP_FAILED ? nullptr : m;
    };
    void* hk = mapzero(size_t(n_blocks) * codes);
    void* hv = mapzero(size_t(n_blocks) * codes);
    void* hks = mapzero(size_t(n_blocks) * scales * 2);
    void* hvs = mapzero(size_t(n_blocks) * scales * 2);
    if (!hk || !hv || !hks || !hvs) {
        std::printf("vk_kv_test: ring wrap >16 GiB: SKIP (host NORESERVE mapping failed)\n");
        const size_t hbytes[4] = {size_t(n_blocks) * codes, size_t(n_blocks) * codes,
                                  size_t(n_blocks) * scales * 2, size_t(n_blocks) * scales * 2};
        void* maps[4] = {hk, hv, hks, hvs};
        for (int i = 0; i < 4; ++i)
            if (maps[i]) ::munmap(maps[i], hbytes[i]);
        for (void* p : {dk, dv, dks, dvs, dtable})
            if (p) (void) free_device(p);
        return;
    }
    // fill the three blocks that cross the ring's end (only those pages are touched)
    uint8_t* const pk = static_cast<uint8_t*>(hk);
    uint8_t* const pv = static_cast<uint8_t*>(hv);
    uint8_t* const pks = static_cast<uint8_t*>(hks);
    uint8_t* const pvs = static_cast<uint8_t*>(hvs);
    for (int64_t b = n_slots - 1; b <= n_slots + 1; ++b) {
        for (size_t i = 0; i < codes; ++i) {
            pk[size_t(b) * codes + i] = uint8_t((unsigned(b) * 13u + unsigned(i) * 7u) & 0xFFu);
            pv[size_t(b) * codes + i] = uint8_t((unsigned(b) * 29u + unsigned(i) * 3u) & 0xFFu);
        }
        for (size_t i = 0; i < scales * 2; ++i) {
            pks[size_t(b) * scales * 2 + i] = uint8_t((unsigned(b) * 17u + unsigned(i)) & 0xFFu);
            pvs[size_t(b) * scales * 2 + i] = uint8_t((unsigned(b) * 31u + unsigned(i)) & 0xFFu);
        }
    }

    std::vector<int32_t> table(size_t(n_blocks), -1);
    CHECK(upload(dtable, table.data(), table.size() * 4));
    kv_ring_table(static_cast<int32_t*>(dtable), n_blocks, n_slots, nullptr);
    CHECK(download(table.data(), dtable, table.size() * 4));
    CHECK(table[0] == 0 && table[size_t(n_slots - 1)] == int32_t((n_slots - 1) % n_slots) &&
          table[size_t(n_slots)] == 0);

    const QsaAttnPools slots{nullptr, nullptr, static_cast<const int8_t*>(dk), static_cast<const int8_t*>(dv),
                             static_cast<const uint16_t*>(dks), static_cast<const uint16_t*>(dvs), nullptr, nullptr,
                             static_cast<const int32_t*>(dtable)};
    KvHostPools host;
    host.k_q = reinterpret_cast<int8_t*>(hk);
    host.v_q = reinterpret_cast<int8_t*>(hv);
    host.k_scale = reinterpret_cast<uint16_t*>(hks);
    host.v_scale = reinterpret_cast<uint16_t*>(hvs);
    kv_ring_restore(slots, host, kKvInt8, n_slots - 1, n_slots + 2, n_slots, s, nullptr);

    bool same = true;
    for (int64_t b = n_slots - 1; b <= n_slots + 1; ++b) {
        const int64_t sl = b % n_slots;
        std::vector<uint8_t> got(64), want(64);
        std::memcpy(want.data(), pk + size_t(b) * codes, 64);
        CHECK(download(got.data(), static_cast<const uint8_t*>(dk) + size_t(sl) * codes, 64));
        same = same && std::memcmp(got.data(), want.data(), 64) == 0;
        std::memcpy(want.data(), pks + size_t(b) * scales * 2, 64);
        CHECK(download(got.data(), static_cast<const uint8_t*>(dks) + size_t(sl) * scales * 2, 64));
        same = same && std::memcmp(got.data(), want.data(), 64) == 0;
    }
    CHECK(same);
    std::printf("vk_kv_test: ring wrap >16 GiB: blocks %lld..%lld restored across the end %s\n",
                (long long) (n_slots - 1), (long long) (n_slots + 1), same ? "match" : "DIFFER");

    ::munmap(hk, size_t(n_blocks) * codes);
    ::munmap(hv, size_t(n_blocks) * codes);
    ::munmap(hks, size_t(n_blocks) * scales * 2);
    ::munmap(hvs, size_t(n_blocks) * scales * 2);
    for (void* p : {dk, dv, dks, dvs, dtable})
        if (p) CHECK_OK(free_device(p));
#endif
}

}  // namespace


// ---- the prompt's KV append (prefill::kv_append): T cells at once, both forms ------------------------
//
// kernels.cu's kv_append_kernel: pos0..pos0+T-1 into the paged pools, FP16 halves or INT8 codes + a scale per
// 64 values.  The reference is the kernel's own arithmetic (one max a group, the scale from the STORED half, the
// codes clamped to +-127) and its own row indexing ((page*2 + kvh)*page_size + pos % page_size).
void run_prompt_append(const char* name, int32_t missing_logical_page) {
    const int T = 9, ps = 4, kvh_n = 2, dim = 256, groups = dim / 64;
    const int64_t pos0 = 4;                        // one page in, so the first cell is not at row 0
    const int pages = 4;                           // positions 4..12 need logical pages 1..3
    std::vector<int32_t> table(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) table[size_t(i)] = i;            // identity: a refusal names a physical page
    if (missing_logical_page >= 0) table[size_t(missing_logical_page)] = -1;

    const size_t rows = size_t(pages) * size_t(kvh_n) * size_t(ps);
    std::vector<float> K(size_t(T) * 2 * dim), V(size_t(T) * 2 * dim);
    fill_cur(K, 11 + unsigned(missing_logical_page + 1), 1.0f);
    fill_cur(V, 12 + unsigned(missing_logical_page + 1), 1.0f);

    // ---- the references
    // one reference a half: K and V share the row indices, so one array would be overwritten (the first run of
    // this section compared the K pool against V's values and read that as a kernel fault)
    std::vector<uint16_t> r_pool[2] = {std::vector<uint16_t>(size_t(rows) * dim, 0xCDCD),
                                       std::vector<uint16_t>(size_t(rows) * dim, 0xCDCD)};
    std::vector<int8_t> r_q[2] = {std::vector<int8_t>(size_t(rows) * dim, int8_t(0x55)),
                                  std::vector<int8_t>(size_t(rows) * dim, int8_t(0x55))};
    std::vector<uint16_t> r_sc[2] = {std::vector<uint16_t>(size_t(rows) * groups, 0xCDCD),
                                     std::vector<uint16_t>(size_t(rows) * groups, 0xCDCD)};
    for (int is_v = 0; is_v < 2; ++is_v)
        for (int h = 0; h < kvh_n; ++h)
            for (int t = 0; t < T; ++t) {
                const int64_t pos = pos0 + t;
                const int page = table[size_t(pos / ps)];
                const size_t row = size_t(page * kvh_n + h) * size_t(ps) + size_t(pos % ps);
                if (page >= 0) {
                    for (int d = 0; d < dim; ++d) {
                        const float x = (is_v ? V : K)[size_t(t * 512 + h * 256 + d)];
                        r_pool[is_v][row * dim + size_t(d)] = strata::kernels::f16_from_f32(x);
                    }
                }
                for (int g = 0; g < groups; ++g) {
                    if (page < 0) continue;
                    float amax = 0.0f;
                    for (int d = g * 64; d < g * 64 + 64; ++d) {
                        const float x = (is_v ? V : K)[size_t(t * 512 + h * 256 + d)];
                        amax = std::max(amax, std::fabs(x));
                    }
                    const uint16_t sb = strata::kernels::f16_from_f32(amax / 127.0f);
                    const float sf = strata::kernels::f32_from_f16(sb);
                    r_sc[is_v][row * size_t(groups) + size_t(g)] = sb;
                    for (int d = g * 64; d < g * 64 + 64; ++d) {
                        const float x = (is_v ? V : K)[size_t(t * 512 + h * 256 + d)];
                        int q = 0;
                        if (sf > 0.0f) {
                            q = int(std::nearbyint(double(x / sf)));
                            q = q < -127 ? -127 : (q > 127 ? 127 : q);
                        }
                        r_q[is_v][row * dim + size_t(d)] = int8_t(q);
                    }
                }
            }
    const size_t pool_n = size_t(rows) * dim, sc_n = size_t(rows) * groups;

    void* dk = nullptr;
    void* dv = nullptr;
    void* dtab = nullptr;
    void* dkp = nullptr;
    void* dvp = nullptr;
    void* dkq = nullptr;
    void* dvq = nullptr;
    void* dks = nullptr;
    void* dvs = nullptr;
    CHECK(malloc_device_raw(&dk, K.size() * 4) == kSuccess);
    CHECK(malloc_device_raw(&dv, V.size() * 4) == kSuccess);
    CHECK(malloc_device_raw(&dtab, table.size() * 4) == kSuccess);
    CHECK(malloc_device_raw(&dkp, pool_n * 2) == kSuccess);
    CHECK(malloc_device_raw(&dvp, pool_n * 2) == kSuccess);
    CHECK(malloc_device_raw(&dkq, pool_n) == kSuccess);
    CHECK(malloc_device_raw(&dvq, pool_n) == kSuccess);
    CHECK(malloc_device_raw(&dks, sc_n * 2) == kSuccess);
    CHECK(malloc_device_raw(&dvs, sc_n * 2) == kSuccess);
    if (!dk || !dv || !dtab || !dkp || !dvp || !dkq || !dvq || !dks || !dvs) return;

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    CHECK(memcpy_sync(dk, K.data(), K.size() * 4, kHostToDevice) == kSuccess);
    CHECK(memcpy_sync(dv, V.data(), V.size() * 4, kHostToDevice) == kSuccess);
    CHECK(memcpy_sync(dtab, table.data(), table.size() * 4, kHostToDevice) == kSuccess);

    // ---- FP16 pools
    CHECK_OK(memset_device(dkp, 0xA5, pool_n * 2));
    CHECK_OK(memset_device(dvp, 0xA5, pool_n * 2));
    strata::prefill::kv_append(static_cast<const float*>(dk), static_cast<const float*>(dv), T, pos0,
                               static_cast<const int32_t*>(dtab), ps, static_cast<uint16_t*>(dkp),
                               static_cast<uint16_t*>(dvp), nullptr, nullptr, nullptr, nullptr, stream);
    CHECK_OK(stream_synchronize(stream));
    std::vector<uint16_t> gkp(pool_n), gvp(pool_n);
    CHECK(memcpy_sync(gkp.data(), dkp, gkp.size() * 2, kDeviceToHost) == kSuccess);
    CHECK(memcpy_sync(gvp.data(), dvp, gvp.size() * 2, kDeviceToHost) == kSuccess);
    {
        bool k_ok = true, v_ok = true;
        for (size_t i = 0; i < pool_n; ++i) {
            const bool written = r_pool[0][i] != 0xCDCD;
            if (written) { k_ok = k_ok && gkp[i] == r_pool[0][i]; v_ok = v_ok && gvp[i] == r_pool[1][i]; }
            else { k_ok = k_ok && gkp[i] == 0xA5A5; v_ok = v_ok && gvp[i] == 0xA5A5; }
        }
        ++g_checks;
        std::printf("vk_kv_test: prompt kv_append %s fp16: K %s, V %s, rows no cell landed on %s\n", name,
                    k_ok ? "bitwise" : "*** DIFFERS ***", v_ok ? "bitwise" : "*** DIFFERS ***",
                    "canary");
        if (!k_ok || !v_ok) ++g_fail;
    }

    // ---- INT8 codes + scales
    CHECK_OK(memset_device(dkq, 0x55, pool_n));
    CHECK_OK(memset_device(dvq, 0x55, pool_n));
    CHECK_OK(memset_device(dks, 0xA5, sc_n * 2));
    CHECK_OK(memset_device(dvs, 0xA5, sc_n * 2));
    strata::prefill::kv_append(static_cast<const float*>(dk), static_cast<const float*>(dv), T, pos0,
                               static_cast<const int32_t*>(dtab), ps, nullptr, nullptr,
                               static_cast<int8_t*>(dkq), static_cast<int8_t*>(dvq), static_cast<uint16_t*>(dks),
                               static_cast<uint16_t*>(dvs), stream);
    CHECK_OK(stream_synchronize(stream));
    std::vector<int8_t> gkq(pool_n), gvq(pool_n);
    std::vector<uint16_t> gks(sc_n), gvs(sc_n);
    CHECK(memcpy_sync(gkq.data(), dkq, gkq.size(), kDeviceToHost) == kSuccess);
    CHECK(memcpy_sync(gvq.data(), dvq, gvq.size(), kDeviceToHost) == kSuccess);
    CHECK(memcpy_sync(gks.data(), dks, gks.size() * 2, kDeviceToHost) == kSuccess);
    CHECK(memcpy_sync(gvs.data(), dvs, gvs.size() * 2, kDeviceToHost) == kSuccess);
    {
        bool ok = true;
        for (size_t i = 0; i < pool_n; ++i)
            ok = ok && gkq[i] == r_q[0][i] && gvq[i] == r_q[1][i];
        // a row no cell landed on keeps the device buffer's canary (0xA5A5), as the fp16 comparison reads it
        for (size_t i = 0; i < sc_n; ++i) {
            const uint16_t wk = r_sc[0][i] == 0xCDCD ? 0xA5A5 : r_sc[0][i];
            const uint16_t wv = r_sc[1][i] == 0xCDCD ? 0xA5A5 : r_sc[1][i];
            ok = ok && gks[i] == wk && gvs[i] == wv;
        }
        {
            size_t qi = pool_n, si = sc_n;
            for (size_t i = 0; i < pool_n; ++i) if (gkq[i] != r_q[0][i]) { qi = i; break; }
            for (size_t i = 0; i < sc_n; ++i)
                if (gks[i] != (r_sc[0][i] == 0xCDCD ? 0xA5A5 : r_sc[0][i])) { si = i; break; }
            if (qi < pool_n)
                std::printf("   first code at %zu/%zu: device %d, reference %d\n", qi, pool_n, int(gkq[qi]),
                            int(r_q[0][qi]));
            if (si < sc_n)
                std::printf("   first scale at %zu/%zu: device %04x, reference %04x\n", si, sc_n,
                            unsigned(gks[si]), unsigned(r_sc[0][si] == 0xCDCD ? 0xA5A5 : r_sc[0][si]));
        }
        ++g_checks;
        std::printf("vk_kv_test: prompt kv_append %s int8: codes and scales %s\n", name,
                    ok ? "bitwise" : "*** DIFFER ***");
        if (!ok) ++g_fail;
    }

    CHECK_OK(stream_destroy(stream));
    for (void* p : {dk, dv, dtab, dkp, dvp, dkq, dvq, dks, dvs})
        if (p) CHECK_OK(free_device(p));
}

// ---- KV streaming's host copy through the prompt's append ------------------------------------------------------
//
// kernels.cu's kv_append_kernel writes the pool page only when the block is resident and the host copy (identity
// layout, pinned host memory) always.  The reference for the host copy is the same append into device pools under the
// identity table - checked bitwise above.  Page 2 is not resident, so the host copy carries cells the pools do not.
void run_prompt_append_host(bool f16) {
    const int T = 9, ps = 4, dim = 256, groups = dim / 64, pages = 4;
    const int64_t pos0 = 4;
    const size_t rows = size_t(pages) * 2 * size_t(ps), pool_n = rows * dim, sc_n = rows * groups;
    std::vector<float> K(size_t(T) * 2 * dim), V(size_t(T) * 2 * dim);
    fill_cur(K, 41, 1.0f);
    fill_cur(V, 42, 1.0f);
    std::vector<int32_t> ident(static_cast<size_t>(pages)), holed(static_cast<size_t>(pages));
    for (int i = 0; i < pages; ++i) { ident[size_t(i)] = i; holed[size_t(i)] = i; }
    holed[2] = -1;
    const size_t bytes[4] = {f16 ? pool_n * 2 : pool_n, f16 ? pool_n * 2 : pool_n, sc_n * 2, sc_n * 2};
    const int n_arr = f16 ? 2 : 4;
    void *dk = nullptr, *dv = nullptr, *dti = nullptr, *dth = nullptr;
    void* ref[4] = {};
    void* dev[4] = {};
    void* host[4] = {};
    CHECK(malloc_device_raw(&dk, K.size() * 4) == kSuccess);
    CHECK(malloc_device_raw(&dv, V.size() * 4) == kSuccess);
    CHECK(malloc_device_raw(&dti, size_t(pages) * 4) == kSuccess);
    CHECK(malloc_device_raw(&dth, size_t(pages) * 4) == kSuccess);
    for (int a = 0; a < n_arr; ++a) {
        CHECK(malloc_device_raw(&ref[a], bytes[a]) == kSuccess);
        CHECK(malloc_device_raw(&dev[a], bytes[a]) == kSuccess);
        CHECK(host_alloc_raw(&host[a], bytes[a], 0) == kSuccess);
        if (!ref[a] || !dev[a] || !host[a]) return;
        CHECK_OK(memset_device(ref[a], 0x5A, bytes[a]));
        CHECK_OK(memset_device(dev[a], 0x5A, bytes[a]));
        std::memset(host[a], 0x5A, bytes[a]);
    }
    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    CHECK(memcpy_sync(dk, K.data(), K.size() * 4, kHostToDevice) == kSuccess);
    CHECK(memcpy_sync(dv, V.data(), V.size() * 4, kHostToDevice) == kSuccess);
    CHECK(memcpy_sync(dti, ident.data(), size_t(pages) * 4, kHostToDevice) == kSuccess);
    CHECK(memcpy_sync(dth, holed.data(), size_t(pages) * 4, kHostToDevice) == kSuccess);
    auto append = [&](const void* table, void* const* to, const KvHostPools* hp) {
        if (f16)
            strata::prefill::kv_append(static_cast<const float*>(dk), static_cast<const float*>(dv), T, pos0,
                                       static_cast<const int32_t*>(table), ps, static_cast<uint16_t*>(to[0]),
                                       static_cast<uint16_t*>(to[1]), nullptr, nullptr, nullptr, nullptr, stream, hp);
        else
            strata::prefill::kv_append(static_cast<const float*>(dk), static_cast<const float*>(dv), T, pos0,
                                       static_cast<const int32_t*>(table), ps, nullptr, nullptr,
                                       static_cast<int8_t*>(to[0]), static_cast<int8_t*>(to[1]),
                                       static_cast<uint16_t*>(to[2]), static_cast<uint16_t*>(to[3]), stream, hp);
    };
    KvHostPools hp;
    if (f16) { hp.k_pool = static_cast<uint16_t*>(host[0]); hp.v_pool = static_cast<uint16_t*>(host[1]); }
    else {
        hp.k_q = static_cast<int8_t*>(host[0]); hp.v_q = static_cast<int8_t*>(host[1]);
        hp.k_scale = static_cast<uint16_t*>(host[2]); hp.v_scale = static_cast<uint16_t*>(host[3]);
    }
    append(dti, ref, nullptr);   // every cell, identity layout: the host copy's reference
    append(dth, dev, &hp);       // page 2 missing from the pools, the host copy whole
    CHECK_OK(stream_synchronize(stream));
    bool host_ok = true, hole_ok = true;
    for (int a = 0; a < n_arr; ++a) {
        std::vector<uint8_t> r(bytes[a]), d(bytes[a]);
        CHECK(memcpy_sync(r.data(), ref[a], bytes[a], kDeviceToHost) == kSuccess);
        CHECK(memcpy_sync(d.data(), dev[a], bytes[a], kDeviceToHost) == kSuccess);
        host_ok = host_ok && std::memcmp(r.data(), host[a], bytes[a]) == 0;
        // page 2's rows (logical page 2 = physical 2 here) stay the canary in the pools, the rest match
        const size_t per_page = bytes[a] / size_t(pages);
        for (size_t i = 0; i < bytes[a]; ++i)
            hole_ok = hole_ok && (i / per_page == 2 ? d[i] == 0x5A : d[i] == r[i]);
    }
    ++g_checks;
    std::printf("vk_kv_test: prompt kv_append host copy %s: host copy %s, pools without the missing page %s\n",
                f16 ? "fp16" : "int8", host_ok ? "bitwise" : "*** DIFFERS ***", hole_ok ? "bitwise" : "*** DIFFER ***");
    if (!host_ok || !hole_ok) ++g_fail;
    CHECK_OK(stream_destroy(stream));
    for (void* p : {dk, dv, dti, dth}) if (p) CHECK_OK(free_device(p));
    for (int a = 0; a < n_arr; ++a) {
        if (ref[a]) CHECK_OK(free_device(ref[a]));
        if (dev[a]) CHECK_OK(free_device(dev[a]));
        if (host[a]) CHECK_OK(free_host(host[a]));
    }
}

// ---- the verify window's multi-cell int8 append (kv_append_q8_steps) -------------------------------
//
// kernels/cuda/kv_q8.cu's kv_append_q8_kernel<true>: T tokens in one launch, token j reading step +
// j * step_stride and its rows at kcur / vcur + j * cur_stride.  Three things make this a gate:
//   * the multi launch is compared BITWISE with T single kv_append_q8_step calls on the same pool.  A kernel
//     that read one step for every token would pile T tokens into one cell - and the padding in both strides
//     means a kernel that ignored a stride reads values that belong to another token;
//   * the same multi launch is captured into a graph and replayed (the step is device memory, so it must
//     capture the way the single form does);
//   * one case leaves a logical page non-resident, so exactly the tokens whose cell lands there write
//     nothing while their neighbours do - a per-token POSITION being read, not just a per-token pointer.
void run_append_steps(const char* name, const QsaShapes& s, int step_pad, int cur_pad,
                      int32_t missing_logical_page) {
    const int T = 5;
    const int ps = int(s.page_size), kvh_n = int(s.n_head_kv), dim = int(s.head_dim);
    const int groups = dim / KV_Q8_GROUP;
    const int64_t pos0 = 3;                 // one page in: positions 3..7 reach logical pages 0 and 1
    const int pages = 2;                    // page 1 covers positions 4..7
    const int step_stride = kStepCount + step_pad;
    const int cur_stride = kvh_n * dim + cur_pad;
    const size_t nvk = size_t(kvh_n) * size_t(dim);
    const size_t rows = size_t(pages) * size_t(kvh_n) * size_t(ps);
    const size_t pool_n = rows * size_t(dim), sc_n = rows * size_t(groups);

    std::vector<int32_t> table(static_cast<size_t>(pages), 0);
    for (int i = 0; i < pages; ++i) table[size_t(i)] = i;
    if (missing_logical_page >= 0) table[size_t(missing_logical_page)] = -1;

    // staging holds every token's 256 values at its own cur_stride offset; the padding is filled FIRST, so a
    // kernel that reads contiguous rows instead of strided ones picks up another token's values.
    std::vector<float> kstage(size_t(T) * size_t(cur_stride)), vstage(size_t(T) * size_t(cur_stride));
    fill_cur(kstage, 31, 1.0f);
    fill_cur(vstage, 32, 1.0f);
    std::vector<int32_t> steps(size_t(T) * size_t(step_stride), 0);
    std::vector<std::vector<float>> ktok;
    std::vector<std::vector<float>> vtok;
    ktok.resize(static_cast<size_t>(T));
    vtok.resize(static_cast<size_t>(T));
    for (int j = 0; j < T; ++j) {
        ktok[size_t(j)].assign(nvk, 0.0f);
        vtok[size_t(j)].assign(nvk, 0.0f);
        fill_cur(ktok[size_t(j)], 41 + unsigned(j) * 2u, 1.0f);
        fill_cur(vtok[size_t(j)], 42 + unsigned(j) * 2u, 1.0f);
        std::memcpy(&kstage[size_t(j) * size_t(cur_stride)], ktok[size_t(j)].data(), nvk * 4);
        std::memcpy(&vstage[size_t(j) * size_t(cur_stride)], vtok[size_t(j)].data(), nvk * 4);
        qsa_step_fill(&steps[size_t(j) * size_t(step_stride)], int(pos0) + j, s);
    }

    // the host reference: every token appended by the single-cell formula.  The pools start as the device's
    // canary, so a cell no token lands on (a non-resident page) compares as canary on both sides.
    Pools ref;
    ref.reset(s, pages);
    std::fill(ref.k_q.begin(), ref.k_q.end(), int8_t(kCanary));
    std::fill(ref.v_q.begin(), ref.v_q.end(), int8_t(kCanary));
    std::fill(ref.k_scale.begin(), ref.k_scale.end(), uint16_t(0xA5A5));
    std::fill(ref.v_scale.begin(), ref.v_scale.end(), uint16_t(0xA5A5));
    for (int j = 0; j < T; ++j) ref_append(ref, s, table, int(pos0) + j, ktok[size_t(j)], vtok[size_t(j)]);

    void* dkq = dev_alloc(pool_n + 64);
    void* dvq = dev_alloc(pool_n + 64);
    void* dks = dev_alloc(sc_n * 2 + 64);
    void* dvs = dev_alloc(sc_n * 2 + 64);
    void* dtab = dev_alloc(table.size() * 4);
    void* dstep = dev_alloc(steps.size() * 4);
    void* dkc = dev_alloc(kstage.size() * 4);
    void* dvc = dev_alloc(vstage.size() * 4);
    CHECK(dkq && dvq && dks && dvs && dtab && dstep && dkc && dvc);
    if (!(dkq && dvq && dks && dvs && dtab && dstep && dkc && dvc)) return;
    CHECK(upload(dtab, table.data(), table.size() * 4));
    CHECK(upload(dstep, steps.data(), steps.size() * 4));
    CHECK(upload(dkc, kstage.data(), kstage.size() * 4));
    CHECK(upload(dvc, vstage.data(), vstage.size() * 4));

    auto poison = [&] {
        CHECK_OK(memset_device(dkq, kCanary, pool_n + 64));
        CHECK_OK(memset_device(dvq, kCanary, pool_n + 64));
        CHECK_OK(memset_device(dks, kCanary, sc_n * 2 + 64));
        CHECK_OK(memset_device(dvs, kCanary, sc_n * 2 + 64));
    };
    auto run_multi = [&](Stream st) {
        kv_append_q8_steps(static_cast<int8_t*>(dkq), static_cast<int8_t*>(dvq), static_cast<uint16_t*>(dks),
                           static_cast<uint16_t*>(dvs), static_cast<const int32_t*>(dtab),
                           static_cast<const int32_t*>(dstep), step_stride, static_cast<const float*>(dkc),
                           static_cast<const float*>(dvc), cur_stride, T, s, st, nullptr);
    };
    struct Read {
        std::vector<uint8_t> kq, vq, ks, vs;
    };
    auto read_pool = [&]() {
        Read r;
        r.kq.assign(pool_n + 64, 0);
        r.vq.assign(pool_n + 64, 0);
        r.ks.assign(sc_n * 2 + 64, 0);
        r.vs.assign(sc_n * 2 + 64, 0);
        CHECK(download(r.kq.data(), dkq, r.kq.size()));
        CHECK(download(r.vq.data(), dvq, r.vq.size()));
        CHECK(download(r.ks.data(), dks, r.ks.size()));
        CHECK(download(r.vs.data(), dvs, r.vs.size()));
        return r;
    };
    auto check_tails = [&](const Read& r) {
        CHECK(is_canary(r.kq.data() + pool_n, 64));
        CHECK(is_canary(r.vq.data() + pool_n, 64));
        CHECK(is_canary(r.ks.data() + sc_n * 2, 64));
        CHECK(is_canary(r.vs.data() + sc_n * 2, 64));
    };

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream, 0));
    poison();
    run_multi(stream);
    CHECK_OK(stream_synchronize(stream));
    const Read multi = read_pool();
    check_tails(multi);

    // the same T cells through T single calls, each with its own step and row pointers
    poison();
    for (int j = 0; j < T; ++j) {
        kv_append_q8_step(static_cast<int8_t*>(dkq), static_cast<int8_t*>(dvq), static_cast<uint16_t*>(dks),
                          static_cast<uint16_t*>(dvs), static_cast<const int32_t*>(dtab),
                          static_cast<const int32_t*>(dstep) + size_t(j) * size_t(step_stride),
                          static_cast<const float*>(dkc) + size_t(j) * size_t(cur_stride),
                          static_cast<const float*>(dvc) + size_t(j) * size_t(cur_stride), s, stream, nullptr);
    }
    CHECK_OK(stream_synchronize(stream));
    const Read singles = read_pool();
    check_tails(singles);

    Read want;
    want.kq.assign(ref.k_q.begin(), ref.k_q.end());
    want.vq.assign(ref.v_q.begin(), ref.v_q.end());
    want.ks.assign(reinterpret_cast<const uint8_t*>(ref.k_scale.data()),
                   reinterpret_cast<const uint8_t*>(ref.k_scale.data()) + ref.k_scale.size() * 2);
    want.vs.assign(reinterpret_cast<const uint8_t*>(ref.v_scale.data()),
                   reinterpret_cast<const uint8_t*>(ref.v_scale.data()) + ref.v_scale.size() * 2);
    char what[200];
    std::snprintf(what, sizeof what, "%s multi vs T single calls, K codes", name);
    same_bytes(what, multi.kq.data(), singles.kq.data(), pool_n);
    std::snprintf(what, sizeof what, "%s multi vs T single calls, V codes", name);
    same_bytes(what, multi.vq.data(), singles.vq.data(), pool_n);
    std::snprintf(what, sizeof what, "%s multi vs T single calls, K scales", name);
    same_bytes(what, multi.ks.data(), singles.ks.data(), sc_n * 2);
    std::snprintf(what, sizeof what, "%s multi vs T single calls, V scales", name);
    same_bytes(what, multi.vs.data(), singles.vs.data(), sc_n * 2);
    std::snprintf(what, sizeof what, "%s K codes vs host reference", name);
    same_bytes(what, multi.kq.data(), want.kq.data(), pool_n);
    std::snprintf(what, sizeof what, "%s V codes vs host reference", name);
    same_bytes(what, multi.vq.data(), want.vq.data(), pool_n);
    std::snprintf(what, sizeof what, "%s K scales vs host reference", name);
    same_bytes(what, multi.ks.data(), want.ks.data(), sc_n * 2);
    std::snprintf(what, sizeof what, "%s V scales vs host reference", name);
    same_bytes(what, multi.vs.data(), want.vs.data(), sc_n * 2);

    // the same launch captured and replayed
    Stream cap = nullptr;
    CHECK_OK(stream_create(&cap, 0));
    CHECK_OK(begin_capture(cap));
    run_multi(cap);
    Graph g = nullptr;
    CHECK_OK(end_capture(cap, &g));
    size_t nodes = 0;
    CHECK_OK(graph_node_count(g, &nodes));
    CHECK(nodes == 1);
    GraphExec x = nullptr;
    CHECK_OK(graph_instantiate(&x, g));
    CHECK_OK(graph_upload(x, nullptr));
    poison();
    CHECK_OK(graph_launch(x, cap));
    CHECK_OK(stream_synchronize(cap));
    const Read graph = read_pool();
    check_tails(graph);
    std::snprintf(what, sizeof what, "%s graph replay, K codes", name);
    same_bytes(what, graph.kq.data(), multi.kq.data(), pool_n);
    std::snprintf(what, sizeof what, "%s graph replay, V codes", name);
    same_bytes(what, graph.vq.data(), multi.vq.data(), pool_n);
    std::snprintf(what, sizeof what, "%s graph replay, K scales", name);
    same_bytes(what, graph.ks.data(), multi.ks.data(), sc_n * 2);
    std::snprintf(what, sizeof what, "%s graph replay, V scales", name);
    same_bytes(what, graph.vs.data(), multi.vs.data(), sc_n * 2);

    std::printf("vk_kv_test: %s digest codes K %016llx V %016llx scales K %016llx V %016llx\n", name,
                (unsigned long long) digest(multi.kq.data(), pool_n),
                (unsigned long long) digest(multi.vq.data(), pool_n),
                (unsigned long long) digest(multi.ks.data(), sc_n * 2),
                (unsigned long long) digest(multi.vs.data(), sc_n * 2));

    CHECK_OK(graph_exec_destroy(x));
    CHECK_OK(graph_destroy(g));
    CHECK_OK(stream_destroy(cap));
    CHECK_OK(stream_destroy(stream));
    for (void* p : {dkq, dvq, dks, dvs, dtab, dstep, dkc, dvc})
        if (p) CHECK_OK(free_device(p));
}

// ---- the batch window's append (kv_append_q8_groups, --parallel) -----------------------------------------
//
// Three slots with 1, 3 and 2 rows of one shared input, compared bitwise with one kv_append_q8_step per row, direct and
// as a replayed graph.  Slots 1 and 2 have a host copy, and slot 1's second page is not resident: its cells there must
// reach the host copy only.  Both strides are padded, so a wrong row offset reads another slot's values.
void run_append_groups(const QsaShapes& s) {
    constexpr int kSlots = 3, kArr = 4;
    const int ntok[kSlots] = {1, 3, 2}, pos0[kSlots] = {5, 2, 0};
    const int T = 6, pages = 2, ps = int(s.page_size), width = int(s.n_head_kv * s.head_dim);
    const int step_stride = kStepCount + 2, cur_stride = width + 13;
    const size_t pool_n = size_t(pages) * size_t(ps) * size_t(width), sc_n = pool_n / KV_Q8_GROUP * 2;
    const size_t bytes[kArr] = {pool_n, pool_n, sc_n, sc_n};
    std::vector<float> K(size_t(T) * size_t(cur_stride)), V(K.size());
    fill_cur(K, 91, 1.0f);
    fill_cur(V, 92, 1.0f);
    std::vector<int32_t> steps(size_t(T) * size_t(step_stride), 0);
    for (int i = 0, row = 0; i < kSlots; ++i)
        for (int j = 0; j < ntok[i]; ++j, ++row) qsa_step_fill(&steps[size_t(row) * size_t(step_stride)], pos0[i] + j, s);
    void* dk = dev_alloc(K.size() * 4);
    void* dv = dev_alloc(V.size() * 4);
    void* dst = dev_alloc(steps.size() * 4);
    CHECK(dk && dv && dst);
    if (!(dk && dv && dst)) return;
    CHECK(upload(dk, K.data(), K.size() * 4));
    CHECK(upload(dv, V.data(), V.size() * 4));
    CHECK(upload(dst, steps.data(), steps.size() * 4));
    struct Slot {
        void* dev[kArr] = {};
        void* host[kArr] = {};
        void* table = nullptr;
    } ref[kSlots], got[kSlots];
    bool have = true;
    for (Slot* set : {ref, got})
        for (int i = 0; i < kSlots; ++i) {
            const int32_t table[2] = {1, i == 1 ? -1 : 0};
            set[i].table = dev_alloc(sizeof table);
            have = have && set[i].table && upload(set[i].table, table, sizeof table);
            for (int a = 0; a < kArr; ++a) {
                set[i].dev[a] = dev_alloc(bytes[a]);
                have = have && set[i].dev[a] && host_alloc_raw(&set[i].host[a], bytes[a], 0) == kSuccess;
            }
        }
    CHECK(have);
    if (!have) return;
    auto poison = [&](Slot* set) {
        for (int i = 0; i < kSlots; ++i)
            for (int a = 0; a < kArr; ++a) {
                CHECK_OK(memset_device(set[i].dev[a], kCanary, bytes[a]));
                std::memset(set[i].host[a], kCanary, bytes[a]);
            }
    };
    auto pools = [&](const Slot& x, int i) {
        KvHostPools h;
        if (i > 0) {
            h.k_q = static_cast<int8_t*>(x.host[0]);
            h.v_q = static_cast<int8_t*>(x.host[1]);
            h.k_scale = static_cast<uint16_t*>(x.host[2]);
            h.v_scale = static_cast<uint16_t*>(x.host[3]);
        }
        return h;
    };
    const float* fk = static_cast<const float*>(dk);
    const float* fv = static_cast<const float*>(dv);
    const int32_t* fs = static_cast<const int32_t*>(dst);
    Stream st = nullptr;
    CHECK_OK(stream_create(&st, 0));
    poison(ref);
    KvAppendQ8Groups groups{};
    for (int i = 0, row = 0; i < kSlots; ++i) {
        const KvHostPools h = pools(ref[i], i);
        auto& g = groups.group[groups.ng++];
        g.k_q = static_cast<int8_t*>(got[i].dev[0]);
        g.v_q = static_cast<int8_t*>(got[i].dev[1]);
        g.k_scale = static_cast<uint16_t*>(got[i].dev[2]);
        g.v_scale = static_cast<uint16_t*>(got[i].dev[3]);
        g.page_table = static_cast<const int32_t*>(got[i].table);
        g.host = pools(got[i], i);
        g.first = row;
        g.ntok = ntok[i];
        for (int j = 0; j < ntok[i]; ++j, ++row)
            kv_append_q8_step(static_cast<int8_t*>(ref[i].dev[0]), static_cast<int8_t*>(ref[i].dev[1]),
                              static_cast<uint16_t*>(ref[i].dev[2]), static_cast<uint16_t*>(ref[i].dev[3]),
                              static_cast<const int32_t*>(ref[i].table), fs + size_t(row) * size_t(step_stride),
                              fk + size_t(row) * size_t(cur_stride), fv + size_t(row) * size_t(cur_stride), s, st,
                              i > 0 ? &h : nullptr);
    }
    CHECK_OK(stream_synchronize(st));
    auto compare = [&](const char* how) {
        for (int i = 0; i < kSlots; ++i)
            for (int a = 0; a < kArr; ++a) {
                std::vector<uint8_t> r(bytes[a]), d(bytes[a]);
                CHECK(download(r.data(), ref[i].dev[a], bytes[a]));
                CHECK(download(d.data(), got[i].dev[a], bytes[a]));
                CHECK(!is_canary(r.data(), r.size()));   // the case wrote something
                char what[96];
                std::snprintf(what, sizeof what, "groups (%s) slot %d array %d", how, i, a);
                same_bytes(what, d.data(), r.data(), bytes[a]);
                std::snprintf(what, sizeof what, "groups (%s) slot %d host array %d", how, i, a);
                same_bytes(what, static_cast<const uint8_t*>(got[i].host[a]), static_cast<const uint8_t*>(ref[i].host[a]),
                           bytes[a]);
            }
    };
    poison(got);
    kv_append_q8_groups(groups, fs, step_stride, fk, fv, cur_stride, T, s, st);
    CHECK_OK(stream_synchronize(st));
    compare("direct");
    CHECK_OK(begin_capture(st));
    kv_append_q8_groups(groups, fs, step_stride, fk, fv, cur_stride, T, s, st);
    Graph g = nullptr;
    CHECK_OK(end_capture(st, &g));
    GraphExec x = nullptr;
    CHECK_OK(graph_instantiate(&x, g));
    CHECK_OK(graph_upload(x, nullptr));
    poison(got);
    CHECK_OK(graph_launch(x, st));
    CHECK_OK(stream_synchronize(st));
    compare("graph");
    std::printf("vk_kv_test: batch groups, 3 slots of 1 / 3 / 2 rows compared with single appends\n");
    CHECK_OK(graph_exec_destroy(x));
    CHECK_OK(graph_destroy(g));
    CHECK_OK(stream_destroy(st));
    for (void* p : {dk, dv, dst}) CHECK_OK(free_device(p));
    for (Slot* set : {ref, got})
        for (int i = 0; i < kSlots; ++i) {
            CHECK_OK(free_device(set[i].table));
            for (int a = 0; a < kArr; ++a) {
                CHECK_OK(free_device(set[i].dev[a]));
                CHECK_OK(free_host(set[i].host[a]));
            }
        }
}

// ---- the verify window's multi-cell q4_0 append (kv_append_q4_steps) -------------------------------
//
// The q4 twin of run_append_steps above, with the CUDA kernel's own row rule: kv_append_q4_steps takes only a
// step stride, and token j's rows are at j * n_head_kv * head_dim (the single call is n_steps = 1, stride 0).
// Checked the same way - multi vs T single calls, both vs the host transcription, the graph replay, canaries -
// plus the FOLDED plane (v_q4 null: V shares K's pool and rows), which is the CUDA kernel's `planes == 1`.
void run_append_q4_steps(const char* name, const QsaShapes& s, int step_pad, int32_t missing_logical_page,
                         bool folded) {
    const int T = 4;
    const int ps = int(s.page_size), kvh_n = int(s.n_head_kv), dim = int(s.head_dim);
    const int blocks = dim / QK4_0;
    const int64_t pos0 = 3;                 // positions 3..6 reach logical pages 0 and 1
    const int pages = 2;
    const int step_stride = kStepCount + step_pad;
    const size_t nvk = size_t(kvh_n) * size_t(dim);
    const size_t rows = size_t(pages) * size_t(kvh_n) * size_t(ps);
    const size_t per_row = size_t(blocks) * sizeof(block_q4_0);
    const size_t bytes = rows * per_row;

    std::vector<int32_t> table(static_cast<size_t>(pages), 0);
    for (int i = 0; i < pages; ++i) table[size_t(i)] = i;
    if (missing_logical_page >= 0) table[size_t(missing_logical_page)] = -1;

    std::vector<float> kstage(size_t(T) * nvk), vstage(size_t(T) * nvk);
    std::vector<int32_t> steps(size_t(T) * size_t(step_stride), 0);
    std::vector<std::vector<float>> ktok;
    std::vector<std::vector<float>> vtok;
    ktok.resize(static_cast<size_t>(T));
    vtok.resize(static_cast<size_t>(T));
    for (int j = 0; j < T; ++j) {
        ktok[size_t(j)].assign(nvk, 0.0f);
        vtok[size_t(j)].assign(nvk, 0.0f);
        fill_cur(ktok[size_t(j)], 61 + unsigned(j) * 2u, 1.0f);
        fill_cur(vtok[size_t(j)], 62 + unsigned(j) * 2u, 1.0f);
        std::memcpy(&kstage[size_t(j) * nvk], ktok[size_t(j)].data(), nvk * 4);
        std::memcpy(&vstage[size_t(j) * nvk], vtok[size_t(j)].data(), nvk * 4);
        qsa_step_fill(&steps[size_t(j) * size_t(step_stride)], int(pos0) + j, s);
    }
    // the folded call's V rows are the K rows, which is what the CUDA kernel's `planes == 1` means
    const std::vector<std::vector<float>>* vtokens = folded ? &ktok : &vtok;

    PoolsQ4 ref;
    ref.reset(s, pages);
    std::fill(ref.k.begin(), ref.k.end(), uint8_t(kCanary));
    std::fill(ref.v.begin(), ref.v.end(), uint8_t(kCanary));
    for (int j = 0; j < T; ++j)
        ref_append_q4(ref, s, table, int(pos0) + j, ktok[size_t(j)], (*vtokens)[size_t(j)]);

    void* dk = dev_alloc(bytes + 64);
    void* dv = folded ? nullptr : dev_alloc(bytes + 64);
    void* dtab = dev_alloc(table.size() * 4);
    void* dstep = dev_alloc(steps.size() * 4);
    void* dkc = dev_alloc(kstage.size() * 4);
    void* dvc = folded ? nullptr : dev_alloc(vstage.size() * 4);
    CHECK(dk && dtab && dstep && dkc && (folded || dv));
    if (!(dk && dtab && dstep && dkc && (folded || dv))) return;
    CHECK(upload(dtab, table.data(), table.size() * 4));
    CHECK(upload(dstep, steps.data(), steps.size() * 4));
    CHECK(upload(dkc, kstage.data(), kstage.size() * 4));
    if (dvc) CHECK(upload(dvc, vstage.data(), vstage.size() * 4));

    auto poison = [&] {
        CHECK_OK(memset_device(dk, kCanary, bytes + 64));
        if (dv) CHECK_OK(memset_device(dv, kCanary, bytes + 64));
    };
    auto run_multi = [&](Stream st) {
        kv_append_q4_steps(static_cast<uint8_t*>(dk), static_cast<uint8_t*>(dv),
                           static_cast<const int32_t*>(dtab), static_cast<const int32_t*>(dstep), step_stride, T,
                           static_cast<const float*>(dkc), static_cast<const float*>(dvc), s, st, nullptr);
    };
    struct Read {
        std::vector<uint8_t> k, v;
    };
    auto read_pool = [&]() {
        Read r;
        r.k.assign(bytes + 64, 0);
        CHECK(download(r.k.data(), dk, r.k.size()));
        if (dv) {
            r.v.assign(bytes + 64, 0);
            CHECK(download(r.v.data(), dv, r.v.size()));
        }
        return r;
    };

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream, 0));
    poison();
    run_multi(stream);
    CHECK_OK(stream_synchronize(stream));
    const Read multi = read_pool();
    CHECK(is_canary(multi.k.data() + bytes, 64));
    if (dv) CHECK(is_canary(multi.v.data() + bytes, 64));

    poison();
    for (int j = 0; j < T; ++j) {
        kv_append_q4_step(static_cast<uint8_t*>(dk), static_cast<uint8_t*>(dv),
                          static_cast<const int32_t*>(dtab),
                          static_cast<const int32_t*>(dstep) + size_t(j) * size_t(step_stride),
                          static_cast<const float*>(dkc) + size_t(j) * nvk,
                          static_cast<const float*>(dvc) + size_t(j) * nvk, s, stream, nullptr);
    }
    CHECK_OK(stream_synchronize(stream));
    const Read singles = read_pool();
    CHECK(is_canary(singles.k.data() + bytes, 64));
    if (dv) CHECK(is_canary(singles.v.data() + bytes, 64));

    char what[200];
    std::snprintf(what, sizeof what, "%s multi vs T single calls, K blocks", name);
    same_bytes(what, multi.k.data(), singles.k.data(), bytes);
    std::snprintf(what, sizeof what, "%s K blocks vs host reference", name);
    same_bytes(what, multi.k.data(), ref.k.data(), bytes);
    if (dv) {
        std::snprintf(what, sizeof what, "%s multi vs T single calls, V blocks", name);
        same_bytes(what, multi.v.data(), singles.v.data(), bytes);
        std::snprintf(what, sizeof what, "%s V blocks vs host reference", name);
        same_bytes(what, multi.v.data(), ref.v.data(), bytes);
    }

    Stream cap = nullptr;
    CHECK_OK(stream_create(&cap, 0));
    CHECK_OK(begin_capture(cap));
    run_multi(cap);
    Graph g = nullptr;
    CHECK_OK(end_capture(cap, &g));
    size_t nodes = 0;
    CHECK_OK(graph_node_count(g, &nodes));
    CHECK(nodes == 1);
    GraphExec x = nullptr;
    CHECK_OK(graph_instantiate(&x, g));
    CHECK_OK(graph_upload(x, nullptr));
    poison();
    CHECK_OK(graph_launch(x, cap));
    CHECK_OK(stream_synchronize(cap));
    const Read replay = read_pool();
    std::snprintf(what, sizeof what, "%s graph replay, K blocks", name);
    same_bytes(what, replay.k.data(), multi.k.data(), bytes);
    if (dv) {
        std::snprintf(what, sizeof what, "%s graph replay, V blocks", name);
        same_bytes(what, replay.v.data(), multi.v.data(), bytes);
    }

    std::printf("vk_kv_test: %s digest K %016llx V %016llx\n", name,
                (unsigned long long) digest(multi.k.data(), bytes),
                (unsigned long long) (dv ? digest(multi.v.data(), bytes) : 0ull));

    CHECK_OK(graph_exec_destroy(x));
    CHECK_OK(graph_destroy(g));
    CHECK_OK(stream_destroy(cap));
    CHECK_OK(stream_destroy(stream));
    if (dv) CHECK_OK(free_device(dv));
    for (void* p : {dk, dtab, dstep, dkc, dvc})
        if (p) CHECK_OK(free_device(p));
}

// ---- the FP16 pools (the DEFAULT --kv format): qsa.cu's kv_append_kernel / kv_gather_kernel ------------------
//
// The writer stores f16(kcur) / f16(vcur) into the resident page's cell; the reader is a pure uint2 copy of the
// selected cells into the fp16 scratch.  Neither does any arithmetic, so both are gated BITWISE against a host
// transcription of the same two kernels, at the pack's geometry and with a non-resident page.
void run_fp16_case(const char* name, QsaShapes s, int pages, const std::vector<int32_t>& table, unsigned seed) {
    const int cells = pages * int(s.page_size);
    const size_t n = size_t(s.n_head_kv) * size_t(s.head_dim);         // one cell's elements
    const size_t rows = size_t(pages) * size_t(s.n_head_kv) * size_t(s.page_size);

    std::vector<float> kcur(n), vcur(n);
    fill_cur(kcur, seed * 2u + 1u, 1.0f);
    fill_cur(vcur, seed * 2u + 2u, 1.0f);

    void* dk = dev_alloc(rows * size_t(s.head_dim) * 2 + 64);
    void* dv = dev_alloc(rows * size_t(s.head_dim) * 2 + 64);
    void* dtab = dev_alloc(table.size() * 4);
    void* dstep = dev_alloc(qsa_step_bytes());
    void* dkc = dev_alloc(n * 4);
    void* dvc = dev_alloc(n * 4);
    CHECK(dk && dv && dtab && dstep && dkc && dvc);
    if (!(dk && dv && dtab && dstep && dkc && dvc)) return;
    CHECK(upload(dtab, table.data(), table.size() * 4));
    CHECK(upload(dkc, kcur.data(), n * 4));
    CHECK(upload(dvc, vcur.data(), n * 4));

    const int pos = cells - 2;                    // a cell inside the last resident page
    int32_t host_step[kStepCount] = {};
    qsa_step_fill(host_step, pos, s);
    CHECK(upload(dstep, host_step, qsa_step_bytes()));
    CHECK_OK(memset_device(dk, kCanary, rows * size_t(s.head_dim) * 2 + 64));
    CHECK_OK(memset_device(dv, kCanary, rows * size_t(s.head_dim) * 2 + 64));

    kv_append_step(static_cast<uint16_t*>(dk), static_cast<uint16_t*>(dv),
                   static_cast<const int32_t*>(dtab), static_cast<const int32_t*>(dstep),
                   static_cast<const float*>(dkc), static_cast<const float*>(dvc), s, nullptr, nullptr);
    CHECK_OK(stream_synchronize(nullptr));

    // the reference: f16(kcur) at (page*kv_heads + h)*page_size + pos%page_size, and the canary elsewhere
    std::vector<uint16_t> want_k(rows * size_t(s.head_dim), 0xA5A5), want_v(rows * size_t(s.head_dim), 0xA5A5);
    const int page = table[size_t(pos) / size_t(s.page_size)];
    if (page >= 0)
        for (int h = 0; h < int(s.n_head_kv); ++h) {
            const size_t row = (size_t(page) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.page_size) +
                               size_t(pos) % size_t(s.page_size);
            for (int d = 0; d < int(s.head_dim); ++d) {
                want_k[row * size_t(s.head_dim) + size_t(d)] = f16_from_f32(kcur[size_t(h) * size_t(s.head_dim) + size_t(d)]);
                want_v[row * size_t(s.head_dim) + size_t(d)] = f16_from_f32(vcur[size_t(h) * size_t(s.head_dim) + size_t(d)]);
            }
        }
    std::vector<uint16_t> got(rows * size_t(s.head_dim));
    CHECK(download(got.data(), dk, got.size() * 2));
    char what[160];
    std::snprintf(what, sizeof what, "%s fp16 append K", name);
    same_bytes(what, reinterpret_cast<const uint8_t*>(got.data()), reinterpret_cast<const uint8_t*>(want_k.data()),
               got.size() * 2);
    CHECK(download(got.data(), dv, got.size() * 2));
    std::snprintf(what, sizeof what, "%s fp16 append V", name);
    same_bytes(what, reinterpret_cast<const uint8_t*>(got.data()), reinterpret_cast<const uint8_t*>(want_v.data()),
               got.size() * 2);

    // the gather: a subset of the written cells, bitwise the pool's own halves
    std::vector<int32_t> ids;
    for (int c = 0; c < cells; ++c) if (table[size_t(c) / size_t(s.page_size)] >= 0) ids.push_back(c);
    if (ids.size() > 4) ids.resize(4);
    const int n_ids = int(ids.size());
    if (n_ids > 0) {
        const size_t scratch_n = size_t(n_ids) * n;
        void* dksc = dev_alloc(scratch_n * 2 + 64);
        void* dvsc = dev_alloc(scratch_n * 2 + 64);
        void* dids = dev_alloc(size_t(n_ids) * 4);
        CHECK(dksc && dvsc && dids);
        if (dksc && dvsc && dids) {
            CHECK(upload(dids, ids.data(), size_t(n_ids) * 4));
            CHECK_OK(memset_device(dksc, kCanary, scratch_n * 2 + 64));
            CHECK_OK(memset_device(dvsc, kCanary, scratch_n * 2 + 64));
            int32_t gather_step[kStepCount] = {};
            gather_step[kStepWidth] = n_ids;
            CHECK(upload(dstep, gather_step, qsa_step_bytes()));
            kv_gather_step(static_cast<const uint16_t*>(dk), static_cast<const uint16_t*>(dv),
                           static_cast<const int32_t*>(dtab), static_cast<const int32_t*>(dids),
                           static_cast<const int32_t*>(dstep), n_ids, s, static_cast<uint16_t*>(dksc),
                           static_cast<uint16_t*>(dvsc), nullptr);
            CHECK_OK(stream_synchronize(nullptr));
            std::vector<uint16_t> want_sc(scratch_n), got_sc(scratch_n);
            for (int id = 0; id < n_ids; ++id)
                for (int h = 0; h < int(s.n_head_kv); ++h) {
                    const size_t row = (size_t(table[size_t(ids[size_t(id)]) / size_t(s.page_size)]) * size_t(s.n_head_kv) +
                                        size_t(h)) * size_t(s.page_size) +
                                       size_t(ids[size_t(id)]) % size_t(s.page_size);
                    for (int d = 0; d < int(s.head_dim); ++d) {
                        const size_t at = (size_t(id) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.head_dim) + size_t(d);
                        want_sc[at] = want_k[row * size_t(s.head_dim) + size_t(d)];
                    }
                }
            CHECK(download(got_sc.data(), dksc, got_sc.size() * 2));
            std::snprintf(what, sizeof what, "%s fp16 gather K", name);
            same_bytes(what, reinterpret_cast<const uint8_t*>(got_sc.data()),
                       reinterpret_cast<const uint8_t*>(want_sc.data()), scratch_n * 2);
            // V uses the same rows
            for (int id = 0; id < n_ids; ++id)
                for (int h = 0; h < int(s.n_head_kv); ++h) {
                    const size_t row = (size_t(table[size_t(ids[size_t(id)]) / size_t(s.page_size)]) * size_t(s.n_head_kv) +
                                        size_t(h)) * size_t(s.page_size) +
                                       size_t(ids[size_t(id)]) % size_t(s.page_size);
                    for (int d = 0; d < int(s.head_dim); ++d)
                        want_sc[(size_t(id) * size_t(s.n_head_kv) + size_t(h)) * size_t(s.head_dim) + size_t(d)] =
                            want_v[row * size_t(s.head_dim) + size_t(d)];
                }
            CHECK(download(got_sc.data(), dvsc, got_sc.size() * 2));
            std::snprintf(what, sizeof what, "%s fp16 gather V", name);
            same_bytes(what, reinterpret_cast<const uint8_t*>(got_sc.data()),
                       reinterpret_cast<const uint8_t*>(want_sc.data()), scratch_n * 2);
        }
        for (void* p : {dksc, dvsc, dids}) if (p) CHECK_OK(free_device(p));
    }
    for (void* p : {dk, dv, dtab, dstep, dkc, dvc}) if (p) CHECK_OK(free_device(p));
}

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_kv_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_kv_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    // 1. the pack's geometry, three pages, a permuted page table
    QsaShapes s = qsa_real_shapes();
    run_case("pack(256, page4, permuted)", s, 3, {2, 0, 1}, 1);

    // 2. one cell a page (the unpaged case), a deeper permutation
    QsaShapes s1 = s;
    s1.page_size = 1;
    run_case("page1(256, 6 pages)", s1, 6, {3, 0, 5, 1, 4, 2}, 2);

    // 3. the narrower head the module also serves: two 64-value groups, still a whole-word scale run
    QsaShapes s2 = s;
    s2.head_dim = 128;
    s2.page_size = 2;
    run_case("head128(page2)", s2, 3, {1, 2, 0}, 3);

    // 4. the rotation the q4 cache lives behind
    run_fwht_case();

    // 5. the q4_0 twin at the pack geometry, page 4; then page 1 and page 2
    run_q4_case("q4 pack(256, page4, permuted)", s, 3, {2, 0, 1}, 4);
    run_q4_case("q4 page1(256, 6 pages)", s1, 6, {3, 0, 5, 1, 4, 2}, 5);
    QsaShapes s3 = s;
    s3.page_size = 2;
    run_q4_case("q4 page2(256, 3 pages)", s3, 3, {1, 2, 0}, 6);

    // 6. the prompt's append: nine cells from page 1 of a four-page table, both forms, then a page the
    //    streaming driver left non-resident (nothing written, the canary stays)
    run_prompt_append("resident", -1);
    run_prompt_append("page 2 not resident", 2);
    run_prompt_append_host(true);
    run_prompt_append_host(false);

    // 7. gate 5: the ring's wrap, small enough for the 6900 and then the >16 GiB copy contract
    run_ring_gate(s);
    run_ring_giant(s);

    // 8. the verify window's multi-cell int8 append - padded strides, then contiguous strides with a
    //    non-resident page so only the tokens whose cell lands there skip their store
    // 10. the FP16 pools (the DEFAULT --kv): append + gather, bitwise, at the pack geometry and with a
    //     non-resident page (nothing written, the canary stays)
    run_fp16_case("fp16 pack(256, page4)", s, 3, {2, 0, 1}, 71);
    run_fp16_case("fp16 page1(256, 6 pages)", s1, 6, {3, 0, 5, 1, 4, 2}, 72);
    {
        QsaShapes s_abs = s;
        run_fp16_case("fp16 page 1 not resident", s_abs, 3, {0, -1, 2}, 73);
    }

    run_append_steps("steps padded strides", s, 2, 13, -1);
    run_append_steps("steps contiguous, page 1 absent", s, 0, 0, 1);
    run_append_groups(s);

    // 9. the q4_0 twin - a padded step stride, a non-resident page, and the folded plane (V shares K)
    run_append_q4_steps("q4 steps padded stride", s, 3, -1, false);
    run_append_q4_steps("q4 steps contiguous, page 1 absent", s, 0, 1, false);
    run_append_q4_steps("q4 steps folded plane", s, 0, -1, true);

    std::printf("vk_kv_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
