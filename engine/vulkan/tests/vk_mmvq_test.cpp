// engine/vulkan/tests/vk_mmvq_test.cpp - the dense GEMV gate: engine/mmvq.cpp's native_quantize_q8_1 and
// single-column native_mmvq (shaders/mmvq.comp) against host references, at the flagship pack's geometry.
//
// Three gates, each with its own reference and its own claim:
//
//   1. the q8_1 quantizer   bit-exact, all 36 bytes of every block, against iqhost::q8_1_store_block - which is
//                           itself the reference vk_grouped_test uses for the fused SwiGLU producer, so the
//                           pack's two q8_1 writers are held to one transcription of q8_1_finite.hpp.
//   2. the GEMV             bit-exact against a host transcription of the SAME order (one warp a row, k = lane,
//                           lane + 32, ..., then the 32-lane xor tree).  The dots underneath are the ones
//                           vk_qdot_test proves bit-exact against the stored CUDA goldens.
//   3. the whole row        relative L1 under 2e-2 against a DOUBLE-precision product of ggml's own dequantized
//                           weights, the bound and the reference core/native_dense_parity.cpp uses on the CUDA
//                           side.  This is the gate that would catch a mistake shared by the device and the host
//                           transcription (both read a scale from the same wrong byte), because this reference is
//                           transcribed from ggml-quants.c's dequantize_row_*, not from qdot.cuh.
//
// The summation order is this port's, not native_mmvq.cu's kernel's (whose thread/block mapping differs per
// format and per n_in).  That is allowed by the same argument the CUDA parity test rests on - the contract there
// is the L1 bound, not bits - so gate 2 defines the order and gate 3 bounds how good any order may be.
//
// Also checked: the host policy (native_mmvq_supported answers for exactly the pack's six dense formats),
// native_q8_1_bytes / native_mmvq_weight_bytes, the argument checks throwing as native_mmvq.cu's do, and that a
// 3-column call is bitwise three single-column calls (native_mmvq_multi_exact's property).
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "iq_host_dots.hpp"
#include "dense_host_dots.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/native_mmvq.hpp"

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

namespace {

namespace k = strata::kernels;

// qk values per block, bytes per block, dot calls per block and the iqs of call 0 - engine/mmvq.cpp's FmtD.
struct Fmt {
    int t;
    const char* name;
    int qk, bytes, ipb, step;
};
const Fmt kTypes[] = {
    {8, "Q8_0", 32, 34, 4, 2},      {12, "Q4_K", 256, 144, 16, 2}, {13, "Q5_K", 256, 176, 16, 2},
    {14, "Q6_K", 256, 210, 32, 1},  {20, "IQ4_NL", 32, 18, 2, 2},  {23, "IQ4_XS", 256, 136, 8, 4},
};

// the shapes the pack actually calls the dense GEMV with, plus two awkward ones
struct Shape {
    int n_in, n_out;
    const char* why;
};
const Shape kShapes[] = {
    {2560, 640, "ffn_gate/up_shexp"},   // the pack's shared-expert FF width in, 640 out
    {640, 2560, "ffn_down_shexp"},      // and back out to n_embd
    {160, 320, "per_layer_token_embd"}, // IQ4_NL 160 -> 320: n_in below one workgroup of rows, n_out not x8
    {2560, 37, "odd n_out"},            // 5 workgroups, the last one mostly idle
    {6144, 96, "ssm_out rows"},         // 24 superblocks: several RDNA steps and a padded last one (5 a step at 1 column)
};

bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

float h2f(uint16_t u) { return iqhost::f16_to_f32(u); }

// ---- the double-precision reference: ggml-quants.c's dequantize_row_*, transcribed in double ------------------
// ggml's own block structs and formulas (GGML_COMMON_* from strata-quant-common.h), so this shares no code and no
// byte offset with the shaders or with qdot.cuh.
inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

void dequant_double(int t, const uint8_t* p, int n, std::vector<double>& out) {
    out.assign((size_t) n, 0.0);
    double* y = out.data();
    if (t == 8) {
        for (int i = 0; i < n / QK8_0; ++i) {
            block_q8_0 b;
            std::memcpy(&b, p + (size_t) i * sizeof b, sizeof b);
            const double d = h2f(b.d);
            for (int j = 0; j < QK8_0; ++j) *y++ = d * (double) b.qs[j];
        }
    } else if (t == 12) {
        for (int i = 0; i < n / QK_K; ++i) {
            block_q4_K b;
            std::memcpy(&b, p + (size_t) i * sizeof b, sizeof b);
            const double d = h2f(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
            const double mn = h2f(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
            const uint8_t* q = b.qs;
            int is = 0;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, b.scales, &sc, &m);
                const double d1 = d * sc, m1 = mn * m;
                get_scale_min_k4(is + 1, b.scales, &sc, &m);
                const double d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
                q += 32;
                is += 2;
            }
        }
    } else if (t == 13) {
        for (int i = 0; i < n / QK_K; ++i) {
            block_q5_K b;
            std::memcpy(&b, p + (size_t) i * sizeof b, sizeof b);
            const double d = h2f(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
            const double mn = h2f(b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
            const uint8_t* ql = b.qs;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, b.scales, &sc, &m);
                const double d1 = d * sc, m1 = mn * m;
                get_scale_min_k4(is + 1, b.scales, &sc, &m);
                const double d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (b.qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (b.qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (t == 14) {
        for (int i = 0; i < n / QK_K; ++i) {
            block_q6_K b;
            std::memcpy(&b, p + (size_t) i * sizeof b, sizeof b);
            const double d = h2f(b.d);
            const uint8_t* ql = b.ql;
            const uint8_t* qh = b.qh;
            const int8_t* sc = b.scales;
            for (int m = 0; m < QK_K; m += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) (int8_t) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    } else if (t == 20) {
        for (int i = 0; i < n / QK4_NL; ++i) {
            block_iq4_nl b;
            std::memcpy(&b, p + (size_t) i * sizeof b, sizeof b);
            const double d = h2f(b.d);
            for (int j = 0; j < QK4_NL / 2; ++j) {
                y[j + 0] = d * kvalues_iq4nl[b.qs[j] & 0xf];
                y[j + QK4_NL / 2] = d * kvalues_iq4nl[b.qs[j] >> 4];
            }
            y += QK4_NL;
        }
    } else {   // 23 IQ4_XS
        for (int i = 0; i < n / QK_K; ++i) {
            block_iq4_xs b;
            std::memcpy(&b, p + (size_t) i * sizeof b, sizeof b);
            const double d = h2f(b.d);
            const uint8_t* qs = b.qs;
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                const int ls = ((b.scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b.scales_h >> 2 * ib) & 3) << 4);
                const double dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                    y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32;
                qs += 16;
            }
        }
    }
}

// ---- the host transcription of mmvq.comp's order ----------------------------------------------------------
// one dot, the format's own reference (the dense four from dense_host_dots.hpp with the fused tail the shaders
// write; the i-quants from iq_host_dots.hpp, which vk_qdot_test holds to the CUDA goldens)
float host_dot(const Fmt& f, const uint8_t* wrow, const uint8_t* y, int kbx, int iqs) {
    switch (f.t) {
        case 8: return dense_host::dot_q8_0(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 12: return dense_host::dot_q4_k(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 13: return dense_host::dot_q5_k(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        case 14: return dense_host::dot_q6_k(wrow, 0, y, 0, kbx, iqs, dense_host::kFma);
        default: return iqhost::dot(f.t, wrow, y, kbx, iqs);
    }
}

// mmvq.comp mode 1: k = lane, lane + 32, ... of nb * ipb calls, then the 32-lane xor tree
float host_row(const Fmt& f, const uint8_t* wrow, const uint8_t* y, int nb) {
    float s[32] = {};
    const int total = nb * f.ipb;
    for (int i = 0; i < total; ++i) s[i & 31] += host_dot(f, wrow, y, i / f.ipb, f.step * (i % f.ipb));
    iqhost::warp_sum_32(s);
    return s[0];
}

// mmvq.comp mode 3 (rdna_rows): HIP's RDNA kernels (kernels/cuda/rdna_mmvq.cu rdna_q6k_kernel, rdna_kq_kernel), which
// native_mmvq takes for Q6_K, Q4_K, Q5_K and IQ4_XS: lane L's superblock sums fma'd in order, then the xor tree 1 .. 16
int32_t host_dp4a(uint32_t a, uint32_t b, int32_t c) {
    for (int i = 0; i < 4; ++i) c += int32_t(int8_t(a >> (8 * i))) * int32_t(int8_t(b >> (8 * i)));
    return c;
}
uint32_t rd32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
uint32_t host_iq4_lut4(uint32_t idx) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= uint32_t(uint8_t(kv[(idx >> (8 * i)) & 15])) << (8 * i);
    return r;
}
bool rdna_fmt(int t) { return t == 12 || t == 13 || t == 14 || t == 23; }
float host_row_rdna(int t, const uint8_t* wrow, const uint8_t* y, int n_in) {
    const int nsb = n_in / 256, BB = t == 14 ? 210 : t == 12 ? 144 : t == 13 ? 176 : 136;
    float s[32] = {};
    for (int L = 0; L < 32; ++L) {
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* b = wrow + (size_t) sb * BB;
            int32_t w0, w1;
            float f1, f2 = 0.0f;
            int xb, xi;
            if (t == 14) {
                const int n = L >> 4, qd = (L >> 2) & 3, l = (L & 3) * 8;
                const int ql_off = n * 64 + (qd & 1) * 32 + l, qh_off = 128 + n * 32 + l, sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
                const int hs = 2 * qd, ns = qd >= 2 ? 4 : 0;
                const uint32_t lo0 = (rd32(b + ql_off) >> ns) & 0x0f0f0f0fu, lo1 = (rd32(b + ql_off + 4) >> ns) & 0x0f0f0f0fu;
                const uint32_t hi0 = ((rd32(b + qh_off) >> hs) & 0x03030303u) << 4, hi1 = ((rd32(b + qh_off + 4) >> hs) & 0x03030303u) << 4;
                w0 = int32_t((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                w1 = int32_t((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                uint16_t dh;
                std::memcpy(&dh, b + 208, 2);
                f1 = h2f(dh) * (float) (int8_t) b[sc_off];
                xb = n * 4 + qd;
                xi = l >> 2;
            } else {
                const int j = L >> 2, l0 = (L & 3) * 8;
                xb = j;
                xi = l0 >> 2;
                uint16_t d0, d1;
                std::memcpy(&d0, b, 2);
                std::memcpy(&d1, b + 2, 2);
                if (t == 23) {
                    const int hl = l0 >= 16 ? 4 : 0;
                    w0 = int32_t(host_iq4_lut4((rd32(b + 8 + 16 * j + (l0 & 15)) >> hl) & 0x0f0f0f0fu));
                    w1 = int32_t(host_iq4_lut4((rd32(b + 8 + 16 * j + (l0 & 15) + 4) >> hl) & 0x0f0f0f0fu));
                    const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((d1 >> (2 * j)) & 3) << 4);
                    f1 = h2f(d0) * (float) (ls - 32);
                } else {
                    const int qo = (t == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
                    uint32_t v0 = (rd32(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (rd32(b + qo + 4) >> ns) & 0x0f0f0f0fu;
                    if (t == 13) {
                        v0 |= ((rd32(b + 16 + l0) >> j) & 0x01010101u) << 4;
                        v1 |= ((rd32(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
                    }
                    w0 = int32_t(v0);
                    w1 = int32_t(v1);
                    const uint8_t* sc8 = b + 4;
                    int sc, m;
                    if (j < 4) { sc = sc8[j] & 63; m = sc8[j + 4] & 63; }
                    else { sc = (sc8[j + 4] & 0xF) | ((sc8[j - 4] >> 6) << 4); m = (sc8[j + 4] >> 4) | ((sc8[j] >> 6) << 4); }
                    f1 = h2f(d0) * (float) sc;
                    f2 = h2f(d1) * (float) m;
                }
            }
            const uint8_t* xq = y + (size_t) (sb * 8 + xb) * 36;
            uint16_t dh8;
            std::memcpy(&dh8, xq, 2);
            const float d8 = h2f(dh8);
            const uint32_t q0 = rd32(xq + 4 + 4 * xi), q1 = rd32(xq + 8 + 4 * xi);
            const int32_t s1 = host_dp4a(uint32_t(w1), q1, host_dp4a(uint32_t(w0), q0, 0));
            if (t == 12 || t == 13) {
                const int32_t s2 = host_dp4a(0x01010101u, q1, host_dp4a(0x01010101u, q0, 0));
                // HIP's fmaf(d8, f1 * s1 - f2 * s2, acc) as hipcc contracts it (checked against HIP's own output)
                const float p2 = f2 * (float) s2;
                s[L] = std::fma(d8, std::fma(f1, (float) s1, -p2), s[L]);
            } else {
                s[L] = std::fma(f1 * d8, (float) s1, s[L]);
            }
        }
    }
    for (int o = 1; o <= 16; o <<= 1) {
        float t2[32];
        for (int i = 0; i < 32; ++i) t2[i] = s[i] + s[i ^ o];
        std::memcpy(s, t2, sizeof s);
    }
    return s[0];
}

double rel_l1(const std::vector<float>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        n += std::fabs((double) a[i] - b[i]);
        d += std::fabs(b[i]);
    }
    return n / (d + 1e-30);
}

// ---- fixtures ----------------------------------------------------------------------------------------------
// random blocks, then the fp16 block scales overwritten with small values (so the double reference and the dots
// stay finite and the block sums do not swamp the per-weight term)
void fill_weights(std::vector<uint8_t>& blob, const Fmt& f, int n_in, int n_out, unsigned seed) {
    std::mt19937 rng(seed);
    blob.assign((size_t) n_out * (size_t) (n_in / f.qk) * (size_t) f.bytes, 0);
    for (auto& b : blob) b = (uint8_t) rng();
    const int nb = n_in / f.qk;
    for (int r = 0; r < n_out; ++r)
        for (int k = 0; k < nb; ++k) {
            uint8_t* blk = &blob[((size_t) r * nb + k) * (size_t) f.bytes];
            const float d = 0.002f + 0.0005f * float((r + k) % 7);
            const uint16_t hd = iqhost::f32_to_f16_bits(d), hm = iqhost::f32_to_f16_bits(d * 0.5f);
            std::memcpy(blk + 0, &hd, 2);          // d: every format but Q6_K keeps it at block offset 0
            if (f.t == 12 || f.t == 13) std::memcpy(blk + 2, &hm, 2);   // dmin
            if (f.t == 14) std::memcpy(blk + 208, &hd, 2);
        }
}

// activations: standard normal plus one outlier per 64 elements, as native_dense_parity.cpp draws them
void fill_x(std::vector<float>& x, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    x.resize((size_t) n);
    for (auto& v : x) v = nd(rng);
    for (int i = 0; i < n; i += 64) x[(size_t) i] *= 12.f;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_mmvq_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_mmvq_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    // native_mmvq.cu requires an explicit non-null stream and the engine's gemv_quantized refuses a null one, so
    // every call below takes this stream (never the default one) - the contract the decode path actually uses.
    Stream st = nullptr;
    CHECK_OK(stream_create(&st));
    void* const sk = (void*) st;

    // ---- the LAST BYTE OF A WEIGHT TENSOR (the window's first-replay VM fault) -----------------------------
    // Q6_K's block is 210 bytes and its `d` field sits at byte 208, read as a 32-bit word at a byte address, so
    // the last block of the last row touches 4 bytes PAST the tensor.  Q6_K 2560x10240 is exactly 21,504,000 B,
    // a whole number of 4 KiB pages: with no slack in the allocation the read left the buffer and the card
    // faulted (the fault page was exactly that allocation's end).  This case reads the last row of
    // a Q6_K matrix sized to the byte, so the allocator's slack is what it is testing.
    {
        const int n_in = 2560, n_out = 10240;      // blk.0.attn_qkv's shape, ggml's Q6_K
        const size_t nb = size_t(n_in / 256), row_bytes = nb * 210;
        std::vector<uint8_t> w(row_bytes * size_t(n_out));
        // a REALISTIC Q6_K tensor: random quant bytes are fine, but the scales must be in a sane range or the
        // products overflow to NaN and the gate measures nothing (the first version read 2,789 NaN rows).
        {
            Fmt f6{};
            for (const Fmt& f : kTypes) if (f.t == 14) f6 = f;
            fill_weights(w, f6, n_in, n_out, 7);
        }
        void* dw = nullptr;
        CHECK_OK(malloc_device_raw(&dw, w.size()));            // exactly the tensor's bytes, as native_dense allocates it
        void* dq = nullptr;
        CHECK_OK(malloc_device_raw(&dq, size_t(n_in / 32) * 36));
        void* dy = nullptr;
        CHECK_OK(malloc_device_raw(&dy, size_t(n_out) * 4));
        CHECK(dw && dq && dy);
        if (dw && dq && dy) {
            CHECK_OK(memcpy_sync(dw, w.data(), w.size(), kHostToDevice));
            CHECK_OK(memset_device(dq, 0x3c, size_t(n_in / 32) * 36));
            CHECK_OK(memset_device(dy, 0, size_t(n_out) * 4));
            k::native_mmvq(14, dw, dq, static_cast<float*>(dy), n_in, n_out, 1, sk);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> y(size_t(n_out), 0.0f);
            CHECK_OK(memcpy_sync(y.data(), dy, y.size() * 4, kDeviceToHost));
            size_t n_nf = 0, first = 0;
            for (size_t i = 0; i < y.size(); ++i)
                if (!std::isfinite(y[i])) { if (n_nf == 0) first = i; ++n_nf; }
            const bool finite = n_nf == 0;
            ++g_checks;
            std::printf("vk_mmvq_test: Q6_K 2560x10240 at the exact byte size (last block's d past the tensor): "
                        "%s", finite ? "ran, outputs finite\n" : "*** NOT FINITE *** ");
            if (!finite)
                std::printf("%zu of %zu rows non-finite, first at %zu (value %g) - rows 0..%d are below the last "
                            "block, so a nonzero count means the read is wrong, not the tail\n",
                            n_nf, y.size(), first, double(y[first]), n_out - 1);
            if (!finite) ++g_fail;
        }
        for (void* p : {dw, dq, dy}) if (p) CHECK_OK(free_device(p));
    }

    // ---- 0. the host policy ------------------------------------------------------------------------------------
    for (const Fmt& f : kTypes) {
        CHECK(k::native_mmvq_supported(f.t));
        if (!k::native_mmvq_supported(f.t)) std::printf("FAIL native_mmvq_supported(%d) is false\n", f.t);
    }
    // everything this backend has no device-gated dot for answers no: Q4_0/Q5_0/Q5_1 (2/6/7), Q3_K (11), the
    // IQ2_XXS/IQ2_XS pair (16/17), the experts' formats (18/21/22), Q2_0 (42), NVFP4 (40) and the trellis tail
    for (int t : {2, 6, 7, 11, 16, 17, 18, 21, 22, 29, 40, 42, 144, 145, 146, 147, 148, 149}) {
        if (k::native_mmvq_supported(t)) {
            std::printf("FAIL native_mmvq_supported(%d) is true\n", t);
            ++g_fail;
        }
        ++g_checks;
    }
    CHECK(k::native_q8_1_bytes(2560) == (size_t) (2560 / 32) * 36);
    CHECK(k::native_q8_1_bytes(2560, 3) == (size_t) 3 * (2560 / 32) * 36);
    for (const Fmt& f : kTypes) {
        CHECK(k::native_mmvq_weight_bytes(f.t, 2560, 7) == (size_t) 7 * (2560 / f.qk) * (size_t) f.bytes);
    }
    // the argument checks throw, as native_mmvq.cu's do (the engine reports them by projection name)
    auto throws = [](auto fn) {
        try {
            fn();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    CHECK(throws([] { (void) k::native_mmvq_weight_bytes(11, 2560, 7); }));   // no kernel for Q3_K
    CHECK(throws([] { (void) k::native_q8_1_bytes(2500); }));                  // not a multiple of 32
    CHECK(throws([] { (void) k::native_q8_1_bytes(2560, 0); }));               // ncols < 1
    CHECK(throws([] { (void) k::native_mmvq_weight_bytes(8, 2500, 7); }));     // 2500 % 32
    CHECK(throws([] { (void) k::native_mmvq_weight_bytes(14, 2560, 0); }));    // n_out <= 0
    CHECK(throws([] { k::native_quantize_q8_1(nullptr, nullptr, 2500, 1, (void*) 1); }));
    CHECK(throws([] { k::native_mmvq(8, nullptr, nullptr, nullptr, 2560, 7, 1, (void*) 1); }));
    CHECK(throws([] { k::native_mmvq(11, nullptr, nullptr, nullptr, 2560, 7, 1, (void*) 1); }));

    for (const Fmt& f : kTypes) {
        for (const Shape& sh : kShapes) {
            if (sh.n_in % f.qk != 0) continue;
            const int nb = sh.n_in / f.qk;
            const size_t row_bytes = (size_t) nb * (size_t) f.bytes;
            std::vector<uint8_t> whost;
            fill_weights(whost, f, sh.n_in, sh.n_out, 1000u + (unsigned) f.t);
            std::vector<float> x;
            fill_x(x, sh.n_in, 77u + (unsigned) f.t);

            // ---- device side ---------------------------------------------------------------------------------
            void* dw = nullptr;
            void* dx = nullptr;
            void* dxq = nullptr;
            void* dy = nullptr;
            void* dy3 = nullptr;
            CHECK_OK(malloc_device_raw(&dw, whost.size()));
            CHECK_OK(malloc_device_raw(&dx, x.size() * 4));
            CHECK_OK(malloc_device_raw(&dxq, k::native_q8_1_bytes(sh.n_in)));
            CHECK_OK(malloc_device_raw(&dy, (size_t) sh.n_out * 4));
            CHECK_OK(malloc_device_raw(&dy3, (size_t) 7 * sh.n_out * 4));
            CHECK_OK(memcpy_sync(dw, whost.data(), whost.size(), kHostToDevice));
            CHECK_OK(memcpy_sync(dx, x.data(), x.size() * 4, kHostToDevice));

            // ---- 1. the q8_1 quantizer ---------------------------------------------------------------------
            k::native_quantize_q8_1((const float*) dx, dxq, sh.n_in, 1, sk);
            CHECK_OK(stream_synchronize(st));
            std::vector<uint8_t> xq(k::native_q8_1_bytes(sh.n_in));
            CHECK_OK(memcpy_sync(xq.data(), dxq, xq.size(), kDeviceToHost));
            int q_bad = 0, q_blocks = 0;
            for (int b = 0; b < sh.n_in / 32; ++b) {
                uint8_t ref[36];
                iqhost::q8_1_store_block(&x[(size_t) b * 32], ref);
                if (std::memcmp(ref, &xq[(size_t) b * 36], 36) != 0) {
                    // the hex dump is here because a q8_1 mismatch is nearly always one field: d or s by a half
                    // ulp (the driver's pack conversion), or a code at a rounding boundary
                    if (q_bad == 0) {
                        std::printf("FAIL %s %dx%d: q8_1 block %d differs\n  ref", f.name, sh.n_in, sh.n_out, b);
                        for (int i = 0; i < 36; ++i) std::printf(" %02x", ref[i]);
                        std::printf("\n  dev");
                        for (int i = 0; i < 36; ++i) std::printf(" %02x", xq[(size_t) b * 36 + i]);
                        std::printf("\n");
                    }
                    ++q_bad;
                }
                ++q_blocks;
            }
            CHECK(q_bad == 0);
            ++g_checks;   // one check per (format, shape) for the block sweep, the count is reported

            // ---- 2. the GEMV, bitwise against the host transcription of the same order ----------------------
            k::native_mmvq(f.t, dw, dxq, (float*) dy, sh.n_in, sh.n_out, 1, sk);
            CHECK_OK(stream_synchronize(st));
            std::vector<float> ydev((size_t) sh.n_out);
            CHECK_OK(memcpy_sync(ydev.data(), dy, ydev.size() * 4, kDeviceToHost));
            int y_bad = 0;
            for (int r = 0; r < sh.n_out; ++r) {
                const float h = rdna_fmt(f.t) && sh.n_in % 256 == 0
                                    ? host_row_rdna(f.t, whost.data() + (size_t) r * row_bytes, xq.data(), sh.n_in)
                                    : host_row(f, whost.data() + (size_t) r * row_bytes, xq.data(), nb);
                if (!same_bits(h, ydev[(size_t) r]) && y_bad++ < 5)
                    std::printf("FAIL %s %dx%d: row %d device %.9g host %.9g\n", f.name, sh.n_in, sh.n_out, r,
                                ydev[(size_t) r], h);
                ++g_checks;
            }
            CHECK(y_bad == 0);

            // ---- 3. the row against the double-precision dequantized product -------------------------------
            std::vector<double> wd;
            std::vector<double> ref((size_t) sh.n_out);
            for (int r = 0; r < sh.n_out; ++r) {
                dequant_double(f.t, whost.data() + (size_t) r * row_bytes, sh.n_in, wd);
                double a = 0;
                for (int c = 0; c < sh.n_in; ++c) a += wd[(size_t) c] * (double) x[(size_t) c];
                ref[(size_t) r] = a;
            }
            const double l1 = rel_l1(ydev, ref);
            if (l1 >= 2e-2) {
                std::printf("FAIL %s %dx%d: relative L1 %.3e over the 2e-2 bound\n", f.name, sh.n_in, sh.n_out, l1);
                ++g_fail;
            }
            ++g_checks;

            // ---- 4. seven columns in one launch (the DFlash2 head) == seven single-column calls ------------------
            {
                std::vector<float> x3((size_t) 7 * sh.n_in), tmp;
                for (int j = 0; j < 7; ++j) {
                    fill_x(tmp, sh.n_in, 500u + (unsigned) j);
                    std::copy(tmp.begin(), tmp.end(), x3.begin() + (size_t) j * sh.n_in);
                }
                void* dx3 = nullptr;
                void* dxq3 = nullptr;
                CHECK_OK(malloc_device_raw(&dx3, x3.size() * 4));
                CHECK_OK(malloc_device_raw(&dxq3, k::native_q8_1_bytes(sh.n_in, 7)));
                CHECK_OK(memcpy_sync(dx3, x3.data(), x3.size() * 4, kHostToDevice));
                k::native_quantize_q8_1((const float*) dx3, dxq3, sh.n_in, 7, sk);
                k::native_mmvq(f.t, dw, dxq3, (float*) dy3, sh.n_in, sh.n_out, 7, sk);
                CHECK_OK(stream_synchronize(st));
                std::vector<float> y3((size_t) 7 * sh.n_out);
                CHECK_OK(memcpy_sync(y3.data(), dy3, y3.size() * 4, kDeviceToHost));
                int c_bad = 0;
                for (int j = 0; j < 7; ++j) {
                    k::native_mmvq(f.t, dw, (const uint8_t*) dxq3 + (size_t) j * (sh.n_in / 32) * 36,
                                   (float*) dy, sh.n_in, sh.n_out, 1, sk);
                    CHECK_OK(stream_synchronize(st));
                    std::vector<float> y1((size_t) sh.n_out);
                    CHECK_OK(memcpy_sync(y1.data(), dy, y1.size() * 4, kDeviceToHost));
                    for (int r = 0; r < sh.n_out; ++r)
                        if (!same_bits(y1[(size_t) r], y3[(size_t) j * sh.n_out + r]) && c_bad++ == 0)
                            std::printf("FAIL %s %dx%d: column %d row %d differs from its single-column call\n",
                                        f.name, sh.n_in, sh.n_out, j, r);
                }
                CHECK(c_bad == 0);
                free_device(dx3);
                free_device(dxq3);
            }

            std::printf("vk_mmvq_test: %-6s %5dx%-5d q8_1 %4d blocks, %5d rows bit-exact, rel L1 %.2e\n", f.name,
                        sh.n_in, sh.n_out, q_blocks, sh.n_out, l1);

            free_device(dw);
            free_device(dx);
            free_device(dxq);
            free_device(dy);
            free_device(dy3);
        }
    }

    CHECK_OK(stream_destroy(st));
    std::printf("vk_mmvq_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
