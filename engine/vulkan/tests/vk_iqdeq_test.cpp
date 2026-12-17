// engine/vulkan/tests/vk_iqdeq_test.cpp - the prompt path's IQ test: an IQ pack's expert blocks to FP16 (src/engine/
// iq_dequant_f16.cpp over shaders/pf_iq_dequant.comp).
//
// The reference is LLAMA.CPP'S OWN dequantize_row_iq2_s / iq3_xxs / iq3_s / iq4_nl / iq4_xs / q2_0 / q4_K / q5_K / q6_K
// transcribed (the K-quants in the CUDA's arithmetic order, see ref_q45_k)
// here (ggml/src/ggml-quants.c), not the CUDA kernel the shader was written from: two independent
// transcriptions of one format is what catches a shared misreading, and the pair has to agree bitwise on
// every value.
//
//   flat   iq_dequant_f16: 3 superblocks a format, random bytes throughout - which is what makes every one of
//          iq2s_grid's 1024 entries, every iq3s_grid entry and every sign mask value reachable - with `d` forced
//          finite (a random half's exponent 31 would make the comparison about NaN payloads, not about
//          dequantization).  Also with the one-float `scale` the NVFP4 down path applies.
//   gu     iq_dequant_gu_f16: a 3 x (n_embd 512) role matrix, so two superblocks a row: the interleaved
//          rows 2r / 2r+1 layout, and the two-scale `tail`.
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/iq_kernels.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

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

constexpr int QK = 256;

uint32_t g_seed = 9;
uint8_t rnd8() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return uint8_t(g_seed >> 16);
}

void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}

// a superblock's bytes, with its fp16 scale forced finite and small
void fill_block(uint8_t* b, size_t bytes, bool has_d) {
    for (size_t i = 0; i < bytes; ++i) b[i] = rnd8();
    if (has_d) {
        const float d = 0.001f + float(rnd8()) / 255.0f * 0.02f;
        const uint16_t h = strata::kernels::f16_from_f32(d);
        b[0] = uint8_t(h & 0xFFu);
        b[1] = uint8_t(h >> 8);
    }
}

// ---- llama.cpp's dequantizers, transcribed ----------------------------------------------------------------
float f16v(const uint8_t* p) {
    return strata::kernels::f32_from_f16(uint16_t(p[0] | (p[1] << 8)));
}

void ref_iq2_s(const uint8_t* x, float* out) {   // dequantize_row_iq2_s
    const float d = f16v(x);
    const uint8_t* qs = x + 2;                // qs[QK_K/4]
    const uint8_t* qh = qs + QK / 4;          // qh[QK_K/32]
    const uint8_t* scales = qh + QK / 32;     // scales[QK_K/32]
    const uint8_t* signs = qs + QK / 8;
    float* y = out;
    for (int ib32 = 0; ib32 < QK / 32; ++ib32) {
        const float db[2] = {d * (0.5f + (scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (scales[ib32] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t* grid = (const uint8_t*) (iq2s_grid + ((qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300))));
            for (int j = 0; j < 8; ++j) y[j] = dl * (float) grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

void ref_iq3_xxs(const uint8_t* x, float* out) {   // dequantize_row_iq3_xxs
    const float d = f16v(x);
    const uint8_t* qs = x + 2;                     // qs[3*QK_K/8]
    const uint8_t* gas = qs + QK / 4;              // scales_and_signs
    float* y = out;
    for (int ib32 = 0; ib32 < QK / 32; ++ib32) {
        uint32_t aux32;
        std::memcpy(&aux32, gas + 4 * ib32, 4);
        const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t* g1 = (const uint8_t*) (iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t* g2 = (const uint8_t*) (iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * (float) g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * (float) g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

void ref_iq3_s(const uint8_t* x, float* out) {   // dequantize_row_iq3_s
    const float d = f16v(x);
    const uint8_t* qs = x + 2;                   // qs[QK_K/4]
    const uint8_t* qh = qs + QK / 4;             // qh[QK_K/32]
    const uint8_t* signs = qh + QK / 32;         // signs[QK_K/8]
    const uint8_t* scales = signs + QK / 8;      // scales[QK_K/64]
    float* y = out;
    for (int ib32 = 0; ib32 < QK / 32; ib32 += 2) {
        const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
        const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
        for (int half = 0; half < 2; ++half) {
            const float db = half == 0 ? db1 : db2;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* g1 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256)));
                const uint8_t* g2 = (const uint8_t*) (iq3s_grid + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * (float) g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * (float) g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

void ref_iq4_nl(const uint8_t* x, float* out) {   // dequantize_row_iq4_nl: 8 blocks of 32 a superblock
    float* y = out;
    for (int ib = 0; ib < QK / 32; ++ib) {
        const uint8_t* b = x + size_t(ib) * 18;
        const float d = f16v(b);
        for (int j = 0; j < 16; ++j) y[j] = d * (float) kvalues_iq4nl[b[2 + j] & 0xf];
        for (int j = 0; j < 16; ++j) y[j + 16] = d * (float) kvalues_iq4nl[b[2 + j] >> 4];
        y += 32;
    }
}

void ref_iq4_xs(const uint8_t* x, float* out) {   // dequantize_row_iq4_xs
    float* y = out;
    const uint8_t* qs = x + 8;   // d, scales_h[2], scales_l[4], qs[128]
    const float d = f16v(x);
    const uint16_t sh = uint16_t(x[2] | (x[3] << 8));
    for (int ib = 0; ib < QK / 32; ++ib) {
        const int ls = ((x[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) y[j] = dl * (float) kvalues_iq4nl[qs[j] & 0xf];
        for (int j = 0; j < 16; ++j) y[j + 16] = dl * (float) kvalues_iq4nl[qs[j] >> 4];
        y += 32;
        qs += 16;
    }
}

void ref_q2_0(const uint8_t* x, float* out) {   // dequantize_row_q2_0: four 64-value blocks
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = x + size_t(b) * 18;
        const float d = f16v(blk);
        for (int j = 0; j < 64; ++j) {
            const uint8_t q = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
            out[b * 64 + j] = (float) ((int) q - 1) * d;
        }
    }
}

// the K-quants of Unsloth's UD files (dequantize_row_q4_K / _q5_K / _q6_K), with the CUDA's arithmetic order
// (iq_kernels.cu dq_q4_k / dq_q5_k: d1 * q - m1 contracted to one fma; dq_q6_k: (d * sc) * q)
int k4(const uint8_t* s, int j, bool m) {   // get_scale_min_k4
    if (j < 4) return s[j + (m ? 4 : 0)] & 63;
    return m ? ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) : ((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4));
}
void ref_q45_k(const uint8_t* x, float* out, bool q5) {
    const float d = f16v(x), dmin = f16v(x + 2);
    const uint8_t* qh = x + 16;
    const uint8_t* ql = x + (q5 ? 48 : 16);
    for (int il = 0; il < 4; ++il)
        for (int hi = 0; hi < 2; ++hi) {
            const int sub = 2 * il + hi;
            const float d1 = d * float(k4(x + 4, sub, false)), m1 = dmin * float(k4(x + 4, sub, true));
            for (int l = 0; l < 32; ++l) {
                int q = hi ? (ql[32 * il + l] >> 4) : (ql[32 * il + l] & 0xF);
                if (q5 && (qh[l] & (1 << sub))) q += 16;
                out[64 * il + 32 * hi + l] = std::fma(d1, float(q), -m1);
            }
        }
}
void ref_q6_k(const uint8_t* x, float* out) {
    const float d = f16v(x + 208);
    for (int ip = 0; ip < 2; ++ip)
        for (int il = 0; il < 32; ++il) {
            const uint8_t* ql = x + 64 * ip + il;
            const uint8_t qh = x[128 + 32 * ip + il];
            const int8_t* sc = reinterpret_cast<const int8_t*>(x + 192 + 8 * ip + il / 16);
            float* y = out + 128 * ip + il;
            y[0] = d * float(sc[0]) * float(int((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
            y[32] = d * float(sc[2]) * float(int((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
            y[64] = d * float(sc[4]) * float(int((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32);
            y[96] = d * float(sc[6]) * float(int((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
        }
}

void ref_q2_k(const uint8_t* x, float* out) {   // dq_q2_k: dl * q - ml, contracted
    const float d = f16v(x + 80), dmin = f16v(x + 82);
    for (int n = 0; n < 2; ++n)
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 32; ++l) {
                const uint8_t sc = x[8 * n + 2 * j + l / 16];
                const int q = (x[16 + 32 * n + l] >> (2 * j)) & 3;
                out[128 * n + 32 * j + l] = std::fma(d * float(sc & 0xF), float(q), -(dmin * float(sc >> 4)));
            }
}
void ref_q3_k(const uint8_t* x, float* out) {   // dq_q3_k: (d * (us - 32)) * (q - (hbit ? 0 : 4))
    const uint8_t* s = x + 96;
    for (int n = 0; n < 2; ++n)
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 32; ++l) {
                const int is = 8 * n + 2 * j + l / 16;
                const int us = is < 4  ? ((s[is] & 0xF) | ((s[is + 8] & 3) << 4)) :
                               is < 8  ? ((s[is] & 0xF) | (((s[is + 4] >> 2) & 3) << 4)) :
                               is < 12 ? ((s[is - 8] >> 4) | (((s[is] >> 4) & 3) << 4)) :
                                         ((s[is - 8] >> 4) | (((s[is - 4] >> 6) & 3) << 4));
                const int q = ((x[32 + 32 * n + l] >> (2 * j)) & 3) - ((x[l] & (1 << (4 * n + j))) ? 0 : 4);
                out[128 * n + 32 * j + l] = (f16v(x + 108) * float(us - 32)) * float(q);
            }
}

size_t sb_bytes(int type);

void reference(int type, const uint8_t* blob, int64_t nsb, float* out) {
    for (int64_t i = 0; i < nsb; ++i) {
        const uint8_t* b = blob + i * sb_bytes(type);
        float* y = out + i * QK;
        switch (type) {
            case 12: ref_q45_k(b, y, false); break;
            case 13: ref_q45_k(b, y, true); break;
            case 14: ref_q6_k(b, y); break;
            case 10: ref_q2_k(b, y); break;
            case 11: ref_q3_k(b, y); break;
            case 22: ref_iq2_s(b, y); break;
            case 18: ref_iq3_xxs(b, y); break;
            case 21: ref_iq3_s(b, y); break;
            case 20: ref_iq4_nl(b, y); break;
            case 23: ref_iq4_xs(b, y); break;
            default: ref_q2_0(b, y); break;
        }
    }
}

size_t sb_bytes(int type) {
    return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : type == 10 ? 84 : type == 11 ? 110 :
           type == 22 ? 82 : type == 18 ? 98 : type == 21 ? 110 : type == 42 ? 72 : type == 20 ? 144 : 136;
}
// a superblock of random bytes with its scales finite (Q4_K / Q5_K: d and dmin; Q6_K: d at 208)
void fill_sb(int type, uint8_t* b) {
    fill_block(b, sb_bytes(type), true);
    if (type == 12 || type == 13) {
        const uint16_t h = strata::kernels::f16_from_f32(0.0005f + float(rnd8()) / 255.0f * 0.005f);
        b[2] = uint8_t(h & 0xFFu);
        b[3] = uint8_t(h >> 8);
    }
    if (type == 10 || type == 11) {   // Q2_K: d@80, dmin@82; Q3_K: d@108
        const size_t at = type == 10 ? 80 : 108;
        for (size_t k = 0; k < (type == 10 ? 2u : 1u); ++k) {
            const uint16_t h = strata::kernels::f16_from_f32(0.0005f + float(rnd8()) / 255.0f * 0.005f);
            b[at + 2 * k] = uint8_t(h & 0xFFu);
            b[at + 2 * k + 1] = uint8_t(h >> 8);
        }
    }
    if (type == 14) {
        const uint16_t h = strata::kernels::f16_from_f32(0.0005f + float(rnd8()) / 255.0f * 0.005f);
        b[208] = uint8_t(h & 0xFFu);
        b[209] = uint8_t(h >> 8);
    }
}
const char* type_name(int t) {
    switch (t) {
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        default: return "Q2_0";
    }
}

// compare the device's halves against f16(the reference's float): the kernel converts one f32 product with
// __float2half_rn, so the pair must agree BITWISE
size_t differing(const std::vector<uint16_t>& got, const std::vector<float>& want, size_t* first) {
    size_t n = 0;
    for (size_t i = 0; i < want.size(); ++i)
        if (got[i] != strata::kernels::f16_from_f32(want[i])) {
            if (n == 0 && first != nullptr) *first = i;
            ++n;
        }
    return n;
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_iqdeq_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_iqdeq_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    const int64_t nsb = 3;
    const size_t nval = size_t(nsb) * QK;

    // ---- flat: the down role
    for (int type : {18, 20, 21, 22, 23, 42, 12, 13, 14, 10, 11}) {
        std::vector<uint8_t> blob(size_t(nsb) * sb_bytes(type));
        for (int64_t i = 0; i < nsb; ++i) fill_sb(type, blob.data() + i * sb_bytes(type));
        std::vector<float> want(nval);
        reference(type, blob.data(), nsb, want.data());

        void* dblob = dev_alloc(blob.size());
        void* ddst = dev_alloc(nval * 2);
        CHECK(dblob && ddst);
        if (dblob && ddst) {
            CHECK_OK(memcpy_sync(dblob, blob.data(), blob.size(), kHostToDevice));
            CHECK_OK(memset_device(ddst, 0xCD, nval * 2));
            strata::kernels::iq_dequant_f16(type, dblob, int64_t(nval), static_cast<uint16_t*>(ddst), stream, nullptr);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got(nval);
            CHECK_OK(memcpy_sync(got.data(), ddst, nval * 2, kDeviceToHost));
            size_t first = 0;
            const size_t bad = differing(got, want, &first);
            ++g_checks;
            std::printf("vk_iqdeq_test: flat %-8s %zu values: %s", type_name(type), nval,
                        bad == 0 ? "bitwise" : "*** DIFFERS ***");
            if (bad != 0) {
                std::printf(" (%zu values, first at %zu: device %04x, reference %04x)", bad, first,
                            unsigned(got[first]), unsigned(strata::kernels::f16_from_f32(want[first])));
                // which bit of the value: the sign, or the magnitude
                const uint16_t a = got[first], b = strata::kernels::f16_from_f32(want[first]);
                std::printf("[diff %04x]", unsigned(a ^ b));
                const size_t sb = first / QK, j = first % QK;
                const uint8_t* blk = blob.data() + sb * sb_bytes(type);
                std::printf(" sb %zu value %zu: block bytes 0..3 %02x %02x %02x %02x, 34..37 %02x %02x %02x %02x",
                            sb, j, blk[0], blk[1], blk[2], blk[3], blk[34], blk[35], blk[36], blk[37]);
            }
            std::printf("\n");
            if (bad != 0) ++g_fail;

            // the one-float scale (the NVFP4 down path): the CONVERTED value times it, converted again
            const float sc = 1.5f;
            void* dscale = dev_alloc(4);
            CHECK(dscale);
            if (dscale) {
                CHECK_OK(memcpy_sync(dscale, &sc, 4, kHostToDevice));
                strata::kernels::iq_dequant_f16(type, dblob, int64_t(nval), static_cast<uint16_t*>(ddst), stream,
                                                static_cast<const float*>(dscale));
                CHECK_OK(stream_synchronize(stream));
                CHECK_OK(memcpy_sync(got.data(), ddst, nval * 2, kDeviceToHost));
                size_t sfirst = 0;
                size_t sbad = 0;
                for (size_t i = 0; i < nval; ++i) {
                    const float v = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(want[i])) * sc;
                    if (got[i] != strata::kernels::f16_from_f32(v)) {
                        if (sbad == 0) sfirst = i;
                        ++sbad;
                    }
                }
                ++g_checks;
                std::printf("vk_iqdeq_test: flat %-8s with the down scale: %s\n", type_name(type),
                            sbad == 0 ? "bitwise" : "*** DIFFERS ***");
                if (sbad != 0) {
                    std::printf("   %zu values, first at %zu\n", sbad, sfirst);
                    ++g_fail;
                }
                CHECK_OK(free_device(dscale));
            }
        }
        for (void* p : {dblob, ddst}) if (p) CHECK_OK(free_device(p));
    }

    // ---- gate/up: the interleaved rows, with the two-scale tail
    for (int type : {18, 20, 21, 22, 23, 42, 12, 13, 14, 10, 11}) {
        const int64_t rows = 3, n_embd = 512;   // 2 superblocks a row
        const int64_t per_row = n_embd / 256;
        std::vector<uint8_t> gate(size_t(rows * per_row) * sb_bytes(type)), up(gate.size());
        for (auto& b : gate) b = rnd8();
        for (auto& b : up) b = rnd8();
        for (int64_t i = 0; i < rows * per_row; ++i) {
            fill_sb(type, gate.data() + i * sb_bytes(type));
            fill_sb(type, up.data() + i * sb_bytes(type));
        }
        std::vector<float> wgate(size_t(rows * per_row) * QK), wup(wgate.size());
        reference(type, gate.data(), rows * per_row, wgate.data());
        reference(type, up.data(), rows * per_row, wup.data());

        std::vector<uint16_t> want(size_t(2 * rows * n_embd));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < n_embd; ++c) {
                want[size_t((2 * r + 0) * n_embd + c)] = strata::kernels::f16_from_f32(wgate[size_t(r * n_embd + c)]);
                want[size_t((2 * r + 1) * n_embd + c)] = strata::kernels::f16_from_f32(wup[size_t(r * n_embd + c)]);
            }

        void* dg = dev_alloc(gate.size());
        void* du = dev_alloc(up.size());
        void* dd = dev_alloc(want.size() * 2);
        CHECK(dg && du && dd);
        if (dg && du && dd) {
            CHECK_OK(memcpy_sync(dg, gate.data(), gate.size(), kHostToDevice));
            CHECK_OK(memcpy_sync(du, up.data(), up.size(), kHostToDevice));
            CHECK_OK(memset_device(dd, 0xCD, want.size() * 2));
            strata::kernels::iq_dequant_gu_f16(type, dg, du, rows, n_embd, static_cast<uint16_t*>(dd), stream, nullptr);
            CHECK_OK(stream_synchronize(stream));
            std::vector<uint16_t> got(want.size());
            CHECK_OK(memcpy_sync(got.data(), dd, want.size() * 2, kDeviceToHost));
            size_t first = 0, bad = 0;
            for (size_t i = 0; i < want.size(); ++i)
                if (got[i] != want[i]) {
                    if (bad == 0) first = i;
                    ++bad;
                }
            ++g_checks;
            std::printf("vk_iqdeq_test: gu %-8s (%lld x %lld, interleaved rows): %s\n", type_name(type), (long long) rows,
                        (long long) n_embd, bad == 0 ? "bitwise" : "*** DIFFERS ***");
            if (bad != 0) {
                std::printf("   %zu values, first at %zu (row %zu): device %04x, reference %04x\n", bad, first, first / size_t(n_embd),
                            unsigned(got[first]), unsigned(want[first]));
                ++g_fail;
            }

            // the tail: gate * tail[0], up * tail[1]
            const float tl[2] = {1.25f, 0.75f};
            void* dtail = dev_alloc(8);
            CHECK(dtail);
            if (dtail) {
                CHECK_OK(memcpy_sync(dtail, tl, 8, kHostToDevice));
                strata::kernels::iq_dequant_gu_f16(type, dg, du, rows, n_embd, static_cast<uint16_t*>(dd), stream,
                                                   static_cast<const float*>(dtail));
                CHECK_OK(stream_synchronize(stream));
                CHECK_OK(memcpy_sync(got.data(), dd, want.size() * 2, kDeviceToHost));
                size_t tbad = 0, tfirst = 0;
                for (size_t i = 0; i < want.size(); ++i) {
                    const bool up_row = (i / size_t(n_embd)) % 2 == 1;
                    const float v = strata::kernels::f32_from_f16(want[i]) * (up_row ? tl[1] : tl[0]);
                    if (got[i] != strata::kernels::f16_from_f32(v)) {
                        if (tbad == 0) tfirst = i;
                        ++tbad;
                    }
                }
                ++g_checks;
                std::printf("vk_iqdeq_test: gu %-8s with the two-scale tail: %s\n", type_name(type),
                            tbad == 0 ? "bitwise" : "*** DIFFERS ***");
                if (tbad != 0) {
                    std::printf("   %zu values, first at %zu\n", tbad, tfirst);
                    ++g_fail;
                }
                CHECK_OK(free_device(dtail));
            }
        }
        for (void* p : {dg, du, dd}) if (p) CHECK_OK(free_device(p));
    }

    CHECK_OK(stream_destroy(stream));
    std::printf("vk_iqdeq_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
