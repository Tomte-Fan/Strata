// engine/vulkan/tests/vk_embed_test.cpp - the token-embedding test: engine/embed.cpp (shaders/embed_rows.comp)
// against the CUDA dequantizers, at the flagship pack's geometry (n_embd 2560 = 10 blocks a row) and in both
// table placements the engine uses.
//
// What is gated, and why each part matters:
//   1. policy      embed_type_supported answers yes for exactly the types the shader decodes - Q6_K (14), the
//                  six i-quant formats this backend has kernels for (18/20/21/22/23/42; the pack's token_embd is
//                  IQ4_XS) and BF16 (30, --embd-gguf) - and no for everything else, so NativeEmbed::load refuses
//                  an unsupported table by name instead of a shader decoding zeros.
//   2. gather      iq_embed_rows: table in VRAM and table in PINNED HOST memory (NativeEmbed's default
//                  placement; the runtime binds the imported shadow).  Bit-exact against the host reference.
//   3. one row     iq_dequant_f32 on an INTERIOR row pointer (NativeEmbed::gather_one passes dev_ + token*row_):
//                  a row is 1360/2100/5120 B in, which a descriptor binding offset may not be, so this is the
//                  path that proves the base+offset contract (gpu::vulkan::buffer_base).
//
// The host reference below is iq_kernels.cu's dq_dispatch transcribed against strata-quant-common.h's own block
// structs and codebooks (the same header gen_iq_tables.py took the shader's tables from), tid for tid.  Every
// value is compared as f32 bits: the decode is a half->float conversion and integer value multiplies in a fixed
// order, so there is no tolerance to apply.
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "iq_host_dots.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/iq_kernels.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace iqhost;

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

constexpr int kNEmbd = 2560;               // the flagship pack: 10 blocks of 256
constexpr int kBlocksPerRow = kNEmbd / 256;
constexpr int kRows = 16;
constexpr int32_t kTokens[] = {15, 0, 7, 3, 11};

// bytes one 256-value block occupies: iq_row_bytes(t, 256), the shader's bsz switch
// (iq_host_dots.hpp's block_bytes is per 32/64-value block, so this one has its own name)
int blk256_bytes(int ty) {
    switch (ty) {
        case 13: return sizeof(block_q5_K);
        case 14: return sizeof(block_q6_K);
        case 18: return sizeof(block_iq3_xxs);
        case 20: return 8 * (int) sizeof(block_iq4_nl);   // 8 x 32 values
        case 21: return sizeof(block_iq3_s);
        case 22: return sizeof(block_iq2_s);
        case 23: return sizeof(block_iq4_xs);
        case 30: return 512;
        case 42: return 4 * (int) sizeof(block_q2_0);     // 4 x 64 values
        default: return 0;
    }
}

float f16(uint16_t h) { return f16_to_f32(h); }
float f16at(const uint8_t* p) { return f16(h16(p)); }
uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// ---- the host reference: iq_kernels.cu's dq_dispatch, one tid role at a time ---------------------------------
void dq_host(int ty, const uint8_t* row, float* out) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
        const uint8_t* blk = row + (size_t) b * blk256_bytes(ty);
        float* yb = out + (size_t) b * 256;
        switch (ty) {
            case 14: {
                const auto* x = reinterpret_cast<const block_q6_K*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    for (int tt = tid; tt < 64; tt += 32) {
                        const int ip = tt / 32, il = tt % 32, is = 8 * ip + il / 16;
                        const uint8_t* ql = x->ql + 64 * ip + il;
                        const uint8_t qh = x->qh[32 * ip + il];
                        const int8_t* sc = x->scales + is;
                        float* o = yb + 128 * ip + il;
                        o[0]  = (f16(x->d) * (float) sc[0]) * (float) (((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
                        o[32] = (f16(x->d) * (float) sc[2]) * (float) (((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
                        o[64] = (f16(x->d) * (float) sc[4]) * (float) (((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32);
                        o[96] = (f16(x->d) * (float) sc[6]) * (float) (((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
                    }
                }
                break;
            }
            case 13: {   // dq_q5_k: d * q - m as one fma (nvcc and hipcc contract it)
                const auto* x = reinterpret_cast<const block_q5_K*>(blk);
                const float dall = f16at(blk), dmin = f16at(blk + 2);
                auto sm = [&](int j, int& d, int& m) {
                    const uint8_t* q = x->scales;
                    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
                    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
                };
                for (int tt = 0; tt < 64; ++tt) {
                    const int il = tt / 16, ir = tt % 16, is = 2 * il;
                    float* y = yb + 64 * il + 2 * ir;
                    const uint8_t* ql = x->qs + 32 * il + 2 * ir;
                    const uint8_t* qh = x->qh + 2 * ir;
                    int sc = 0, m = 0;
                    sm(is + 0, sc, m);
                    const float d1 = dall * (float) sc, m1 = dmin * (float) m;
                    sm(is + 1, sc, m);
                    const float d2 = dall * (float) sc, m2 = dmin * (float) m;
                    uint8_t hm = (uint8_t) (1 << (2 * il));
                    y[0] = std::fma(d1, (float) ((ql[0] & 0xF) + (qh[0] & hm ? 16 : 0)), -m1);
                    y[1] = std::fma(d1, (float) ((ql[1] & 0xF) + (qh[1] & hm ? 16 : 0)), -m1);
                    hm <<= 1;
                    y[32] = std::fma(d2, (float) ((ql[0] >> 4) + (qh[0] & hm ? 16 : 0)), -m2);
                    y[33] = std::fma(d2, (float) ((ql[1] >> 4) + (qh[1] & hm ? 16 : 0)), -m2);
                }
                break;
            }
            case 18: {
                const auto* x = reinterpret_cast<const block_iq3_xxs*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    const int il = tid / 8, ib = tid % 8;
                    float* y = yb + 32 * ib + 8 * il;
                    const uint8_t* q3 = x->qs + 8 * ib;
                    const uint8_t* gas = x->qs + QK_K / 4 + 4 * ib;
                    const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + q3[2 * il + 0]);
                    const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + q3[2 * il + 1]);
                    const uint32_t aux32 = (uint32_t) rd16(gas) | ((uint32_t) rd16(gas + 2) << 16);
                    const float d = f16(x->d) * (0.5f + (float) (aux32 >> 28)) * 0.5f;
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = d * (float) grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = d * (float) grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                }
                break;
            }
            case 20: {
                const auto* x = reinterpret_cast<const block_iq4_nl*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    const int il = tid / 8, ib = tid % 8;
                    float* y = yb + 32 * ib + 4 * il;
                    const uint8_t* q4 = x[ib].qs + 4 * il;
                    const float d = f16(x[ib].d);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = d * (float) kvalues_iq4nl[q4[j] & 0xf];
                        y[j + 16] = d * (float) kvalues_iq4nl[q4[j] >> 4];
                    }
                }
                break;
            }
            case 21: {
                const auto* x = reinterpret_cast<const block_iq3_s*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    const int il = tid / 8, ib = tid % 8;
                    float* y = yb + 32 * ib + 8 * il;
                    const uint8_t* qs = x->qs + 8 * ib;
                    const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(
                        iq3s_grid + (qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)));
                    const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(
                        iq3s_grid + (qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)));
                    const float d = f16(x->d) * (1 + 2 * ((x->scales[ib / 2] >> (4 * (ib % 2))) & 0xf));
                    const uint8_t signs = x->signs[4 * ib + il];
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = d * (float) grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = d * (float) grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                }
                break;
            }
            case 22: {
                const auto* x = reinterpret_cast<const block_iq2_s*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    const int il = tid / 8, ib = tid % 8;
                    float* y = yb + 32 * ib + 8 * il;
                    const uint8_t* grid = reinterpret_cast<const uint8_t*>(
                        iq2s_grid + (x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)));
                    const float d = f16(x->d) * (0.5f + (float) ((x->scales[ib] >> (4 * (il / 2))) & 0xf)) * 0.25f;
                    const uint8_t signs = x->qs[QK_K / 8 + 4 * ib + il];
                    for (int j = 0; j < 8; ++j)
                        y[j] = d * (float) grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                break;
            }
            case 23: {
                const auto* x = reinterpret_cast<const block_iq4_xs*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    const int il = tid / 8, ib = tid % 8;
                    float* y = yb + 32 * ib + 4 * il;
                    const uint8_t* q4 = x->qs + 16 * ib + 4 * il;
                    const float d = f16(x->d) *
                                    (float) ((((x->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) |
                                              (((x->scales_h >> (2 * ib)) & 3) << 4)) - 32);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = d * (float) kvalues_iq4nl[q4[j] & 0xf];
                        y[j + 16] = d * (float) kvalues_iq4nl[q4[j] >> 4];
                    }
                }
                break;
            }
            case 30: {
                for (int i = 0; i < 256; ++i) {
                    const uint32_t bits = (uint32_t) rd16(blk + 2 * i) << 16;
                    std::memcpy(&yb[i], &bits, 4);
                }
                break;
            }
            case 42: {
                const auto* x = reinterpret_cast<const block_q2_0*>(blk);
                for (int tid = 0; tid < 32; ++tid) {
                    const int bb = tid / 8, part = tid % 8;
                    const float d = f16(x[bb].d);
                    for (int j = 0; j < 8; ++j) {
                        const int i = part * 8 + j;
                        const int code = (x[bb].qs[i / 4] >> ((i % 4) * 2)) & 3;
                        yb[bb * 64 + i] = d * (float) (code - 1);
                    }
                }
                break;
            }
            default: std::abort();
        }
    }
}

// ---- random blocks with a finite scale; every code/layout pattern is legal ------------------------------------
void fill_row(int ty, uint8_t* row, std::mt19937& rng) {
    const int bsz = blk256_bytes(ty);
    for (int b = 0; b < kBlocksPerRow; ++b) {
        uint8_t* blk = row + (size_t) b * bsz;
        for (int i = 0; i < bsz; ++i) blk[i] = (uint8_t) rng();
        auto put_scale = [&](uint8_t* at) {
            const uint16_t h = (uint16_t) f32_to_f16((float) (rng() % 1900u + 100u) / 1000.0f);
            std::memcpy(at, &h, 2);
        };
        if (ty == 14) put_scale(blk + 208);
        else if (ty == 13) { put_scale(blk); put_scale(blk + 2); }   // d and dmin
        else if (ty == 20) { for (int k = 0; k < 8; ++k) put_scale(blk + (size_t) 18 * k); }
        else if (ty == 30) {
            for (int i = 0; i < 256; ++i) {
                const float f = (float) ((int) (rng() % 2001u) - 1000) / 500.0f;
                uint32_t fb = 0;
                std::memcpy(&fb, &f, 4);
                const uint16_t h = (uint16_t) (fb >> 16);   // truncate to bf16: finite, no Inf/NaN
                std::memcpy(blk + (size_t) 2 * i, &h, 2);
            }
        } else if (ty == 42) { for (int k = 0; k < 4; ++k) put_scale(blk + (size_t) 18 * k); }
        else put_scale(blk);                              // 18 / 21 / 22 / 23: d at offset 0
    }
}

bool same_bits(const float* a, const float* b, int n) { return std::memcmp(a, b, (size_t) n * 4) == 0; }

// One whole case for a type: device table, pinned host table, gather and one-row paths.
void run_type(int ty, const char* name) {
    const int bsz = blk256_bytes(ty);
    const size_t row_bytes = (size_t) bsz * kBlocksPerRow;
    const size_t table_bytes = row_bytes * kRows;
    std::mt19937 rng(1000u + (unsigned) ty);
    std::vector<uint8_t> table(table_bytes);
    for (int r = 0; r < kRows; ++r) fill_row(ty, &table[(size_t) r * row_bytes], rng);

    std::vector<float> want((size_t) kRows * kNEmbd);
    for (int r = 0; r < kRows; ++r) dq_host(ty, &table[(size_t) r * row_bytes], &want[(size_t) r * kNEmbd]);

    const int n_tok = (int) (sizeof kTokens / sizeof kTokens[0]);

    {   // ---- table in VRAM, token ids in VRAM --------------------------------------------------------------
        void* dtab = nullptr;
        void* dtok = nullptr;
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dtab, table_bytes));
        CHECK_OK(malloc_device_raw(&dtok, sizeof kTokens));
        CHECK_OK(malloc_device_raw(&dout, (size_t) n_tok * kNEmbd * 4));
        CHECK_OK(memcpy_sync(dtab, table.data(), table_bytes, kHostToDevice));
        CHECK_OK(memcpy_sync(dtok, kTokens, sizeof kTokens, kHostToDevice));
        strata::kernels::iq_embed_rows(ty, dtab, row_bytes, (const int32_t*) dtok, n_tok, kNEmbd, (float*) dout,
                                       nullptr);
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> got((size_t) n_tok * kNEmbd);
        CHECK_OK(memcpy_sync(got.data(), dout, got.size() * 4, kDeviceToHost));
        int bad = 0;
        for (int t = 0; t < n_tok; ++t)
            if (!same_bits(&got[(size_t) t * kNEmbd], &want[(size_t) kTokens[t] * kNEmbd], kNEmbd)) ++bad;
        CHECK(bad == 0);
        std::printf("vk_embed_test: %-6s gather, VRAM table   %d/%d rows bit-exact\n", name, n_tok - bad, n_tok);

        // interior row pointer: the gather_one path (dev_ + token * row_bytes)
        const int row = 9;
        void* drow = nullptr;
        CHECK_OK(malloc_device_raw(&drow, (size_t) kNEmbd * 4));
        strata::kernels::iq_dequant_f32(ty, (const uint8_t*) dtab + (size_t) row * row_bytes, kNEmbd, (float*) drow,
                                        nullptr);
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> got1((size_t) kNEmbd);
        CHECK_OK(memcpy_sync(got1.data(), drow, got1.size() * 4, kDeviceToHost));
        CHECK(same_bits(got1.data(), &want[(size_t) row * kNEmbd], kNEmbd));
        std::printf("vk_embed_test: %-6s one row, VRAM table   row %d bit-exact\n", name, row);
        free_device(drow);
        free_device(dtab);
        free_device(dtok);
        free_device(dout);
    }

    {   // ---- table in PINNED HOST memory (NativeEmbed's default), token ids in VRAM -------------------------
        void* htab = nullptr;
        CHECK_OK(host_alloc_raw(&htab, table_bytes, 0));
        std::memcpy(htab, table.data(), table_bytes);
        void* dtok = nullptr;
        void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&dtok, sizeof kTokens));
        CHECK_OK(malloc_device_raw(&dout, (size_t) n_tok * kNEmbd * 4));
        CHECK_OK(memcpy_sync(dtok, kTokens, sizeof kTokens, kHostToDevice));
        strata::kernels::iq_embed_rows(ty, htab, row_bytes, (const int32_t*) dtok, n_tok, kNEmbd, (float*) dout,
                                       nullptr);
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> got((size_t) n_tok * kNEmbd);
        CHECK_OK(memcpy_sync(got.data(), dout, got.size() * 4, kDeviceToHost));
        int bad = 0;
        for (int t = 0; t < n_tok; ++t)
            if (!same_bits(&got[(size_t) t * kNEmbd], &want[(size_t) kTokens[t] * kNEmbd], kNEmbd)) ++bad;
        CHECK(bad == 0);
        std::printf("vk_embed_test: %-6s gather, host table   %d/%d rows bit-exact\n", name, n_tok - bad, n_tok);

        // the interior pointer of a MAPPED table: a row is 1360/2100/5120 B into the allocation, which a
        // descriptor binding offset may not be - hence the base + push-constant offset the shader takes
        const int row = 5;
        void* drow = nullptr;
        CHECK_OK(malloc_device_raw(&drow, (size_t) kNEmbd * 4));
        strata::kernels::iq_dequant_f32(ty, (const uint8_t*) htab + (size_t) row * row_bytes, kNEmbd, (float*) drow,
                                        nullptr);
        CHECK_OK(stream_synchronize(nullptr));
        std::vector<float> got1((size_t) kNEmbd);
        CHECK_OK(memcpy_sync(got1.data(), drow, got1.size() * 4, kDeviceToHost));
        CHECK(same_bits(got1.data(), &want[(size_t) row * kNEmbd], kNEmbd));
        std::printf("vk_embed_test: %-6s one row, host table   row %d bit-exact\n", name, row);
        free_device(drow);
        free_device(dtok);
        free_device(dout);
        free_host(htab);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_embed_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_embed_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    // ---- 0. policy: exactly the types the shader dequantizes -----------------------------------------------
    // Q8_0 (8) is the Unsloth UD-Q4_K_XL pack's token_embd (its 32-value blocks: not in the 256-block loop below)
    // Q5_K (13) is the token_embd of Unsloth's Qwen4-35B-A3B UD-IQ4_XS
    for (int ty : {8, 13, 14, 18, 20, 21, 22, 23, 30, 42}) CHECK(strata::kernels::embed_type_supported(ty));
    for (int ty : {2, 3, 6, 7, 11, 12, 16, 17, 29, 40, 144, 145, 146, 147, 148, 149})
        CHECK(!strata::kernels::embed_type_supported(ty));
    for (int ty : {13, 14, 18, 20, 21, 22, 23, 30, 42})
        CHECK(strata::kernels::iq_row_bytes(ty, kNEmbd) == (size_t) blk256_bytes(ty) * kBlocksPerRow);

    run_type(13, "Q5_K");
    run_type(14, "Q6_K");
    run_type(18, "IQ3XXS");
    run_type(20, "IQ4NL");
    run_type(21, "IQ3S");
    run_type(22, "IQ2S");
    run_type(23, "IQ4XS");
    run_type(30, "BF16");
    run_type(42, "Q2_0");

    std::printf("vk_embed_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
