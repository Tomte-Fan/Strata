// vk-df2: the DFlash2 drafter's kernels (src/engine/df2.cpp over shaders/df2_*.comp) against host transcriptions of
// kernels/cuda/dflash2.cu, on random data at the drafter's shapes.
//
//   bitwise   q8_tile / q4_tile (the tiled planes, read back through the GEMM's own addressing), quant_rows (the planar
//             quantization), topk (value-descending, ties to the lower index, mapped), iota_pos
//   bounded   gemm Q8 and Q4 (1, 7 and 12 columns, one to three matrices, every shape the host picks): within 1e-5 of the sum of
//             the terms' magnitudes, against a double sum; attention (the masks, the ring, the merge): the dequantized output
//             within 1.5 steps of its block's quantization of a double reference; rope_table_inv within 2 ulp of the double
//             sin / cos; select (bf16 and Q4_0 codebooks): the picks identical and the probabilities within 1e-5
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/f16_bits.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;
using namespace strata::kernels;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);         \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

namespace {

uint32_t g_seed = 7;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}
float unit() { return float(rnd()) / float(1u << 24); }
float sym() { return unit() * 2.0f - 1.0f; }

void* dev(size_t bytes) {
    void* p = nullptr;
    return malloc_device_raw(&p, bytes) == kSuccess ? p : nullptr;
}
template <class T> T* up(const std::vector<T>& h) {
    T* d = static_cast<T*>(dev(h.size() * sizeof(T) + 64));
    if (d) memcpy_sync(d, h.data(), h.size() * sizeof(T), kHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    memcpy_sync(h.data(), d, n * sizeof(T), kDeviceToHost);
    return h;
}

float fdiv(float a, float b) { return (float) ((double) a / (double) b); }

// one matrix in GGUF blocks (Q8_0: 34 bytes, Q4_0: 18 bytes) and its values as floats (w = q * d, Q4: (q - 8) * d)
struct Mat {
    int n_out, n_in;
    bool q4;
    std::vector<uint8_t> blocks;
    std::vector<int8_t> q;    // the integer code per value (Q4: q - 8)
    std::vector<float> d;     // per block
};
Mat make_mat(int n_out, int n_in, bool q4) {
    Mat m{n_out, n_in, q4, {}, {}, {}};
    const int nb = n_in / 32;
    m.blocks.resize((size_t) n_out * nb * (q4 ? 18 : 34));
    m.q.resize((size_t) n_out * n_in);
    m.d.resize((size_t) n_out * nb);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = m.blocks.data() + ((size_t) r * nb + b) * (q4 ? 18 : 34);
            const uint16_t h = f16_from_f32(0.002f + 0.02f * unit());
            blk[0] = uint8_t(h & 0xFF);
            blk[1] = uint8_t(h >> 8);
            m.d[(size_t) r * nb + b] = f32_from_f16(h);
            for (int i = 0; i < 32; ++i) {
                int v;
                if (q4) {
                    v = int(rnd() % 16u);
                    uint8_t& byte = blk[2 + (i & 15)];
                    byte = i < 16 ? uint8_t((byte & 0xF0) | v) : uint8_t((byte & 0x0F) | (v << 4));
                    v -= 8;
                } else {
                    v = int(rnd() % 256u) - 128;
                    blk[2 + i] = uint8_t(v);
                }
                m.q[(size_t) r * n_in + (size_t) b * 32 + i] = int8_t(v);
            }
        }
    return m;
}

// the planar quantization (quant_block), on the host: d = amax / 127, q = rint(v * (127 / amax))
void ref_quant(const std::vector<float>& x, int K, int ncols, std::vector<int8_t>& xq, std::vector<float>& xd) {
    xq.assign((size_t) ncols * K, 0);
    xd.assign((size_t) ncols * K / 32, 0.0f);
    for (int c = 0; c < ncols; ++c)
        for (int b = 0; b < K / 32; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[(size_t) c * K + b * 32 + i]));
            const float inv = amax > 0.0f ? fdiv(127.0f, amax) : 0.0f;
            xd[(size_t) c * (K / 32) + b] = fdiv(amax, 127.0f);
            for (int i = 0; i < 32; ++i) {
                const float p = x[(size_t) c * K + b * 32 + i] * inv;
                xq[(size_t) c * K + b * 32 + i] = int8_t(std::nearbyint(p));
            }
        }
}

void test_gemm() {
    struct Case { std::vector<int> outs; int n_in; bool q4; std::vector<int> cols; };
    const Case cases[] = {
        {{640}, 2560, true, {1, 7, 12}},           // akp / mkp: a row a subgroup
        {{4096, 1024, 1024}, 2560, true, {7}},     // q / k / v: three matrices, two subgroups of two rows
        {{2560}, 4096, true, {1, 7}},              // o_proj
        {{640}, 2560, false, {7}},                 // Q8: a row a subgroup
        {{2560}, 2560, false, {1, 7}},             // Q8: two rows
        {{4096, 1024}, 2560, false, {7}},          // Q8: four rows, two matrices
    };
    for (const Case& cs : cases) {
        std::vector<Mat> mats;
        std::vector<void*> wdev;
        for (int n_out : cs.outs) {
            mats.push_back(make_mat(n_out, cs.n_in, cs.q4));
            const Mat& m = mats.back();
            void* blocks = up(m.blocks);
            const size_t plane = (size_t) n_out * cs.n_in / (cs.q4 ? 2 : 1);
            uint8_t* w = static_cast<uint8_t*>(dev(plane + (size_t) n_out * cs.n_in / 32 * 2 + 64));
            if (cs.q4) df2_q4_tile(blocks, w, w + plane, cs.n_in, (int64_t) n_out * cs.n_in / 32, nullptr);
            else df2_q8_tile(blocks, w, w + plane, cs.n_in, (int64_t) n_out * cs.n_in / 32, nullptr);
            device_synchronize();
            free_device(blocks);
            wdev.push_back(w);
        }
        for (int ncols : cs.cols) {
            std::vector<int8_t> xq((size_t) std::max(ncols, 8) * cs.n_in);
            std::vector<float> xd((size_t) std::max(ncols, 8) * cs.n_in / 32);
            for (auto& v : xq) v = int8_t(int(rnd() % 255u) - 127);
            for (auto& v : xd) v = 0.001f + 0.01f * unit();
            int8_t* dxq = up(xq);
            float* dxd = up(xd);
            Df2Mat dm[3];
            std::vector<float*> ys;
            for (size_t i = 0; i < mats.size(); ++i) {
                ys.push_back(static_cast<float*>(dev((size_t) ncols * mats[i].n_out * 4)));
                dm[i] = Df2Mat{wdev[i], ys.back(), mats[i].n_out, cs.q4};
            }
            df2_gemm(dm, (int) mats.size(), dxq, dxd, cs.n_in, ncols, nullptr);
            device_synchronize();
            long bad = 0;
            double worst = 0.0;
            for (size_t i = 0; i < mats.size(); ++i) {
                const Mat& m = mats[i];
                const std::vector<float> y = down(ys[i], (size_t) ncols * m.n_out);
                for (int c = 0; c < ncols; ++c)
                    for (int r = 0; r < m.n_out; ++r) {
                        double s = 0.0, mag = 0.0;
                        for (int b = 0; b < cs.n_in / 32; ++b) {
                            long isum = 0;
                            for (int k = 0; k < 32; ++k)
                                isum += long(m.q[(size_t) r * cs.n_in + b * 32 + k]) * long(xq[(size_t) c * cs.n_in + b * 32 + k]);
                            const double t = (double) m.d[(size_t) r * (cs.n_in / 32) + b] * (double) xd[(size_t) c * (cs.n_in / 32) + b] * (double) isum;
                            s += t;
                            mag += std::fabs(t);
                        }
                        const double err = std::fabs((double) y[(size_t) c * m.n_out + r] - s);
                        if (mag > 0) worst = std::max(worst, err / mag);
                        if (!(err <= 1e-5 * mag + 1e-30)) ++bad;
                    }
                free_device(ys[i]);
            }
            ++g_checks;
            std::printf("vk_df2_test: gemm %s %d matrices (%d rows) x %d in, %2d columns: %ld outside 1e-5, worst %.2e\n", cs.q4 ? "Q4" : "Q8",
                        (int) mats.size(), std::accumulate(cs.outs.begin(), cs.outs.end(), 0), cs.n_in, ncols, bad, worst);
            if (bad) ++g_fail;
            free_device(dxq);
            free_device(dxd);
        }
        for (void* w : wdev) free_device(w);
    }
}

void test_quant_rows() {
    const int K = 2560, ncols = 7;
    std::vector<float> x((size_t) K * ncols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = sym() * (1.0f + float(i % 13));
    for (int i = 0; i < 32; ++i) x[(size_t) 64 + i] = 0.0f;   // an all-zero block
    x[200] = 127.0f;                                             // d = 1 exactly: the quotients are the values
    for (int i = 1; i < 32; ++i) x[(size_t) 192 + i] = float(i) - 15.5f;
    std::vector<int8_t> want_q;
    std::vector<float> want_d;
    ref_quant(x, K, ncols, want_q, want_d);
    float* dx = up(x);
    int8_t* dq = static_cast<int8_t*>(dev(x.size() + 64));
    float* dd = static_cast<float*>(dev(want_d.size() * 4 + 64));
    df2_quant_rows(dx, K, ncols, dq, dd, nullptr);
    device_synchronize();
    const std::vector<int8_t> q = down(dq, x.size());
    const std::vector<float> d = down(dd, want_d.size());
    const bool ok = std::memcmp(q.data(), want_q.data(), q.size()) == 0 && std::memcmp(d.data(), want_d.data(), d.size() * 4) == 0;
    ++g_checks;
    std::printf("vk_df2_test: quant_rows %d x %d: %s\n", ncols, K, ok ? "bitwise" : "*** DIFFER ***");
    if (!ok) ++g_fail;
    free_device(dx);
    free_device(dq);
    free_device(dd);
}

void test_topk(int pad) {   // pad: unused floats after each row (the planar Q4_0 draft head)
    const int rows = 7, n = 106299, ld = n + pad;
    std::vector<float> logits((size_t) rows * ld);
    for (auto& v : logits) v = float(int(rnd() % 20000u)) * 0.001f;   // many equal values: ties go to the lower index
    std::vector<int32_t> map(n);
    std::iota(map.begin(), map.end(), 0);
    for (int i = n - 1; i > 0; --i) std::swap(map[i], map[rnd() % uint32_t(i + 1)]);
    float* dl = up(logits);
    int32_t* dm = up(map);
    uint32_t* scratch = static_cast<uint32_t*>(dev((size_t) rows * kDf2TopBlocks * kDf2TopK * 2 * 4));
    float* dv = static_cast<float*>(dev(rows * 16 * 4));
    int32_t* dt = static_cast<int32_t*>(dev(rows * 16 * 4));
#if defined(STRATA_Q4_LITE)
    df2_topk(dl, n, dm, rows, scratch, dv, dt, nullptr, pad ? ld : 0);
#else
    df2_topk(dl, n, dm, rows, scratch, dv, dt, nullptr);
#endif
    device_synchronize();
    const std::vector<float> v = down(dv, rows * 16);
    const std::vector<int32_t> t = down(dt, rows * 16);
    long bad = 0;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        const float* row = logits.data() + (size_t) r * ld;
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
        for (int k = 0; k < 16; ++k) bad += v[r * 16 + k] != row[idx[k]] || t[r * 16 + k] != map[idx[k]];
    }
    ++g_checks;
    std::printf("vk_df2_test: topk %d rows of %d (+%d): %ld of %d picks differ\n", rows, n, pad, bad, rows * 16);
    if (bad) ++g_fail;
    for (void* p : {(void*) dl, (void*) dm, (void*) scratch, (void*) dv, (void*) dt}) free_device(p);
}

void test_rope() {
    const int rows = 16;
    const float theta = 10000000.0f;
    std::vector<int32_t> pos(rows);
    for (int r = 0; r < rows; ++r) pos[r] = r < 8 ? 1000 + r : int(rnd() % 200000u);
    int32_t* dp = up(pos);
    double* dinv = static_cast<double*>(dev(64 * 8));
    float* dt = static_cast<float*>(dev(rows * 128 * 4));
    df2_rope_inv(theta, dinv, nullptr);
    df2_rope_table_inv(dp, rows, dinv, dt, nullptr);
    device_synchronize();
    const std::vector<float> t = down(dt, rows * 128);
    int worst = 0;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < 64; ++i) {
            const double inv = std::pow((double) theta, -(double) (2 * i) / 128.0);
            double ang = (double) pos[r] * inv;
            ang -= 6.283185307179586476925286766559 * std::nearbyint(ang / 6.283185307179586476925286766559);
            const float a = (float) ang;
            const float c = (float) std::cos((double) a), s = (float) std::sin((double) a);
            auto ulp = [](float x, float y) {
                int32_t ix, iy;
                std::memcpy(&ix, &x, 4);
                std::memcpy(&iy, &y, 4);
                if ((ix < 0) != (iy < 0)) return (x == y) ? 0 : 1000;
                return std::abs(ix - iy);
            };
            const int u = std::max(ulp(c, t[(r * 2 + 0) * 64 + i]), ulp(s, t[(r * 2 + 1) * 64 + i]));
            worst = std::max(worst, u);
        }
    ++g_checks;
    std::printf("vk_df2_test: rope_table_inv %d rows: worst %d ulp from the double sin / cos\n", rows, worst);
    if (worst > 2) ++g_fail;
    std::vector<int32_t> iota(37);
    int32_t* di = static_cast<int32_t*>(dev(37 * 4));
    df2_iota_pos(di, 1234, 37, nullptr);
    device_synchronize();
    iota = down(di, 37);
    bool iok = true;
    for (int i = 0; i < 37; ++i) iok = iok && iota[i] == 1234 + i;
    CHECK(iok);
    for (void* p : {(void*) dp, (void*) dinv, (void*) dt, (void*) di}) free_device(p);
}

// QH query and KV K/V heads (Flash-Next 32 / 8; Qwen4-35B-A3B 16 / 2, whose default is the causal block mask: dflash2_attention_mode.hpp)
void test_attention(int QH, int KV, bool causal) {
    const int slots = 2048, window = 2048, H = kDf2Hd, W = QH * H;
    for (int s : {5, 300, 2100}) {   // a short context, one that spans chunks, one past the window (the ring wraps)
        std::vector<float> q((size_t) 8 * QH * H), kr((size_t) KV * slots * H), vr(kr.size()), kb((size_t) 8 * KV * H), vb(kb.size());
        for (auto* v : {&q, &kr, &vr, &kb, &vb})
            for (auto& x : *v) x = sym();
        float* dq = up(q);
        float* dkr = up(kr);
        float* dvr = up(vr);
        float* dkb = up(kb);
        float* dvb = up(vb);
        int32_t* dpos = up(std::vector<int32_t>{s});
        float* part = static_cast<float*>(dev((size_t) kDf2MaxChunks * (QH / 4) * 32 * 130 * 4));
        int8_t* xq = static_cast<int8_t*>(dev(8 * W + 64));
        float* xd = static_cast<float*>(dev(8 * (W / 32) * 4 + 64));
        if (QH == kDf2Kv * kDf2Gqa && KV == kDf2Kv && !causal) df2_attention(dq, dkr, dvr, dkb, dvb, dpos, slots, window, part, xq, xd, nullptr);
        else df2_attention(dq, dkr, dvr, dkb, dvb, dpos, slots, window, QH, KV, part, xq, xd, nullptr, nullptr, nullptr, causal);
        device_synchronize();
        const std::vector<int8_t> gq = down(xq, 8 * W);
        const std::vector<float> gd = down(xd, 8 * (W / 32));
        const int lo = std::max(0, s - (window - 1)), nctx = s - lo;
        long bad = 0;
        double worst = 0.0;
        for (int row = 0; row < 8; ++row)
            for (int head = 0; head < QH; ++head) {
                const int kvh = head / (QH / KV);
                std::vector<double> sc, w;
                std::vector<const float*> vs;
                const double scale = 1.0 / std::sqrt((double) H);
                for (int k = 0; k < nctx + 8; ++k) {
                    const float *kk, *vv;
                    if (k < nctx) {
                        if (!((lo + k) > (s + row - window))) continue;
                        kk = &kr[((size_t) kvh * slots + (lo + k) % slots) * H];
                        vv = &vr[((size_t) kvh * slots + (lo + k) % slots) * H];
                    } else {
                        if (causal && k - nctx > row) continue;
                        kk = &kb[((size_t) (k - nctx) * KV + kvh) * H];
                        vv = &vb[((size_t) (k - nctx) * KV + kvh) * H];
                    }
                    double dot = 0.0;
                    for (int d = 0; d < H; ++d) dot += (double) q[((size_t) row * QH + head) * H + d] * scale * kk[d];
                    sc.push_back(dot);
                    vs.push_back(vv);
                }
                const double m = *std::max_element(sc.begin(), sc.end());
                double l = 0.0;
                for (double x : sc) l += std::exp(x - m);
                for (int blk = 0; blk < 4; ++blk) {
                    double o[32], amax = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        double acc = 0.0;
                        for (size_t k = 0; k < sc.size(); ++k) acc += std::exp(sc[k] - m) * vs[k][blk * 32 + j];
                        o[j] = acc / l;
                        amax = std::max(amax, std::fabs(o[j]));
                    }
                    const int qb = head * 4 + blk;
                    const double d = gd[(size_t) row * (W / 32) + qb];
                    for (int j = 0; j < 32; ++j) {
                        const double got = (double) gq[(size_t) row * W + qb * 32 + j] * d;
                        const double err = std::fabs(got - o[j]);
                        worst = std::max(worst, amax > 0 ? err / (amax / 127.0) : 0.0);
                        if (err > 1.5 * amax / 127.0 + 1e-12) ++bad;
                    }
                }
            }
        ++g_checks;
        std::printf("vk_df2_test: attention %d / %d heads%s at position %d: %ld of %d outputs past 1.5 quantization steps, worst %.2f steps\n",
                    QH, KV, causal ? " causal" : "", s, bad, 8 * W, worst);
        if (bad) ++g_fail;
        for (void* p : {(void*) dq, (void*) dkr, (void*) dvr, (void*) dkb, (void*) dvb, (void*) dpos, (void*) part, (void*) xq, (void*) xd})
            free_device(p);
    }
}

void test_select() {
    const int rank = 256, rows = 7, vocab = 3000;
    for (bool q4 : {false, true}) {
        std::vector<float> hp((size_t) rows * rank), unary((size_t) rows * 16);
        for (auto& v : hp) v = sym();
        for (auto& v : unary) v = sym() * 4.0f;
        std::vector<int32_t> tok((size_t) rows * 16);
        for (auto& t : tok) t = int32_t(rnd() % uint32_t(vocab));
        const size_t row_bytes = q4 ? rank / 32 * 18 : rank * 2;
        std::vector<uint8_t> pred(row_bytes * vocab), succ(row_bytes * vocab);
        std::vector<float> pv((size_t) vocab * rank), sv((size_t) vocab * rank);   // the values the kernel reads
        for (int which = 0; which < 2; ++which) {
            std::vector<uint8_t>& cb = which ? succ : pred;
            std::vector<float>& val = which ? sv : pv;
            for (int t = 0; t < vocab; ++t) {
                uint8_t* row = cb.data() + (size_t) t * row_bytes;
                if (q4) {
                    for (int b = 0; b < rank / 32; ++b) {
                        uint8_t* blk = row + b * 18;
                        const uint16_t h = f16_from_f32(0.01f + 0.05f * unit());
                        blk[0] = uint8_t(h & 0xFF);
                        blk[1] = uint8_t(h >> 8);
                        for (int i = 0; i < 16; ++i) blk[2 + i] = uint8_t(rnd());
                        for (int i = 0; i < 32; ++i) {
                            const int byte = blk[2 + (i & 15)];
                            val[(size_t) t * rank + b * 32 + i] = float((i < 16 ? (byte & 15) : (byte >> 4)) - 8) * f32_from_f16(h);
                        }
                    }
                } else {
                    for (int i = 0; i < rank; ++i) {
                        float f = sym() * 0.3f;
                        uint32_t u;
                        std::memcpy(&u, &f, 4);
                        const uint16_t b = uint16_t(u >> 16);
                        row[2 * i] = uint8_t(b & 0xFF);
                        row[2 * i + 1] = uint8_t(b >> 8);
                        u = uint32_t(b) << 16;
                        std::memcpy(&f, &u, 4);
                        val[(size_t) t * rank + i] = f;
                    }
                }
            }
        }
        const int32_t anchor = int32_t(rnd() % uint32_t(vocab));
        float* dhp = up(hp);
        float* dun = up(unary);
        int32_t* dtok = up(tok);
        uint8_t* dpred = up(pred);
        uint8_t* dsucc = up(succ);
        int32_t* danc = up(std::vector<int32_t>{anchor});
        int32_t* dout = static_cast<int32_t*>(dev(64));
        float* dprob = static_cast<float*>(dev(64));
        df2_select(dhp, dun, dtok, reinterpret_cast<const uint16_t*>(dpred), reinterpret_cast<const uint16_t*>(dsucc), rank, rows, danc, dout, dprob,
                   nullptr, q4);
        device_synchronize();
        const std::vector<int32_t> got = down(dout, rows);
        const std::vector<float> gp = down(dprob, rows);
        int bad = 0;
        double worst = 0.0;
        int prev = anchor;
        for (int i = 0; i < rows; ++i) {
            double sc[16];
            for (int j = 0; j < 16; ++j) {
                const int t = tok[i * 16 + j];
                double acc = 0.0;
                for (int e = 0; e < rank; ++e) acc += (double) sv[(size_t) t * rank + e] * ((double) pv[(size_t) prev * rank + e] * hp[(size_t) i * rank + e]);
                sc[j] = unary[i * 16 + j] + acc;
            }
            int bj = 0;
            for (int j = 1; j < 16; ++j)
                if (sc[j] > sc[bj]) bj = j;
            double z = 0.0;
            for (int j = 0; j < 16; ++j) z += std::exp(sc[j] - sc[bj]);
            bad += got[i] != tok[i * 16 + bj];
            worst = std::max(worst, std::fabs(gp[i] - 1.0 / z));
            prev = got[i];   // the device's own walk (a near-tie pick then cannot cascade into every later row)
        }
        ++g_checks;
        std::printf("vk_df2_test: select (%s codebooks): %d of %d picks differ, probabilities within %.2e\n", q4 ? "Q4_0" : "bf16", bad, rows, worst);
        if (bad || worst > 1e-5) ++g_fail;
        for (void* p : {(void*) dhp, (void*) dun, (void*) dtok, (void*) dpred, (void*) dsucc, (void*) danc, (void*) dout, (void*) dprob}) free_device(p);
    }
}

}  // namespace

int main() {
    int n = 0;
    if (device_count(&n) != kSuccess || n < 1) {
        std::printf("vk_df2_test: no Vulkan device - skipped\n");
        return 77;
    }
    std::printf("vk_df2_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());
    test_gemm();
    test_quant_rows();
    test_topk(0);
#if defined(STRATA_Q4_LITE)
    test_topk(5);
#endif
    test_rope();
    test_attention(32, 8, false);   // Flash-Next
    test_attention(16, 2, true);    // Qwen4-35B-A3B (its default)
    test_attention(16, 2, false);
    test_select();
    std::printf("vk_df2_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
