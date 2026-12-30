// ncvk_vision_gpu.cpp - see ncvk_vision.hpp
#include "ncvk_vision.hpp"

#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ncvk {

namespace {
constexpr int kD = 2048, kFF = 6144, kOut = 3072, kPatchIn = 588, kPatchPad = 608;  // (the products take K in steps of 32)
constexpr float kEps = 1e-5f;
constexpr int kEnts = 512;
constexpr size_t kPiece = 2u << 20;
}  // namespace

bool VisionGpu::load(const std::string& path, std::string& err) {
    ncx::Pack pk;
    if (!pk.open(path, err)) return false;
    // two passes over the same list: the sizes, then the bytes
    for (int pass = 0; pass < 2 && err.empty(); ++pass) {
        size_t off = 0;
        auto take = [&](size_t n) { const size_t o = off; off += (n + 255) / 256 * 256; return o; };
        auto find = [&](const std::string& name) -> const ncx::Tensor* {
            const ncx::Tensor* t = pk.find(name);
            if (!t && err.empty()) err = "vision pack: missing tensor " + name;
            return t;
        };
        auto f32 = [&](const std::string& name) -> size_t {
            const ncx::Tensor* t = find(name);
            if (!t) return 0;
            if (t->code != ncx::C_F32 || t->numel() != kD) { err = "vision pack: " + name + " has an unexpected format"; return 0; }
            const size_t o = take(kD * 4);
            if (pass) std::memcpy(host + o, pk.ptr(*t), kD * 4);
            return o;
        };
        auto mat = [&](const std::string& name, int N, int K, int pad = 0) -> Mat {
            Mat m;
            const ncx::Tensor* t = find(name);
            if (!t) return m;
            if (static_cast<int>(t->shape[0]) != N || static_cast<size_t>(t->numel()) != static_cast<size_t>(N) * K ||
                (t->code != ncx::C_S8_K && t->code != ncx::C_BF16) || (t->code == ncx::C_S8_K && K % 256)) {
                err = "vision pack: " + name + " has an unexpected shape or format";
                return m;
            }
            m.N = N;
            m.K = pad ? pad : K;
            m.fwht = t->fwht;
            m.code = t->code == ncx::C_S8_K ? C_S8R : C_BF16;
            m.bytes = m.code == C_S8R ? mat_bytes(C_S8R, static_cast<size_t>(N), static_cast<size_t>(K)) : static_cast<size_t>(N) * m.K * 2;
            m.off = take(m.bytes);
            if (pass) {
                if (m.code == C_S8R) repack_s8k(pk.ptr(*t), N, K, host + m.off);
                else {
                    std::memset(host + m.off, 0, m.bytes);
                    for (int n = 0; n < N; ++n) std::memcpy(host + m.off + static_cast<size_t>(n) * m.K * 2, pk.ptr(*t) + static_cast<size_t>(n) * K * 2, static_cast<size_t>(K) * 2);
                }
            }
            return m;
        };
        patch = mat("vision_encoder.patch_conv.weight", kD, kPatchIn, kPatchPad);
        ln_pre = f32("vision_encoder.ln_pre.weight");
        layers.assign(30, Layer{});
        for (int l = 0; l < 30 && err.empty(); ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            Layer& L = layers[static_cast<size_t>(l)];
            L.attn_norm = f32(p + "attention_norm.weight");
            L.ffn_norm = f32(p + "ffn_norm.weight");
            L.wq = mat(p + "attention.wq.weight", kD, kD);
            L.wk = mat(p + "attention.wk.weight", kD, kD);
            L.wv = mat(p + "attention.wv.weight", kD, kD);
            L.wo = mat(p + "attention.wo.weight", kD, kD);
            L.w1 = mat(p + "feed_forward.w1.weight", kFF, kD);
            L.w2 = mat(p + "feed_forward.w2.weight", kD, kFF);
            L.w3 = mat(p + "feed_forward.w3.weight", kFF, kD);
        }
        pre_mm = f32("pre_mm_projector_norm.weight");
        merger = mat("patch_merger.merging_layer.weight", kD, 4 * kD);
        w_in = mat("vision_language_adapter.w_in.weight", kOut, kD);
        w_out = mat("vision_language_adapter.w_out.weight", kOut, kOut);
        if (!err.empty()) return false;
        if (pass) break;
        total = off;
        host = e.halloc<uint8_t>(total);
        ents = e.halloc<CopyEnt>(kEnts);
        if (!host || !ents) { err = "no pinned memory for the picture reader's weights"; return false; }
    }
    std::vector<float> cs(128 * 64 * 2);
    for (int p = 0; p < 128; ++p)
        for (int i = 0; i < 64; ++i) {
            // pair i < 32 turns with the row by theta^(-4i/128), i >= 32 with the column by theta^(-(4(i - 32) + 2)/128)
            const int j = i < 32 ? 2 * i : 2 * (i - 32) + 1;
            const float ang = static_cast<float>(p) * (1.0f / std::pow(10000.0f, static_cast<float>(2 * j) / 128.0f));
            cs[static_cast<size_t>(p * 64 + i) * 2] = std::cos(ang);
            cs[static_cast<size_t>(p * 64 + i) * 2 + 1] = std::sin(ang);
        }
    rope_d = e.dalloc<float>(cs.size());
    e.q.memcpy(rope_d, cs.data(), cs.size() * 4).wait();
    return true;
}

int VisionGpu::max_patches() const {
    if (!mm_ok()) return 0;
    const size_t c = static_cast<size_t>(std::min(e.Y1R, e.HB));
    // y1 holds four arrays of n x 2048, hbuf one; the largest set of weights at once (a layer's seven matrices, or the merger) the ring
    size_t need = std::max(merger.bytes, w_in.bytes + w_out.bytes);
    for (const Layer& L : layers) need = std::max(need, L.wq.bytes + L.wk.bytes + L.wv.bytes + L.wo.bytes + L.w1.bytes + L.w2.bytes + L.w3.bytes + 4096);
    if (need > e.scratch_bytes * static_cast<size_t>(e.nring)) return 0;
    return static_cast<int>(std::min(c * 10 * 4096 / (4 * kD), c * 12288 / kD));
}

const uint8_t* VisionGpu::put(const Mat& m) {
    uint8_t* d = e.scratch[0] + ring_at;
    for (size_t o = 0; o < m.bytes; o += kPiece)
        ents[n_ents++] = CopyEnt{addr(host + m.off + o), addr(d + o), static_cast<uint32_t>(std::min(kPiece, m.bytes - o)), 0};
    ring_at += (m.bytes + 255) / 256 * 256;
    return d;
}

void VisionGpu::linear(const Mat& m, const uint8_t* w, float* x, float* y, int rows) {
    if (m.fwht) fwht128(e.q, x, static_cast<size_t>(rows) * (m.K / 128));
    if (!mm_dense(e.q, m.code, w, m.N, m.K, x, y, rows)) gemv(e.q, m.code, w, m.N, m.K, x, y, rows);
}

bool VisionGpu::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err) {
    const int hp = h / 14, wp = w / 14, n = hp * wp, nt = n / 4;
    if (n > max_patches() || hp > 128 || wp > 128) { err = "the picture is too large for the card's prompt buffers"; return false; }
    const double t0 = now_s();
    e.q.wait();
    e.prompt_take(e.CH);
    e.hist_ready = false;                                   // (the ring's slots are ours: the last step's misses in it are not admitted)
    const size_t nd = static_cast<size_t>(n) * kD;
    float *hid = e.hbuf, *xn = e.y1, *q = e.y1 + nd, *k = e.y1 + 2 * nd, *v = e.y1 + 3 * nd, *a = e.xall, *b = e.eo;
    const int slice = static_cast<int>(static_cast<size_t>(e.CH) * 7680 / kFF) / 128 * 128;  // rows of the feed-forward at once (xall, eo)
    auto norm = [&](size_t off) { return reinterpret_cast<const float*>(host + off); };
    auto begin = [&]() { ring_at = 0; n_ents = 0; };
    auto copy = [&]() { copy_slabs(e.q, ents, n_ents, static_cast<uint32_t>(kPiece)); };

    std::vector<float> pt(static_cast<size_t>(n) * kPatchPad, 0.f);
    for (int p = 0; p < n; ++p) {
        const int py = p / wp, px = p % wp;
        float* d = pt.data() + static_cast<size_t>(p) * kPatchPad;
        for (int c = 0; c < 3; ++c)
            for (int ky = 0; ky < 14; ++ky)
                std::memcpy(d + c * 196 + ky * 14, chw + (static_cast<size_t>(c) * h + static_cast<size_t>(py * 14 + ky)) * w + px * 14, 14 * 4);
    }
    e.q.memcpy(xn, pt.data(), pt.size() * 4);
    begin();
    const uint8_t* wp_d = put(patch);
    copy();
    linear(patch, wp_d, xn, q, n);
    rms_rows(e.q, q, norm(ln_pre), hid, n, kD, kEps);
    e.q.wait();
    const double t1 = now_s();
    for (const Layer& L : layers) {
        begin();
        const uint8_t *q_w = put(L.wq), *k_w = put(L.wk), *v_w = put(L.wv), *o_w = put(L.wo), *w1 = put(L.w1), *w3 = put(L.w3), *w2 = put(L.w2);
        copy();
        rms_rows(e.q, hid, norm(L.attn_norm), xn, n, kD, kEps);
        Mat m = L.wq;
        linear(m, q_w, xn, q, n);                           // (rotates xn once for the three)
        const bool rot = m.fwht;
        m = L.wk; if (rot == m.fwht) m.fwht = false; else { err = "vision pack: mixed rotations"; return false; }
        linear(m, k_w, xn, k, n);
        m = L.wv; if (rot == m.fwht) m.fwht = false; else { err = "vision pack: mixed rotations"; return false; }
        linear(m, v_w, xn, v, n);
        vis_rope(e.q, q, rope_d, n, wp);
        vis_rope(e.q, k, rope_d, n, wp);
        vis_attn(e.q, q, k, v, xn, n);
        linear(L.wo, o_w, xn, q, n);
        add_inplace(e.q, hid, q, nd);
        rms_rows(e.q, hid, norm(L.ffn_norm), xn, n, kD, kEps);
        if (L.w1.fwht != L.w3.fwht) { err = "vision pack: mixed rotations"; return false; }
        for (int r = 0; r < n; r += slice) {
            const int R = std::min(slice, n - r);
            float* x = xn + static_cast<size_t>(r) * kD;
            linear(L.w1, w1, x, a, R);
            m = L.w3; m.fwht = false;
            linear(m, w3, x, b, R);
            vis_swiglu(e.q, a, b, static_cast<size_t>(R) * kFF);
            linear(L.w2, w2, a, q, R);
            add_inplace(e.q, hid + static_cast<size_t>(r) * kD, q, static_cast<size_t>(R) * kD);
        }
        e.q.wait();                                         // (the next layer's weights take these slots; and no submission grows long)
    }
    const double t2 = now_s();
    rms_rows(e.q, hid, norm(pre_mm), xn, n, kD, kEps);
    vis_unfold(e.q, xn, q, nt, wp);
    begin();
    const uint8_t* mg = put(merger);
    copy();
    linear(merger, mg, q, k, nt);
    e.q.wait();
    begin();
    const uint8_t *wi = put(w_in), *wo = put(w_out);
    copy();
    linear(w_in, wi, k, v, nt);                             // (nt x 3072 floats fit n x 2048)
    vis_gelu(e.q, v, static_cast<size_t>(nt) * kOut);
    linear(w_out, wo, v, q, nt);
    std::vector<float> yo(static_cast<size_t>(nt) * kOut);
    e.q.memcpy(yo.data(), q, yo.size() * 4).wait();
    out.resize(yo.size());
    for (size_t i = 0; i < yo.size(); ++i) out[i] = ncxv::f_to_bf16(yo[i]);
    const double t3 = now_s();
    ms[0] = (t1 - t0) * 1e3; ms[1] = (t2 - t1) * 1e3; ms[2] = (t3 - t2) * 1e3; ms[3] = (t3 - t0) * 1e3;
    return true;
}

}  // namespace ncvk
