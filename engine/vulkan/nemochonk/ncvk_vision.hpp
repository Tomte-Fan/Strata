// ncvk_vision.hpp - the picture encoder on the card (the processor's version is NcxVision, ncvk_vision.cpp).
//
// The same function as ncx_vision.cu's card path (fp32 activations) on the engine's own prompt products (nc_mm.comp / nc_mm_d2.comp: FP16
// inputs, FP32 sums).  It holds no video memory: the weights stay in pinned RAM and go into the miss ring's slots a layer at a time, the
// activations use the prompt chunk's buffers, which are free between a request's start and its prompt.
#pragma once

#include "ncvk_engine.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ncvk {

class VisionGpu {
public:
    explicit VisionGpu(Engine& eng) : e(eng) {}
    bool load(const std::string& pack, std::string& err);
    // the most patches (14 x 14 pixels) of one picture the prompt's buffers hold; a larger one is the processor's
    int max_patches() const;
    // chw [3][h][w] normalised, h and w multiples of 28; out: [h / 28 * w / 28][3072] bf16
    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err);
    size_t ram_bytes() const { return total; }

private:
    struct Mat { size_t off = 0, bytes = 0; int code = 0, N = 0, K = 0; bool fwht = false; };
    struct Layer { Mat wq, wk, wv, wo, w1, w2, w3; size_t attn_norm = 0, ffn_norm = 0; };
    const uint8_t* put(const Mat& m);                       // queue the matrix's copy into the ring; its place there
    void linear(const Mat& m, const uint8_t* w, float* x, float* y, int rows);  // x is rotated in place when the matrix is
    Engine& e;
    uint8_t* host = nullptr;                                // pinned: every weight
    size_t total = 0, ring_at = 0;
    CopyEnt* ents = nullptr;                                // pinned: the copies queued since the last wait
    int n_ents = 0;
    Mat patch, merger, w_in, w_out;
    size_t ln_pre = 0, pre_mm = 0;
    float* rope_d = nullptr;                                // (cos, sin) [128 positions][64]
    std::vector<Layer> layers;
};

}  // namespace ncvk
