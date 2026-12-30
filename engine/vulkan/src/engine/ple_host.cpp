// src/engine/ple_host.cpp - the PLE block's host arithmetic (ple.cu:222): the workspace size the caller has to
// own, because the block is captured and may not allocate inside a stream capture.
//
// The five regions are the same ones the kernel carves, in the same order and alignment, and the geometry is the
// model's own constants from ngram.hpp (NG_HC_DIM 10240 = 4 streams of 2560), not this file's numbers.  Nothing
// here touches the device, so it is compiled rather than stubbed and answers the CUDA build's byte count; the
// block itself - ple_block / ple_block_projected / ple_history_advance / ple_iq4nl_dequant - stays a named abort
// until the kernel is transcribed.
#include "strata/kernels/ple.hpp"

#include "strata/kernels/ngram.hpp"

namespace strata::kernels {

// ple.cu:222: five hc_dim floats + n_embd + hc, then the Q8 activation image, then the BF16 embedding copy, each
// 16-byte aligned because d_scratch is cast to float* and d_act to uint8_t* at those offsets, and then the 256
// bytes of headroom the size function has always added.  The carve itself (float* d_key ... uint16_t* d_emb16)
// walks the same three regions in the same order, so this count is what the kernel's pointers require.
uint64_t ple_block_scratch_bytes() {
    const size_t f = (size_t) (5 * NG_HC_DIM + NG_N_EMBD + NG_HC) * sizeof(float);
    const size_t q = (size_t) (NG_N_EMBD / 32) * 34;
    const size_t e = (size_t) NG_N_EMBD * sizeof(uint16_t);
    return ((f + 15) & ~(size_t) 15) + ((q + 15) & ~(size_t) 15) + e + 256;
}

}  // namespace strata::kernels
