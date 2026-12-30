// src/engine/sampler.cpp - the token pick on Vulkan: sample_tokens' greedy path.
//
//   kernels/cuda/sampler.cu  sampler_greedy_kernel   shaders/sampler_greedy.comp
//
// The DECODE default is greedy: generate.cpp starts with `greedy = true` and `--seed`/`--temperature` are what
// turn sampling on.  This port carries the greedy kernel with its penalties (`apply_penalties` and the history
// window), its logit bias, its lowest-index tie rule and its `-inf`/NaN answer of 0.
//
// The sampled chain (top_k / top_p / min_p / temperature / the Philox draw, or the Gumbel-max pick) is HIP's default
// split path: `sampler_split_part_kernel` + `sampler_split_merge_kernel` (shaders/sampler_split.comp), up to 64 rows
// and 262,144 logits (kSplitMaxRows, kSplitMaxBlocks: a verify window and Qwen's 248,320).  HIP's fallbacks for wider
// calls (`sampler_one_block_kernel`, the old `sampler_kernel`, STRATA_OLD_SAMPLER / STRATA_SAMPLER_ONE_BLOCK) are not
// ported: no Vulkan caller makes such a call, and one that did gets a line saying so.  `sample_greedy_cluster` is
// sm_90+ only on CUDA and answers false; this backend does not call it.
//
// The verify window's `sample_tokens_spec` / `sample_tokens_proposal` (the window's samplers) are not here and stay
// named aborts; `argmax_rows` is ported in verify_small.cpp and the window's picked-token probability
// (`row_top_prob`) is row_top_prob.cpp.
#include "strata/kernels/sampler.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline module_pipe(const char* name) {
    static thread_local std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan sampler: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan sampler: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) {
        std::fprintf(stderr, "sample_tokens: %s is not a 4-byte aligned device allocation\n", what);
        std::exit(1);
    }
    return a;
}

// sampler_greedy.comp's push block.  `out` is a descriptor binding (binding 1) with its byte offset here, not a
// buffer reference: the verify window's destination is pinned host memory, which has no device address.
struct PcGreedy {
    int32_t n_vocab, history_len, plen, has_bias;
    float repeat, freq, present;
    int32_t pad0;
    uint64_t logits, history, bias;
    uint32_t dst_off;
    int32_t pad1;
};
static_assert(sizeof(PcGreedy) == 64, "sampler_greedy.comp's push block");

// sampler_split.comp's push block (both modules)
struct PcSplit {
    int32_t n_vocab, history_len, plen, has_bias;
    int32_t k, n_blocks, min_keep, gumbel;
    float top_p, min_p, inv_t, repeat;
    float freq, present;
    uint32_t dst_off;
    int32_t pad;
    uint64_t seed, counter;
    uint64_t logits, history, bias, cand;
};
static_assert(sizeof(PcSplit) == 112, "sampler_split.comp's push block");

constexpr int kSelMax = 64, kSplitBlockSpan = 4096, kSplitMaxBlocks = 64, kSplitMaxRows = 64;

int sampled_k(int top_k, int n_vocab) {   // sampler.cu sampled_k: 1..64 as given; 0 (off) and wider keep 64
    const int k = (top_k > 0 && top_k < kSelMax) ? top_k : kSelMax;
    return k > n_vocab ? n_vocab : k;
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

// The split path's candidate lists, one buffer a stream (sampler.cu split_scratch keys it by device and stream), sized
// once for the most rows and blocks: 64 x 64 x 64 entries of 8 bytes, 2 MiB.
void* split_scratch(void* stream) {
    static std::mutex mu;
    static PerCard<std::map<void*, void*>> slots_;
    auto& slots = slots_.here();
    std::lock_guard<std::mutex> lock(mu);
    auto it = slots.find(stream);
    if (it != slots.end()) return it->second;
    void* p = nullptr;
    if (strata::gpu::malloc_device_raw(&p, (size_t) kSplitMaxRows * kSplitMaxBlocks * kSelMax * 8) != kSuccess) {
        std::fprintf(stderr, "sample_tokens: the sampled path's 2 MiB of candidate lists could not be allocated\n");
        std::exit(1);
    }
    slots.emplace(stream, p);
    return p;
}

void sample_split(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                  const SamplerParams& p, const void* out_base, uint64_t out_off, void* stream) {
    const int k = sampled_k(p.top_k, n_vocab);
    const int n_blocks = (n_vocab + kSplitBlockSpan - 1) / kSplitBlockSpan;
    if (n_blocks > kSplitMaxBlocks || n_tokens > kSplitMaxRows) {
        std::fprintf(stderr,
                     "sample_tokens: the sampled path on Vulkan takes at most %d rows of %d logits (got %d rows of %d); "
                     "HIP's one-block fallback for wider calls is not ported\n",
                     kSplitMaxRows, kSplitMaxBlocks * kSplitBlockSpan, n_tokens, n_vocab);
        std::exit(1);
    }
    void* cand = split_scratch(stream);
    PcSplit pc{};
    pc.n_vocab = n_vocab;
    pc.history_len = history_len;
    pc.plen = p.penalty_last_n;
    pc.has_bias = p.logit_bias != nullptr ? 1 : 0;
    pc.k = k;
    pc.n_blocks = n_blocks;
    pc.min_keep = p.min_keep;
    pc.gumbel = (p.gumbel || env_on("STRATA_SPEC_GUMBEL")) ? 1 : 0;   // sampler.cu: p.gumbel || gumbel_env()
    pc.top_p = p.top_p;
    pc.min_p = p.min_p;
    pc.inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;    // sampled_tail_warp's inv_t, correctly rounded
    pc.repeat = p.penalty_repeat;
    pc.freq = p.penalty_freq;
    pc.present = p.penalty_present;
    pc.dst_off = static_cast<uint32_t>(out_off);
    pc.seed = p.seed;
    pc.counter = p.counter;
    pc.logits = addr(logits, "logits");
    pc.history = (history != nullptr && history_len > 0 && p.penalty_last_n > 0) ? addr(history, "history") : 0ull;
    pc.bias = p.logit_bias != nullptr ? addr(p.logit_bias, "logit_bias") : 0ull;
    pc.cand = addr(cand, "the candidate lists");
    const void* binds[1] = {out_base};
    Error e = dispatch((Stream) stream, module_pipe("sampler_split"), &pc, sizeof pc, binds, 1,
                       Grid{static_cast<uint32_t>(n_blocks), static_cast<uint32_t>(n_tokens), 1}, Grid{128, 1, 1});
    if (e == kSuccess)
        e = dispatch((Stream) stream, module_pipe("sampler_split_merge"), &pc, sizeof pc, binds, 1,
                     Grid{static_cast<uint32_t>(n_tokens), 1, 1}, Grid{32, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "sample_tokens launch: the sampled path's dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

}  // namespace

// sampler.cu:1260
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    if (n_tokens <= 0 || n_vocab <= 0) return;
    if (p.penalty_last_n > 0 && (history == nullptr || history_len <= 0)) {
        std::fprintf(stderr, "sample_tokens: penalty_last_n %d needs a history (got %p, len %d)\n", p.penalty_last_n,
                     (const void*) history, history_len);
        std::exit(1);
    }
    if (logits == nullptr || out == nullptr) {
        std::fprintf(stderr, "sample_tokens: logits and out are required device pointers\n");
        std::exit(1);
    }
    const void* out_base = nullptr;
    uint64_t out_off = 0;
    if (!buffer_base(out, &out_base, &out_off) || (out_off % 4u) != 0 || out_off > 0xFFFFFFFFull) {
        std::fprintf(stderr, "sample_tokens: out is not a 4-byte aligned device allocation or host import\n");
        std::exit(1);
    }
    if (!(p.greedy || p.temperature <= 0.0f)) {
        sample_split(logits, n_tokens, n_vocab, history, history_len, p, out_base, out_off, stream);
        if (stream == nullptr) (void) strata::gpu::device_synchronize();
        return;
    }
    const PcGreedy pc{n_vocab,
                      history_len,
                      p.penalty_last_n,
                      p.logit_bias != nullptr ? 1 : 0,
                      p.penalty_repeat,
                      p.penalty_freq,
                      p.penalty_present,
                      0,
                      addr(logits, "logits"),
                      history != nullptr ? addr(history, "history") : 0ull,
                      p.logit_bias != nullptr ? addr(p.logit_bias, "logit_bias") : 0ull,
                      static_cast<uint32_t>(out_off),
                      0};
    const void* binds[1] = {out_base};
    Grid g;
    g.x = static_cast<uint32_t>(n_tokens);
    const Error e = dispatch((Stream) stream, module_pipe("sampler_greedy"), &pc, sizeof pc, binds, 1, g,
                             Grid{1024, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "sample_tokens launch: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
    if (stream == nullptr) (void) strata::gpu::device_synchronize();
}

// The batch window's one-launch draw (--parallel) is not ported.  False means "nothing launched" (sampler.hpp): the
// caller then draws each row with sample_tokens, as HIP does by default.
bool sample_tokens_slots(const float*, int, const SamplerSlotRow*, int, int*, void*) { return false; }

}  // namespace strata::kernels
