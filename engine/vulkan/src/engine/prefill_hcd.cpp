// src/engine/prefill_hcd.cpp - the hyper-connection read's down and inject projections as one product on Vulkan:
// prefill/wmma_gemm.cu's strata_pf_hcdown_bf16 (STRATA_PF_HCDOWN, on by default on HIP's RX 7000 table).
//
//   lo[t, n]  = sum_k xn16[t, k] Wd[n, k]   (n < nd)      inj[t, n] = sum_k xn16[t, k] Wi[n, k]   (n < ni)
//
// Without it the prompt runs the two as separate products over the same xn16 (T x 10,240 BF16): the down (N 320) on the
// matrix cores and the inject (N 4) on pf_gemm's dot shape, which re-reads all of xn16 for 4 columns.  Here the
// weight rows are Wd's then Wi's and one pass over xn16 makes both (pf_hcd_cm: pf_gemm_cm.comp with -DHCD=1).
//
// The down columns are pf_gemm_cm's k chain: without split k they are the bits of the separate down product.  A short
// chunk (a Qwen4 4,096-token chunk: 3 x 32 tiles) leaves most of the card idle on a long k, so the product is cut into S
// slices of k when the tiles are fewer than a target (STRATA_VK_HCD_WGS, default 256 workgroups), and pf_hcd_red adds
// the slices in order into lo and inj.  The inject's columns are a matrix-core sum, not the dot shape's order:
// rounding-level, as on HIP (where hipBLASLt's order is the one replaced).
//
// The float16 matrices only (RX 7000 / 9000): elsewhere, and where a buffer is not aligned for the 16-byte loads, the
// two separate products run here (Gemm::bf16), so the caller's contract (true = lo and inj written) always holds.
// STRATA_VK_HCD_SPLIT=<S> forces S slices (1: none).
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/vulkan_forms.hpp"
#include "../../../src/prefill/wmma_gemm.h"   // strata_pf_hcdown_bf16's declaration (engine/src/prefill)

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::prefill {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline pipe_named(const char* name) {
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) std::fprintf(stderr, "vulkan prefill hcd: %s\n", err.c_str());
        return p;
    }
    std::fprintf(stderr, "vulkan prefill hcd: shader '%s' is not in the embedded set\n", name);
    return nullptr;
}

struct Pipes {
    Pipeline gemm = nullptr, red = nullptr;
    Pipeline gemm_g = nullptr;   // pf_hcd_cmg (vk_cm_g_on): the same bits, for K a multiple of 32
};
const Pipes& pipes() {
    static PerCardOnce<Pipes> per_card;
    return per_card.get([] {
        Pipes r;
        const char* e = std::getenv("STRATA_VK_GEMM_CM");
        if ((e != nullptr && e[0] == '0') || !device_has_coopmat(false, true)) return r;
        r.gemm = pipe_named("pf_hcd_cm");
        r.red = pipe_named("pf_gemm_red_hcd");
        if (r.gemm == nullptr || r.red == nullptr) r = Pipes{};
        if (r.gemm != nullptr && vk_cm_g_on()) r.gemm_g = pipe_named("pf_hcd_cmg");
        return r;
    });
}

bool addr_of(const void* p, uint64_t* a) { return p != nullptr && device_address(p, a); }

struct PcHcd {
    int32_t mode, T, N, K, ldy, ldx;
    float beta;
    int32_t flags;
    uint64_t x, w, y, wi, inj;
    int32_t nd, pad;
};
static_assert(sizeof(PcHcd) == 80, "pf_gemm_cm.comp's HCD push block");
struct PcRedHcd {
    int32_t T, N, ldy, S;
    float beta;
    int32_t nd;
    uint64_t p, y, inj;
};
static_assert(sizeof(PcRedHcd) == 48, "pf_gemm_red.comp's HCD push block");

int env_int(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0' ? std::atoi(e) : dflt;
}

}  // namespace

bool vk_hcdown_default() {
    static PerCardOnce<bool> per_card;
    return per_card.get([] {
        const char* e = std::getenv("STRATA_VK_HCDOWN");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return pipes().gemm != nullptr;
    });
}

}  // namespace strata::prefill

bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream) {
    using namespace strata::prefill;
    if (!X || !Wd || !Wi || !lo || !inj || T < 1 || nd < 1 || ni < 1 || K < 1 || ldx < K) return false;
    const Pipes& pp = pipes();
    uint64_t xa = 0, wa = 0, ia = 0, la = 0, ja = 0;
    const int64_t N = nd + ni;
    const bool fits = pp.gemm != nullptr && nd % 16 == 0 && K % 8 == 0 && ldx % 8 == 0 && T <= (int64_t(1) << 24) &&
                      N <= 4096 && K <= (int64_t(1) << 24) && T * ldx < (int64_t(1) << 31) && addr_of(X, &xa) &&
                      addr_of(Wd, &wa) && addr_of(Wi, &ia) && addr_of(lo, &la) && addr_of(inj, &ja) &&
                      (xa | wa | ia) % 16u == 0 && (la | ja) % 4u == 0;
    if (!fits) {   // the two separate products (Gemm::bf16's own routes)
        Gemm g;
        std::string err;
        if (!g.init_external(stream, nullptr, 0, nullptr, 0, err)) return false;
        g.bf16(X, Wd, lo, T, nd, K, 0, 0.0f, ldx);
        g.bf16(X, Wi, inj, T, ni, K, 0, 0.0f, ldx);
        return true;
    }
    PcHcd pc{};
    pc.mode = 0;
    pc.T = int32_t(T);
    pc.N = int32_t(N);
    pc.K = int32_t(K);
    pc.ldx = int32_t(ldx);
    pc.beta = 0.0f;
    pc.x = xa;
    pc.w = wa;
    pc.y = la;
    pc.wi = ia;
    pc.inj = ja;
    pc.nd = int32_t(nd);
    Grid g;
    g.x = uint32_t((N + 127) / 128);
    g.y = uint32_t((T + 127) / 128);
    const uint64_t wgs = uint64_t(g.x) * g.y, nst = uint64_t(K + 31) / 32;
    static const int target = env_int("STRATA_VK_HCD_WGS", 256), forced = env_int("STRATA_VK_HCD_SPLIT", 0);
    uint64_t S = forced > 0 ? uint64_t(forced) : (wgs >= uint64_t(target) ? 1 : (uint64_t(target) + wgs - 1) / wgs);
    S = std::min<uint64_t>({S, 32, std::max<uint64_t>(nst / 8, 1)});
    size_t scr_bytes = 0;
    void* scr = S > 1 ? vk_split_scratch(stream, &scr_bytes) : nullptr;
    while (S > 1 && S * uint64_t(T) * uint64_t(N) * 4 > scr_bytes) --S;
    Error e;
    const Pipeline gp = pp.gemm_g != nullptr && K % 32 == 0 ? pp.gemm_g : pp.gemm;
    if (S > 1) {
        uint64_t sa = 0;
        if (!addr_of(scr, &sa)) return false;
        pc.y = sa;
        pc.ldy = int32_t(N);
        pc.flags = int32_t(S) << 8;
        g.z = uint32_t(S);
        e = dispatch((Stream) stream, gp, &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
        if (e == kSuccess) {
            const PcRedHcd pr{int32_t(T), int32_t(N), int32_t(N), int32_t(S), 0.0f, int32_t(nd), sa, la, ja};
            Grid gr;
            gr.x = uint32_t((uint64_t(T) * uint64_t(N) + 255) / 256);
            e = dispatch((Stream) stream, pp.red, &pr, sizeof pr, nullptr, 0, gr, Grid{256, 1, 1});
        }
    } else {
        e = dispatch((Stream) stream, gp, &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    }
    if (e != kSuccess) {
        std::fprintf(stderr, "strata_pf_hcdown_bf16: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
    return true;
}
