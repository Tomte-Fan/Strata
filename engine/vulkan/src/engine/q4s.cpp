// src/engine/q4s.cpp - the Qwen4 .strata (Q4S) experts on Vulkan: strata/kernels/q4s_expert.hpp for the q4_lite build
// (STRATA_HAVE_Q4S), so this engine reads Strata's own Compact / Balanced / Ultra files as the HIP engine does.
//
//   q4s_fwht128           q4s_act.comp -DQ4S_FWHT=1   k_q4s_fwht128: a subgroup a 128-float block
//   q4s_expert_grouped    q4s_gemv.comp (gate/up), q4s_act.comp (SwiGLU / S_xd / FWHT), q4s_gemv.comp -DQ4S_DN=1 (down):
//                         k_q4s_grouped_gemv<false>, k_q4s_grouped_act, k_q4s_grouped_gemv<true>
//   q4s_prefill_grouped_host   the prompt's tiles of 64 entries x 128 outputs, built on the host from its grp_start: q4s_mm.comp
//                         (gate/up) on the FP16 matrix cores (RX 7000 / 9000) or q4s_mm_d2.comp in FP16 dot2 (RX 6000), then
//                         q4s_act.comp, then the same kernel with -DQ4S_DN=1 (down).  For q4s_prefill_grouped (device tables), on a card
//                         with neither, and for a call of fewer than 32 entries: the three decode launches (the CUDA file's low-memory
//                         fallback).  The tiles stage both operands as FP16 and sum in FP32: STRATA_VK_Q4S_MM_CHECK=N measures them
//                         against the decode kernels (relative RMS 6.8-7.5e-4 on every call of a 3,700-token prompt, RX 9070 XT)
//
// The blob table is the caller's: the verify window's plan slot (Verifier::fixup_plan_ptrs publishes it as device addresses), the MTP
// layer's (moe_group_resident writes addresses), or the prompt's host table, translated here as native_expert_i8_put_record does.
// With a live group count the gate/up and down grids take min(live groups, cap) rows by an indirect dispatch (exp_args.comp), as
// native_expert_grouped does: on RADV a launched row past the count costs more than the weights of a small call.  Its arguments sit
// in the 256 bytes q4s_expert_scratch_bytes adds past the activations.
#if defined(STRATA_HAVE_Q4S)
#include "strata/kernels/q4s_expert.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/coopmat.hpp"
#include "q4_codec.hpp"   // src/q4lite: build_e8p_codebook

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline module_pipe(const char* name) {
    static std::map<std::string, Pipeline> cache;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan q4s: %s\n", err.c_str());
            std::exit(1);
        }
        cache.emplace(name, p);
        return p;
    }
    std::fprintf(stderr, "vulkan q4s: shader '%s' is not in the embedded set\n", name);
    std::exit(1);
}

void need(bool ok, const char* what, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "%s: %s\n", what, why);
        std::exit(1);
    }
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    need(device_address(p, &a), what, "the buffer is not a live device allocation with a device address");
    need((a % 16) == 0, what, "the buffer address is not 16-byte aligned");
    return a;
}

void launched(const char* what, Error e) {
    if (e == kSuccess) return;
    std::fprintf(stderr, "%s: dispatch failed (%d)\n", what, int(e));
    std::exit(1);
}

struct Tables {
    void* e8p = nullptr;
    void* trit = nullptr;
    void* dummy = nullptr;   // bound where the caller passes no table (16 zero bytes)
    uint64_t e8p_a = 0, trit_a = 0;
};
PerCard<Tables> g_tabs;
std::mutex g_tab_mu;

const Tables& tables() {
    if (g_tabs.here().e8p == nullptr) need(q4s_init(-1), "q4s", "the E8P / trit tables could not be made");
    return g_tabs.here();
}

struct PcGemv {
    uint64_t x, out, e8p, trit;
    int32_t rows, K, cap_groups, flags;
};
static_assert(sizeof(PcGemv) == 48, "q4s_gemv.comp's push block");
struct PcAct {
    uint64_t x, y;
    int32_t n, cap_groups, flags, pad;
};
static_assert(sizeof(PcAct) == 32, "q4s_act.comp's push block");
struct PcActT {   // q4s_act.comp -DQ4S_ACT_TILES=1
    uint64_t x, y, tiles;
    int32_t n, ntiles;
};
static_assert(sizeof(PcActT) == 32, "q4s_act.comp's tile push block");
struct PcArgs {
    uint32_t gx_gu, gx_dn, rows, pad;
    uint64_t args;
};
static_assert(sizeof(PcArgs) == 24, "exp_args.comp's push block");

size_t gu_bytes_of(int64_t cap_entries, int64_t n_ff) {
    return ((size_t) cap_entries * (size_t) (2 * n_ff) * sizeof(float) + 255u) & ~(size_t) 255;
}
size_t act_bytes_of(int64_t cap_entries, int64_t n_ff) {
    return ((size_t) cap_entries * (size_t) n_ff * sizeof(float) + 255u) & ~(size_t) 255;
}

// the three launches; `args`: 24 bytes of device memory for the indirect grids (nullptr: direct, gy rows)
void grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev, const int32_t* ent_dst,
             const int32_t* ent_tok, int64_t cap_groups, const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
             int n_embd, int n_ff, void* stream, int64_t grid_groups, void* args) {
    const char* what = "q4s_expert_grouped";
    need(n_embd % 256 == 0 && n_ff % 256 == 0, what, "n_embd and n_ff must be multiples of 256");
    need(cap_groups <= 0x7FFFFFFF, what, "too many groups");
    const Tables& T = tables();
    const int gy = int((grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups);
    const void* ng = n_groups_dev != nullptr ? (const void*) n_groups_dev : T.dummy;
    const int live = n_groups_dev != nullptr ? 1 : 0;
    const uint32_t gx_gu = uint32_t((2 * n_ff + 31) / 32), gx_dn = uint32_t((n_embd + 31) / 32);
    const bool indirect = args != nullptr && n_groups_dev != nullptr;
    if (indirect) {
        const PcArgs pa{gx_gu, gx_dn, uint32_t(gy), 0u, addr(args, what)};
        const void* b[1] = {n_groups_dev};
        launched("q4s_expert_grouped/args", dispatch((Stream) stream, module_pipe("exp_args"), &pa, sizeof pa, b, 1, Grid{1, 1, 1},
                                                     Grid{1, 1, 1}));
    }
    const uint64_t gu_a = addr(gu_scratch, what), act_a = addr(act_scratch, what);
    {   // 1. gate/up: gu[e] = W_gu . xr[ent_tok[e]]
        const PcGemv pc{addr(xr_f32, what), gu_a, T.e8p_a, T.trit_a, 2 * n_ff, n_embd, int(cap_groups), live | (ent_tok ? 2 : 0)};
        const void* b[4] = {grp_ptr, grp_start, ent_tok != nullptr ? (const void*) ent_tok : T.dummy, ng};
        launched("q4s_expert_grouped/gu",
                 indirect ? dispatch_indirect((Stream) stream, module_pipe("q4s_gemv"), &pc, sizeof pc, b, 4, args, Grid{256, 1, 1})
                          : dispatch((Stream) stream, module_pipe("q4s_gemv"), &pc, sizeof pc, b, 4, Grid{gx_gu, uint32_t(gy), 1},
                                     Grid{256, 1, 1}));
    }
    {   // 2. act[e] = FWHT128((silu(gate) * up) / S_xd)
        const PcAct pc{gu_a, act_a, n_ff, int(cap_groups), live, 0};
        const void* b[3] = {grp_ptr, grp_start, ng};
        launched("q4s_expert_grouped/act",
                 dispatch((Stream) stream, module_pipe("q4s_act"), &pc, sizeof pc, b, 3, Grid{uint32_t(gy), 1, 1}, Grid{256, 1, 1}));
    }
    {   // 3. down: out[ent_dst[e]] = W_dn . act[e]
        const PcGemv pc{act_a, addr(out_f32, what), T.e8p_a, T.trit_a, n_embd, n_ff, int(cap_groups), live | (ent_dst ? 2 : 0)};
        const void* b[4] = {grp_ptr, grp_start, ent_dst != nullptr ? (const void*) ent_dst : T.dummy, ng};
        launched("q4s_expert_grouped/down",
                 indirect ? dispatch_indirect((Stream) stream, module_pipe("q4s_gemv_dn"), &pc, sizeof pc, b, 4,
                                              static_cast<uint8_t*>(args) + 12, Grid{256, 1, 1})
                          : dispatch((Stream) stream, module_pipe("q4s_gemv_dn"), &pc, sizeof pc, b, 4, Grid{gx_dn, uint32_t(gy), 1},
                                     Grid{256, 1, 1}));
    }
}

// a prompt's group table on the device: one per stream, grown as needed (a free waits for the queue, as native_expert_i8's scratch)
void* table_for(void* stream, size_t bytes) {
    struct Buf { void* p = nullptr; size_t bytes = 0; };
    static PerCard<std::map<void*, Buf>> per_stream_;
    auto& per_stream = per_stream_.here();
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    Buf& b = per_stream[stream];
    if (bytes > b.bytes) {
        if (b.p != nullptr) gpu::free_device(b.p);
        b.p = nullptr;
        b.bytes = 0;
        const size_t want = (bytes + 4095) & ~(size_t) 4095;
        need(gpu::malloc_device_raw(&b.p, want) == kSuccess, "q4s_prefill_grouped_host", "no device memory for the group table");
        b.bytes = want;
    }
    return b.p;
}

// ---- the prompt's tiles (q4s_mm.comp: kTileRows entries of one blob x 128 outputs a workgroup, on the FP16 matrix cores) ----------
struct Tile {
    uint64_t blob;
    int32_t row0, nrows;
};
static_assert(sizeof(Tile) == 16, "q4s_mm.comp's Tile");
constexpr int kTileRows = 64;
struct PcMm {
    uint64_t x, y, tiles, ent, e8p, trit;
    int32_t N, K, ntiles, flags;
};
static_assert(sizeof(PcMm) == 64, "q4s_mm.comp's push block");

// The prompt's tiles: on the FP16 matrix cores (q4s_mm: RX 7000 / 9000), else in FP16 dot2 (q4s_mm_d2: RDNA2's
// VK_VALVE_shader_mixed_float_dot_product), else none.  STRATA_VK_Q4S_MM=0: the prompt's experts on the decode kernels (q4s_gemv).
bool mm_cm() {
    return device_has_coopmat(false, true);
}
bool mm_on() {
    static PerCardOnce<bool> per_card;
    return per_card.get([] {
        const char* e = std::getenv("STRATA_VK_Q4S_MM");
        return !(e && e[0] == '0') && (mm_cm() || device_has_mixed_dot2());
    });
}
// The prompt's tiles on the FP16 matrix cores (q4s_mm2.comp, HIP's k_q4s_hw arithmetic): the weights as exact integers in FP16.
//   1 q4s_mm2: 128 rows x 64 entries a workgroup; each 64-value group's products are scaled by the row's scale in FP32 (the
//     accumulator's element map measured by cm_probe).  Gate/up rel rms 2.1e-4 against the FP32 decode kernels (q4s_mm 7.7e-4).
//   2 q4s_mm2f: 128 rows x 128 entries; the row's scale folded into the FP16 weights (one more rounding: rel rms 2.9e-4).
//   0 q4s_mm (the kernel before).
// STRATA_VK_Q4S_MM2=0 / 1 / 2 picks one.  The default is 2 on RX 9000 (gfx12) and 1 elsewhere (measured 2026-12-22, Qwen4 Compact
// 16K prompt, gemm gate/up stage: RX 9070 XT 724 ms with 1, 676 ms with 2; RX 7900 XTX 645 ms with 1, 647 ms with 2).
int mm2_mode() {
    static PerCardOnce<int> per_card;
    return per_card.get([] {
        const char* e = std::getenv("STRATA_VK_Q4S_MM2");
        const bool gfx12 = std::string(strata::gpu::vulkan::gfx_here()).rfind("gfx12", 0) == 0;
        const int want = e ? std::atoi(e) : gfx12 ? 2 : 1;
        if (want <= 0 || !mm_cm()) return 0;
        if (want == 1 && !(coopmat_layout().ok && coopmat_layout().elems == 8)) return 0;
        return want >= 2 ? 2 : 1;
    });
}
bool mm2_on() { return mm2_mode() != 0; }
struct PcMm2 {
    uint64_t x, y, tiles, ent, e8p, trit, cmap;
    int32_t N, K, ntiles, flags;
};
static_assert(sizeof(PcMm2) == 72, "q4s_mm2.comp's push block");
// below this many entries a call stays on the decode kernels (a 64-row tile would be mostly empty)
int mm_min_entries() {
    static const int v = [] { const char* e = std::getenv("STRATA_VK_Q4S_MM_MIN"); return e ? std::atoi(e) : 32; }();
    return v;
}

void mm_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const void* tiles, int ntiles, int n_groups, int n_entries,
                const int32_t* ent_dst, const int32_t* ent_tok, const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                int n_embd, int n_ff, void* stream) {
    const char* what = "q4s_prefill_grouped_host";
    const Tables& T = tables();
    const uint64_t tiles_a = addr(tiles, what) , gu_a = addr(gu_scratch, what), act_a = addr(act_scratch, what);
    uint64_t tok_a = 0, dst_a = 0;
    if (ent_tok) need(device_address(ent_tok, &tok_a), what, "ent_tok is not a device allocation");
    if (ent_dst) need(device_address(ent_dst, &dst_a), what, "ent_dst is not a device allocation");
    const bool m2 = mm2_on();
    uint64_t cmap_a = 0;
    if (mm2_mode() == 1) cmap_a = addr(coopmat_layout().dev, what);
    auto run = [&](const char* mod, uint64_t x, uint64_t y, uint64_t ent, int N, int K) {
        const bool is2 = std::strncmp(mod, "q4s_mm2", 7) == 0;
        for (int t0 = 0; t0 < ntiles; t0 += 65535) {
            const int nt = std::min(65535, ntiles - t0);
            const uint64_t ta = tiles_a + uint64_t(t0) * sizeof(Tile);
            if (is2) {
                const PcMm2 pc{x, y, ta, ent, T.e8p_a, T.trit_a, cmap_a, N, K, nt, ent ? 2 : 0};
                launched(mod, dispatch((Stream) stream, module_pipe(mod), &pc, sizeof pc, nullptr, 0,
                                       Grid{uint32_t((N + 127) / 128), uint32_t(nt), 1}, Grid{256, 1, 1}));
            } else {
                const PcMm pc{x, y, ta, ent, T.e8p_a, T.trit_a, N, K, nt, ent ? 2 : 0};
                launched(mod, dispatch((Stream) stream, module_pipe(mod), &pc, sizeof pc, nullptr, 0,
                                       Grid{uint32_t((N + 127) / 128), uint32_t(nt), 1}, Grid{256, 1, 1}));
            }
        }
    };
    const char* gu_mod = mm2_mode() == 2 ? "q4s_mm2f" : m2 ? "q4s_mm2" : mm_cm() ? "q4s_mm" : "q4s_mm_d2";
    const char* dn_mod = mm2_mode() == 2 ? "q4s_mm2f_dn" : m2 ? "q4s_mm2_dn" : mm_cm() ? "q4s_mm_dn" : "q4s_mm_d2_dn";
    // STRATA_VK_Q4S_MM_STAGES (measurement): 1 gate/up on the tiles, 2 down on the tiles, 3 both (the default); a step not on the tiles takes
    // the decode kernel over the same groups
    static const int stages = [] { const char* e = std::getenv("STRATA_VK_Q4S_MM_STAGES"); return e ? std::atoi(e) : 3; }();
    auto gemv = [&](const char* mod, uint64_t x, uint64_t y, const int32_t* ent, int N, int K) {
        const PcGemv pc{x, y, T.e8p_a, T.trit_a, N, K, n_groups, ent ? 2 : 0};
        const void* b[4] = {grp_ptr, grp_start, ent ? (const void*) ent : T.dummy, T.dummy};
        launched(mod, dispatch((Stream) stream, module_pipe(mod), &pc, sizeof pc, b, 4,
                               Grid{uint32_t((N + 31) / 32), uint32_t(std::min(n_groups, 65535)), 1}, Grid{256, 1, 1}));
    };
    if (stages & 1) run(gu_mod, addr(xr_f32, what), gu_a, tok_a, 2 * n_ff, n_embd);
    else gemv("q4s_gemv", addr(xr_f32, what), gu_a, ent_tok, 2 * n_ff, n_embd);
    // SwiGLU + FWHT a workgroup a tile (STRATA_VK_Q4S_ACT_TILES=0: a workgroup a group, which leaves a big group to one workgroup,
    // one entry after the other: 7.9 ms a call for one group of 12288 entries on the RX 7900 XTX, 1.5 ms a tile; 2026-12-22)
    static const bool act_tiles = [] { const char* e = std::getenv("STRATA_VK_Q4S_ACT_TILES"); return !(e && e[0] == '0'); }();
    if (act_tiles) {
        for (int t0 = 0; t0 < ntiles; t0 += 65535) {
            const int nt = std::min(65535, ntiles - t0);
            const PcActT pc{gu_a, act_a, tiles_a + uint64_t(t0) * sizeof(Tile), n_ff, nt};
            launched("q4s_prefill/act", dispatch((Stream) stream, module_pipe("q4s_act_t"), &pc, sizeof pc, nullptr, 0,
                                                 Grid{uint32_t(nt), 1, 1}, Grid{256, 1, 1}));
        }
    } else {
        const PcAct pc{gu_a, act_a, n_ff, n_groups, 0, 0};
        const void* b[3] = {grp_ptr, grp_start, T.dummy};
        launched("q4s_prefill/act", dispatch((Stream) stream, module_pipe("q4s_act"), &pc, sizeof pc, b, 3,
                                             Grid{uint32_t(std::min(n_groups, 65535)), 1, 1}, Grid{256, 1, 1}));
    }
    if (stages & 2) run(dn_mod, act_a, addr(out_f32, what), dst_a, n_embd, n_ff);
    else gemv("q4s_gemv_dn", act_a, addr(out_f32, what), ent_dst, n_embd, n_ff);
    // STRATA_VK_Q4S_MM_CHECK=N (diagnostic): for the first N calls, each step on the tiles and on the decode kernel over the same inputs,
    // and how far apart they are (the decode kernel's sums are FP32 throughout)
    static const int check = [] { const char* e = std::getenv("STRATA_VK_Q4S_MM_CHECK"); return e ? std::atoi(e) : 0; }();
    static int checked = 0;
    if (checked < check) {
        ++checked;
        const size_t gn = (size_t) n_entries * 2 * n_ff, dn = (size_t) n_entries * n_embd, nmax = std::max(gn, dn);
        float *ta = nullptr, *tb = nullptr;
        need(gpu::malloc_device_raw((void**) &ta, nmax * 4) == kSuccess && gpu::malloc_device_raw((void**) &tb, nmax * 4) == kSuccess, what,
             "the check's buffers");
        std::vector<float> ha(nmax), hb(nmax), hx;
        auto cmp = [&](const char* step, size_t n, int width) {
            need(gpu::stream_synchronize((Stream) stream) == kSuccess, what, "the check's sync");
            need(gpu::memcpy_sync(ha.data(), ta, n * 4, gpu::kDeviceToHost) == kSuccess &&
                 gpu::memcpy_sync(hb.data(), tb, n * 4, gpu::kDeviceToHost) == kSuccess, what, "the check's copy");
            double se = 0, sb = 0, md = 0, mb = 0, wr = 0;
            int we = -1;
            for (size_t r = 0; r < n / width; ++r) {
                double re = 0, rb = 0;
                for (int c = 0; c < width; ++c) {
                    const double a = ha[r * width + c], b = hb[r * width + c], d = a - b;
                    re += d * d; rb += b * b;
                    md = std::max(md, std::fabs(d)); mb = std::max(mb, std::fabs(b));
                }
                se += re; sb += rb;
                const double rr = rb > 0 ? std::sqrt(re / rb) : (re > 0 ? 1e9 : 0);
                if (rr > wr) { wr = rr; we = int(r); }
            }
            std::fprintf(stderr, "q4s check %d %s: %d entries, rel rms %.3e, worst entry %d rel %.3e, max |diff| %.3e of max %.3e\n", checked, step,
                         n_entries, sb > 0 ? std::sqrt(se / sb) : 0.0, we, wr, md, mb);
        };
        run(gu_mod, addr(xr_f32, what), addr(ta, what), tok_a, 2 * n_ff, n_embd);
        gemv("q4s_gemv", addr(xr_f32, what), addr(tb, what), ent_tok, 2 * n_ff, n_embd);
        cmp("gate/up", gn, 2 * n_ff);
        run(dn_mod, act_a, addr(ta, what), 0, n_embd, n_ff);
        gemv("q4s_gemv_dn", act_a, addr(tb, what), nullptr, n_embd, n_ff);
        cmp("down", dn, n_embd);
        {   // the inputs' ranges
            std::vector<float> h((size_t) n_entries * n_ff);
            need(gpu::memcpy_sync(h.data(), act_scratch, h.size() * 4, gpu::kDeviceToHost) == kSuccess, what, "the check's copy");
            float m = 0; for (float v : h) m = std::max(m, std::fabs(v));
            std::fprintf(stderr, "q4s check %d: max |act| %.3e\n", checked, m);
        }
        gpu::free_device(ta);
        gpu::free_device(tb);
    }
}

}  // namespace

bool q4s_init(int device) {
    (void) device;   // the caller's current card: its tables are kept per card
    std::lock_guard<std::mutex> lk(g_tab_mu);
    if (g_tabs.here().e8p != nullptr) return true;
    uint8_t e8p_host[2048];
    strata::q4lite::build_e8p_codebook(e8p_host);
    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>(((x % 3) - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>(((x % 3) - 1) & 0xFF);
    }
    const uint8_t zeros[256] = {};
    void *e = nullptr, *t = nullptr, *d = nullptr;
    bool ok = gpu::malloc_device_raw(&e, 2048) == kSuccess && gpu::malloc_device_raw(&t, 2048) == kSuccess &&
              gpu::malloc_device_raw(&d, 256) == kSuccess && gpu::memcpy_sync(e, e8p_host, 2048, gpu::kHostToDevice) == kSuccess &&
              gpu::memcpy_sync(t, trit_host, 2048, gpu::kHostToDevice) == kSuccess &&
              gpu::memcpy_sync(d, zeros, 256, gpu::kHostToDevice) == kSuccess;
    uint64_t ea = 0, ta = 0;
    ok = ok && device_address(e, &ea) && device_address(t, &ta);
    if (!ok) {
        if (e) gpu::free_device(e);
        if (t) gpu::free_device(t);
        if (d) gpu::free_device(d);
        return false;
    }
    g_tabs.here().trit = t;
    g_tabs.here().dummy = d;
    g_tabs.here().e8p_a = ea;
    g_tabs.here().trit_a = ta;
    g_tabs.here().e8p = e;
    return true;
}

size_t q4s_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) noexcept {
    return gu_bytes_of(cap_entries, n_ff) + act_bytes_of(cap_entries, n_ff) + 256;   // + the indirect grids' arguments
}

void q4s_fwht128(const float* x, float* y, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    need(K % 128 == 0, "q4s_fwht128", "K must be a multiple of 128");
    const int n128 = M * (K / 128);
    const PcAct pc{addr(x, "q4s_fwht128"), addr(y, "q4s_fwht128"), n128, 0, 0, 0};
    launched("q4s_fwht128", dispatch((Stream) stream, module_pipe("q4s_fwht"), &pc, sizeof pc, nullptr, 0,
                                     Grid{uint32_t((n128 + 7) / 8), 1, 1}, Grid{256, 1, 1}));
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    grouped(grp_ptr, grp_start, n_groups_dev, ent_dst, ent_tok, cap_groups, xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff,
            stream, grid_groups, nullptr);
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, void* scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    uint8_t* s = static_cast<uint8_t*>(scratch);
    float* gu = reinterpret_cast<float*>(s);
    float* act = reinterpret_cast<float*>(s + gu_bytes_of(cap_entries, n_ff));
    void* args = s + gu_bytes_of(cap_entries, n_ff) + act_bytes_of(cap_entries, n_ff);
    static const bool indirect_on = [] { const char* e = std::getenv("STRATA_VK_EXP_INDIRECT"); return !(e && e[0] == '0'); }();
    grouped(grp_ptr, grp_start, n_groups_dev, ent_dst, ent_tok, cap_groups, xr_f32, gu, act, out_f32, n_embd, n_ff, stream,
            grid_groups, indirect_on ? args : nullptr);
}

void q4s_prefill_prep_x(const float* xr_f32, int n_tok, int n_embd, void* stream) {
    (void) xr_f32; (void) n_tok; (void) n_embd; (void) stream;   // nothing to prepare: the tiles stage FP32 activations as FP16 themselves
}

void q4s_prefill_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* ent_dst, const int32_t* ent_tok,
                         int n_groups, int n_entries, int n_tok,
                         const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                         int n_embd, int n_ff, void* stream,
                         uint32_t gu_code_mask, uint32_t dn_code_mask,
                         bool prep_x, bool force_exact) {
    (void) n_tok; (void) gu_code_mask; (void) dn_code_mask; (void) prep_x; (void) force_exact;
    if (n_groups <= 0 || n_entries <= 0) return;
    grouped(grp_ptr, grp_start, nullptr, ent_dst, ent_tok, n_groups, xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream,
            n_groups, nullptr);
}

void q4s_prefill_grouped_host(const uint64_t* host_grp_ptr, const int32_t* host_grp_start,
                              const int32_t* ent_dst, const int32_t* ent_tok,
                              int n_groups, int n_entries, int n_tok,
                              const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                              int n_embd, int n_ff, void* stream,
                              uint32_t gu_code_mask, uint32_t dn_code_mask,
                              bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;
    // [the blobs' device addresses (n_groups u64) | grp_start (n_groups + 1 i32) | the tiles], staged by the runtime when the copy is recorded
    const size_t ptr_bytes = (size_t) n_groups * 8, start_bytes = ((size_t) n_groups + 1) * 4;
    const size_t tile_off = (ptr_bytes + start_bytes + 15) & ~(size_t) 15;
    const bool tiles_on = mm_on() && n_entries >= mm_min_entries();
    const int32_t tile_rows = mm2_mode() == 2 ? 128 : kTileRows;   // q4s_mm2f: 128 entries a tile
    std::vector<uint8_t> rec(tile_off);
    std::vector<Tile> tiles;
    for (int g = 0; g < n_groups; ++g) {
        const void* p = reinterpret_cast<const void*>(static_cast<uintptr_t>(host_grp_ptr[g]));
        uint64_t a = 0, room = 0;
        if (p != nullptr && !device_address(p, &a) && !host_device_address(p, &a, &room)) {
            std::fprintf(stderr, "q4s_prefill_grouped_host: blob pointer %p is neither device memory nor pinned host memory\n", p);
            std::exit(1);
        }
        std::memcpy(rec.data() + 8 * (size_t) g, &a, 8);
        if (tiles_on && a != 0)
            for (int32_t e0 = host_grp_start[g]; e0 < host_grp_start[g + 1]; e0 += tile_rows)
                tiles.push_back(Tile{a, e0, std::min<int32_t>(tile_rows, host_grp_start[g + 1] - e0)});
    }
    std::memcpy(rec.data() + ptr_bytes, host_grp_start, start_bytes);
    rec.resize(tile_off + tiles.size() * sizeof(Tile));
    if (!tiles.empty()) std::memcpy(rec.data() + tile_off, tiles.data(), tiles.size() * sizeof(Tile));
    uint8_t* d = static_cast<uint8_t*>(table_for(stream, rec.size()));
    need(gpu::memcpy_async(d, rec.data(), rec.size(), gpu::kHostToDevice, (Stream) stream) == kSuccess, "q4s_prefill_grouped_host",
         "the group table copy failed");
    static const bool stats = [] { const char* e = std::getenv("STRATA_VK_Q4S_MM_STATS"); return e && e[0] == '1'; }();
    if (stats) {   // STRATA_VK_Q4S_MM_STATS=1 (measurement): each call's groups, entries and tiles
        int full = 0, small = 0;
        for (const Tile& t : tiles) { full += t.nrows == tile_rows; small += t.nrows <= 16; }
        std::fprintf(stderr, "q4s mm stats: %d groups, %d entries, %d tokens, %zu tiles (%d full, %d of <= 16)\n", n_groups, n_entries,
                     n_tok, tiles.size(), full, small);
    }
    if (tiles_on) {
        if (tiles.empty()) return;
        mm_grouped(reinterpret_cast<const unsigned long long*>(d), reinterpret_cast<const int32_t*>(d + ptr_bytes), d + tile_off,
                   int(tiles.size()), n_groups, n_entries, ent_dst, ent_tok, xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream);
        return;
    }
    q4s_prefill_grouped(reinterpret_cast<const unsigned long long*>(d), reinterpret_cast<const int32_t*>(d + ptr_bytes), ent_dst,
                        ent_tok, n_groups, n_entries, n_tok, xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream,
                        gu_code_mask, dn_code_mask, prep_x, force_exact);
}

bool q4s_prefill_tc_available(int device) {
    (void) device;
    return false;
}

}  // namespace strata::kernels
#endif  // STRATA_HAVE_Q4S
