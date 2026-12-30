// fused_native.cpp - the prompt path's fused experts (strata/prefill/moe_fused_iq.hpp) in the Vulkan build.
//
// Without them every MoE layer of a prompt took the host-grouped walk (native_expert_i8; this build has no MMQ): the
// router's ids come down, the card waits while the CPU sorts the rows by expert, and the tables go back up (342 ms of a
// 4K prompt on the RX 7900 XTX, "host grouping" in STRATA_PREFILL_TIMING=1).  Here, as in the CUDA build's fused path,
// the routing stays on the GPU: fused_group.comp groups the rows (offsets, tiles, slot and src), and each launch of
// experts_native runs iq_mmq_h11.comp over the tiles of its experts - gate/up with SwiGLU and H's q8_1 rounding in the
// epilogue (mode 2), then down into the rows of Dm the combine reads (mode 3).  The products are the FLOAT16 ones of
// the host-grouped walk (iq_mmq_h11 modes 0 and 1: the same bits a row, vk-fused): gate/up IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q4_K or Q5_K with any of those or IQ4_NL, Q2_0 or Q6_K down (native_supported),
// on a device with FLOAT16 cooperative matrices.  STRATA_VK_FUSED=0 keeps the host-grouped walk.
//
// The formats of the activations (`xa`, quantize_act_native) and of H (`ha`) are the q8_1 rows the walk uses,
// act_bytes their size; the grouping table's layout is fused_group.comp's.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/vulkan_forms.hpp"

#include "strata/kernels/iq_kernels.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace strata::prefill::fused {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

std::atomic<int64_t> g_embd{0};   // the hidden width: quantize_act_native's columns (NativeGeom does not carry it)

Pipeline find_pipe(const char* name, bool fatal) {
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        Pipeline p = pipeline_module(i, err);
        if (!p && fatal) {
            std::fprintf(stderr, "vulkan fused experts: %s: %s\n", name, err.c_str());
            std::exit(1);
        }
        return p;
    }
    if (fatal) {
        std::fprintf(stderr, "vulkan fused experts: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    return nullptr;
}

Pipeline group_pipe() {
    static const Pipeline p = find_pipe("fused_group", true);
    return p;
}

// The FLOAT16 expert kernel, or nullptr where the device has no FLOAT16 matrices or refuses the pipeline (not cached
// before the device is up: device_has_coopmat answers false then).
Pipeline h11_pipe() {
    if (!device_has_coopmat(false, true)) return nullptr;
    static PerCardOnce<Pipeline> per_card;
    return per_card.get([] {
        const Pipeline p = find_pipe("iq_mmq_h11", false);
        if (!p) std::fprintf(stderr, "vulkan fused experts: iq_mmq_h11 refused; the prompt's experts keep the host-grouped path\n");
        return p;
    });
}

// The format's own module (iq_mmq_h11.comp -DH11_FMT=<type>: one decode compiled, the codebook array that format's size,
// so three workgroups a WGP fit in an RX 7000's shared memory where the generic module's 16 KB codebook let two), or the
// generic h11_pipe() where there is none.  The same bits (vk-fused compares it with the walk's generic module).
// STRATA_VK_H11_FMT=0 keeps the generic module.
Pipeline h11_fmt_pipe(int fmt) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_H11_FMT"); return !(e && e[0] == '0'); }();
    // STRATA_VK_H11_PF: the format's module that loads the next K step's weights and q8_1 rows before the current
    // step's products (iq_mmq_h11.comp -DH11_PFMT; the same bits).  Default: IQ4_NL, IQ3_S, IQ2_S and Q2_0, the ones
    // measured faster (vk-bench-fused, RX 7900 XTX and RX 9070 XT); IQ3_XXS measured slower.  =1 every format that
    // has one, =0 none.
    static const int pf_env = [] { const char* e = std::getenv("STRATA_VK_H11_PF"); return e && e[0] ? (e[0] == '1' ? 1 : 0) : -1; }();
    const bool pf = pf_env == 1 || (pf_env < 0 && (fmt == 20 || fmt == 21 || fmt == 22 || fmt == 42));
    const Pipeline g = h11_pipe();
    if (!on || !g || fmt < 0 || fmt >= 64) return g;
    static std::mutex mu;
    struct Formats { Pipeline cache[64] = {}; bool tried[64] = {}; };
    static PerCard<Formats> formats;
    Pipeline (&cache)[64] = formats.here().cache;
    bool (&tried)[64] = formats.here().tried;
    std::lock_guard<std::mutex> lk(mu);
    if (!tried[fmt]) {
        tried[fmt] = true;
        for (const char* pre : {"iq_mmq_h11_p", "iq_mmq_h11_f"}) {
            if (!pf && pre[11] == 'p') continue;
            const std::string name = pre + std::to_string(fmt);
            for (int i = 0; i < shader_count() && !cache[fmt]; ++i)
                if (name == shader_info(i).name) cache[fmt] = find_pipe(name.c_str(), false);
            if (cache[fmt]) break;
        }
    }
    return cache[fmt] ? cache[fmt] : g;
}

void fail(const char* what, const char* why) {
    std::fprintf(stderr, "vulkan fused experts: %s: %s\n", what, why);
    std::exit(1);
}

void launched(const char* what, Error e) {
    if (e != kSuccess) fail(what, "dispatch failed");
}

uint64_t addr_of(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a)) fail(what, "a buffer is not a live device allocation");
    if (a % 4 != 0) fail(what, "a buffer is not 4-byte aligned");
    return a;
}

struct PcGrp {
    int32_t mode, n, k, ne;
};
static_assert(sizeof(PcGrp) == 16, "fused_group.comp's push block");

struct PcMmq {   // iq_mmq_h11.comp's (iq_mmq.comp's) push block
    int32_t fmt, nsb, rows, n_ff;
    uint32_t row_bytes, up_off;
    int32_t mode, xbir, n_embd, pad0;
    uint64_t x_addr, o1_addr, o2_addr;
};
static_assert(sizeof(PcMmq) == 64, "iq_mmq_h11.comp's push block");

void group_step(int mode, const void* ids, int64_t n, int k, int ne, void* scratch, void* slot, void* src, void* stream,
                uint32_t groups) {
    const PcGrp pc{mode, int32_t(n), k, ne};
    const void* binds[4] = {ids, scratch, slot, src};
    Grid g;
    g.x = groups;
    launched("fused_group", dispatch((Stream) stream, group_pipe(), &pc, sizeof pc, binds, 4, g, Grid{256, 1, 1}));
}

uint32_t spread(int64_t n) { return uint32_t(std::clamp<int64_t>((n + 255) / 256, 1, 1024)); }

// The launches' blob tables: 256 tables of kMaxBatch addresses in one device buffer, used in turn.  Each is written by
// a stream-ordered copy before its launch (the runtime stages the host bytes at once), so a table is not rewritten
// before the launch that reads it has run on that stream.
uint64_t* blob_table(int i) {
    static PerCardOnce<void*> per_card;
    void* const buf = per_card.get([] {
        void* buf = nullptr;
        if (gpu::malloc_device_raw(&buf, 256 * kMaxBatch * sizeof(uint64_t)) != kSuccess)
            fail("experts_native", "no device memory for the blob tables");
        return buf;
    });
    return static_cast<uint64_t*>(buf) + (size_t) (i & 255) * kMaxBatch;
}

}  // namespace

// STRATA_PF_DM16 (prefill.cpp asks per call): the down rows as FP16, clamped to +-65504 and rounded to nearest, for
// moe_combine16 (half the bytes written and read; HIP's gfx11 default).  dm_f16_used(): the form the last call wrote.
// Per host thread, as HIP's.
static thread_local bool g_dm16_want = false, g_dm16_used = false;
void want_dm_f16(bool on) { on = on && strata::prefill::vk_dm16_allowed(); g_dm16_want = g_dm16_used = on; }   // STRATA_PF_DM16=1 only where measured (vk_dm16_allowed)
bool dm_f16_used() { return g_dm16_used; }

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 32) * 36u; }

size_t group_bytes(int64_t n, int n_expert) {
    return sizeof(int32_t) * ((size_t) 4 * (size_t) n_expert + 8u + (size_t) (n / 128) + 1u);
}

bool native_supported(int gu_type, int d_type) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_FUSED"); return !(e && e[0] == '0'); }();
    if (!on) return false;
    if (const char* e = std::getenv("STRATA_VK_MMQ_H11"); e && e[0] == '0') return false;
    auto gu_ok = [](int t) {
        return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 23 || t == 29 || t == 10 || t == 11 ||
               t == 12 || t == 13 || t == 14 || t == 8;
    };
    auto d_ok = [](int t) {
        return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 ||
               t == 10 || t == 11 || t == 12 || t == 13 || t == 14 || t == 7 || t == 8;
    };
    if (!gu_ok(gu_type) || !d_ok(d_type)) return false;
    return h11_pipe() != nullptr;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    g_embd.store(cols, std::memory_order_relaxed);
    strata::kernels::quantize_q8_1_rows(x, rows, cols, xa, stream);
}

void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src,
           void* stream) {
    if (n <= 0) return;
    if (n_expert <= 0 || n_expert > 1024) fail("group", "more than 1024 experts");
    group_step(0, ids, n, k, n_expert, scratch, slot, src, stream, 1);
    group_step(1, ids, n, k, n_expert, scratch, slot, src, stream, spread(n));
    group_step(2, ids, n, k, n_expert, scratch, slot, src, stream, 1);
    group_step(3, ids, n, k, n_expert, scratch, slot, src, stream, spread(n));
}

void group_bounds(const int32_t* bounds, int n_expert, void* scratch, void* stream) {
    if (n_expert <= 0 || n_expert > 1024) fail("group_bounds", "more than 1024 experts");
    group_step(4, bounds, 0, 1, n_expert, scratch, scratch, scratch, stream, 1);
    group_step(2, bounds, 0, 1, n_expert, scratch, scratch, scratch, stream, 1);
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream, bool want_dm16, bool* dm16_out) {
    if (dm16_out) *dm16_out = false;
    const int nb = b.e1 - b.e0;
    if (nb <= 0 || n <= 0) return;
    if (nb > kMaxBatch) fail("experts_native", "more experts than a launch takes");
    const Pipeline h = h11_pipe();
    if (!h) fail("experts_native", "the FLOAT16 kernel is not available");
    const int64_t n_embd = g_embd.load(std::memory_order_relaxed);
    const int64_t n_ff = g.gu_row > 0 ? (int64_t) (g.up_off / g.gu_row) : 0;
    if (n_embd <= 0 || n_embd % 128 != 0 || (n_embd / 32) % 2 != 0 || n_ff <= 0 || n_ff % 64 != 0 ||
        (n_ff / 32) % 2 != 0 || (int64_t) g.up_off != n_ff * (int64_t) g.gu_row)
        fail("experts_native", "the layer's geometry is not one the FLOAT16 kernel takes");

    const bool f16 = (want_dm16 && strata::prefill::vk_dm16_allowed()) || g_dm16_want;   // the call's own word since 0.2.45
    g_dm16_used = f16;
    if (dm16_out) *dm16_out = f16;
    uint64_t tab[kMaxBatch] = {};
    for (int i = 0; i < nb; ++i)
        if (b.blob[i] != nullptr) tab[i] = addr_of(b.blob[i], "experts_native: an expert blob");
    static std::atomic<int> next{0};
    uint64_t* t = blob_table(next.fetch_add(1, std::memory_order_relaxed));
    if (gpu::memcpy_async(t, tab, sizeof(uint64_t) * (size_t) nb, gpu::kHostToDevice, (Stream) stream) != kSuccess)
        fail("experts_native", "the blob table's upload failed");

    const uint64_t range = uint64_t(uint32_t(b.e0)) | (uint64_t(uint32_t(b.e1)) << 32);
    Grid grid;
    grid.y = uint32_t(std::min<int64_t>((n + 127) / 128 + nb, (n + 127) / 128 + n_expert));   // the launch's tiles at most
    const void* binds[4] = {t, scratch, src, scratch};
    {   // gate/up: 64 gate rows and their up rows a workgroup, H as q8_1 rows into ha
        const PcMmq pc{g.gu_type, int32_t(n_embd / 32), int32_t(2 * n_ff), int32_t(n_ff), uint32_t(g.gu_row),
                       uint32_t(g.up_off), 2, int32_t(n_embd / 32 * 36), int32_t(n_embd), n_expert,
                       addr_of(xa, "experts_native: xa"), addr_of(ha, "experts_native: ha"), range};
        grid.x = uint32_t(n_ff / 64);
        launched("experts_native/gu", dispatch((Stream) stream, h11_fmt_pipe(g.gu_type), &pc, sizeof pc, binds, 4, grid, Grid{256, 1, 1}));
    }
    {   // down: H's rows in, Dm's rows out
        const PcMmq pc{g.d_type, int32_t(n_ff / 32), int32_t(n_embd), int32_t(n_ff), uint32_t(g.d_row),
                       uint32_t(g.down_off), f16 ? 7 : 3, int32_t(n_ff / 32 * 36), int32_t(n_embd), n_expert,
                       addr_of(ha, "experts_native: ha"), addr_of(dm, "experts_native: dm"), range};
        grid.x = uint32_t(n_embd / 128);
        launched("experts_native/down", dispatch((Stream) stream, h11_fmt_pipe(g.d_type), &pc, sizeof pc, binds, 4, grid, Grid{256, 1, 1}));
    }
}

}  // namespace strata::prefill::fused
