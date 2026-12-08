// engine/vulkan/tests/vk_smoke.cpp - the first device smoke test: real dispatches, real numbers, real device.
//
// Runs the smoke shader set on the selected Radeon and checks every numeric against a CPU reference that
// mirrors each kernel's arithmetic word for word (the contracts at the top of each .comp file).  On a
// machine with no AMD/RADV device (the dev box, CI without hardware) the runtime refuses cleanly and this
// test SKIPS with exit code 77 (ctest SKIP_RESULT) - a skip, never a fake pass.
//
// What a pass means: the queue is alive (every numeric came back FROM the device), the subgroup pin holds
// (the reduce numbers are right), the dot4 variant selection produces the same answer as the generic path
// (dot4 parity), and the copies that moved the bytes in and out are the same copies the engine will use.
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <execinfo.h>   // backtrace(): a test machine without gdb still gets the crash stack on stderr
#include <unistd.h>     // ::_exit

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

// Crash reporter: a segfault on a machine with no debugger names its frames on stderr (with a -g build,
// glibc resolves them to file:line).  Kept permanently: the test machine for this backend ships without
// gdb, and a bare "exit 139" in CI evidence is unreadable.  Skipped under ASan, whose own handler must
// stay installed (SIGSEGV is its report path).
static void crash_handler(int sig) {
    void* frames[64];
    const int n = ::backtrace(frames, 64);
    std::fprintf(stderr, "\nvk_smoke: signal %d, backtrace:\n", sig);
    ::backtrace_symbols_fd(frames, n, 2);
    ::_exit(139);
}

using namespace strata::gpu;
using namespace strata::gpu::vulkan;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(cond)) {                                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                 \
            ++g_fail;                                                                   \
        }                                                                               \
    } while (0)
#define CHECK_OK(expr)                                                                  \
    do {                                                                                \
        ++g_checks;                                                                     \
        const Error e_ = (expr);                                                        \
        if (e_ != kSuccess) {                                                           \
            std::printf("FAIL %s:%d  %s -> Error %d\n", __FILE__, __LINE__, #expr, int(e_)); \
            ++g_fail;                                                                   \
        }                                                                               \
    } while (0)

// Deterministic little xorshift: every random value in this test is reproducible on any card.
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    }
    float uniform(float lo, float hi) {   // not IEEE-strict, needs none: a fixed test pattern is all it is
        return lo + (float)(double)(next() >> 11) / 9007199254740992.0 * (hi - lo);
    }
};

// f16 <-> f32, host side.  The scales used below are all exact binary fractions, so packing is lossless and
// the CPU reference multiplies the SAME value the kernel's bit-surgery unpack_f16 returns.
static uint32_t f16_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = int32_t((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = b & 0x7FFFFFu;
    if (exp <= 0) return sign;                       // the test never feeds a denormal scale
    if (exp >= 31) return sign | 0x7C00u;
    return sign | (uint32_t(exp) << 10) | (man >> 13);   // exact for the values chosen here
}

static int shader_index(const char* base, bool dot4) {
    for (int i = 0; i < shader_count(); ++i)
        if (std::strcmp(shader_info(i).base, base) == 0 && shader_info(i).dot4_variant == dot4) return i;
    return -1;
}

// The GEMV kernel's activation quantisation, mirrored in plain float ops (see gemv_q8_0.comp:99 - floor
// form, NOT std::round; the two differ for exact negative halves and the kernel is the authority).
static int quant_x(float xv, float xs) {
    float t = std::floor(xv / xs + 0.5f);
    t = t < -127.0f ? -127.0f : (t > 127.0f ? 127.0f : t);
    return int(t);
}

// One GEMV run (either family, either twin) on operands the CALLER also fed to the CPU reference, so a
// repack or upload bug cannot hide behind freshly drawn data.  `use_dot4` picks the twin by module
// (pipeline_module), which is exactly the dot4 parity mechanism: the same data, both twins, one device.
static void run_gemv(const char* family, bool use_dot4, int rows, int ncols, const std::vector<float>& x,
                     const std::vector<uint32_t>& wq, const std::vector<float>& ws_f,
                     const std::vector<uint32_t>& wsc_q8_0, std::vector<float>* out_dev) {
    const bool q8_1 = std::strcmp(family, "gemv_q8_1") == 0;
    const void* scales = q8_1 ? (const void*) ws_f.data() : (const void*) wsc_q8_0.data();
    const size_t scale_bytes = q8_1 ? ws_f.size() * 4 : wsc_q8_0.size() * 4;

    void *dx = nullptr, *dw = nullptr, *ds = nullptr, *dout = nullptr;
    CHECK_OK(malloc_device_raw(&dx, x.size() * 4));
    CHECK_OK(malloc_device_raw(&dw, wq.size() * 4));
    CHECK_OK(malloc_device_raw(&ds, ws_f.size() * 4));   // the larger of the two layouts
    CHECK_OK(malloc_device_raw(&dout, size_t(rows) * 4));
    CHECK_OK(memcpy_sync(dx, x.data(), x.size() * 4, kHostToDevice));
    CHECK_OK(memcpy_sync(dw, wq.data(), wq.size() * 4, kHostToDevice));
    CHECK_OK(memcpy_sync(ds, scales, scale_bytes, kHostToDevice));

    std::string err;
    const int want = shader_index(family, use_dot4);
    std::fprintf(stderr, "[vk-smoke] step: 3 gemv %s dot4=%d\n", family, int(use_dot4));
    Pipeline p = pipeline_module(want, err);
    if (!p) {
        std::printf("vk_smoke: %s (dot4=%d) unavailable: %s\n", family, int(use_dot4), err.c_str());
        ++g_fail;
        free_device(dx); free_device(dw); free_device(ds); free_device(dout);
        return;
    }
    struct Pc { int ncols, nrows, hw_dot4, pad; } pc{ncols, rows, use_dot4 ? 1 : 0, 0};
    const void* binds[4] = {dx, dw, ds, dout};
    CHECK_OK(dispatch(nullptr, p, &pc, sizeof pc, binds, 4, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
    CHECK_OK(stream_synchronize(nullptr));

    // VK_SMOKE_DEBUG=1: read the scale buffer back and compare with the host bytes, so a numeric FAIL
    // separates "upload wrong" from "kernel decodes wrong" without a debugger on the test machine.
    if (std::getenv("VK_SMOKE_DEBUG")) {
        std::vector<uint32_t> ds_back(64, 0xDEADu);
        CHECK_OK(memcpy_sync(ds_back.data(), ds, 256, kDeviceToHost));
        const uint32_t* host = q8_1 ? reinterpret_cast<const uint32_t*>(ws_f.data())
                                    : reinterpret_cast<const uint32_t*>(wsc_q8_0.data());
        std::printf("  dbg %s dot4=%d scales host/dev:", family, int(use_dot4));
        bool same = true;
        for (int i = 0; i < 8; ++i) { same = same && ds_back[i] == host[i]; }
        std::printf(" %s  h0..3=%08x %08x %08x %08x  d0..3=%08x %08x %08x %08x\n", same ? "match" : "DIFFER",
                    host[0], host[1], host[2], host[3], ds_back[0], ds_back[1], ds_back[2], ds_back[3]);
    }

    out_dev->assign(size_t(rows), 0.0f);
    CHECK_OK(memcpy_sync(out_dev->data(), dout, size_t(rows) * 4, kDeviceToHost));
    free_device(dx); free_device(dw); free_device(ds); free_device(dout);
}

static bool close_rel(const std::vector<float>& got, const std::vector<float>& ref, double tol, const char* what) {
    bool ok = true;
    for (size_t i = 0; i < got.size() && ok; ++i) {
        const double a = got[i], b = ref[i];
        const double scale = std::max(1.0, std::fabs(b));
        if (std::fabs(a - b) > tol * scale) {
            std::printf("FAIL %s row %zu: device %.9g, CPU %.9g\n", what, i, a, b);
            ok = false;
        }
    }
    ++g_checks;
    if (!ok) ++g_fail;
    return ok;
}

int main() {
#ifndef __SANITIZE_ADDRESS__
    std::signal(SIGSEGV, crash_handler);
    std::signal(SIGABRT, crash_handler);
#endif
    // Progress markers on stderr: when a run crashes on a machine without a debugger, the last line printed
    // names the step that died (stdout is block-buffered into a pipe, stderr is not).
    auto step = [](const char* what) { std::fprintf(stderr, "[vk-smoke] step: %s\n", what); };
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_smoke: SKIP (no AMD/RADV Vulkan device: %s)\n", "");
        return 77;   // ctest SKIP_RESULT - a machine without the hardware proves nothing here
    }
    std::printf("vk_smoke: device \"%s\" on %s, dot4=%d\n", device_vendor_name(), device_render_node(),
                int(device_has_hw_dot4()));
    CHECK(std::strlen(device_render_node()) > 0);   // selection is by DRM render node, never ordinal
    CHECK(std::strlen(device_vendor_name()) > 0);

    // ---- 1. poison_fill round-trip: shader-dispatch fill, read back (arena init path) --------------------
    step("1 poison round-trip");
    {
        void* p = nullptr;
        CHECK_OK(malloc_device_raw(&p, 8192));
        CHECK_OK(poison_fill(p, 8192));
        std::vector<uint32_t> back(2048, 0);
        CHECK_OK(memcpy_sync(back.data(), p, 8192, kDeviceToHost));
        bool all = true;
        for (const uint32_t w : back) all = all && w == 0x7fc00000u;
        CHECK(all);
        CHECK_OK(free_device(p));
    }

    // ---- 2. memset / H2D / D2H / D2D round-trips -----------------------------------------------------------
    step("2 memset + copy round-trips");
    {
        void* a = nullptr; void* b = nullptr;
        CHECK_OK(malloc_device_raw(&a, 4096));
        CHECK_OK(malloc_device_raw(&b, 4096));
        CHECK_OK(memset_device(a, 0xAB, 4096));
        std::vector<uint8_t> back(4096, 0);
        CHECK_OK(memcpy_sync(back.data(), a, 4096, kDeviceToHost));
        bool all = true;
        for (uint8_t v : back) all = all && v == 0xAB;
        CHECK(all);
        std::vector<float> up(1000);
        Rng rng;
        for (float& v : up) v = rng.uniform(-1e3f, 1e3f);
        CHECK_OK(memcpy_sync(a, up.data(), up.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(b, a, up.size() * 4, kDeviceToDevice));
        std::vector<float> down(1000, 0.0f);
        CHECK_OK(memcpy_sync(down.data(), b, up.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(down.data(), up.data(), up.size() * 4) == 0);   // bytes, not tolerances
        CHECK_OK(free_device(a));
        CHECK_OK(free_device(b));
    }

    // ---- 3. GEMV numerics + dot4 parity (both twins vs the same CPU reference) ----------------------------
    for (const char* family : {"gemv_q8_0", "gemv_q8_1"}) {
        const int rows = 8, ncols = 512;   // 16 blocks; grid=rows, 32-wide pinned workgroups
        const int nblocks = ncols / 32;
        Rng rng;
        rng.s ^= uint64_t(rows) * 0x1000193ull + uint64_t(ncols) * 7ull;
        std::vector<float> x(static_cast<size_t>(ncols));
        for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
        std::vector<int8_t> wqb(size_t(rows) * ncols);
        for (int8_t& v : wqb) v = int8_t(rng.next() % 255) - 127;
        std::vector<uint32_t> wq(size_t(rows) * (ncols / 4), 0u);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < ncols; ++c)
                wq[size_t(r) * (ncols / 4) + c / 4] |=
                    uint32_t(uint8_t(wqb[size_t(r) * ncols + c])) << (8u * (c % 4));
        std::vector<float> ws_f(size_t(rows) * nblocks);
        for (float& v : ws_f) v = float(1 + rng.next() % 16) / 16.0f;
        std::vector<uint32_t> wsc_q8_0(size_t(rows) * (nblocks / 2), 0u);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < nblocks; ++b) {
                const uint32_t h = f16_bits(ws_f[size_t(r) * nblocks + b]);
                wsc_q8_0[size_t(r) * (nblocks / 2) + b / 2] |= h << (b % 2 == 0 ? 0u : 16u);
            }

        // The CPU reference in double from the SAME packed operands the kernels get.  The activation
        // quantisation is mirrored in plain float - same ops as the kernel (floor form, float divide) -
        // so a quant-boundary value rounds identically on both sides and the only remaining difference
        // is the float accumulation order, which the 1e-3 tolerance covers.
        std::vector<float> xs_blk(static_cast<size_t>(nblocks));
        std::vector<std::vector<int>> xqb(static_cast<size_t>(nblocks));   // quantised activations, per block
        for (int b = 0; b < nblocks; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[size_t(b) * 32 + i]));
            const float xs = amax > 0.0f ? amax / 127.0f : 1.0f;
            xs_blk[b] = xs;
            xqb[b].resize(32);
            for (int i = 0; i < 32; ++i) xqb[b][i] = quant_x(x[size_t(b) * 32 + i], xs);
        }
        std::vector<float> ref(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            double total = 0.0;
            for (int b = 0; b < nblocks; ++b) {
                const float xs_f = xs_blk[b];
                double s;
                if (family[7] == '0') {   // q8_0: f16 pair, decode like the kernel
                    const uint32_t hw = wsc_q8_0[size_t(r) * (nblocks / 2) + b / 2];
                    const uint16_t hb = (b % 2 == 0) ? uint16_t(hw & 0xFFFFu) : uint16_t(hw >> 16);
                    const uint32_t bits = ((hb & 0x8000u) << 16) | (((hb >> 10) & 0x1Fu) + 112u << 23) |
                                          ((hb & 0x3FFu) << 13);
                    float wf;
                    std::memcpy(&wf, &bits, 4);
                    s = double(xs_f) * double(wf);
                } else {                  // q8_1: f32 scale straight through
                    s = double(xs_f) * double(ws_f[size_t(r) * nblocks + b]);
                }
                for (int i = 0; i < 32; ++i) {
                    const uint32_t word = wq[size_t(r) * (ncols / 4) + b * 8 + i / 4];
                    const int wv = (int32_t(word << (24u - 8u * (i % 4)))) >> 24;
                    total += double(xqb[b][i]) * double(wv) * s;
                }
            }
            ref[size_t(r)] = float(total);
        }

        // generic twin (the family default on a no-dot4 device; forced on a dot4 one) vs reference
        std::vector<float> got_gen, got_dot4;
        run_gemv(family, false, rows, ncols, x, wq, ws_f, wsc_q8_0, &got_gen);
        CHECK(got_gen.size() == ref.size());
        close_rel(got_gen, ref, 1e-3, "gemv generic");

        // the dot4 twin vs the SAME reference AND vs the generic output (parity)
        run_gemv(family, true, rows, ncols, x, wq, ws_f, wsc_q8_0, &got_dot4);
        if (got_dot4.size() == ref.size()) {
            close_rel(got_dot4, ref, 1e-3, "gemv dot4 vs CPU");
            close_rel(got_dot4, got_gen, 1e-3, "gemv dot4 vs generic");
        }
    }

    // ---- 4. sampler (LDS): only when its pipeline survived init on this device -----------------------------
    step("4 sampler_shared");
    {
        const PipelineInfo* pi = pipeline_by_name("sampler_shared");
        if (pi && pi->created) {
            const int rows = 4, cols = 4096;   // contract: cols <= 16256
            Rng rng;
            rng.s ^= 0x5DEECE66Dull;
            std::vector<float> src(size_t(rows) * cols);
            for (float& v : src) v = rng.uniform(-10.0f, 10.0f);
            // plant a known max in row 0 so argmax is pinned independent of the RNG
            src[size_t(1) * cols + 777] = 1234.5f;
            std::vector<float> argmax(size_t(rows), -1.0f), denom(size_t(rows), 0.0f);
            void *ds = nullptr, *da = nullptr, *dd = nullptr;
            CHECK_OK(malloc_device_raw(&ds, src.size() * 4));
            CHECK_OK(malloc_device_raw(&da, size_t(rows) * 4));
            CHECK_OK(malloc_device_raw(&dd, size_t(rows) * 4));
            CHECK_OK(memcpy_sync(ds, src.data(), src.size() * 4, kHostToDevice));
            std::string err;
            Pipeline p = pipeline_for("sampler_shared", err);
            CHECK(p != nullptr);
            if (p) {
                const int pc[2] = {rows, cols};
                const void* binds[3] = {ds, da, dd};
                CHECK_OK(dispatch(nullptr, p, pc, sizeof pc, binds, 3, Grid{uint32_t(rows), 1, 1}, Grid{64, 1, 1}));
                CHECK_OK(stream_synchronize(nullptr));
                CHECK_OK(memcpy_sync(argmax.data(), da, size_t(rows) * 4, kDeviceToHost));
                CHECK_OK(memcpy_sync(denom.data(), dd, size_t(rows) * 4, kDeviceToHost));
                CHECK(argmax[1] == 777.0f);   // planted argmax
                for (int r = 0; r < rows; ++r) {
                    float mx = src[size_t(r) * cols];
                    for (int c = 1; c < cols; ++c) mx = std::max(mx, src[size_t(r) * cols + c]);
                    int idx = 0;
                    for (int c = 0; c < cols; ++c)
                        if (src[size_t(r) * cols + c] == mx) { idx = c; break; }   // first wins (kernel rule)
                    double dsu = 0.0;
                    for (int c = 0; c < cols; ++c) dsu += std::exp(double(src[size_t(r) * cols + c]) - double(mx));
                    CHECK(argmax[r] == float(idx));
                    CHECK(std::fabs(double(denom[r]) - dsu) < 1e-3 * dsu + 1e-3);
                }
            }
            free_device(ds); free_device(da); free_device(dd);
        } else {
            std::printf("vk_smoke: sampler_shared pipeline not created (vk_result %d) - LDS refusal recorded, "
                        "numeric skipped\n", pi ? pi->vk_result : -1);
        }
    }

    // ---- 5. moe_sum: out[tok][h] = sum_e w[tok][e] * expert[e][tok][h] ------------------------------------
    step("5 moe_sum");
    {
        const int tokens = 2, hidden = 128, topk = 4;
        Rng rng;
        rng.s ^= 0xC0FFEEull;
        std::vector<float> ex(size_t(topk) * tokens * hidden), wt(size_t(tokens) * topk);
        for (float& v : ex) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : wt) v = rng.uniform(0.0f, 1.0f);
        std::vector<float> got(size_t(tokens) * hidden, 0.0f);
        void *de = nullptr, *dw = nullptr, *do_ = nullptr;
        CHECK_OK(malloc_device_raw(&de, ex.size() * 4));
        CHECK_OK(malloc_device_raw(&dw, wt.size() * 4));
        CHECK_OK(malloc_device_raw(&do_, got.size() * 4));
        CHECK_OK(memcpy_sync(de, ex.data(), ex.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(dw, wt.data(), wt.size() * 4, kHostToDevice));
        std::string err;
        Pipeline p = pipeline_for("moe_sum", err);
        CHECK(p != nullptr);
        if (p) {
            const int pc[3] = {tokens, hidden, topk};
            const void* binds[3] = {de, dw, do_};
            CHECK_OK(dispatch(nullptr, p, pc, sizeof pc, binds, 3, Grid{uint32_t(tokens), uint32_t(hidden / 64), 1},
                              Grid{64, 1, 1}));
            CHECK_OK(stream_synchronize(nullptr));
            CHECK_OK(memcpy_sync(got.data(), do_, got.size() * 4, kDeviceToHost));
            std::vector<float> ref(size_t(tokens) * hidden);
            for (int t = 0; t < tokens; ++t)
                for (int h = 0; h < hidden; ++h) {
                    double acc = 0.0;
                    for (int e = 0; e < topk; ++e)
                        acc += double(wt[size_t(t) * topk + e]) *
                               double(ex[size_t(e) * tokens * hidden + size_t(t) * hidden + h]);
                    ref[size_t(t) * hidden + h] = float(acc);
                }
            close_rel(got, ref, 1e-4, "moe_sum");
        }
        free_device(de); free_device(dw); free_device(do_);
    }

    // ---- 6. subgroup_reduce: rows=16 cols=100 (cols not a multiple of 32: the striding path) ---------------
    step("6 subgroup_reduce");
    {
        const int rows = 16, cols = 100;
        Rng rng;
        rng.s ^= 0xBADC0DEull;
        std::vector<float> src(size_t(rows) * cols);
        for (float& v : src) v = rng.uniform(-100.0f, 100.0f);
        std::vector<float> got(size_t(rows), 0.0f);
        void *ds = nullptr, *dd = nullptr;
        CHECK_OK(malloc_device_raw(&ds, src.size() * 4));
        CHECK_OK(malloc_device_raw(&dd, size_t(rows) * 4));
        CHECK_OK(memcpy_sync(ds, src.data(), src.size() * 4, kHostToDevice));
        std::string err;
        Pipeline p = pipeline_for("subgroup_reduce", err);
        CHECK(p != nullptr);
        if (p) {
            const int pc[2] = {rows, cols};
            const void* binds[2] = {ds, dd};
            CHECK_OK(dispatch(nullptr, p, pc, sizeof pc, binds, 2, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
            CHECK_OK(stream_synchronize(nullptr));
            CHECK_OK(memcpy_sync(got.data(), dd, size_t(rows) * 4, kDeviceToHost));
            std::vector<float> ref(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) acc += double(src[size_t(r) * cols + c]);
                ref[size_t(r)] = float(acc);
            }
            close_rel(got, ref, 1e-4, "subgroup_reduce");
        }
        free_device(ds); free_device(dd);
    }

    // ---- 7. the evidence: the queue really ran our work -----------------------------------------------------
    step("7 stats");
    const Stats st = stats();
    std::printf("vk_smoke: stats dispatches=%llu submits=%llu copies=%llu syncs=%llu replays=%llu\n",
                (unsigned long long) st.dispatches, (unsigned long long) st.submits,
                (unsigned long long) st.copies, (unsigned long long) st.host_syncs,
                (unsigned long long) st.graph_replays);
    CHECK(st.dispatches >= 8);   // poison 1 + gemv 4 + sampler 1 + moe_sum 1 + subgroup_reduce 1: every dispatch above went through dispatch()
    CHECK(st.submits >= 1 && st.copies >= 25 && st.host_syncs >= 1);

    if (g_fail) {
        std::printf("vk_smoke: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("vk_smoke: %d checks passed on %s\n", g_checks, device_render_node());
    return 0;
}
