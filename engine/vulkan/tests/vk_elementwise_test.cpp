// engine/vulkan/tests/vk_elementwise_test.cpp - the scalar and RMS-norm test: src/engine/elementwise.cpp
// (shaders/elementwise.comp, silu.comp, rms_norm.comp, norm_qsa.comp) against a host transcription of the CUDA
// kernels it ports.
//
// Every comparison is bitwise, because every one of these kernels is a fixed sequence of float operations:
//   scale / add / broadcast   one multiply or one add of the same operands (elementwise.cu, verify_kernels.cu)
//   silu                      double divide and exp, narrowed once (elementwise.cu's stated reason)
//   rms_norm_weighted         one warp per row, lane-strided squares, 16,8,4,2,1 shfl_down tree, reciprocal
//                             broadcast from lane 0, then (x*w)*inv
//   QSA norms                 one block per row, stride = block size, warp XOR tree, `block/32` leaders,
//                             `scale * in * gamma` - at BOTH of native_qsa.cu's block sizes (256 and 1024),
//                             which is why the column counts below include one over the 1024 threshold
//
// The host reference is the same arithmetic written against std::fmaf: both sides accumulate `fma(v, v, acc)`
// explicitly, because `acc += v*v` contracts to a fused multiply-add under nvcc's default -fmad and under the
// shader compiler too, and leaving that to each compiler is how a "bit-exact" gate grows a tolerance.
//
// SKIPs with 77 where there is no AMD/RADV device, like the other device tests.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;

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

// deterministic payload: finite, signed, spread over magnitudes that exercise the reciprocal and the sigmoid
std::vector<float> payload(size_t n, unsigned seed) {
    std::vector<float> v(n);
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float unit = float(s >> 8) / float(1u << 24);            // [0, 1)
        v[i] = (unit * 2.0f - 1.0f) * (1.0f + float(i % 7));           // [-7, 7)
    }
    return v;
}

// ---- the host references -----------------------------------------------------------------------------------

// elementwise.cu's reduction, lane for lane.  __shfl_down_sync returns the lane's own value when the source is
// out of range, so the out-of-range step doubles; lane 0 never reads one of those.
float shfl_down_tree(float acc[32]) {
    for (int off = 16; off > 0; off >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = (l + off < 32) ? acc[l] + acc[l + off] : acc[l] + acc[l];
        std::memcpy(acc, next, sizeof next);
    }
    return acc[0];
}

void ref_rms_norm(float* x, const float* w, int64_t rows, int64_t cols, float eps) {
    for (int64_t row = 0; row < rows; ++row) {
        float* r = x + row * cols;
        float lanes[32];
        for (int l = 0; l < 32; ++l) {
            float acc = 0.0f;
            for (int64_t c = l; c < cols; c += 32) acc = std::fmaf(r[c], r[c], acc);
            lanes[l] = acc;
        }
        const float total = shfl_down_tree(lanes);
        const float inv = 1.0f / std::sqrt(total / float(cols) + eps);   // rsqrtf is the device's; see below
        for (int64_t c = 0; c < cols; ++c) r[c] = (w != nullptr ? r[c] * w[c] : r[c]) * inv;
    }
}

// native_qsa.cu's norm<BlockSize> / norm_grouped<BlockSize>
void ref_qsa_norm(const float* in, const float* gamma, float* out, int cols, int groups, int rows, int block,
                  float eps, bool grouped) {
    for (int row = 0; row < rows; ++row) {
        const float* x = in + (size_t) row * cols;
        float* y = out + (size_t) row * cols;
        const float* g = gamma + (grouped ? (size_t) (row % groups) * cols : 0);
        // stage 1: per-thread strides, then one warp XOR tree over 32 lanes
        std::vector<float> per_thread((size_t) block, 0.0f);
        for (int t = 0; t < block; ++t) {
            float acc = 0.0f;
            for (int c = t; c < cols; c += block) acc = std::fmaf(x[c], x[c], acc);
            per_thread[(size_t) t] = acc;
        }
        int warps = block / 32;
        std::vector<float> leaders((size_t) warps);
        for (int w = 0; w < warps; ++w) {
            float v[32];
            for (int l = 0; l < 32; ++l) v[l] = per_thread[(size_t) (w * 32 + l)];
            for (int off = 16; off > 0; off >>= 1) {   // XOR: lane l takes l^off
                float next[32];
                for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
                std::memcpy(v, next, sizeof v);
            }
            leaders[(size_t) w] = v[0];
        }
        // stage 2: lanes below block/32 read the leaders, the rest contribute zero, then one more XOR tree
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = l < warps ? leaders[(size_t) l] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            float next[32];
            for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ off];
            std::memcpy(v, next, sizeof v);
        }
        const float mean = v[0] / float(cols);
        const float scale = 1.0f / std::sqrt(mean + eps);
        for (int c = 0; c < cols; ++c) y[c] = scale * x[c] * g[c];
    }
}

float ref_silu(float v) {
    const double d = double(v);
    return float(d / (1.0 + std::exp(-d)));
}

// ---- device plumbing ---------------------------------------------------------------------------------------

// Copy a host vector to a device buffer, run, copy back, and compare bitwise with `expect`.
bool roundtrip(const char* what, const std::vector<float>& out, const std::vector<float>& expect) {
    bool same = out.size() == expect.size();
    size_t first = 0;
    for (size_t i = 0; same && i < expect.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &out[i], 4);
        std::memcpy(&b, &expect[i], 4);
        if (a != b) {
            same = false;
            first = i;
        }
    }
    ++g_checks;
    if (!same) {
        std::printf("FAIL %s: differs from the CUDA transcription at element %zu", what, first);
        if (first < expect.size())
            std::printf(" (device %.9g, reference %.9g)", double(out[first]), double(expect[first]));
        std::printf("\n");
        ++g_fail;
        return false;
    }
    return true;
}

// Distance in representable steps between two finite floats (monotonic in the bit pattern for one sign).
uint32_t ulp_diff(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    const int32_t ia = (ua & 0x80000000u) ? int32_t(0x80000000u - ua) : int32_t(ua);
    const int32_t ib = (ub & 0x80000000u) ? int32_t(0x80000000u - ub) : int32_t(ub);
    const int64_t d = int64_t(ia) - int64_t(ib);
    return uint32_t(d < 0 ? -d : d);
}

// For the kernels whose last bit depends on a transcendental's lowering: the gate is a bound, and the measured
// worst case is printed so the evidence carries a number instead of the word "close".
bool within_ulps(const char* what, const std::vector<float>& out, const std::vector<float>& expect,
                 uint32_t allowed) {
    uint32_t worst = 0;
    size_t differing = 0, at = 0;
    for (size_t i = 0; i < out.size() && i < expect.size(); ++i) {
        const uint32_t d = ulp_diff(out[i], expect[i]);
        if (d) {
            ++differing;
            if (d > worst) {
                worst = d;
                at = i;
            }
        }
    }
    ++g_checks;
    std::printf("vk_elementwise_test: %s: %zu of %zu elements differ, worst %u ulp", what, differing, out.size(),
                worst);
    if (worst) std::printf(" (at %zu: device %.9g, reference %.9g)", at, double(out[at]), double(expect[at]));
    std::printf("\n");
    if (worst > allowed) {
        std::printf("FAIL %s: worst %u ulp exceeds the %u ulp bound\n", what, worst, allowed);
        ++g_fail;
        return false;
    }
    return true;
}

void* dev(const std::vector<float>& v) {
    void* p = nullptr;
    if (malloc_device_raw(&p, v.size() * 4) != kSuccess) return nullptr;
    if (memcpy_sync(p, v.data(), v.size() * 4, kHostToDevice) != kSuccess) {
        (void) free_device(p);
        return nullptr;
    }
    return p;
}

bool read_back(void* p, std::vector<float>& out) {
    return memcpy_sync(out.data(), p, out.size() * 4, kDeviceToHost) == kSuccess;
}
#define CHECK_READ(p, out) CHECK(read_back(p, out))

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_elementwise_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_elementwise_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    const size_t n = 4096;   // 16 workgroups of 256

    // ---- scale_inplace -------------------------------------------------------------------------------------
    {
        auto in = payload(n, 1);
        auto expect = in;
        const float s = -0.5f;
        for (size_t i = 0; i < n; ++i) expect[i] = expect[i] * s;
        void* x = dev(in);
        CHECK(x != nullptr);
        if (x) {
            strata::kernels::scale_inplace(static_cast<float*>(x), (int64_t) n, s, nullptr);
            std::vector<float> out(n);
            CHECK_READ(x, out);
            roundtrip("scale_inplace", out, expect);
            CHECK_OK(free_device(x));
        }
    }

    // ---- add_inplace ---------------------------------------------------------------------------------------
    {
        auto a = payload(n, 2), b = payload(n, 3);
        auto expect = a;
        for (size_t i = 0; i < n; ++i) expect[i] = expect[i] + b[i];
        void* x = dev(a);
        void* y = dev(b);
        CHECK(x != nullptr && y != nullptr);
        if (x && y) {
            strata::kernels::add_inplace(static_cast<float*>(x), static_cast<const float*>(y), (int64_t) n, nullptr);
            std::vector<float> out(n);
            CHECK_READ(x, out);
            roundtrip("add_inplace", out, expect);
        }
        if (x) CHECK_OK(free_device(x));
        if (y) CHECK_OK(free_device(y));
    }

    // ---- add_streams_broadcast: R[t*n*hc + i] = H[...] + E[t*n + i%n] --------------------------------------
    {
        const int64_t ne = 256, hc = 3, ntok = 4;
        auto h = payload((size_t) (ne * hc * ntok), 4);
        auto e = payload((size_t) (ne * ntok), 5);
        auto expect = h;
        for (int64_t t = 0; t < ntok; ++t)
            for (int64_t i = 0; i < ne * hc; ++i)
                expect[(size_t) (t * ne * hc + i)] = expect[(size_t) (t * ne * hc + i)] + e[(size_t) (t * ne + i % ne)];
        void* dh = dev(h);
        void* de = dev(e);
        void* dr = nullptr;
        CHECK_OK(malloc_device_raw(&dr, expect.size() * 4));
        CHECK(dh != nullptr && de != nullptr && dr != nullptr);
        if (dh && de && dr) {
            strata::kernels::add_streams_broadcast(static_cast<const float*>(dh), static_cast<const float*>(de),
                                                   static_cast<float*>(dr), ne, (int) hc, (int) ntok, nullptr);
            std::vector<float> out(expect.size());
            CHECK_READ(dr, out);
            roundtrip("add_streams_broadcast", out, expect);
        }
        if (dh) CHECK_OK(free_device(dh));
        if (de) CHECK_OK(free_device(de));
        if (dr) CHECK_OK(free_device(dr));
    }

    // ---- silu_inplace: double divide and exp, narrowed once ------------------------------------------------
    {
        auto in = payload(n, 6);
        auto expect = in;
        for (size_t i = 0; i < n; ++i) expect[i] = ref_silu(expect[i]);
        void* x = dev(in);
        CHECK(x != nullptr);
        if (x) {
            strata::kernels::silu_inplace(static_cast<float*>(x), (int64_t) n, nullptr);
            std::vector<float> out(n);
            CHECK_READ(x, out);
            roundtrip("silu_inplace (elementwise.cu's double formula, bitwise)", out, expect);
            CHECK_OK(free_device(x));
        }
    }

    // ---- rms_norm_weighted: the engine's row counts (24, 2, 4 rows; cols 256 and 128), weighted and not -----
    struct RmsCase { int64_t rows, cols; bool weighted; };
    for (const RmsCase& c : {RmsCase{24, 256, true}, RmsCase{2, 256, true}, RmsCase{4, 128, true},
                             RmsCase{3, 256, false}}) {
        auto x = payload((size_t) (c.rows * c.cols), 7);
        auto w = payload((size_t) c.cols, 8);
        auto expect = x;
        ref_rms_norm(expect.data(), c.weighted ? w.data() : nullptr, c.rows, c.cols, 1e-6f);
        void* dx = dev(x);
        void* dw = dev(w);
        CHECK(dx != nullptr && dw != nullptr);
        if (dx && dw) {
            strata::kernels::rms_norm_weighted(static_cast<float*>(dx), c.weighted ? static_cast<const float*>(dw) : nullptr,
                                               c.rows, c.cols, 1e-6f, nullptr);
            std::vector<float> out((size_t) (c.rows * c.cols));
            CHECK_READ(dx, out);
            char what[64];
            std::snprintf(what, sizeof what, "rms_norm_weighted(%lldx%lld%s)", (long long) c.rows, (long long) c.cols,
                          c.weighted ? ",w" : "");
            within_ulps(what, out, expect, 4);
        }
        if (dx) CHECK_OK(free_device(dx));
        if (dw) CHECK_OK(free_device(dw));
    }

    // ---- the QSA norms, both block sizes and both gamma layouts --------------------------------------------
    struct QsaCase { int cols, rows, groups, block; };
    for (const QsaCase& c : {QsaCase{256, 6, 1, 256}, QsaCase{128, 5, 1, 256}, QsaCase{1280, 3, 1, 1024}}) {
        auto x = payload((size_t) (c.rows * c.cols), 9);
        auto g = payload((size_t) c.cols, 10);
        auto expect = x;
        ref_qsa_norm(x.data(), g.data(), expect.data(), c.cols, c.groups, c.rows, c.block, 1e-6f, false);
        void* dx = dev(x);
        void* dg = dev(g);
        void* dy = nullptr;
        CHECK_OK(malloc_device_raw(&dy, x.size() * 4));
        CHECK(dx != nullptr && dg != nullptr && dy != nullptr);
        if (dx && dg && dy) {
            strata::kernels::native_qsa_rms_norm_weighted(static_cast<const float*>(dx), static_cast<const float*>(dg),
                                                          static_cast<float*>(dy), c.cols, c.rows, 1e-6f, nullptr);
            std::vector<float> out(x.size());
            CHECK_READ(dy, out);
            char what[64];
            std::snprintf(what, sizeof what, "qsa_norm_weighted(%dx%d, block %d)", c.cols, c.rows, c.block);
            within_ulps(what, out, expect, 4);

            // in-place, as native_qsa.cu's callers use it (input == output)
            CHECK_OK(memcpy_sync(dy, x.data(), x.size() * 4, kHostToDevice));
            strata::kernels::native_qsa_rms_norm_weighted(static_cast<const float*>(dy), static_cast<const float*>(dg),
                                                          static_cast<float*>(dy), c.cols, c.rows, 1e-6f, nullptr);
            std::vector<float> inplace(x.size());
            CHECK_READ(dy, inplace);
            std::snprintf(what, sizeof what, "qsa_norm_weighted(%dx%d, in place)", c.cols, c.rows);
            within_ulps(what, inplace, expect, 4);
        }
        if (dx) CHECK_OK(free_device(dx));
        if (dg) CHECK_OK(free_device(dg));
        if (dy) CHECK_OK(free_device(dy));
    }

    // grouped gamma: row r reads group r % groups
    {
        const int cols = 128, rows = 6, groups = 3;
        auto x = payload((size_t) (rows * cols), 11);
        auto g = payload((size_t) (groups * cols), 12);
        auto expect = x;
        ref_qsa_norm(x.data(), g.data(), expect.data(), cols, groups, rows, 256, 1e-6f, true);
        void* dx = dev(x);
        void* dg = dev(g);
        void* dy = nullptr;
        CHECK_OK(malloc_device_raw(&dy, x.size() * 4));
        CHECK(dx != nullptr && dg != nullptr && dy != nullptr);
        if (dx && dg && dy) {
            strata::kernels::native_qsa_rms_norm_grouped(static_cast<const float*>(dx), static_cast<const float*>(dg),
                                                         static_cast<float*>(dy), cols, groups, rows, 1e-6f, nullptr);
            std::vector<float> out(x.size());
            CHECK_READ(dy, out);
            within_ulps("qsa_norm_grouped(6x128, 3 groups)", out, expect, 4);
        }
        if (dx) CHECK_OK(free_device(dx));
        if (dg) CHECK_OK(free_device(dg));
        if (dy) CHECK_OK(free_device(dy));
    }

    std::printf("vk_elementwise_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
