// coopmat.cpp - cm_probe.comp's three modes (see coopmat.hpp): the accumulator's element order, and an int8 and a
// float16 16x16x16 product for vk-coopmat.
#include "strata/kernels/coopmat.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

using namespace strata::gpu;
using namespace strata::gpu::vulkan;

struct PcProbe {   // cm_probe.comp's push block
    uint64_t out_addr, a_addr, b_addr;
    int32_t mode, pad0;
};

Pipeline probe_pipe(std::string& err) {
    for (int i = 0; i < shader_count(); ++i)
        if (std::strcmp(shader_info(i).name, "cm_probe") == 0) return pipeline_module(i, err);
    err = "cm_probe is not in the embedded shader set";
    return nullptr;
}

// mode 0/1/2 with `a`, `b` (bytes each) uploaded and `out_bytes` read back into `out`
bool run_probe(int mode, const void* a, size_t ab_bytes, const void* b, void* out, size_t out_bytes) {
    if (!device_has_coopmat(mode == 1, mode >= 2)) return false;
    std::string err;
    Pipeline p = probe_pipe(err);
    if (!p) {
        std::fprintf(stderr, "strata vulkan: cooperative matrices: %s\n", err.c_str());
        return false;
    }
    void *dout = nullptr, *da = nullptr, *db = nullptr;
    bool ok = malloc_device_raw(&dout, 4096) == kSuccess && malloc_device_raw(&da, 1024) == kSuccess &&
              malloc_device_raw(&db, 1024) == kSuccess;
    PcProbe pc{0, 0, 0, mode, 0};
    if (ok && a != nullptr) ok = memcpy_sync(da, a, ab_bytes, kHostToDevice) == kSuccess &&
                                  memcpy_sync(db, b, ab_bytes, kHostToDevice) == kSuccess;
    ok = ok && device_address(dout, &pc.out_addr) && device_address(da, &pc.a_addr) && device_address(db, &pc.b_addr);
    ok = ok && dispatch(nullptr, p, &pc, sizeof pc, nullptr, 0, Grid{1, 1, 1}, Grid{32, 1, 1}) == kSuccess;
    ok = ok && device_synchronize() == kSuccess && memcpy_sync(out, dout, out_bytes, kDeviceToHost) == kSuccess;
    if (dout) free_device(dout);
    if (da) free_device(da);
    if (db) free_device(db);
    return ok;
}

}  // namespace

const CoopmatLayout& coopmat_layout() {
    static PerCard<CoopmatLayout> layouts;
    static PerCard<std::once_flag> once;
    CoopmatLayout& L = layouts.here();
    std::call_once(once.here(), [&L] {
        float m[257] = {};
        if (!run_probe(0, nullptr, 0, nullptr, m, sizeof m)) return;
        const int elems = int(m[256]);
        if (elems * 32 != 256) {
            std::fprintf(stderr, "strata vulkan: cooperative matrices: %d accumulator elements a lane (not 8): not used\n", elems);
            return;
        }
        bool seen[256] = {};
        for (int cell = 0; cell < 256; ++cell) {   // cell = r * 16 + c holds lane * elems + i
            const int v = int(m[cell]);
            if (v < 0 || v >= 256 || float(v) != m[cell] || seen[v]) {
                std::fprintf(stderr, "strata vulkan: cooperative matrices: the accumulator map is not a permutation: not used\n");
                return;
            }
            seen[v] = true;
            L.rc[v] = uint32_t(((cell / 16) << 4) | (cell % 16));
        }
        void* d = nullptr;
        if (malloc_device_raw(&d, sizeof L.rc) != kSuccess || memcpy_sync(d, L.rc, sizeof L.rc, kHostToDevice) != kSuccess) {
            if (d) free_device(d);
            return;
        }
        L.elems = elems;
        L.dev = d;
        L.ok = true;
    });
    return L;
}

namespace {
// mode 3 (B: the lane's elements run down rows k of column lane & 15) or 4 (A: along columns k of row lane & 15): 8 or
// 16 as in coopmat_b_layout(), 0 for any other order
int operand_layout(int mode) {
    uint16_t b[256];
    {
        for (int i = 0; i < 256; ++i) {   // i = k * 16 + n as a float16 (exact below 2048)
            const float v = float(i);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint32_t e = ((u >> 23) & 0xFF), mant = (u >> 13) & 0x3FF;
            b[i] = i == 0 ? 0 : uint16_t(((e - 127 + 15) << 10) | mant);
        }
        float m[513] = {};
        if (!run_probe(mode, b, 512, b, m, sizeof m)) return 0;
        const int L = int(m[512]);
        if (L != 8 && L != 16) return 0;
        for (int lane = 0; lane < 32; ++lane)
            for (int i = 0; i < L; ++i) {
                const int k = L == 8 ? 8 * (lane >> 4) + i : i, n = lane & 15;
                if (m[lane * 16 + i] != float(mode == 3 ? k * 16 + n : n * 16 + k)) return 0;
            }
        return L;
    }
}
}  // namespace

int coopmat_b_layout() {
    static PerCardOnce<int> kind;
    return kind.get([] { return operand_layout(3); });
}

int coopmat_a_layout() {
    static PerCardOnce<int> kind;
    return kind.get([] { return operand_layout(4); });
}

bool coopmat_product_s8(const int8_t a[256], const int8_t b[256], int32_t c[256]) {
    return run_probe(1, a, 256, b, c, 256 * sizeof(int32_t));
}

bool coopmat_product_f16(const uint16_t a[256], const uint16_t b[256], float c[256]) {
    return run_probe(2, a, 512, b, c, 256 * sizeof(float));
}

}  // namespace strata::kernels
