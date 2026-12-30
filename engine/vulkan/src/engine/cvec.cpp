// src/engine/cvec.cpp - the control vector state machine (cvec.cu's host half, ported whole; the kernel
// half is cvec_apply.comp).  The tables are ordinary device buffers, the per-request flag an int the
// captured graphs read at replay, exactly the CUDA shape - so cvec.hpp's contracts (covers() at load time,
// a flag switch between requests only, bit-identical stock runs) carry over unchanged.
//
// The tables are kept per card, as in cvec.cu: cvec_replicate uploads them to the current card.
#include "strata/kernels/cvec.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, staged in the shader's x[16]

Cvec g_cvec;               // the description; its device pointers are the uploading device's
bool g_on_host = false;
constexpr int kDevices = 64;
struct DevTables { void* dir = nullptr; void* s = nullptr; void* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;

int cur_device() { return gpu::vulkan::card(); }
struct OnCard {   // card d for a scope
    const int prev = cur_device();
    explicit OnCard(int d) { gpu::set_device(d); }
    ~OnCard() { gpu::set_device(prev); }
};

bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (gpu::malloc_device_raw(&t.dir, g_dir_host.size() * sizeof(float)) != gpu::kSuccess ||
        gpu::malloc_device_raw(&t.s, g_s_host.size() * sizeof(float)) != gpu::kSuccess ||
        gpu::malloc_device_raw(&t.on, sizeof(int)) != gpu::kSuccess ||
        gpu::memcpy_sync(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), gpu::kHostToDevice) != gpu::kSuccess ||
        gpu::memcpy_sync(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), gpu::kHostToDevice) != gpu::kSuccess ||
        gpu::memcpy_sync(t.on, &flag, sizeof(int), gpu::kHostToDevice) != gpu::kSuccess) {
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    for (int d = 0; d < kDevices; ++d) {   // a new vector replaces the old one on every device
        if (g_dev[d].dir == nullptr) continue;
        const OnCard on(d);
        gpu::device_synchronize();
        gpu::free_device(g_dev[d].dir);
        gpu::free_device(g_dev[d].s);
        gpu::free_device(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) return false;
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = (const float*) t.dir;
    g_cvec.s = (const float*) t.s;
    g_cvec.on = (const int*) t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        const OnCard here(d);
        gpu::device_synchronize();   // nothing in flight may still read the flag
        if (gpu::memcpy_sync(g_dev[d].on, &v, sizeof(int), gpu::kHostToDevice) != gpu::kSuccess) {
            std::fprintf(stderr, "control vector: the flag update failed to reach the device\n");
            std::exit(1);
        }
    }
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

bool cvec_tables(const float** dir, const float** s, const int** on) {
    if (!g_cvec.loaded()) return false;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) return false;
    *dir = (const float*) t.dir; *s = (const float*) t.s; *on = (const int*) t.on;
    return true;
}

namespace {
// A binding must be a resolvable pointer even when the kernel must never read it (write == 0 leaves
// bo/inj unused, CUDA's nullptr path) - one tiny device float stands in, bound instead.
void* null_bind() {
    static gpu::vulkan::PerCard<void*> per_card;
    void*& p = per_card.here();
    if (p == nullptr && gpu::malloc_device_raw(&p, 1024) != gpu::kSuccess) {
        std::fprintf(stderr, "cvec_apply: the dummy binding allocation failed\n");
        std::exit(1);
    }
    return p;
}
}  // namespace

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    if (write && (bo == nullptr || inj == nullptr)) throw std::runtime_error("cvec_apply: write without bo/inj");
    if (T < 0 || T > 65535 || layer < 0 || layer > 0x7ffffff || r_ld <= 0 || T * r_ld > 0x7fffffffLL ||
        bo_ld < 0 || bo_ld > 0x7fffffffLL || inj_ld < 0 || inj_ld > 0x7fffffffLL || T * inj_ld > 0x7fffffffLL ||
        T * bo_ld > 0x7fffffffLL)
        throw std::runtime_error("cvec_apply: grid or strides out of the shader's u32 index range");
    struct Pc { int mode, layer, n, hc, write; uint32_t r_ld, bo_ld, inj_ld; };
    const Pc pc{g_cvec.mode, (int) layer, (int) g_cvec.n_embd, (int) g_cvec.hc, write ? 1 : 0,
                (uint32_t) r_ld, (uint32_t) bo_ld, (uint32_t) inj_ld};
    const void* binds[6] = {R, t.dir, t.s, t.on, write ? (const void*) bo : null_bind(),
                            write ? (const void*) inj : null_bind()};
    gpu::vulkan::Grid g; g.x = (uint32_t) g_cvec.hc; g.y = (uint32_t) T;
    std::string err;
    gpu::vulkan::Pipeline p = nullptr;
    for (int i = 0; i < gpu::vulkan::shader_count(); ++i) {
        if (std::strcmp(gpu::vulkan::shader_info(i).name, "cvec_apply") != 0) continue;
        p = gpu::vulkan::pipeline_module(i, err);
        break;
    }
    if (!p) throw std::runtime_error("cvec_apply: " + (err.empty() ? std::string("shader not in the embedded set") : err));
    if (gpu::vulkan::dispatch((gpu::Stream) stream, p, &pc, sizeof pc, binds, 6, g, gpu::vulkan::Grid{256, 1, 1}) !=
        gpu::kSuccess)
        throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace strata::kernels
