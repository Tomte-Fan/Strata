// src/engine/doorbell.cpp - the handoff doorbell on Vulkan: kernels/elementwise.cu's
// doorbell_publish and doorbell_ring.
//
// The destinations are MAPPED PINNED HOST MEMORY - the device addresses `cudaHostGetDevicePointer` returned when
// the session created the bell - so this is the same "write what the CPU reads" seam as the weight-staging copies,
// with one addition: the ring must be ordered AFTER the payload, which is what the kernel's
// `__threadfence_system()` does and what `memoryBarrierBuffer()` stands in for here.  Its absence is the
// failure elementwise.cu records at length: the host observes the ring, reads a payload that has not landed,
// and the loop looks like it is running on the previous token's routing.
//
// doorbell_publish is ONE block of 256 with one thread a float, as in CUDA; doorbell_ring is one thread.
#include "strata/kernels/elementwise.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline module_pipe(const char* name) {
    static std::map<std::string, Pipeline> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan doorbell: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan doorbell: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

struct PcBell {
    int32_t mode, n, k, has_w, n_expert, vec4_ok;
};
static_assert(sizeof(PcBell) == 24, "doorbell.comp's push block");
// the payload copied 16 bytes a store: both ends 16-byte aligned (a binding's v[0] is the pointer itself) and whole vec4s
int32_t vec4_ok(const void* x, const void* x_out, int64_t n) {
    return (reinterpret_cast<uintptr_t>(x) % 16u) == 0 && (reinterpret_cast<uintptr_t>(x_out) % 16u) == 0 && n % 4 == 0 ? 1 : 0;
}

}  // namespace

// elementwise.cu:311
void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (x == nullptr || ids == nullptr || x_out == nullptr || ids_out == nullptr || d_seq == nullptr) {
        std::fprintf(stderr, "doorbell_publish: a payload or ring pointer is null\n");
        std::exit(1);
    }
    if (n <= 0 || n > INT_MAX || k < 0 || k > INT_MAX) {
        std::fprintf(stderr, "doorbell_publish: n=%lld k=%lld exceeds the int32 launch fields\n", (long long) n,
                     (long long) k);
        std::exit(1);
    }
    const bool has_w = weights != nullptr && weights_out != nullptr;
    const PcBell pc{0, int32_t(n), int32_t(k), has_w ? 1 : 0, 0, vec4_ok(x, x_out, n)};
    // the destinations are mapped host imports, which this runtime binds as descriptors (see the shader header);
    // with no weights the last two bindings point at `x` and are never written
    const void* binds[8] = {x, x_out, ids, ids_out, has_w ? static_cast<const void*>(weights) : x,
                            has_w ? static_cast<const void*>(weights_out) : const_cast<float*>(x), d_seq, d_seq};
    Grid g;
    g.x = 1;
    const Error e =
        dispatch((Stream) stream, module_pipe("doorbell"), &pc, sizeof pc, binds, 8, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "doorbell_publish: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

// elementwise.cu:209
void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
    const PcBell pc{1, 0, 0, 0, 0, 0};
    const void* binds[8] = {d_seq, d_seq, d_seq, d_seq, d_seq, d_seq, d_seq, d_seq};   // only binding 7 is read
    Grid g;
    g.x = 1;
    const Error e = dispatch((Stream) stream, module_pipe("doorbell"), &pc, sizeof pc, binds, 8, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "doorbell_ring: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

// elementwise.cu:385 - the publish that knows which experts are resident
void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (x == nullptr || ids == nullptr || x_out == nullptr || ids_out == nullptr || d_seq == nullptr) {
        std::fprintf(stderr, "doorbell_publish_res: a payload or ring pointer is null\n");
        std::exit(1);
    }
    if (k > 1024) {
        std::fprintf(stderr, "doorbell_publish_res: k too large\n");
        std::exit(1);
    }
    if (n <= 0 || n > INT_MAX || k < 0) {
        std::fprintf(stderr, "doorbell_publish_res: n=%lld k=%lld exceeds the int32 launch fields\n", (long long) n,
                     (long long) k);
        std::exit(1);
    }
    // an absent residency table means "nothing is resident": the CUDA's `d_res == nullptr` case
    const PcBell pc{2, int32_t(n), int32_t(k), 0, n_expert, vec4_ok(x, x_out, n)};
    const void* res_bind = d_res != nullptr ? static_cast<const void*>(d_res) : static_cast<const void*>(d_seq);
    const void* binds[8] = {x, x_out, ids, ids_out, x, x, d_seq, res_bind};
    Grid g;
    g.x = 1;
    const Error e = dispatch((Stream) stream, module_pipe("doorbell"), &pc, sizeof pc, binds, 8, g, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "doorbell_publish_res: dispatch failed (%d)\n", int(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
