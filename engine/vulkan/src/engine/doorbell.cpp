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
    static thread_local std::map<std::string, Pipeline> cache;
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

// verify_kernels.cu's handoff_publish (STRATA_SPLIT_OVERLAP): the payload into mapped memory, then the next stage's flag.
// The flag is the READING card's memory (a GPU only polls its own card's), so between two cards no launch can raise it: the
// host does, once this stream has finished (Verifier::run).  A host function in the window would do it too, but a captured
// window runs those on the thread that launches it, which has this window's layers to serve.
void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    if (na + nb + nc <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        std::fprintf(stderr, "handoff_publish: invalid arguments\n");
        std::exit(1);
    }
    if (na > 0) copy_from_mapped(dst, a, na, stream);
    if (nb > 0) copy_from_mapped(dst + na, b, nb, stream);
    if (nc > 0) copy_from_mapped(dst + na + nb, c, nc, stream);
    void* own = nullptr;
    if (strata::gpu::host_device_pointer_raw(&own, flag) != kSuccess) return;   // the host's to raise
    const PcBell pc{3, 0, 0, drop != nullptr ? 1 : 0, 0, 0};
    const void* w = drop != nullptr ? drop : flag;
    const void* binds[8] = {flag, flag, w, flag, flag, flag, flag, flag};
    const Error e = dispatch((Stream) stream, module_pipe("doorbell"), &pc, sizeof pc, binds, 8, Grid{1, 1, 1}, Grid{256, 1, 1});
    if (e != kSuccess) {
        std::fprintf(stderr, "handoff_publish: dispatch failed (%d)\n", int(e));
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
