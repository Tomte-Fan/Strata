// src/engine/hadamard_signs.cpp - the APR rotation's sign tables on Vulkan (the native decode chain):
// kernels::hadamard_device_signs.
//
// iq_kernels.cu:5483 uploads a host sign vector once per (device, host pointer, width) and hands the device
// address back; the transform that reads it (`hadamard_rows` / `hadamard_rows_f16`) runs only for a pack whose
// expert layout carries Hadamard-folded blocks, and this one does not - but the verify window asks for the two
// tables unconditionally while it allocates (verify.cpp:1261), which is why this is on the token loop's path.
//
// One logical device per process, so the CUDA's per-device map collapses to the (host pointer, width) pair.
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "strata/gpu/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>

namespace strata::kernels {
namespace {

struct Key {
    const float* host;
    int width;
    bool operator<(const Key& o) const { return host < o.host || (host == o.host && width < o.width); }
};

}  // namespace

const float* hadamard_device_signs(const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    static strata::gpu::vulkan::PerCard<std::map<Key, float*>> table_;
    auto& table = table_.here();
    const Key key{host, width};
    auto it = table.find(key);
    if (it != table.end()) return it->second;
    void* dev = nullptr;
    if (strata::gpu::malloc_device_raw(&dev, (size_t) width * sizeof(float)) != strata::gpu::kSuccess ||
        dev == nullptr) {
        std::fprintf(stderr, "hadamard_device_signs: the %d-value table could not be allocated\n", width);
        std::exit(1);
    }
    if (strata::gpu::memcpy_sync(dev, host, (size_t) width * sizeof(float), strata::gpu::kHostToDevice) !=
        strata::gpu::kSuccess) {
        std::fprintf(stderr, "hadamard_device_signs: the %d-value table could not be copied\n", width);
        std::exit(1);
    }
    table.emplace(key, static_cast<float*>(dev));
    return static_cast<const float*>(dev);
}

}  // namespace strata::kernels
