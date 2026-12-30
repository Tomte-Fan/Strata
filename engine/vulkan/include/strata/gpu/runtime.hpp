// vulkan/include/strata/gpu/runtime.hpp - the device runtime of the Vulkan build (plan 2026-11-20, compat design).
//
// The shared host files keep calling the CUDA runtime names; on Vulkan those names come from
// vulkan/vulkan_compat/cuda_runtime.h (first on the include path, as include/strata/hip_compat is on HIP and
// metal_compat on Metal), which forwards every one to the functions declared here.  vulkan/src/gpu/runtime.cpp
// implements them on the Vulkan loader:
//   - a device pointer is NOT a CPU address.  cudaMalloc reserves a device-local VkBuffer and hands back an
//     address from a PROT_NONE VA hole: pointer arithmetic inside an arena works (device.cu does it), a CPU
//     dereference of a device pointer SIGSEGVs instead of reading plausible garbage, and the runtime maps any
//     pointer in the hole back to (VkBuffer, offset) for descriptor writes and copies.  caps().unified_memory
//     is false and host_view() returns nullptr: a device allocation has no CPU view;
//   - cudaHostAlloc is pinned host memory in the CUDA sense: an aligned allocation wrapped as host-visible
//     device memory through VK_EXT_external_memory_host (so kernels can bind it directly, zero-copy), with
//     the CPU still holding the same address.  Without the extension it degrades to plain pinned pages and the
//     direct-binding paths report kErrorUnsupported rather than reading stale data;
//   - copies to or from a device pointer stage through host-visible buffers (vkCmdCopyBuffer), since device
//     local memory is not host visible on a discrete card;
//   - a Stream is a VkQueue lane + a command-buffer recorder; an Event is a VkEvent/timeline pair; begin/
//     end_capture record command buffers and graph_launch submits them (the CUDA graph rule "per-step values
//     live in device buffers, not in arguments" holds here too);
//   - the device work is the SPIR-V modules embedded from shaders/ (strata/gpu/vulkan.hpp), dispatched through
//     pipelines created once at init, with the subgroup size pinned per module.
// The CUDA, HIP and Metal builds never include this directory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// The signatures and the meaning of each call are those of the CUDA runtime call of the same purpose.

namespace strata::gpu {

enum Error : int { kSuccess = 0, kNotReady = 600, kErrorInvalidValue = 1, kErrorMemoryAllocation = 2, kErrorUnsupported = 801,
                   kErrorLaunchFailure = 719 };
struct StreamImpl;
struct EventImpl;
struct GraphImpl;
struct GraphExecImpl;
using Stream = StreamImpl*;   // nullptr = the default (legacy) stream, as on CUDA
using Event = EventImpl*;
using Graph = GraphImpl*;
using GraphExec = GraphExecImpl*;
enum CopyKind : int { kHostToHost = 0, kHostToDevice = 1, kDeviceToHost = 2, kDeviceToDevice = 3, kCopyDefault = 4 };
using HostFn = void (*)(void*);
struct DeviceProp {   // the fields the host code reads
    char name[256] = {};
    char gcnArchName[256] = {};   // "gfx1030" on Vulkan too (from the DRM render node / deviceName, see vulkan.hpp) so
                                  // the host prints a gfx string the way the HIP build does; empty = unidentified
    int major = 0, minor = 0, warpSize = 32, multiProcessorCount = 0;
    size_t totalGlobalMem = 0;
    int integrated = 0;   // VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU (an AMD APU under RADV); 0 = discrete Radeon
};

inline constexpr unsigned kHostAllocDefault = 0;
inline constexpr unsigned kHostAllocPortable = 1;
inline constexpr unsigned kHostAllocMapped = 2;
inline constexpr unsigned kHostRegisterPortable = 1;
inline constexpr unsigned kHostRegisterMapped = 2;
inline constexpr unsigned kHostRegisterReadOnly = 8;
inline constexpr unsigned kEventDefault = 0;
inline constexpr unsigned kEventBlockingSync = 1;
inline constexpr unsigned kEventDisableTiming = 2;
// A timing-only event (STRATA_PREFILL_TIMING's marks): its record writes a GPU timestamp into the stream's open command
// buffer and does NOT submit; elapsed / query / synchronize submit the stream first.  For events that only time a stream:
// a wait on one from another stream blocks the host (runtime.cpp, kWaitEvent).  STRATA_VK_LAZY_MARKS=0: an ordinary event.
inline constexpr unsigned kEventLazyTiming = 0x100;
inline constexpr unsigned kStreamNonBlocking = 1;

struct Caps {
    bool unified_memory = false;   // a discrete Radeon: device-local memory has no CPU view (see the header above)
};
inline Caps caps() { return Caps{}; }
void* host_view(const void* device_pointer);   // nullptr on Vulkan: there is nothing to view

Error get_last_error();
Error peek_last_error();
const char* error_string(Error e);

Error get_device(int* dev);
Error set_device(int dev);
Error device_count(int* n);
/// Why there is no device, worded for the device report (device.cu prints it when device_count() is 0).
/// Empty while the runtime is healthy.  Written once by the lazy init in src/gpu/runtime.cpp.
extern std::string g_init_error;
Error device_synchronize();
Error mem_get_info(size_t* free_b, size_t* total_b);
Error get_device_properties(DeviceProp* p, int dev);
Error device_integrated(int* v, int dev);
Error device_sm_count(int* v, int dev);
Error device_clock_khz(int* v, int dev);
Error runtime_version(int* v);
Error device_can_access_peer(int* v, int dev, int peer);
Error device_enable_peer_access(int peer, unsigned flags);
inline constexpr Error kErrorPeerAccessAlreadyEnabled = Error(704);

/// The gfx string of a device ("gfx1030"), "" when the runtime cannot identify the chip.  device.cu's Vulkan
/// branch takes d.arch from here; see vulkan.hpp for the deviceName / PCI-id tables behind it.
const char* device_gfx(int dev);

Error malloc_device_raw(void** p, size_t bytes);
template <class T> inline Error malloc_device(T** p, size_t bytes) { return malloc_device_raw((void**) (void*) p, bytes); }
Error free_device(void* p);
Error host_alloc_raw(void** p, size_t bytes, unsigned flags);
template <class T> inline Error host_alloc(T** p, size_t bytes, unsigned flags) { return host_alloc_raw((void**) (void*) p, bytes, flags); }
Error free_host(void* p);
template <class T> inline Error malloc_host(T** p, size_t bytes) { return host_alloc_raw((void**) (void*) p, bytes, 0); }
Error host_device_pointer_raw(void** dev, void* host);
template <class T> inline Error host_device_pointer(T** dev, void* host, unsigned = 0) {
    return host_device_pointer_raw((void**) (void*) dev, host);
}
/// The card a device pointer is on (cudaPointerGetAttributes: dflash2.cpp's QSA row staging, 0.2.41 #10809).  One card
/// at a time: a pointer inside the device address range is on device 0; any other pointer is not one this runtime
/// tracks, and the answer is kErrorInvalidValue, as CUDA's for memory it does not know.
Error pointer_device(const void* p, int* dev);
Error host_register(void* p, size_t bytes, unsigned flags);
Error host_unregister(void* p);
Error memset_device(void* p, int value, size_t bytes);
Error memset_async(void* p, int value, size_t bytes, Stream s = nullptr);

/// Fill a device allocation with the NaN pattern 0x7fc00000 (the engine's poison, device.cu).  vkCmdFillBuffer
/// could write the word, but poison_fill is a KERNEL in the shader set, and dispatching it runs
/// the same queue path every other kernel takes - a stronger "the queue works" probe for the first device check.
/// DeviceArena's Vulkan branch in device.cu calls this (the poison_fill shader, shaders/poison_fill.comp).
Error poison_fill(void* device_pointer, size_t bytes, Stream s = nullptr);

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind k);
Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind k, Stream s = nullptr);
Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, CopyKind k,
                      Stream s = nullptr);
Error memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream s = nullptr);

Error stream_create(Stream* s, unsigned flags);
inline Error stream_create(Stream* s) { return stream_create(s, 0); }
Error stream_destroy(Stream s);
Error stream_synchronize(Stream s);
Error stream_query(Stream s);
Error stream_wait_event(Stream s, Event e, unsigned flags = 0);
Error launch_host_func(Stream s, HostFn fn, void* arg);

Error event_create(Event* e, unsigned flags);
inline Error event_create(Event* e) { return event_create(e, 0); }
Error event_destroy(Event e);
Error event_record(Event e, Stream s = nullptr);
Error event_query(Event e);
Error event_synchronize(Event e);
Error event_elapsed_ms(float* ms, Event a, Event b);

Error begin_capture(Stream s);
Error end_capture(Stream s, Graph* g);
Error graph_node_count(Graph g, size_t* n);
Error graph_instantiate(GraphExec* x, Graph g);
inline Error graph_instantiate(GraphExec* x, Graph g, unsigned long long) { return graph_instantiate(x, g); }
Error graph_launch(GraphExec x, Stream s);
/// Whether graph_launch(x, s) only queues GPU work and returns without waiting on the GPU or running a host step:
/// the graph is (or can be) kept as one prerecorded command buffer.  A caller that serves the graph's host doorbells
/// can then launch it from its own thread instead of a helper.
bool graph_launch_queues_only(GraphExec x, Stream s);
Error graph_upload(GraphExec x, Stream s);
Error graph_destroy(Graph g);
Error graph_exec_destroy(GraphExec x);

}  // namespace strata::gpu
