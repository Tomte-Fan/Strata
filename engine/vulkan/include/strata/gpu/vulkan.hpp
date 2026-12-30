// vulkan/include/strata/gpu/vulkan.hpp - what the Vulkan kernel library needs beyond strata/gpu/runtime.hpp.
//
// The host code never includes this: it sees only runtime.hpp and the strata/kernels::* headers.  The Vulkan
// implementations of those kernel headers turn their `void* stream` into a gpu::Stream and call dispatch():
// recorded against the stream, replayed into a command buffer at submit or at graph launch (the
// same model as the Metal runtime's re-encode-per-launch).
//
// The device-selection tables here are PURE (no Vulkan calls, no globals): the CPU test
// tests/vulkan_selection_cpu_test.cpp pins them against captures from real cards, and the no-GPU check runs that test on
// a machine with no driver at all.  runtime.cpp feeds them the VkPhysicalDevice properties and the
// VK_EXT_physical_device_drm node numbers it read.
#pragma once
#include <cstdio>

#include <mutex>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "strata/gpu/runtime.hpp"

namespace strata::gpu::vulkan {

/// One embedded SPIR-V module (generated/*/spv.h, the shader set) and how the runtime treats it.
struct ShaderEntryInfo {
    const char* name;              // "gemv_q8_0", "gemv_q8_0_dot4", ...
    const char* base;              // family name; the dot4 variants share it with their generic twin
    const unsigned char* spv;      // the module bytes
    uint32_t bytes;
    bool dot4_variant;             // a member of a dot4 family: chosen only when the device probes capable
    uint32_t pin_subgroup_size;    // 0 = no pin; 32 = the pipeline is created with
                                   // VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT (reduce-width rule)
};
int shader_count();
const ShaderEntryInfo& shader_info(int i);

/// The outcome of creating one pipeline per family at init (families = base names).  sampler_shared carries the
/// LDS requirement: its creation FAILS on a 32 KiB-LDS device and that failure is recorded, not fatal (the
/// "wrong LDS is visible" case).  Dispatching a pipeline that failed returns kErrorUnsupported.
struct PipelineInfo {
    const char* name;              // family (base) name
    bool created;
    int32_t vk_result;             // the VkResult of vkCreateComputePipelines (or the runtime's refusal code)
    uint32_t pinned_subgroup;      // the pin the pipeline carries (0 = none)
    bool pin_applied;              // the device accepted the pin
    bool dot4_selected;            // the dot4 module was chosen for this family
    const char* module_name;       // the module actually compiled in (dot4 selection outcome, for the device report)
};
int pipeline_count();
const PipelineInfo* pipeline_by_name(const char* family);

/// The device facts the selection and dot4 decisions were made from (all recorded for the device report).
bool cached_waits();
bool host_gpu_coherent(const void* p);   // pinned host memory the GPU reads uncached (a dispatch may poll it)
/// Waits on this word (kernels::wait_flag_ge and friends) run as host callbacks, never as GPU spins: for a word the
/// CPU raises only after GPU work on another stream completes, which a spin would hold behind it on the one queue.
void host_wait_only(const void* word);
bool stream_own_queue(Stream s);   // runtime.cpp: the stream submits to a second queue (see there for the rule)
#if defined(STRATA_VK_NEMOCHONK)
// The next command recorded on s gets no barrier before it: it may run beside the command before it, so it must not
// read what that one writes, nor write what it reads or writes (strata-nemochonk's independent decode products).
void stream_skip_next_barrier(Stream s);
#endif
// runtime.cpp: from now on keep the card out of runtime suspend only while *busy is true (a server's request flag,
// set at READY) and for 60 s after (STRATA_VK_IDLE_SUSPEND_S); before this call it is kept up throughout.
// STRATA_VK_KEEP_AWAKE=1 keeps it up anyway.
void keep_awake_gate(const std::atomic<bool>* busy);
/// runtime.cpp: write `value` to a word of mapped host memory from an own-queue stream's queue, after the work queued
/// before it, and submit - a flag the GPU spins on, raised without a host function (no worker thread to wake on the
/// caller's core).  False (nothing recorded) for a stream on the runtime's queue, in a capture, or a word that is not
/// mapped host memory; STRATA_VK_FLAG_WRITE=0 always says false.
bool stream_write_word(Stream s, uint32_t* host_word, uint32_t value);
/// runtime.cpp: VK_KHR_shader_clock's device clock is enabled (gpu_stamp.comp runs), and its tick in nanoseconds
/// (the device's timestampPeriod; the realtime clock and the timestamps share it on RADV).
bool device_has_clock();
float device_timestamp_period();
bool is_host_wait_only(const void* word);
bool device_has_hw_dot4();             // VK_KHR_shader_integer_dot_product + the arith bit probed true
// VK_KHR_cooperative_matrix enabled with 16x16x16 subgroup matrices of int8 x int8 -> int32 (s8) and / or
// float16 x float16 -> float32 (f16); STRATA_VK_COOPMAT=0 turns it off
bool device_has_coopmat(bool s8, bool f16);
// VK_VALVE_shader_mixed_float_dot_product enabled with float16 x float16 -> float32 dots; STRATA_VK_MIXDOT=0 turns it off
bool device_has_mixed_dot2();
const char* device_render_node();      // "/dev/dri/renderD129" (VK_EXT_physical_device_drm) or ""
/// Host-to-device copies this thread records between on (true) and off (false) promise that their host source stays as it is until
/// the stream is submitted (a queued expert fill's blob: ExpertCache::fill_slot_queued's contract): their CPU copies into staging
/// may then run on worker threads (STRATA_VK_STAGE_THREADS), all done before the segment is submitted.  Nests.
void host_source_stable(bool on);
const char* device_vendor_name();      // VkPhysicalDeviceProperties.deviceName, verbatim

// ---- dispatch -------------------------------------------------------------------------------------------

struct Grid {
    uint32_t x = 1, y = 1, z = 1;
};
using Pipeline = struct PipelineImpl*;

/// The pipeline of a family (never created lazily: init built the whole set; nullptr + `err` if it failed).
Pipeline pipeline_for(const char* family, std::string& err);

/// The pipeline of one MODULE, by registry index (shader_info).  Init creates one module per family; this
/// creates the OTHER twin of a dot4 family on demand, under exactly the init rules (same pin, same refusal),
/// and caches the outcome in the module's registry slot.  tests/vk_smoke.cpp uses it for the variant
/// parity - both twins of a GEMV family run on the same device against the same CPU reference.  The family
/// selection itself is untouched: pipeline_for() never reports a test-created pipeline.
Pipeline pipeline_module(int shader_index, std::string& err);

/// One compute dispatch.  `bindings` are device pointers for set 0 bindings 1..n (the .comp files' layout:
/// params are push constants, storage buffers start at binding 1; n <= 8); `pc`/`pc_bytes` (<= 128, the
/// Vulkan-minimum push-constant budget) are pushed verbatim.
/// Values are copied at launch, as a CUDA kernel's arguments are - and during stream capture they are recorded
/// and replayed at graph launch, so per-step values live in device buffers, not in arguments (the CUDA graph
/// rule).  Dispatches on one stream are ordered, as kernels on one CUDA stream are.
Error dispatch(Stream s, Pipeline p, const void* pc, uint32_t pc_bytes, const void* const* bindings, uint32_t n_bindings,
               Grid groups, Grid local);
/// dispatch with the workgroup counts read on the device when the command runs (vkCmdDispatchIndirect): `args` is a
/// device pointer, 4-byte aligned, to three uints an earlier command wrote.  Refused (kErrorInvalidValue) for memory
/// that is not a device allocation.
Error dispatch_indirect(Stream s, Pipeline p, const void* pc, uint32_t pc_bytes, const void* const* bindings,
                        uint32_t n_bindings, const void* args, Grid local);

/// The raw u64 VkDeviceAddress of a device pointer, for kernels that walk a table of addresses (fetch_blobs).
/// False when the device does not offer bufferDeviceAddress or the pointer is not a device-local allocation
/// (a pinned host range cannot carry the address bit next to a host import) - never a made-up number.
bool device_address(const void* device_pointer, uint64_t* out);
// The device address of pinned host memory from cudaHostAlloc (driver memory) and the bytes left in it; false for any
// other pointer (device memory: device_address; a registered / imported or GTT-chunked host range: no address).
bool host_device_address(const void* host_pointer, uint64_t* out, uint64_t* room);
// The bytes from `host_pointer` to the end of the part of its pinned range that is backed by driver (GTT) memory, which
// the copy engine reads directly; true only for a range that is GTT-backed (in full or in part, see back_with_gtt).
bool host_backed_prefix(const void* host_pointer, uint64_t* bytes);
/// Several cards: which card's memory backs which part of the large registrations made from here on, as {end offset, card} in
/// ascending order; empty: the registering card's, all of it (the default).  Each card copies its own part directly.
void host_cards_next(const std::vector<std::pair<uint64_t, int>>& ends);

/// The allocation BASE and byte offset of a device or pinned-host pointer, for a kernel that must bind through a
/// descriptor at offset 0 and carry an interior offset (a row of a packed table) in a push constant: a
/// storage-buffer binding offset must meet minStorageBufferOffsetAlignment, a byte offset in the shader need not.
/// False when the pointer belongs to neither the device nor the host map (never a made-up base).
bool buffer_base(const void* device_pointer, const void** base, uint64_t* offset);

/// The `[base, base + bytes)` of the allocation that holds `p` (a device allocation or a host import).  For
/// diagnostics only: a VM fault address means nothing until it is compared with the range it fell outside of.
bool allocation_range(const void* p, uint64_t* base, uint64_t* bytes);

/// True when `a` is a VkDeviceAddress inside a live allocation (and when it is not one at all).  A table the
/// engine may publish either as tokens or as translated addresses needs this to tell the two apart.
bool address_is_live(uint64_t a);

// After a failed submit: the address the card faulted at, as the driver tells it (VK_EXT_device_fault), one line each.
void fault_report(std::FILE* f);

/// Counters for tests and the dispatch-cost budget.
struct Stats {
    uint64_t dispatches = 0, submits = 0, copies = 0, host_syncs = 0, graph_replays = 0;
    uint64_t graph_recordings = 0;   // graphs recorded into a kept command buffer (STRATA_VK_PREREC)
};
Stats stats();

// ---- several cards (a layer split) ----------------------------------------------------------------------
/// The calling thread's current card (set_device), 0 .. device_count-1, and its gfx name.  A Pipeline is good on every card: a
/// launch runs the module on its stream's card.  What a kernel file keeps for itself - a buffer, or a choice made from what the
/// card can do - is kept per card, in one of the two holders below.
int card();
inline const char* gfx_here() { return device_gfx(card()); }
constexpr int kCardSlots = 8;   // the runtime's kMaxCards

template <class T>
struct PerCard {
    T v[kCardSlots]{};
    T& here() { return v[card()]; }
};

/// A value made once per card, by the first call on it.
template <class T>
class PerCardOnce {
public:
    template <class F>
    const T& get(F&& make) {
        const int c = card();
        std::call_once(once_[c], [&] { v_[c] = make(); });
        return v_[c];
    }

private:
    std::once_flag once_[kCardSlots];
    T v_[kCardSlots]{};
};

// ---- the pure selection tables (tests/vulkan_selection_cpu_test.cpp pins every row) --------------------

/// The gfx string from a Vulkan deviceName.  Handles the two real Mesa spellings,
/// "AMD Radeon RX 6900 XT (RADV NAVI21)" -> "gfx1030" and any name that embeds the gfx token itself
/// ("... (gfx1030)").  "" when the table has no row - the caller then tries gfx_from_pci(), and an empty
/// arch string downstream means "unidentified chip", never a wrong gfx.
const char* gfx_from_radv_name(const char* device_name);

/// Fallback: the PCI device id (the Vulkan deviceID / DRM device id) -> gfx.  "" when unknown.
const char* gfx_from_pci(uint32_t device_id);

/// The compute units for the device report (0 when unknown; nothing in the engine's first Vulkan
/// path divides by it - prefill's split grid code already tolerates 0).
int cu_count_for_name(const char* device_name);

/// Whether this physical device is a real hardware Vulkan device Strata may use: vendor 0x1002 (AMD) via
/// RADV with a DRM render node.  llvmpipe / any driver without a DRM node is out: a software rasterizer
/// would silently pass every numeric gate with no gate having touched hardware (a capture on 2026-11-20 shows
/// llvmpipe enumerated on both test machines, no DRM node, and it must never be selectable).
bool is_hardware_device(uint32_t vendor_id, uint32_t device_id, const char* device_name, const char* driver_name,
                        bool has_drm_render_node);

/// An SPIR-V module's declared requiredSubgroupSize (OpExecutionMode SubgroupSize), 0 when the module
/// declares none - which is every module glslc builds here, since this SDK's GLSL front-end cannot spell the
/// declaration; the pin therefore comes from ShaderEntryInfo, host side.  Kept because a spirv-as-authored
/// module MAY declare one, and the two must then agree.
uint32_t declared_subgroup_size(const void* spv_words, size_t bytes);

}  // namespace strata::gpu::vulkan
