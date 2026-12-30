// vulkan/src/gpu/runtime.cpp - the Vulkan device runtime behind strata/gpu/runtime.hpp.
//
// Plan 2026-11-20, the ROCm-free AMD path.  Everything device-facing lives in this translation unit: the
// Vulkan loader calls, the pointer maps, the pipeline registry, the stream/event/graph model.  The compat
// layer (vulkan_compat/cuda_runtime.h) forwards the CUDA runtime names here; nothing else may call Vulkan.
//
// THE MEMORY MODEL (the backend "never opens /dev/kfd" - that is the reason; the shape is this):
//   * cudaMalloc -> one device-local VkBuffer.  The pointer the host holds is an address inside a PROT_NONE
//     VA reservation (the "hole"): arena arithmetic (device.cu does `(char*)base_ + start` constantly) works,
//     a CPU dereference SIGSEGVs instead of reading garbage, and the runtime maps any hole address back to
//     (VkBuffer, offset) for descriptor writes and copies.  There is deliberately no sub-allocator: one
//     VkBuffer per cudaMalloc, like the CUDA runtime itself; DeviceArena does its own sub-allocation and the
//     maps resolve its interior pointers.
//   * cudaHostAlloc / cudaMallocHost / cudaHostRegister -> host memory tracked in a second map, with a
//     shadow VkDeviceMemory through VK_EXT_external_memory_host when the device allows the import, so
//     kernels can bind it directly (zero-copy pinned host memory, the CUDA semantics; cudaHostGetDevicePointer
//     is the identity).  Without the extension - or when a registered range cannot satisfy the device's
//     minImportBufferAlignment - the memory is still tracked and copyable, but binding it to a kernel is
//     refused with kErrorUnsupported rather than reading stale data.
//   * Copies to or from device pointers stage through host-visible buffers (vkCmdCopyBuffer): device-local
//     memory is never exposed to the CPU.  caps().unified_memory is false and host_view() says so.
//   * SEVERAL CARDS (a layer split): each card has its own Vulkan device, maps and queues.  cudaMalloc and cudaHostAlloc
//     memory belongs to the card that was current; another card stages copies of it and cannot bind it.  Host memory that
//     kernels of two cards bind is registered (cudaHostRegister): each card imports the pages itself.  Driver memory is
//     never shared between cards as a dma-buf: measured on an RX 6900 XT + RX 7900 XTX (2026-12-27), after one such
//     import every submission of the importing card waited for the exporting card's running work (0.14 -> 55 ms beside
//     a 60 ms spin).  Only semaphores cross.  A GPU polls words of its own card's memory only.
//   * A device buffer a submitted command buffer may still reference is never destroyed early: frees ride
//     on the retire list and are drained when the last outstanding fence retires.
//
// STREAMS / EVENTS / GRAPHS: the runtime drives one compute queue a card; streams are ordered, not concurrent (a
// later item, never claimed here).  A stream records one command buffer; submit() ends it and queues it
// with a fence, whose retirement runs the D2H landing memcpys and frees the staging.  An Event is a fence
// queued after its stream's pending work, so queue order gives CUDA's "the event sees the preceding work".
// Capture records the operations as Recs; graph_launch replays them through the same eager path - the same
// re-encode-per-launch model as the Metal runtime, which keeps the CUDA graph rule (addresses baked,
// values free to change before replay) exactly.
//
// DEVICE SELECTION never uses the Vulkan ordinal: VK_EXT_physical_device_drm gives the /dev/dri/renderD node
// per device, STRATA_VULKAN_RENDER_NODE / STRATA_VULKAN_DEVICE select by node or name, and devices without a
// DRM node (llvmpipe in the test machines' captures) are never usable.  The gfx string comes from the deviceName
// codename table ("(RADV NAVI21)" -> gfx1030), then the PCI-id fallback, then "" = "unidentified" (never a
// guess).  The tables are pure and CPU-tested (tests/vulkan_selection_cpu_test.cpp).
#include <execinfo.h>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <dlfcn.h>
#include <unistd.h>   // gettid

#include "strata/core/progress.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <vulkan/vulkan.h>

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <string>
#include <map>
#include <vector>

#include "poison_fill_spv.h"
#if defined(STRATA_VK_NEMOCHONK)
#include "nc_spv.inc"
#endif
#include "gemv_q8_0_spv.h"
#include "gemv_q8_0_dot4_spv.h"
#include "gemv_q8_1_spv.h"
#include "gemv_q8_1_dot4_spv.h"
#include "subgroup_reduce_spv.h"
#include "sampler_shared_spv.h"
#include "moe_sum_spv.h"
#include "copy_i32_mapped_spv.h"
#include "wait_spin_spv.h"
#include "wait_spin_atomic_spv.h"
#include "gpu_stamp_spv.h"
#include "copy_f32_mapped_spv.h"
#include "copy_rows_mapped_spv.h"
#include "copy_indexed_spv.h"
#include "fetch_blobs_spv.h"
#include "cvec_apply_spv.h"
#include "iq_dots_spv.h"
#include "iq_gu_spv.h"
#include "swiglu_q8_1_spv.h"
#include "exp_args_spv.h"
#if defined(STRATA_HAVE_Q4S)   // the Qwen4 .strata (Q4S) experts (src/engine/q4s.cpp): a q4_lite build only
#include "q4s_gemv_spv.h"
#include "q4s_gemv_dn_spv.h"
#include "q4s_act_spv.h"
#include "q4s_fwht_spv.h"
#include "q4s_act_t_spv.h"
#include "q4s_mm_spv.h"
#include "q4s_mm_dn_spv.h"
#include "q4s_mm_d2_spv.h"
#include "q4s_mm_d2_dn_spv.h"
#include "q4s_mm2_spv.h"
#include "q4s_mm2_dn_spv.h"
#include "q4s_mm2f_spv.h"
#include "q4s_mm2f_dn_spv.h"
#endif
#include "rdna_gr_spv.h"
#include "rdna_gr_up_spv.h"
#include "sampler_split_spv.h"
#include "sampler_split_merge_spv.h"
#include "gr_q8_spv.h"
#include "gr_q8_down_p1_spv.h"
#include "gr_q8_down_p2_spv.h"
#include "gr_q8_down_p4_spv.h"
#include "gr_q8_up_p1_spv.h"
#include "gr_q8_up_p2_spv.h"
#include "gr_q8_up_p4_spv.h"
#include "gr_q8_up_p8_spv.h"
#include "gr_q8_mid_spv.h"
#include "bf16_gemv_multi_spv.h"
#include "kv_stream_spv.h"
#include "kv_stream_reset_spv.h"
#include "kv_stream_resolve_spv.h"
#include "kv_stream_copy_spv.h"
#include "iq_gu_ed_spv.h"
#include "iq_gu_ed_dot4_spv.h"
#include "iq_gu_gs_spv.h"
#include "iq_gu_gs_dot4_spv.h"
#include "iq_down_f42_spv.h"
#include "iq_down_gs_spv.h"
#include "iq_down_gs_dot4_spv.h"
#include "iq_down_f42_dot4_spv.h"
#include "iq_down_spv.h"
#include "iq_mmq_spv.h"
#include "embed_rows_spv.h"
#include "embed_rows_dot4_spv.h"
#include "iq_gu_dot4_spv.h"
#include "iq_down_dot4_spv.h"
#include "iq_mmq_dot4_spv.h"
#include "iq_mmq_big_spv.h"
#include "iq_mmq_big_dot4_spv.h"
#include "mmvq_dot4_spv.h"
#include "mmvq_lds_dot4_spv.h"
#include "mmvq_multi_dot4_spv.h"
#include "mmvq_multi_spv.h"
#include "mmvq_m1_spv.h"
#include "mmvq_m1_dot4_spv.h"
#include "mmvq_m2_spv.h"
#include "mmvq_m2_dot4_spv.h"
#include "mmvq_m4_spv.h"
#include "mmvq_m4_dot4_spv.h"
#include "mmvq_m3_spv.h"
#include "mmvq_m3_dot4_spv.h"
#include "mmvq_m5_spv.h"
#include "mmvq_m5_dot4_spv.h"
#include "mmvq_m6_spv.h"
#include "mmvq_m6_dot4_spv.h"
#include "iq_dots_dot4_spv.h"
#include "mmvq_spv.h"
#include "mmvq_lds_spv.h"
#include "elementwise_spv.h"
#include "silu_spv.h"
#include "rms_norm_spv.h"
#include "norm_qsa_spv.h"
#include "rope_neox_spv.h"
#include "native_rope_spv.h"
#include "norm_rope_spv.h"
#include "kv_q8_spv.h"
#include "kv_q4_spv.h"
#include "fwht256_spv.h"
#include "window_ids_spv.h"
#include "qsa_index_spv.h"
#include "qsa_gate_spv.h"
#include "qsa_topk_spv.h"
#include "indexer_append_spv.h"
#include "qsa_decode_attn_spv.h"
#include "kv_ring_table_spv.h"
#include "fused_gdn_conv_l2_spv.h"
#include "fused_gdn_ab_spv.h"
#include "fused_gdn_step_norm_spv.h"
#include "bf16_gemv_spv.h"
#include "gr_down_silu_spv.h"
#include "gr_pre_gated_spv.h"
#include "gr_post_spv.h"
#include "ple_gate_spv.h"
#include "ple_broadcast_spv.h"
#include "ple_conv_spv.h"
#include "ple_history_spv.h"
#include "ple_legacy_spv.h"
#include "ple_iq4nl_spv.h"
#include "router_top_spv.h"
#include "router_generic_spv.h"
#include "router_generic_fast_spv.h"
#include "shexp_spv.h"
#include "moe_combine_spv.h"
#include "bf16_bulk_spv.h"
#include "gr_dequant_q8_0_spv.h"
#include "doorbell_spv.h"
#include "sampler_greedy_spv.h"
#include "s2_expert_spv.h"
#include "moe_hit_spv.h"
#include "pf_convert_spv.h"
#include "fused_group_spv.h"
#include "pf_gemm_spv.h"
#include "pf_gemm_big_spv.h"
#include "pf_gemm_big_d2_spv.h"
#include "pf_gr_spv.h"
#include "pf_dequant_spv.h"
#include "pf_ple_spv.h"
#include "pf_gdn_spv.h"
#include "pf_kv_append_spv.h"
#include "pf_moe_spv.h"
#include "pf_qsa_spv.h"
#include "pf_iq_dequant_spv.h"
#include "qsa_block_spv.h"
#include "qsa_score_t_spv.h"
#include "fused_gr_read_spv.h"
#include "vw_small_spv.h"
#include "mtp_small_spv.h"
#include "df2_gemm_spv.h"
#include "df2_gemm_dot4_spv.h"
#include "df2_gemm_q4r1_spv.h"
#include "df2_gemm_q4r1_dot4_spv.h"
#include "df2_gemm_q8r1_spv.h"
#include "df2_gemm_q8r1_dot4_spv.h"
#include "df2_gemm_q8r2_spv.h"
#include "df2_gemm_q8r2_dot4_spv.h"
#include "df2_gemm_q8r4_spv.h"
#include "df2_gemm_q8r4_dot4_spv.h"
#include "df2_small_spv.h"
#include "df2_small_m0_spv.h"
#include "df2_small_m1_spv.h"
#include "df2_small_m2_spv.h"
#include "df2_small_m3_spv.h"
#include "df2_small_m4_spv.h"
#include "df2_small_m5_spv.h"
#include "df2_small_m6_spv.h"
#include "df2_small_m7_spv.h"
#include "df2_topk_spv.h"
#include "df2_attn_spv.h"
#include "df2_attn_f16_spv.h"
#include "vw_gdn_spv.h"
#include "vw_gdn_step_spv.h"
#include "row_top_prob_spv.h"
#include "logits_nonfinite_spv.h"
#include "df2_tap_spv.h"
#include "hostmap_probe_spv.h"
#include "cm_probe_spv.h"
#include "qsa_prompt_attn_spv.h"
#include "qsa_prompt_attn_f16_spv.h"
#include "qsa_prompt_attn_cm_spv.h"
#include "iq_mmq_cm_spv.h"
#include "iq_mmq_h11_spv.h"
#include "iq_mmq_h11_f10_spv.h"
#include "iq_mmq_h11_f11_spv.h"
#include "iq_mmq_h11_f12_spv.h"
#include "iq_mmq_h11_f13_spv.h"
#include "iq_mmq_h11_f14_spv.h"
#include "iq_mmq_h11_f16_spv.h"
#include "iq_mmq_h11_f17_spv.h"
#include "iq_mmq_h11_f18_spv.h"
#include "iq_mmq_h11_f19_spv.h"
#include "iq_mmq_h11_f20_spv.h"
#include "iq_mmq_h11_f21_spv.h"
#include "iq_mmq_h11_f22_spv.h"
#include "iq_mmq_h11_f23_spv.h"
#include "iq_mmq_h11_f29_spv.h"
#include "iq_mmq_h11_f42_spv.h"
#include "iq_mmq_h11_p18_spv.h"
#include "iq_mmq_h11_p20_spv.h"
#include "iq_mmq_h11_p21_spv.h"
#include "iq_mmq_h11_p22_spv.h"
#include "iq_mmq_h11_p23_spv.h"
#include "iq_mmq_h11_p42_spv.h"
#include "gdn_chunk_spv.h"
#include "gdn_chunk_prep_spv.h"
#include "gdn_chunk_prep16_spv.h"
#include "gdn_w12_spv.h"
#include "gdn_w12_16_spv.h"
#include "gdn_conv16_spv.h"
#include "qsa_prompt_attn_r_spv.h"
#include "qsa_prompt_attn_r16_spv.h"
#include "qsa_prompt_attn_rf_spv.h"
#include "qsa_prompt_attn_rf16_spv.h"
#include "pf_gemm_cm_spv.h"
#include "pf_gemm_cm256_spv.h"
#include "pf_gemm_cmg_spv.h"
#include "pf_hcd_cmg_spv.h"
#include "pf_upmix_cmg_spv.h"
#include "pf_upmix_cm_spv.h"
#include "pf_upmix_d2_spv.h"
#include "pf_hcd_cm_spv.h"
#include "pf_gemm_red_hcd_spv.h"
#include "pf_gr_w4_spv.h"
#include "pf_comb4_spv.h"
#include "pf_gemm_red_spv.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <unordered_map>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// STRATA_VK_PROFILE=1: where a decode's wall time goes inside the driver - the time spent IN vkQueueSubmit (RADV
// validates every imported host range per submit, runtime.cpp's host-import note) and in blocking fence waits,
// with the host ranges imported as shadows.  Printed once at exit; off, each wrapper is one relaxed load.
namespace strata::gpu::impl { std::mutex& queue_lock(VkQueue q); }   // below, with the runtime

namespace {
struct VkProf {
    std::atomic<unsigned long long> submit_ns{0}, submit_n{0}, submit_max_ns{0}, wait_ns{0}, wait_n{0};
    std::atomic<unsigned long long> import_bytes{0}, import_n{0};
    std::atomic<unsigned long long> gpu_ns{0}, gpu_n{0};   // GPU busy time per submitted segment (timestamps)
};
VkProf g_vkprof;
int vkprof_level() {
    static const int lv = [] { const char* e = std::getenv("STRATA_VK_PROFILE"); return e ? std::atoi(e) : 0; }();
    return lv;
}
// per-command GPU time (STRATA_VK_PROFILE=2), by shader / copy kind
std::mutex g_cmdprof_mu;
std::map<std::string, std::pair<double, unsigned long long>> g_cmdprof;   // name -> (ms, count)
bool vkprof_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_VK_PROFILE");
        const bool v = e != nullptr && e[0] != '\0' && e[0] != '0';
        if (v)
            std::atexit([] {
                const auto& p = g_vkprof;
                std::fprintf(stderr,
                             "strata vulkan profile: vkQueueSubmit %llu calls, %.1f ms total, %.3f ms mean, %.1f ms max; "
                             "fence waits %llu, %.1f ms total; host imports %llu (%.1f MiB); GPU busy %.1f ms over "
                             "%llu segments (%.3f ms mean)\n",
                             p.submit_n.load(), p.submit_ns.load() / 1e6,
                             p.submit_n.load() ? p.submit_ns.load() / 1e6 / p.submit_n.load() : 0.0,
                             p.submit_max_ns.load() / 1e6, p.wait_n.load(), p.wait_ns.load() / 1e6,
                             p.import_n.load(), p.import_bytes.load() / 1048576.0, p.gpu_ns.load() / 1e6,
                             p.gpu_n.load(), p.gpu_n.load() ? p.gpu_ns.load() / 1e6 / p.gpu_n.load() : 0.0);
                std::vector<std::pair<double, std::string>> rows;
                double tot = 0;
                for (const auto& kv : g_cmdprof) { rows.emplace_back(kv.second.first, kv.first); tot += kv.second.first; }
                std::sort(rows.rbegin(), rows.rend());
                for (size_t i = 0; i < rows.size() && i < 30; ++i) {
                    const auto& c = g_cmdprof[rows[i].second];
                    std::fprintf(stderr, "strata vulkan profile:   %-28s %10.1f ms %5.1f%%  %8llu cmds  %.3f ms mean\n",
                                 rows[i].second.c_str(), rows[i].first, tot > 0 ? 100.0 * rows[i].first / tot : 0.0,
                                 c.second, c.second ? rows[i].first / c.second : 0.0);
                }
            });
        return v;
    }();
    return on;
}
unsigned long long vkprof_now() {
    return (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
// STRATA_VK_BIND_WATCH (any value): the command buffers on the GPU, each with the fence of its latest submit.  The
// bind watch (bind_watch_cb) checks every command buffer the driver unmaps against it: one freed while its fence is
// still pending takes its upload memory (push constants, descriptor pointers) from under the GPU.
bool bind_watch_on() { static const bool v = std::getenv("STRATA_VK_BIND_WATCH") != nullptr; return v; }
std::mutex g_inflight_mu;
std::unordered_map<VkCommandBuffer, VkFence> g_inflight;
std::unordered_map<VkCommandBuffer, int> g_unmapped;   // command buffers whose memory the driver unmapped (freed)
void inflight_note(uint32_t n, const VkSubmitInfo* si, VkFence f) {
    if (!bind_watch_on()) return;
    std::lock_guard<std::mutex> lk(g_inflight_mu);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t c = 0; c < si[i].commandBufferCount; ++c) {
            const VkCommandBuffer cb = si[i].pCommandBuffers[c];
            if (g_unmapped.count(cb)) {
                std::fprintf(stderr, "vk bind-watch: *** command buffer %p is submitted after its memory was unmapped ***\n", (void*) cb);
                void* bt[32];
                const int nb = backtrace(bt, 32);
                backtrace_symbols_fd(bt, nb, 2);
            }
            if (f != VK_NULL_HANDLE) g_inflight[cb] = f;
        }
}
void unmapped_note(VkCommandBuffer cb, bool unbind) {
    std::lock_guard<std::mutex> lk(g_inflight_mu);
    if (unbind) g_unmapped[cb] = 1;
    else g_unmapped.erase(cb);
}
VkFence inflight_fence(VkCommandBuffer cb) {
    std::lock_guard<std::mutex> lk(g_inflight_mu);
    const auto it = g_inflight.find(cb);
    return it == g_inflight.end() ? VK_NULL_HANDLE : it->second;
}
void destroy_fence(VkDevice dev, VkFence f, const VkAllocationCallbacks* a) {
    if (bind_watch_on() && f != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(g_inflight_mu);
        for (auto it = g_inflight.begin(); it != g_inflight.end();) it = it->second == f ? g_inflight.erase(it) : std::next(it);
    }
    vkDestroyFence(dev, f, a);
}
VkResult vkprof_submit(VkQueue q, uint32_t n, const VkSubmitInfo* si, VkFence f) {
    inflight_note(n, si, f);   // before the submit: a free racing it is then still seen
    std::lock_guard<std::mutex> qlk(strata::gpu::impl::queue_lock(q));
    if (!vkprof_on()) return vkQueueSubmit(q, n, si, f);
    const unsigned long long t0 = vkprof_now();
    const VkResult r = vkQueueSubmit(q, n, si, f);
    const unsigned long long dt = vkprof_now() - t0;
    g_vkprof.submit_ns += dt;
    g_vkprof.submit_n += 1;
    unsigned long long m = g_vkprof.submit_max_ns.load();
    while (dt > m && !g_vkprof.submit_max_ns.compare_exchange_weak(m, dt)) {}
    return r;
}
// STRATA_VK_WAITLOG=1 (diagnostic): every host fence wait over 0.1 ms, by call stack (offsets into the module, for
// addr2line), totalled and printed at exit - who blocks the host thread.
struct WaitLog {
    std::mutex m;
    std::map<std::string, std::pair<long, double>> by;
    ~WaitLog() {
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : by) v.emplace_back(kv.second.second, kv.first + " n=" + std::to_string(kv.second.first));
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < 12; ++i)
            std::fprintf(stderr, "strata vulkan waitlog: %.1f ms %s\n", v[i].first, v[i].second.c_str());
    }
};
bool waitlog_on() {
    static const bool on = std::getenv("STRATA_VK_WAITLOG") != nullptr;
    return on;
}
WaitLog& waitlog() {
    static WaitLog w;
    return w;
}
void waitlog_add(double ms) {
    void* fr[10];
    const int k = backtrace(fr, 10);
    std::string key;
    for (int i = 2; i < k; ++i) {
        Dl_info di{};
        char b[32];
        if (dladdr(fr[i], &di) && di.dli_fbase) std::snprintf(b, sizeof b, " 0x%lx", (unsigned long) ((char*) fr[i] - (char*) di.dli_fbase));
        else std::snprintf(b, sizeof b, " ?%p", fr[i]);
        key += b;
    }
    std::lock_guard<std::mutex> lk(waitlog().m);
    auto& e = waitlog().by[key];
    e.first += 1;
    e.second += ms;
}

VkResult vkprof_wait(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t to) {
    if (waitlog_on()) {
        const auto t0 = std::chrono::steady_clock::now();
        const VkResult r = vkWaitForFences(d, n, f, all, to);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 0.1) waitlog_add(ms);
        return r;
    }
    if (!vkprof_on()) return vkWaitForFences(d, n, f, all, to);
    const unsigned long long t0 = vkprof_now();
    const VkResult r = vkWaitForFences(d, n, f, all, to);
    const unsigned long long dt = vkprof_now() - t0;
    g_vkprof.wait_ns += dt;
    g_vkprof.wait_n += 1;
    // a host thread that waited half a second for the queue: who it was (a stall behind a spinning window)
    if (dt > 500000000ull) {
        void* fr[24];
        const int k = backtrace(fr, 24);
        std::fprintf(stderr, "strata vulkan profile: a fence wait took %.1f ms from %.3f s (thread %ld):\n", dt / 1e6,
                     t0 / 1e9, (long) gettid());
        backtrace_symbols_fd(fr, k, 2);
    }
    return r;
}
// STRATA_VK_QLOG: every allocation and free of device memory, timed - to line them up with a stalled submit (the
// kernel may make later submits wait for jobs in flight when buffers come and go: see dpool_free)
bool memlog_on() {
    static const bool on = std::getenv("STRATA_VK_QLOG") != nullptr;
    return on;
}
VkResult vkprof_alloc(VkDevice d, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks* cb, VkDeviceMemory* m) {
    if (!memlog_on()) return vkAllocateMemory(d, ai, cb, m);
    const unsigned long long t0 = vkprof_now();
    const VkResult r = vkAllocateMemory(d, ai, cb, m);
    std::fprintf(stderr, "strata vulkan profile: alloc %.3f MiB type %u at %.3f s took %.3f ms (%d)\n",
                 ai->allocationSize / 1048576.0, ai->memoryTypeIndex, t0 / 1e9, (vkprof_now() - t0) / 1e6, int(r));
    return r;
}
void vkprof_free(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* cb) {
    if (memlog_on() && m != VK_NULL_HANDLE)
        std::fprintf(stderr, "strata vulkan profile: free at %.3f s\n", vkprof_now() / 1e9);
    vkFreeMemory(d, m, cb);
}
void vkprof_import(unsigned long long bytes) {
    if (!vkprof_on()) return;
    g_vkprof.import_n += 1;
    g_vkprof.import_bytes += bytes;
    std::fprintf(stderr, "strata vulkan profile: host range imported as a shadow: %.1f MiB\n", bytes / 1048576.0);
}
}  // namespace

namespace strata::gpu {

// Uppercase for the device-name matching, shared by the pure tables and the runtime.
static std::string ustr(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

thread_local Error g_last_error = kSuccess;
std::string g_init_error;   // why there is no device, worded for the device report (printed once)

namespace {
void set_last(Error e) { if (e != kSuccess) g_last_error = e; }
}  // namespace

// =========================================================================================================
// the pure selection tables - no Vulkan calls, no globals, CPU-testable (the no-GPU check runs them with no driver)
// =========================================================================================================
namespace vulkan {
namespace {

struct NameRow { const char* codename; const char* gfx; };
// Mesa RADV spells RDNA chips as codenames in deviceName ("AMD Radeon RX 6900 XT (RADV NAVI21)"); newer Mesa
// prints the gfx token directly, which gfx_from_radv_name() also handles.  The rows marked [verified] were
// verified against vulkaninfo on an RX 6900 XT and an RX 7900 XTX (Mesa RADV, 2026-11-20); the
// rest come from the Mesa source's chip tables (unverified here - an unknown chip falls back to gfx_from_pci,
// then to "", which the engine reports as "unidentified", never as a wrong gfx).
constexpr NameRow kCodenames[] = {
    {"NAVI10", "gfx1010"}, {"NAVI12", "gfx1011"}, {"NAVI14", "gfx1012"},
    {"NAVI21", "gfx1030"},                                            // RX 6800-6900 [verified: "(RADV NAVI21)"]
    {"NAVI22", "gfx1033"}, {"NAVI23", "gfx1034"}, {"YELLOW_CARP", "gfx1035"},
    {"GC_10_3_7", "gfx1036"},
    {"NAVI31", "gfx1100"}, {"NAVI32", "gfx1101"}, {"NAVI33", "gfx1102"}, {"NAVI34", "gfx1103"},
    {"MENU", "gfx1150"}, {"MENU_2", "gfx1151"},
    {"GC_10_3_6", "gfx1152"},
};
struct PciRow { uint32_t id; const char* gfx; };
// PCI-id fallback for chips whose Mesa spelling is not recognised.  0x73BF and 0x744C are the two
// test cards [verified: lspci 0x73bf = the working card printed beside deviceName "(RADV NAVI21)"; 0x744c = the second
// card whose name waits for renderD128 access].  The rest are from the kernel's amdgpu ids table and are
// marked unverified here; the fallback never invents a gfx for an id it does not list.
constexpr PciRow kPci[] = {
    {0x73BF, "gfx1030"},   // [verified] RX 6900 XT (the deviceID line printed beside the RADV NAVI21 name)
    {0x744C, "gfx1102"},   // [verified] the second card (RDNA3, RX 7600 family); name capture pending node access
    {0x73BB, "gfx1030"},   // RX 6950 XT (unverified here)
    {0x73DF, "gfx1030"},   // RX 6800/6700 XT family (unverified here)
    {0x7470, "gfx1100"},   // RX 7900 XTX (unverified here)
    {0x744E, "gfx1101"},   // RX 7800 XT / 7700 XT (unverified here)
    {0x7550, "gfx1201"},   // RX 9070 family, RDNA4 (unverified here)
};
struct CuRow { const char* pattern; int cus; };
// Compute units for the device report only - nothing in the engine divides by the value (0 tolerated).
constexpr CuRow kCus[] = {
    {"RX 6900 XT", 80}, {"RX 6950 XT", 80}, {"RX 6800 XT", 72}, {"RX 6800", 60}, {"RX 6750 XT", 50},
    {"RX 6700 XT", 40}, {"RX 6700", 40}, {"RX 6650 XT", 32}, {"RX 6600 XT", 28}, {"RX 6600", 28},
    {"RX 7900 XTX", 96}, {"RX 7900 XT", 84}, {"RX 7900 GRE", 84}, {"RX 7800 XT", 60}, {"RX 7700 XT", 54},
    {"RX 7600 XT", 32}, {"RX 7600", 32}, {"RX 9070 XT", 64}, {"RX 9070", 56},
};

}  // namespace

const char* gfx_from_radv_name(const char* device_name) {
    if (!device_name || !*device_name) return "";
    const std::string u = ustr(device_name);
    // Mesa's "(RADV <CODENAME>)" spelling: the codename is the alnum/underscore token after "(RADV ".
    if (const size_t at = u.find("(RADV "); at != std::string::npos) {
        size_t j = at + 6;
        while (j < u.size() && (std::isalnum(static_cast<unsigned char>(u[j])) || u[j] == '_')) ++j;
        const std::string code = u.substr(at + 6, j - (at + 6));
        for (const auto& r : kCodenames)
            if (code == r.codename) return r.gfx;
    }
    // a "gfxNNNN" token wherever a newer Mesa put it: exactly four digits, else it is not a gfx token.
    for (size_t i = 0; i + 3 <= u.size(); ++i) {
        if (u.compare(i, 3, "GFX") != 0) continue;
        size_t j = i + 3;
        while (j < u.size() && std::isdigit(static_cast<unsigned char>(u[j]))) ++j;
        if (j - (i + 3) == 4) {   // the scan consumed every digit, so the run is exactly four (no fifth)
            static thread_local std::string out;
            out = "gfx" + u.substr(i + 3, 4);
            return out.c_str();
        }
        i = j;
    }
    return "";
}

const char* gfx_from_pci(uint32_t device_id) {
    for (const auto& r : kPci)
        if (device_id == r.id) return r.gfx;
    return "";
}

int cu_count_for_name(const char* device_name) {
    if (!device_name) return 0;
    const std::string u = ustr(device_name);
    for (const auto& r : kCus)
        if (u.find(ustr(r.pattern)) != std::string::npos) return r.cus;
    return 0;
}

bool is_hardware_device(uint32_t vendor_id, uint32_t /*device_id*/, const char* /*device_name*/,
                        const char* driver_name, bool has_drm_render_node) {
    // The gate the test machines' captures forced: llvmpipe enumerates next to the Radeons on every test
    // machine (it has no DRM render node) and would silently "pass" every numeric gate without ever touching
    // hardware.  Vendor and driver are checked too because this backend is AMD/RADV by scope: a DRM node
    // driven by something else (panvk, a passed-through foreign node) is out.
    if (!has_drm_render_node) return false;
    if (vendor_id != 0x1002) return false;
    if (!driver_name) return false;
    return ustr(driver_name).find("RADV") != std::string::npos;
}

uint32_t declared_subgroup_size(const void* spv_words, size_t bytes) {
    const uint32_t* w = static_cast<const uint32_t*>(spv_words);
    if (!w || bytes < 20 || (bytes & 3u)) return 0;
    if (w[0] != 0x07230203u) return 0;   // SPIR-V magic
    const size_t n = bytes / 4;
    for (size_t i = 5; i + 1 <= n;) {
        const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n) return 0;   // malformed: treat as "not declared"
        // OpExecutionMode (16): words are <opcode word>, <entry point id>, <mode>, <operands...>; a subgroup pin
        // is the core ExecutionMode SubgroupSize = 35 with its size literal.  RequiredSubgroupSize (44) is an
        // OpExecutionModeId whose operand is an id reference, not a literal, and is deliberately not resolved
        // here: glslc's GLSL front end cannot spell either form (verified on this SDK), so a non-zero answer
        // can only come from a hand-authored module and must then be checked against the host-side pin on purpose.
        if (op == 16 /*OpExecutionMode*/ && wc >= 4 && w[i + 2] == 35 /*SubgroupSize*/)
            return w[i + 3];
        i += wc;
    }
    return 0;
}

}  // namespace vulkan

// vulkan.hpp declares `using Pipeline = struct PipelineImpl*` INSIDE namespace vulkan, so the definition of
// that handle type must live there as well; the runtime stores one PipelineImpl per registry slot.
namespace vulkan {
struct PipelineImpl {
    VkPipeline p = VK_NULL_HANDLE;
    int shader = -1;      // the module actually compiled in (after dot4 selection)
    int family = -1;
};
}  // namespace vulkan

namespace impl {

// =========================================================================================================
// the shader registry (the kernel set, embedded SPIR-V from shaders/)
// =========================================================================================================

struct ShaderEntry {
    const char* name; const char* base; const unsigned char* spv; uint32_t bytes; bool dot4; uint32_t pin;
    uint32_t local;   // the .comp's local_size_x (y/z are 1 in every module)
    uint32_t needs = 0;   // kNeedCm*: device features the module's SPIR-V declares (ensure_module_pipeline refuses it without)
};
// a module on cooperative matrices (VK_KHR_cooperative_matrix, 16x16x16 at subgroup scope): its operand types
constexpr uint32_t kNeedCmS8 = 1u, kNeedCmF16 = 2u;
// pin = the value carried in VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT (0 = no pin).  The GEMVs
// and the reduce pin 32 (the reduce-width rule: their reductions use gl_SubgroupOp, and the tests
// compare against a CPU reference that assumes the 32-lane wave the RDNA targets run).  sampler_shared is
// wave-agnostic by construction (gl_SubgroupID / gl_NumSubgroups) and moe_sum reduces nothing, so neither
// pins; poison fills independent words.
constexpr ShaderEntry kShaders[] = {
    {"poison_fill", "poison_fill", poison_fill_spv, sizeof(poison_fill_spv), false, 0, 256},
    {"gemv_q8_0", "gemv_q8_0", gemv_q8_0_spv, sizeof(gemv_q8_0_spv), false, 32, 32},
    {"gemv_q8_0_dot4", "gemv_q8_0", gemv_q8_0_dot4_spv, sizeof(gemv_q8_0_dot4_spv), true, 32, 32},
    {"gemv_q8_1", "gemv_q8_1", gemv_q8_1_spv, sizeof(gemv_q8_1_spv), false, 32, 32},
    {"gemv_q8_1_dot4", "gemv_q8_1", gemv_q8_1_dot4_spv, sizeof(gemv_q8_1_dot4_spv), true, 32, 32},
    {"subgroup_reduce", "subgroup_reduce", subgroup_reduce_spv, sizeof(subgroup_reduce_spv), false, 32, 32},
    {"sampler_shared", "sampler_shared", sampler_shared_spv, sizeof(sampler_shared_spv), false, 0, 64},
    {"moe_sum", "moe_sum", moe_sum_spv, sizeof(moe_sum_spv), false, 0, 64},
    // Weight staging: one module each for the i32 handoff copy (with its unless / wait-doorbell
    // push flags), the f32 handoff copy (with its or-zero flag), and the verify-window row copy.  None uses a
    // subgroup operation, so none pins; src is volatile-mapped host memory, dst device memory, flags u32.
    {"copy_i32_mapped", "copy_i32_mapped", copy_i32_mapped_spv, sizeof(copy_i32_mapped_spv), false, 0, 128},
    {"copy_f32_mapped", "copy_f32_mapped", copy_f32_mapped_spv, sizeof(copy_f32_mapped_spv), false, 0, 256},
    {"copy_rows_mapped", "copy_rows_mapped", copy_rows_mapped_spv, sizeof(copy_rows_mapped_spv), false, 0, 128},
    {"copy_indexed", "copy_indexed", copy_indexed_spv, sizeof(copy_indexed_spv), false, 0, 256},
    // The blob gather walks u64 address tables (GL_EXT_buffer_reference); no subgroup ops.  The control
    // vector's block reduction mirrors CUDA's warp shuffles lane-for-lane, so it PINS 32: on a wave64-capable
    // device an unpinned 256-thread workgroup could run as four 64-lane subgroups and reduce the wrong tree.
    {"fetch_blobs", "fetch_blobs", fetch_blobs_spv, sizeof(fetch_blobs_spv), false, 0, 256},
    {"cvec_apply", "cvec_apply", cvec_apply_spv, sizeof(cvec_apply_spv), false, 32, 256},
    // I-quant dots: one thread per vec_dot, pure scalar integer work, no subgroup operation,
    // so no pin.  The bit-exactness gate is the golden digest test, not the wave size.
    {"iq_dots", "iq_dots", iq_dots_spv, sizeof(iq_dots_spv), false, 0, 256},
    // native_expert_grouped (iq_kernels.cu's canonical path): gate/up rows, SwiGLU + q8_1, down rows.  Each
    // reduces 32 dots with CUDA's warp_sum (a 32-lane xor tree) and the q8_1 pass reduces 32 activations the
    // same way, so all three PIN 32: on a wave64 device an unpinned workgroup would reduce a 64-lane tree.
    {"iq_gu", "iq_gu", iq_gu_spv, sizeof(iq_gu_spv), false, 32, 256},
    {"swiglu_q8_1", "swiglu_q8_1", swiglu_q8_1_spv, sizeof(swiglu_q8_1_spv), false, 32, 256},
    {"exp_args", "exp_args", exp_args_spv, sizeof(exp_args_spv), false, 0, 1},   // the experts' indirect dispatch arguments
#if defined(STRATA_HAVE_Q4S)
    // the Qwen4 .strata (Q4S) experts: subgroup sums of 32 lanes and the FWHT's 32-lane butterflies, so all PIN 32
    {"q4s_gemv", "q4s_gemv", q4s_gemv_spv, sizeof(q4s_gemv_spv), false, 32, 256},
    {"q4s_gemv_dn", "q4s_gemv_dn", q4s_gemv_dn_spv, sizeof(q4s_gemv_dn_spv), false, 32, 256},   // q4s_gemv.comp -DQ4S_DN=1
    {"q4s_act", "q4s_act", q4s_act_spv, sizeof(q4s_act_spv), false, 32, 256},
    {"q4s_fwht", "q4s_fwht", q4s_fwht_spv, sizeof(q4s_fwht_spv), false, 32, 256},   // q4s_act.comp -DQ4S_FWHT=1
    {"q4s_act_t", "q4s_act_t", q4s_act_t_spv, sizeof(q4s_act_t_spv), false, 32, 256},   // q4s_act.comp -DQ4S_ACT_TILES=1
    // the prompt's Q4S experts on the FP16 matrix cores (nc_mm.comp's tile)
    {"q4s_mm", "q4s_mm", q4s_mm_spv, sizeof(q4s_mm_spv), false, 32, 256, kNeedCmF16},
    {"q4s_mm_dn", "q4s_mm_dn", q4s_mm_dn_spv, sizeof(q4s_mm_dn_spv), false, 32, 256, kNeedCmF16},   // q4s_mm.comp -DQ4S_DN=1
    {"q4s_mm_d2", "q4s_mm_d2", q4s_mm_d2_spv, sizeof(q4s_mm_d2_spv), false, 32, 256},   // FP16 dot2 (VALVE): RDNA2
    {"q4s_mm_d2_dn", "q4s_mm_d2_dn", q4s_mm_d2_dn_spv, sizeof(q4s_mm_d2_dn_spv), false, 32, 256},   // q4s_mm_d2.comp -DQ4S_DN=1
    // HIP's k_q4s_hw arithmetic (exact integer weights, a row scale per 64-value group) on iq_mmq_h11's tile
    {"q4s_mm2", "q4s_mm2", q4s_mm2_spv, sizeof(q4s_mm2_spv), false, 32, 256, kNeedCmF16},
    {"q4s_mm2_dn", "q4s_mm2_dn", q4s_mm2_dn_spv, sizeof(q4s_mm2_dn_spv), false, 32, 256, kNeedCmF16},   // q4s_mm2.comp -DQ4S_DN=1
    // the same with each weight times its row scale in FP16 (iq_mmq_h11's arithmetic) and 128-entry tiles
    {"q4s_mm2f", "q4s_mm2f", q4s_mm2f_spv, sizeof(q4s_mm2f_spv), false, 32, 256, kNeedCmF16},   // q4s_mm2.comp -DQ4S_FOLD=1
    {"q4s_mm2f_dn", "q4s_mm2f_dn", q4s_mm2f_dn_spv, sizeof(q4s_mm2f_dn_spv), false, 32, 256, kNeedCmF16},   // -DQ4S_CFG=3
#endif
    // HIP's RDNA hyper-connection read (rdna_gr.cu): its butterflies are 32-lane xor trees, so both PIN 32
    {"rdna_gr", "rdna_gr", rdna_gr_spv, sizeof(rdna_gr_spv), false, 32, 256},
    {"rdna_gr_up", "rdna_gr_up", rdna_gr_up_spv, sizeof(rdna_gr_up_spv), false, 32, 256},   // rdna_gr.comp -DRDNA_GR_UP=1
    {"iq_gu_ed", "iq_gu_ed", iq_gu_ed_spv, sizeof(iq_gu_ed_spv), false, 32, 256},   // iq_gu.comp -DIQ_GU_ED=1
    {"iq_gu_gs", "iq_gu_gs", iq_gu_gs_spv, sizeof(iq_gu_gs_spv), false, 32, 256},   // iq_gu.comp -DIQ_GU_GS=1
    {"iq_down_f42", "iq_down_f42", iq_down_f42_spv, sizeof(iq_down_f42_spv), false, 32, 256},   // iq_down.comp -DIQ_FMT=42
    {"iq_down_gs", "iq_down_gs", iq_down_gs_spv, sizeof(iq_down_gs_spv), false, 32, 256},   // iq_down.comp -DIQ_DOWN_GS=1
    {"iq_down", "iq_down", iq_down_spv, sizeof(iq_down_spv), false, 32, 256},
    // the prompt's expert groups as int8 tiles (engine/experts.cpp's native_expert_i8): no subgroup operation
    {"iq_mmq", "iq_mmq", iq_mmq_spv, sizeof(iq_mmq_spv), false, 0, 256},
    {"iq_mmq_big", "iq_mmq_big", iq_mmq_big_spv, sizeof(iq_mmq_big_spv), false, 0, 128},   // iq_mmq.comp -DMMQ_BIG=1
    // Token embedding (iq_kernels.cu's embed_rows_kernel / iq_dequant_f32): one 256-value block a workgroup,
    // no subgroup operation, so no pin.
    {"embed_rows", "embed_rows", embed_rows_spv, sizeof(embed_rows_spv), false, 0, 32},
    // native_quantize_q8_1 + single-column native_mmvq (the dense GEMV seam): the q8_1 amax/sum butterflies
    // and the row reduction are CUDA's 32-lane xor trees, so it pins 32 like the expert rows.
    {"mmvq", "mmvq", mmvq_spv, sizeof(mmvq_spv), false, 32, 256},
    {"mmvq_lds", "mmvq_lds", mmvq_lds_spv, sizeof(mmvq_lds_spv), false, 32, 256},   // mmvq.comp -DMMVQ_LDS=1
    {"mmvq_multi", "mmvq_multi", mmvq_multi_spv, sizeof(mmvq_multi_spv), false, 32, 256},   // mmvq.comp -DMMVQ_MULTI=8: 8 columns
    {"mmvq_m1", "mmvq_m1", mmvq_m1_spv, sizeof(mmvq_m1_spv), false, 32, 256},                 // -DMMVQ_MULTI=1, 2, 4
    {"mmvq_m2", "mmvq_m2", mmvq_m2_spv, sizeof(mmvq_m2_spv), false, 32, 256},
    {"mmvq_m4", "mmvq_m4", mmvq_m4_spv, sizeof(mmvq_m4_spv), false, 32, 256},
    {"mmvq_m3", "mmvq_m3", mmvq_m3_spv, sizeof(mmvq_m3_spv), false, 32, 256},
    {"mmvq_m5", "mmvq_m5", mmvq_m5_spv, sizeof(mmvq_m5_spv), false, 32, 256},
    {"mmvq_m6", "mmvq_m6", mmvq_m6_spv, sizeof(mmvq_m6_spv), false, 32, 256},
    // Elementwise (kernels/elementwise.cu, verify_kernels.cu): independent words, no reduction, no subgroup
    // operation - and silu is in float64, so a device without shaderFloat64 refuses that one at pipeline time.
    {"elementwise", "elementwise", elementwise_spv, sizeof(elementwise_spv), false, 0, 256},
    {"silu", "silu", silu_spv, sizeof(silu_spv), false, 0, 256},
    // rms_norm_weighted: one warp per row with CUDA's 16,8,4,2,1 shfl_down tree, so it PINS 32.
    {"rms_norm", "rms_norm", rms_norm_spv, sizeof(rms_norm_spv), false, 32, 256},
    // QSA norms (native_qsa.cu): warp xor trees over a block of 256 or 1024 threads, pinned 32 for the same
    // reason.  The block size is a push constant, so one module serves both of native_qsa.cu's shapes.
    {"norm_qsa", "norm_qsa", norm_qsa_spv, sizeof(norm_qsa_spv), false, 32, 1024},
    // Rotations (rope.cu, native_rope.cu): one thread per row / per pair, no subgroup operation, so no pin.
    // norm_rope reduces the row before rotating it (one warp xor tree and its leader stage), so it PINS 32.
    {"rope_neox", "rope_neox", rope_neox_spv, sizeof(rope_neox_spv), false, 0, 128},
    {"native_rope", "native_rope", native_rope_spv, sizeof(native_rope_spv), false, 0, 128},
    {"norm_rope", "norm_rope", norm_rope_spv, sizeof(norm_rope_spv), false, 32, 256},
    // KV int8 append/gather (kv_q8.cu): one workgroup per KV head for the writer, one invocation per 4
    // values for the reader.  No subgroup operation (the reduction and the 4-code pack are shared-memory), so
    // no pin; the 4-byte pack stays inside a subgroup at either wave size.
    {"kv_q8", "kv_q8", kv_q8_spv, sizeof(kv_q8_spv), false, 0, 256},
    // q4_0 KV (kv_q4.cu): the writer's tie-broken amax is CUDA's 32-lane XOR butterfly and the reader's
    // four-value groups divide 32, so it PINS 32.  fwht256 is one warp per row of 256, the same butterfly.
    {"kv_q4", "kv_q4", kv_q4_spv, sizeof(kv_q4_spv), false, 32, 256},
    {"fwht256", "fwht256", fwht256_spv, sizeof(fwht256_spv), false, 32, 32},
    // Window/selection/gates/indexer: window_ids has no reduction (no pin); qsa_index reduces doubles with
    // CUDA's 32-lane tree and the indexer's two RMS sums are 32-lane trees, so those two PINS 32.  qsa_gate's
    // double sigmoid needs shaderFloat64 (the pipeline refuses a device without it).
    {"window_ids", "window_ids", window_ids_spv, sizeof(window_ids_spv), false, 0, 256},
    {"qsa_index", "qsa_index", qsa_index_spv, sizeof(qsa_index_spv), false, 32, 128},
    {"qsa_gate", "qsa_gate", qsa_gate_spv, sizeof(qsa_gate_spv), false, 0, 256},
    // QSA top-k selection: one 256-thread block, shared-memory scans, no subgroup operation - not pinned.
    {"qsa_topk", "qsa_topk", qsa_topk_spv, sizeof(qsa_topk_spv), false, 0, 256},
    {"indexer_append", "indexer_append", indexer_append_spv, sizeof(indexer_append_spv), false, 32, 256},
    // Decode attention: the chunk kernel and the merge share one module (two modes); every reduction is
    // CUDA's 32-lane XOR tree, so it PINS 32.
    {"qsa_decode_attn", "qsa_decode_attn", qsa_decode_attn_spv, sizeof(qsa_decode_attn_spv), false, 32, 256},
    // Ring table: `table[b] = b % n_slots`, an integer map with no reduction, so no pin.
    {"kv_ring_table", "kv_ring_table", kv_ring_table_spv, sizeof(kv_ring_table_spv), false, 0, 256},
    // GDN: conv+L2's warp sum, the alpha/beta dot and the step's state/RMS reductions are CUDA's 32-lane
    // XOR trees, so all three PIN 32.  The step is CUDA's 512-thread block (128 columns x 4 row groups).
    {"fused_gdn_conv_l2", "fused_gdn_conv_l2", fused_gdn_conv_l2_spv, sizeof(fused_gdn_conv_l2_spv), false, 32, 128},
    {"fused_gdn_ab", "fused_gdn_ab", fused_gdn_ab_spv, sizeof(fused_gdn_ab_spv), false, 32, 256},
    {"fused_gdn_step_norm", "fused_gdn_step_norm", fused_gdn_step_norm_spv, sizeof(fused_gdn_step_norm_spv), false,
     32, 512},
    // The unfused hyper-connection: bf16_gemv's row reduction is CUDA's 32-lane XOR tree (the same
    // `mmvf_warp_sum` the expert rows use), so it PINS 32; the three post-ops are elementwise maps, no pin.
    // bf16_gemv's block size is a push constant (mmvf_block_size), so the module is 256 wide and told which.
    {"bf16_gemv", "bf16_gemv", bf16_gemv_spv, sizeof(bf16_gemv_spv), false, 32, 256},
    {"gr_down_silu", "gr_down_silu", gr_down_silu_spv, sizeof(gr_down_silu_spv), false, 0, 256},
    {"gr_pre_gated", "gr_pre_gated", gr_pre_gated_spv, sizeof(gr_pre_gated_spv), false, 0, 256},
    {"gr_post", "gr_post", gr_post_spv, sizeof(gr_post_spv), false, 0, 256},
    // The PLE block: ple_gate is SUM_ROWS' shape (512 threads, 8 accumulators each, CUDA's 32-lane xor tree
    // and sixteen leaders), so it PINS 32; the rest are elementwise maps with no subgroup operation.  ple_legacy's
    // mode 1 requires shaderFloat64 (the legacy BF16xBF16 dot accumulates in double), as CUDA's kernel does.
    {"ple_gate", "ple_gate", ple_gate_spv, sizeof(ple_gate_spv), false, 32, 512},
    {"ple_broadcast", "ple_broadcast", ple_broadcast_spv, sizeof(ple_broadcast_spv), false, 0, 256},
    {"ple_conv", "ple_conv", ple_conv_spv, sizeof(ple_conv_spv), false, 0, 256},
    {"ple_history", "ple_history", ple_history_spv, sizeof(ple_history_spv), false, 0, 256},
    {"ple_legacy", "ple_legacy", ple_legacy_spv, sizeof(ple_legacy_spv), false, 0, 256},
    {"ple_iq4nl", "ple_iq4nl", ple_iq4nl_spv, sizeof(ple_iq4nl_spv), false, 0, 256},
    // The MoE block: the router's every reduction is CUDA's 32-lane xor tree, so it PINS 32 (the CUDA launch
    // is dim3(32,8), flattened here to 256 with subgroup 0 working).  shexp's double reduction is shared-memory
    // (this front-end has no 64-bit shuffle), so it does not pin; the rest are maps.
    {"router_top", "router_top", router_top_spv, sizeof(router_top_spv), false, 32, 256},
    // router_top10.cu's generic router (Qwen4-35B-A3B's 256 / 8 on the q4_lite build): its reductions are shared-memory
    // trees over 256 threads (double, no 64-bit shuffle here), so it pins nothing
    {"router_generic", "router_generic", router_generic_spv, sizeof(router_generic_spv), false, 0, 256},
    {"router_generic_fast", "router_generic_fast", router_generic_fast_spv, sizeof(router_generic_fast_spv), false, 32, 256},
    {"shexp", "shexp", shexp_spv, sizeof(shexp_spv), false, 0, 256},
    {"moe_combine", "moe_combine", moe_combine_spv, sizeof(moe_combine_spv), false, 0, 256},
    {"bf16_bulk", "bf16_bulk", bf16_bulk_spv, sizeof(bf16_bulk_spv), false, 0, 256},
    {"gr_dequant_q8_0", "gr_dequant_q8_0", gr_dequant_q8_0_spv, sizeof(gr_dequant_q8_0_spv), false, 0, 256},
    {"doorbell", "doorbell", doorbell_spv, sizeof(doorbell_spv), false, 0, 256},
    // The greedy pick: two 32-lane down-shuffle reductions, so it PINS 32, at CUDA's 1,024-thread block.
    {"sampler_greedy", "sampler_greedy", sampler_greedy_spv, sizeof(sampler_greedy_spv), false, 32, 1024},
    // sampler.cu's split sampled path (sampler_split.comp): warp argmax rounds, list merges and the tail are 32-lane code
    {"sampler_split", "sampler_split", sampler_split_spv, sizeof(sampler_split_spv), false, 32, 128},
    {"sampler_split_merge", "sampler_split_merge", sampler_split_merge_spv, sizeof(sampler_split_merge_spv), false, 32, 32},
    // HIP's gfx11 hyper-connection read from the Q8_0 copies (gr_q8.comp): 32-lane transposed butterflies, so PIN 32
    {"gr_q8", "gr_q8", gr_q8_spv, sizeof(gr_q8_spv), false, 32, 256},
    {"gr_q8_down_p1", "gr_q8_down_p1", gr_q8_down_p1_spv, sizeof(gr_q8_down_p1_spv), false, 32, 256},
    {"gr_q8_down_p2", "gr_q8_down_p2", gr_q8_down_p2_spv, sizeof(gr_q8_down_p2_spv), false, 32, 256},
    {"gr_q8_down_p4", "gr_q8_down_p4", gr_q8_down_p4_spv, sizeof(gr_q8_down_p4_spv), false, 32, 256},
    {"gr_q8_up_p1", "gr_q8_up_p1", gr_q8_up_p1_spv, sizeof(gr_q8_up_p1_spv), false, 32, 256},
    {"gr_q8_up_p2", "gr_q8_up_p2", gr_q8_up_p2_spv, sizeof(gr_q8_up_p2_spv), false, 32, 256},
    {"gr_q8_up_p4", "gr_q8_up_p4", gr_q8_up_p4_spv, sizeof(gr_q8_up_p4_spv), false, 32, 256},
    {"gr_q8_up_p8", "gr_q8_up_p8", gr_q8_up_p8_spv, sizeof(gr_q8_up_p8_spv), false, 32, 256},
    {"gr_q8_mid", "gr_q8_mid", gr_q8_mid_spv, sizeof(gr_q8_mid_spv), false, 32, 256},
    {"bf16_gemv_multi", "bf16_gemv_multi", bf16_gemv_multi_spv, sizeof(bf16_gemv_multi_spv), false, 32, 256},   // bf16_gemv.comp -DBF16_MULTI=1
    // kv_stream.cu (kv_stream.comp): the resolve is 32 subgroups of 32 (its block scan), so all PIN 32
    {"kv_stream", "kv_stream", kv_stream_spv, sizeof(kv_stream_spv), false, 32, 256},
    {"kv_stream_reset", "kv_stream_reset", kv_stream_reset_spv, sizeof(kv_stream_reset_spv), false, 32, 256},
    {"kv_stream_resolve", "kv_stream_resolve", kv_stream_resolve_spv, sizeof(kv_stream_resolve_spv), false, 32, 1024},
    {"kv_stream_copy", "kv_stream_copy", kv_stream_copy_spv, sizeof(kv_stream_copy_spv), false, 32, 128},
    // The expert-cache hit path: the S2 row warps reduce with CUDA's 32-lane tree (PIN 32); the hit
    // bookkeeping is a serial select and an elementwise add (no pin).
    {"s2_expert", "s2_expert", s2_expert_spv, sizeof(s2_expert_spv), false, 32, 256},
    {"moe_hit", "moe_hit", moe_hit_spv, sizeof(moe_hit_spv), false, 0, 256},
    // The prompt chunk's small kernels: conversions, copies, a row gather and the Q2 blob dequantizer.
    // Elementwise maps and copies, no subgroup operation, so no pin.
    {"pf_convert", "pf_convert", pf_convert_spv, sizeof(pf_convert_spv), false, 0, 256},
    {"fused_group", "fused_group", fused_group_spv, sizeof(fused_group_spv), false, 0, 256},
    // The prompt GEMM: 16x64 a workgroup with the k axis in shared-memory steps; no subgroup operation
    // (the accumulate is per thread in FP32, in k order), so no pin.
    {"pf_gemm", "pf_gemm", pf_gemm_spv, sizeof(pf_gemm_spv), false, 0, 256},
    // pf_gemm's TILE shape with a 128 x 128 tile (8 x 8 a thread) for a card without float16 matrices: the same k order
    {"pf_gemm_big", "pf_gemm_big", pf_gemm_big_spv, sizeof(pf_gemm_big_spv), false, 32, 256},   // wave32: 2-7% on the 6900 XT
    {"pf_gemm_big_d2", "pf_gemm_big_d2", pf_gemm_big_d2_spv, sizeof(pf_gemm_big_d2_spv), false, 32, 256},   // FP16 dot2 (VALVE)
    // The batched hyper-connection: gr_norm's block sum is CUDA's warp tree + leaders (a 32-lane xor
    // tree), so it PINS 32; the rest are elementwise maps.
    {"pf_gr", "pf_gr", pf_gr_spv, sizeof(pf_gr_spv), false, 32, 256},
    {"pf_gr_w4", "pf_gr", pf_gr_w4_spv, sizeof(pf_gr_w4_spv), false, 32, 256},   // -DGRW4=1: gr_write_norm_rs's 16-byte form
    {"pf_comb4", "pf_comb4", pf_comb4_spv, sizeof(pf_comb4_spv), false, 0, 256},   // moe_combine on 16-byte rows (no subgroup operation)
    // The prompt's weight dequantizer: one thread a 32-element group, a byte-wise decode, no subgroup operation.
    {"pf_dequant", "pf_dequant", pf_dequant_spv, sizeof(pf_dequant_spv), false, 0, 256},
    // The PLE's batched kernels: elementwise maps and a per-channel history walk, no subgroup operation.
    {"pf_ple", "pf_ple", pf_ple_spv, sizeof(pf_ple_spv), false, 0, 256},
    // The GDN chunk: gdn_l2_kernel's reduction is a 32-lane xor tree + four partials, so it PINS 32.
    {"pf_gdn", "pf_gdn", pf_gdn_spv, sizeof(pf_gdn_spv), false, 32, 128},
    // The prompt's KV append: its 64-value max is the xor tree over half a 32-lane subgroup, so it PINS 32.
    {"pf_kv_append", "pf_kv_append", pf_kv_append_spv, sizeof(pf_kv_append_spv), false, 32, 256},
    // The prompt's MoE: the router's warp trees and the centroid tree PINS 32.
    {"pf_moe", "pf_moe", pf_moe_spv, sizeof(pf_moe_spv), false, 32, 256},
    // The rest of the prompt's QSA layer: block_sum is the xor tree over 32-lane warps, so it PINS 32.
    {"pf_qsa", "pf_qsa", pf_qsa_spv, sizeof(pf_qsa_spv), false, 32, 256},
    // The prompt's IQ dequantizer: no subgroup operation, so it does not pin; 32 threads a 256-value superblock.
    {"pf_iq_dequant", "pf_iq_dequant", pf_iq_dequant_spv, sizeof(pf_iq_dequant_spv), false, 0, 32},
    // The prompt's selection: the score's dot is the 32-lane xor tree, so it PINS 32.
    {"qsa_block", "qsa_block", qsa_block_spv, sizeof(qsa_block_spv), false, 32, 256},
    {"qsa_score_t", "qsa_score_t", qsa_score_t_spv, sizeof(qsa_score_t_spv), false, 32, 256},
    // The fused hyper-connection read: warp xor trees, PINS 32; its `xn` is the module's 41 KB shared array.
    {"fused_gr_read", "fused_gr_read", fused_gr_read_spv, sizeof(fused_gr_read_spv), false, 32, 256},
    // The verify window's small kernels: copies and gathers, no subgroup operations, so no pin.
    {"vw_small", "vw_small", vw_small_spv, sizeof(vw_small_spv), false, 0, 256},
    {"mtp_small", "mtp_small", mtp_small_spv, sizeof(mtp_small_spv), false, 0, 256},
    {"df2_gemm", "df2_gemm", df2_gemm_spv, sizeof(df2_gemm_spv), false, 32, 64},
    {"df2_gemm_q4r1", "df2_gemm_q4r1", df2_gemm_q4r1_spv, sizeof(df2_gemm_q4r1_spv), false, 32, 32},
    {"df2_gemm_q8r1", "df2_gemm_q8r1", df2_gemm_q8r1_spv, sizeof(df2_gemm_q8r1_spv), false, 32, 128},
    {"df2_gemm_q8r2", "df2_gemm_q8r2", df2_gemm_q8r2_spv, sizeof(df2_gemm_q8r2_spv), false, 32, 256},
    {"df2_gemm_q8r4", "df2_gemm_q8r4", df2_gemm_q8r4_spv, sizeof(df2_gemm_q8r4_spv), false, 32, 128},
    {"df2_small", "df2_small", df2_small_spv, sizeof(df2_small_spv), false, 32, 256},
    {"df2_small_m0", "df2_small_m0", df2_small_m0_spv, sizeof(df2_small_m0_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=0
    {"df2_small_m1", "df2_small_m1", df2_small_m1_spv, sizeof(df2_small_m1_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=1
    {"df2_small_m2", "df2_small_m2", df2_small_m2_spv, sizeof(df2_small_m2_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=2
    {"df2_small_m3", "df2_small_m3", df2_small_m3_spv, sizeof(df2_small_m3_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=3
    {"df2_small_m4", "df2_small_m4", df2_small_m4_spv, sizeof(df2_small_m4_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=4
    {"df2_small_m5", "df2_small_m5", df2_small_m5_spv, sizeof(df2_small_m5_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=5
    {"df2_small_m6", "df2_small_m6", df2_small_m6_spv, sizeof(df2_small_m6_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=6
    {"df2_small_m7", "df2_small_m7", df2_small_m7_spv, sizeof(df2_small_m7_spv), false, 32, 256},   // df2_small.comp -DDF2_SMALL_MODE=7
    {"df2_topk", "df2_topk", df2_topk_spv, sizeof(df2_topk_spv), false, 32, 256},
    {"df2_attn", "df2_attn", df2_attn_spv, sizeof(df2_attn_spv), false, 32, 128},
    {"df2_attn_f16", "df2_attn_f16", df2_attn_f16_spv, sizeof(df2_attn_f16_spv), false, 32, 128},
    // The verify window's GDN: the block's L2 is the 32-lane xor tree, so it PINS 32.
    {"vw_gdn", "vw_gdn", vw_gdn_spv, sizeof(vw_gdn_spv), false, 32, 128},
    // The verify window's recurrence: the same 32-lane trees, PINS 32.
    {"vw_gdn_step", "vw_gdn_step", vw_gdn_step_spv, sizeof(vw_gdn_step_spv), false, 32, 512},
    {"row_top_prob", "row_top_prob", row_top_prob_spv, sizeof(row_top_prob_spv), false, 32, 1024},
    {"logits_nonfinite", "logits_nonfinite", logits_nonfinite_spv, sizeof(logits_nonfinite_spv), false, 0, 256},
    {"df2_tap", "df2_tap", df2_tap_spv, sizeof(df2_tap_spv), false, 0, 256},
    // A probe (a test's, not the engine's): one thread, no subgroup operation, so no pin.
    {"hostmap_probe", "hostmap_probe", hostmap_probe_spv, sizeof(hostmap_probe_spv), false, 0, 1},
    // the i-quant dots' hardware-dot4 twins (shaders/iq_dots_impl.glsl, -DSTRATA_DOT4_HW=1): ensure_module_pipeline
    // compiles a twin in its generic module's slot when the device enabled VK_KHR_shader_integer_dot_product.  At
    // the END of the table: kFamilies indexes the entries above by position.
    {"wait_spin", "wait_spin", wait_spin_spv, sizeof(wait_spin_spv), false, 0, 1},
    {"wait_spin_atomic", "wait_spin_atomic", wait_spin_atomic_spv, sizeof(wait_spin_atomic_spv), false, 0, 1},
    // STRATA_VERIFY_PROFILE's stage stamps: the device clock (VK_KHR_shader_clock); refused where it is not enabled
    {"gpu_stamp", "gpu_stamp", gpu_stamp_spv, sizeof(gpu_stamp_spv), false, 0, 1},
    {"iq_gu_dot4", "iq_gu", iq_gu_dot4_spv, sizeof(iq_gu_dot4_spv), true, 32, 256},
    {"iq_down_dot4", "iq_down", iq_down_dot4_spv, sizeof(iq_down_dot4_spv), true, 32, 256},
    {"iq_mmq_dot4", "iq_mmq", iq_mmq_dot4_spv, sizeof(iq_mmq_dot4_spv), true, 0, 256},
    {"iq_mmq_big_dot4", "iq_mmq_big", iq_mmq_big_dot4_spv, sizeof(iq_mmq_big_dot4_spv), true, 0, 128},
    {"mmvq_dot4", "mmvq", mmvq_dot4_spv, sizeof(mmvq_dot4_spv), true, 32, 256},
    {"mmvq_lds_dot4", "mmvq_lds", mmvq_lds_dot4_spv, sizeof(mmvq_lds_dot4_spv), true, 32, 256},
    {"mmvq_multi_dot4", "mmvq_multi", mmvq_multi_dot4_spv, sizeof(mmvq_multi_dot4_spv), true, 32, 256},
    {"mmvq_m1_dot4", "mmvq_m1", mmvq_m1_dot4_spv, sizeof(mmvq_m1_dot4_spv), true, 32, 256},
    {"mmvq_m2_dot4", "mmvq_m2", mmvq_m2_dot4_spv, sizeof(mmvq_m2_dot4_spv), true, 32, 256},
    {"mmvq_m4_dot4", "mmvq_m4", mmvq_m4_dot4_spv, sizeof(mmvq_m4_dot4_spv), true, 32, 256},
    {"mmvq_m3_dot4", "mmvq_m3", mmvq_m3_dot4_spv, sizeof(mmvq_m3_dot4_spv), true, 32, 256},
    {"mmvq_m5_dot4", "mmvq_m5", mmvq_m5_dot4_spv, sizeof(mmvq_m5_dot4_spv), true, 32, 256},
    {"mmvq_m6_dot4", "mmvq_m6", mmvq_m6_dot4_spv, sizeof(mmvq_m6_dot4_spv), true, 32, 256},
    {"iq_dots_dot4", "iq_dots", iq_dots_dot4_spv, sizeof(iq_dots_dot4_spv), true, 0, 256},
    {"embed_rows_dot4", "embed_rows", embed_rows_dot4_spv, sizeof(embed_rows_dot4_spv), true, 0, 32},
    {"df2_gemm_dot4", "df2_gemm", df2_gemm_dot4_spv, sizeof(df2_gemm_dot4_spv), true, 32, 64},
    {"df2_gemm_q4r1_dot4", "df2_gemm_q4r1", df2_gemm_q4r1_dot4_spv, sizeof(df2_gemm_q4r1_dot4_spv), true, 32, 32},
    {"df2_gemm_q8r1_dot4", "df2_gemm_q8r1", df2_gemm_q8r1_dot4_spv, sizeof(df2_gemm_q8r1_dot4_spv), true, 32, 128},
    {"df2_gemm_q8r2_dot4", "df2_gemm_q8r2", df2_gemm_q8r2_dot4_spv, sizeof(df2_gemm_q8r2_dot4_spv), true, 32, 256},
    {"df2_gemm_q8r4_dot4", "df2_gemm_q8r4", df2_gemm_q8r4_dot4_spv, sizeof(df2_gemm_q8r4_dot4_spv), true, 32, 128},
    {"iq_gu_ed_dot4", "iq_gu_ed", iq_gu_ed_dot4_spv, sizeof(iq_gu_ed_dot4_spv), true, 32, 256},
    {"iq_gu_gs_dot4", "iq_gu_gs", iq_gu_gs_dot4_spv, sizeof(iq_gu_gs_dot4_spv), true, 32, 256},
    {"iq_down_f42_dot4", "iq_down_f42", iq_down_f42_dot4_spv, sizeof(iq_down_f42_dot4_spv), true, 32, 256},
    {"iq_down_gs_dot4", "iq_down_gs", iq_down_gs_dot4_spv, sizeof(iq_down_gs_dot4_spv), true, 32, 256},
    // the modules on cooperative matrices, after everything above (kFamilies counts positions): built only where the
    // device enabled VK_KHR_cooperative_matrix with the shapes they use (needs), always one subgroup of 32 (pin)
    {"cm_probe", "cm_probe", cm_probe_spv, sizeof(cm_probe_spv), false, 32, 32, kNeedCmS8 | kNeedCmF16},
    // the prompt's attention in one pass (no cooperative matrices: every device), its softmax reductions over 32 lanes
    {"qsa_prompt_attn", "qsa_prompt_attn", qsa_prompt_attn_spv, sizeof(qsa_prompt_attn_spv), false, 32, 256},
    {"qsa_prompt_attn_f16", "qsa_prompt_attn_f16", qsa_prompt_attn_f16_spv, sizeof(qsa_prompt_attn_f16_spv), false, 32, 256},
    {"qsa_prompt_attn_cm", "qsa_prompt_attn_cm", qsa_prompt_attn_cm_spv, sizeof(qsa_prompt_attn_cm_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_cm", "iq_mmq_cm", iq_mmq_cm_spv, sizeof(iq_mmq_cm_spv), false, 32, 256, kNeedCmS8},
    {"iq_mmq_h11", "iq_mmq_h11", iq_mmq_h11_spv, sizeof(iq_mmq_h11_spv), false, 32, 256, kNeedCmF16},
    // iq_mmq_h11.comp -DH11_FMT=<type>: one weight format a module (the fused prompt experts, fused_native.cpp)
    {"iq_mmq_h11_f10", "iq_mmq_h11_f10", iq_mmq_h11_f10_spv, sizeof(iq_mmq_h11_f10_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f11", "iq_mmq_h11_f11", iq_mmq_h11_f11_spv, sizeof(iq_mmq_h11_f11_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f12", "iq_mmq_h11_f12", iq_mmq_h11_f12_spv, sizeof(iq_mmq_h11_f12_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f13", "iq_mmq_h11_f13", iq_mmq_h11_f13_spv, sizeof(iq_mmq_h11_f13_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f14", "iq_mmq_h11_f14", iq_mmq_h11_f14_spv, sizeof(iq_mmq_h11_f14_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f16", "iq_mmq_h11_f16", iq_mmq_h11_f16_spv, sizeof(iq_mmq_h11_f16_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f17", "iq_mmq_h11_f17", iq_mmq_h11_f17_spv, sizeof(iq_mmq_h11_f17_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f18", "iq_mmq_h11_f18", iq_mmq_h11_f18_spv, sizeof(iq_mmq_h11_f18_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f19", "iq_mmq_h11_f19", iq_mmq_h11_f19_spv, sizeof(iq_mmq_h11_f19_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f20", "iq_mmq_h11_f20", iq_mmq_h11_f20_spv, sizeof(iq_mmq_h11_f20_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f21", "iq_mmq_h11_f21", iq_mmq_h11_f21_spv, sizeof(iq_mmq_h11_f21_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f22", "iq_mmq_h11_f22", iq_mmq_h11_f22_spv, sizeof(iq_mmq_h11_f22_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f23", "iq_mmq_h11_f23", iq_mmq_h11_f23_spv, sizeof(iq_mmq_h11_f23_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f29", "iq_mmq_h11_f29", iq_mmq_h11_f29_spv, sizeof(iq_mmq_h11_f29_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_f42", "iq_mmq_h11_f42", iq_mmq_h11_f42_spv, sizeof(iq_mmq_h11_f42_spv), false, 32, 256, kNeedCmF16},
    // -DH11_PFMT=<type>: the same with the next K stage loaded ahead of the products (STRATA_VK_H11_PF)
    {"iq_mmq_h11_p18", "iq_mmq_h11_p18", iq_mmq_h11_p18_spv, sizeof(iq_mmq_h11_p18_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_p20", "iq_mmq_h11_p20", iq_mmq_h11_p20_spv, sizeof(iq_mmq_h11_p20_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_p21", "iq_mmq_h11_p21", iq_mmq_h11_p21_spv, sizeof(iq_mmq_h11_p21_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_p22", "iq_mmq_h11_p22", iq_mmq_h11_p22_spv, sizeof(iq_mmq_h11_p22_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_p23", "iq_mmq_h11_p23", iq_mmq_h11_p23_spv, sizeof(iq_mmq_h11_p23_spv), false, 32, 256, kNeedCmF16},
    {"iq_mmq_h11_p42", "iq_mmq_h11_p42", iq_mmq_h11_p42_spv, sizeof(iq_mmq_h11_p42_spv), false, 32, 256, kNeedCmF16},
    {"gdn_chunk", "gdn_chunk", gdn_chunk_spv, sizeof(gdn_chunk_spv), false, 32, 256, kNeedCmF16},
    {"gdn_chunk_prep", "gdn_chunk", gdn_chunk_prep_spv, sizeof(gdn_chunk_prep_spv), false, 32, 128, kNeedCmF16},   // -DGDN_PREP=1
    {"gdn_chunk_prep16", "gdn_chunk", gdn_chunk_prep16_spv, sizeof(gdn_chunk_prep16_spv), false, 32, 128, kNeedCmF16},   // -DGDN_PREP=2
    {"gdn_w12", "gdn_w12", gdn_w12_spv, sizeof(gdn_w12_spv), false, 32, 256, kNeedCmF16},
    {"gdn_w12_16", "gdn_w12", gdn_w12_16_spv, sizeof(gdn_w12_16_spv), false, 32, 256, kNeedCmF16},   // -DBL=16
    {"gdn_conv16", "gdn_conv16", gdn_conv16_spv, sizeof(gdn_conv16_spv), false, 32, 128},
    {"qsa_prompt_attn_r", "qsa_prompt_attn_r", qsa_prompt_attn_r_spv, sizeof(qsa_prompt_attn_r_spv), false, 32, 128, kNeedCmF16},
    {"qsa_prompt_attn_r16", "qsa_prompt_attn_r", qsa_prompt_attn_r16_spv, sizeof(qsa_prompt_attn_r16_spv), false, 32, 128, kNeedCmF16},   // -DBL=16
    {"qsa_prompt_attn_rf", "qsa_prompt_attn_rf", qsa_prompt_attn_rf_spv, sizeof(qsa_prompt_attn_rf_spv), false, 32, 128, kNeedCmF16},
    {"qsa_prompt_attn_rf16", "qsa_prompt_attn_rf", qsa_prompt_attn_rf16_spv, sizeof(qsa_prompt_attn_rf16_spv), false, 32, 128, kNeedCmF16},   // -DBL=16
    {"pf_gemm_cm", "pf_gemm_cm", pf_gemm_cm_spv, sizeof(pf_gemm_cm_spv), false, 32, 256, kNeedCmF16},
    {"pf_gemm_cm256", "pf_gemm_cm256", pf_gemm_cm256_spv, sizeof(pf_gemm_cm256_spv), false, 32, 256, kNeedCmF16},
    {"pf_gemm_cmg", "pf_gemm_cmg", pf_gemm_cmg_spv, sizeof(pf_gemm_cmg_spv), false, 32, 256, kNeedCmF16},
    {"pf_hcd_cmg", "pf_hcd_cmg", pf_hcd_cmg_spv, sizeof(pf_hcd_cmg_spv), false, 32, 256, kNeedCmF16},
    {"pf_upmix_cmg", "pf_upmix_cmg", pf_upmix_cmg_spv, sizeof(pf_upmix_cmg_spv), false, 32, 256, kNeedCmF16},
    // the hyper-connection read's up projection + gr_mix_r (gr_upmix): pf_gemm_cm's subgroup layout, and pf_gemm_big_d2's
    {"pf_upmix_cm", "pf_upmix_cm", pf_upmix_cm_spv, sizeof(pf_upmix_cm_spv), false, 32, 256, kNeedCmF16},
    {"pf_upmix_d2", "pf_upmix_d2", pf_upmix_d2_spv, sizeof(pf_upmix_d2_spv), false, 32, 256},
    // the hyper-connection read's down + inject as one product (strata_pf_hcdown_bf16) and its split-k sum into lo / inj
    {"pf_hcd_cm", "pf_gemm_cm", pf_hcd_cm_spv, sizeof(pf_hcd_cm_spv), false, 32, 256, kNeedCmF16},   // -DHCD=1
    {"pf_gemm_red_hcd", "pf_gemm_red", pf_gemm_red_hcd_spv, sizeof(pf_gemm_red_hcd_spv), false, 0, 256},   // -DHCD=1
    // pf_gemm_cm's split-k partials summed in order (one element an invocation, no subgroup operation)
    {"pf_gemm_red", "pf_gemm_red", pf_gemm_red_spv, sizeof(pf_gemm_red_spv), false, 0, 256},
#if defined(STRATA_VK_NEMOCHONK)
#include "nc_registry.inc"
#endif
};
constexpr int kShaderCount = static_cast<int>(sizeof(kShaders) / sizeof(kShaders[0]));
constexpr int kFamilies[] = {0, 1, 3, 5, 6, 7};   // the generic twins; the dot4 variants are reached through them
constexpr int kFamilyCount = 6;

// =========================================================================================================
// the runtime state
// =========================================================================================================

constexpr int kMaxCards = 8;                     // cards one process can use
static_assert(kMaxCards == vulkan::kCardSlots, "vulkan.hpp's PerCard");
constexpr size_t kVaHole = 256ull << 30;         // the PROT_NONE device-pointer reservation (256 GiB)
constexpr uint64_t kStageChunk = 64ull << 20;    // staging chunk for copies
// 128 B is the Vulkan MINIMUM maxPushConstantsSize (spec limits table), so no device check is needed and
// every .comp Params block must stay <= 128 B.  The first smoke kernels used 16; the staging and GEMV
// kernels (per-row bases, quant strides) push wider parameter blocks.
constexpr uint32_t kPushSize = 128;
constexpr uint32_t kMaxBindings = 8;             // storage-buffer bindings 1..8 (the engine seams need >4)
constexpr uint32_t kPoisonWord = 0x7fc00000u;    // the engine's NaN poison (device.cu's poison_kernel)

struct StagedChunk {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    uint64_t bytes = 0;
    int cls = -1;          // the staging pool's size class (-1: not pooled)
    bool down = false;     // a device-to-host chunk (cached memory)
};

struct PendingCopy {   // a D2H copy whose host half runs when its Submit's fence retires
    StagedChunk* chunk = nullptr;
    uint64_t bytes = 0;
    void* dst = nullptr;
};

struct DevAlloc { VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; uint64_t size = 0; uint64_t bda = 0; };

struct Runtime;     // one card's runtime (below)

struct HostAlloc {   // pinned host memory + its shadow device buffer (empty when no external_memory_host)
    void* base = nullptr;
    uint64_t size = 0;
    bool owned = false;                 // cudaHostAlloc (munmap on free) vs cudaHostRegister (leave alone)
    bool driver = false;                // owned, and allocated + mapped by the driver (buf/mem ARE the memory)
    bool dev_uncached = false;          // driver memory of a DEVICE_UNCACHED_BIT_AMD type: GPU loads always see the CPU
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    // GTT-BACKED (back_with_gtt): the range is driver memory, mapped in place over the caller's pages in chunks of
    // gtt_chunk bytes; chunk i is gbuf[i]/gmem[i].  buf/mem stay empty.
    uint64_t gtt_chunk = 0;
    std::vector<VkBuffer> gbuf;
    std::vector<VkDeviceMemory> gmem;
    std::vector<Runtime*> gcard;   // chunk i's card, when a plan spread them over several (host_cards_next); empty: the owner's
    // ANOTHER CARD'S VIEW of memory some other card allocated or registered (adopt_host).  no_bind: that card's driver
    // memory, which only its own kernels bind; copies of it are staged here
    bool foreign = false;
    bool no_bind = false;
};

struct Rec {   // one recorded operation; graph capture stores these and graph_launch replays them
    enum Kind : uint8_t { kDispatch, kCopyH2D, kCopyD2H, kCopyD2D, kCopyH2H, kFill, kHostFn, kWaitEvent } kind = kDispatch;
    int shader = -1; uint32_t pc_bytes = 0; unsigned char pc[kPushSize] = {};
    void* bind[kMaxBindings] = {}; uint32_t n_bind = 0; uint32_t groups[3] = {1, 1, 1};
    const void* indirect = nullptr;   // dispatch_indirect: the device pointer to its 3 uint arguments (groups unused)
    void* dst = nullptr; const void* src = nullptr; uint64_t bytes = 0; uint32_t value = 0;
    HostFn fn = nullptr; void* fn_arg = nullptr;
    Event event = nullptr;
};

// The BINDING STAMP: one line per submitted command buffer, naming each command that binds a buffer and the
// extent that buffer had.  A GPU fault names only a page; this says which dispatch could have read it.  It is a
// diagnostic (STRATA_VK_TRACE=1 or STRATA_VK_STAMP=1), built only while a submit is being recorded.
struct BindStamp {
    const char* shader = nullptr;
    void* ptr = nullptr;
    uint64_t base = 0, size = 0;
};

struct Submit {   // one queued command buffer and everything that must outlive it until the fence retires
    VkFence fence = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandPool cb_pool = VK_NULL_HANDLE;        // where cb came from, so the free is legal
    std::vector<VkDescriptorPool> dpools;          // the segment's descriptor pools (a long segment grows)
    std::vector<StagedChunk*> chunks;   // staging owned until retirement (both directions)
    std::vector<PendingCopy> d2h;       // D2H landings: memcpy(mapped -> dst), then free the chunk
    std::vector<BindStamp> stamps;      // STRATA_VK_STAMP: what this segment binds, for a fault's address
    int ts_slot = -1;                   // STRATA_VK_PROFILE: its begin/end timestamp pair
    VkQueryPool cmd_pool = VK_NULL_HANDLE;
    std::vector<const char*> cmd_names;
    bool keep = false;                  // a graph's prerecorded cb: the graph owns cb and dpools, the fence is ours
};

}  // namespace impl

// The handle types runtime.hpp forward-declared at strata::gpu scope (Stream, Event) are defined here, at
// that same scope; their members are the impl value structs declared just above.
struct EventImpl {
    impl::Runtime* rt = nullptr;      // its card: the one current when it was created
    VkSemaphore peer_sem[impl::kMaxCards] = {};   // tsem imported on the other cards that waited for it (peer_semaphore)
    VkFence fence = VK_NULL_HANDLE;   // queued after the recording stream's pending work (queue order = CUDA's rule)
    VkCommandBuffer cb = VK_NULL_HANDLE;   // the empty scratch cb the fence rides on (freed at event_destroy)
    VkCommandPool cb_pool = VK_NULL_HANDLE;   // the scratch pool `cb` came from (one per queue family)
    bool recorded = false;
    bool lands = false;               // several cards: work before it had staged downloads, whose CPU half runs at retire
    bool timing = false;
    std::chrono::steady_clock::time_point when{};
    // a timing event's GPU timestamp: written by its own command buffer after everything queued before it.  The host
    // time at the record measured only how long RECORDING took - a direct DMA copy records in microseconds, so the
    // PCIe probe read 1529 GB/s and chose the x16 PCIe share for a 3.6 GB/s path (2026-12-05).
    VkQueryPool qp = VK_NULL_HANDLE;
    bool stamped = false;
    // recorded inside a capture: which one (the capturing stream and its capture number).  A stream that waits on
    // it while that capture is open JOINS the capture, as in CUDA: see stream_wait_event.
    StreamImpl* cap_owner = nullptr;
    uint64_t cap_gen = 0;
    // GPU-side events (gpu_events()): an eager record adds a signal of `tsem` to `tval` to the recording stream's
    // next submit, and a wait adds a wait for that value to the waiting stream's next submit - no fence, no host
    // block (the fence path above waited on the CPU for every cross-stream wait: the prompt's expert stream, a
    // wait per copy slot and per group, left both queues idle while the host thread blocked).
    VkSemaphore tsem = VK_NULL_HANDLE;
    uint64_t tval = 0;
    VkQueue tq = VK_NULL_HANDLE;   // the queue of the last record (a record on another queue waits for it first)
    // kEventLazyTiming: the record is a timestamp in `lazy_st`'s open command buffer (no submit, no signal); whoever reads
    // the event submits that stream first
    bool lazy = false;
    StreamImpl* lazy_st = nullptr;
};

struct StreamImpl {
    impl::Runtime* rt = nullptr;                   // its card; null: the calling thread's current one
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;           // the open recording; nullptr = nothing recorded yet
    bool peer_wait = false;                        // it waits for another card's event: a staged upload reads its host source after that
    bool wrote = false;                            // a recorded command wrote memory: the next one needs a barrier
#if defined(STRATA_VK_NEMOCHONK)
    bool skip_barrier = false;                     // stream_skip_next_barrier: the next command runs beside the one before it
#endif
    std::vector<VkDescriptorPool> dpools;          // sets for the open segment, owned by the next Submit
    VkQueue q = VK_NULL_HANDLE;                    // its own queue (stream_own_queue); null: the runtime's queue
    uint32_t fam = UINT32_MAX;                     // its queue's family when not the runtime's (the copy family)
    void* afn = nullptr;                           // impl::AsyncFns: its host functions run on a worker thread
    VkSemaphore sig_sem = VK_NULL_HANDLE;          // the next submit also signals this timeline value (a host
    uint64_t sig_val = 0;                          // function's, carried on the work before it: one submit)
    std::vector<std::pair<VkSemaphore, uint64_t>> ev_sigs;    // GPU-side events: the next submit signals these
    std::vector<std::pair<VkSemaphore, uint64_t>> ev_waits;   // ...and waits for these first (stream_wait_event)
    bool xfer = false;                             // that family is transfer-only
    // graph_launch is replaying into this stream (on the engine's launch thread, while another thread polls it):
    // stream_query reports kNotReady while this is set, and does not touch the stream's state from that thread.
    std::atomic<int> replaying{0};
    // THE STREAM'S LOCK.  More than one thread uses a stream: a parked conversation's copy thread queues on its copy
    // stream while the serve thread's synchronous copy submits and drains every stream (drain_all), and the verify
    // window launches on a helper thread.  Unlocked, a drain on one thread and a submit on another left a retired
    // submit in the list - its fence destroyed (vkGetFenceStatus -13) and its vectors freed twice (glibc's "double free
    // or corruption", RX 9070 XT, strata_bench.py's agent session, 2026-12-07).  `mu` covers the open recording, the
    // pool it comes from, the submit and the outstanding list; recursive, as a recording that has to wait drains its own
    // stream.  A drain waits for a fence with it released (fence_waiters keeps that fence alive) and runs a retired
    // submit's host half outside it (landing counts those), so a thread that queues here is never held up by the GPU.
    std::recursive_mutex mu;
    std::atomic<int> landing{0};
    std::unordered_map<VkFence, int> fence_waiters;
    std::vector<VkFence> zombie_fences;            // retired while another thread waited on them: the last waiter frees them
    bool persist = false;                          // the open cb is a graph's prerecording: no ONE_TIME_SUBMIT
    int mark_slot = -1;                            // STRATA_VK_MARKERS: its slot of Rt::marks
    bool capturing = false;
    int ts_slot = -1;                              // STRATA_VK_PROFILE: the open segment's timestamp pair
    VkQueryPool cmd_pool = VK_NULL_HANDLE;         // STRATA_VK_PROFILE=2: a stamp after each command
    std::vector<const char*> cmd_names;
    std::vector<impl::Rec>* recs = nullptr;        // during capture (a joined stream shares the owner's)
    StreamImpl* cap_owner = nullptr;               // during capture: the stream whose begin_capture opened it
    uint64_t cap_gen = 0;                          // the owner's capture number (an event of an older one is stale)
    std::vector<StreamImpl*> joined;               // the owner's: streams that joined its capture
    std::vector<impl::StagedChunk*> pend_chunks;   // H2D staging awaiting the next submit
    std::atomic<int> mc_pending{0};                // staging copies of this segment still running on the copy workers
    impl::StagedChunk* up_pack = nullptr;          // the open segment's shared upload chunk (small staged uploads; in pend_chunks)
    uint64_t up_used = 0;                          // bytes of up_pack taken
    uint64_t up_pending = 0;                       // staged upload bytes recorded since the last submit
    std::vector<impl::PendingCopy> pend_d2h;
    std::vector<impl::Submit> outstanding;         // in submit order
    // the last eight commands handed to this stream, for a submit that fails (a device loss names no command by
    // itself; this is what turns "vkQueueSubmit failed (-4)" into "after sampler_greedy, mmvq, ...")
    const char* recent[8] = {};
    int recent_kind[8] = {};
    unsigned recent_n = 0;
    std::vector<impl::BindStamp> stamps;   // STRATA_VK_STAMP: what the open segment binds, for a fault's address
};

namespace impl {

// ONE RUNTIME PER CARD.  g_rts[k] is card k as the engine numbers them (select_physical's order); a thread's current card
// is t_rt, card 0 on a new thread, as CUDA's current device.  g_rt is the current card's runtime: a public entry point that
// takes a stream, an event or a device pointer first makes that object's card current for its own duration (OnCard), so
// the code below it never asks which card it is on.  A card's Vulkan device is made at its first use.
struct Runtime {
    std::atomic<bool> ready{false};
    bool failed = false;        // its set-up was tried and refused (g_boot_mtx)
    // with several cards: event timelines are made exportable, for the other cards to import
    bool share_sem = false;
    PFN_vkGetSemaphoreFdKHR pfnGetSemaphoreFd = nullptr;
    PFN_vkImportSemaphoreFdKHR pfnImportSemaphoreFd = nullptr;
    VkQueryPool ts_pool = VK_NULL_HANDLE;   // STRATA_VK_PROFILE's segment stamps
    uint32_t ts_next = 0;
    // ---- instance & selection
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    std::string render_node, vendor_name, driver_note, gfx;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memprops{};
    bool ext_external_memory_host = false, has_hw_dot4 = false, subgroup_control = false;
    bool clock = false;  // VK_KHR_shader_clock's shaderDeviceClock enabled: gpu_stamp.comp runs
    // VK_KHR_cooperative_matrix enabled, and which 16x16x16 subgroup shapes the device lists: int8 x int8 -> int32 and
    // float16 x float16 -> float32 (STRATA_VK_COOPMAT=0 leaves it off: the cm modules are then never built)
    bool cm = false, cm_s8 = false, cm_f16 = false;
    // VK_VALVE_shader_mixed_float_dot_product enabled with float16 x float16 -> float32 (OpFDot2MixAcc32VALVE, RDNA2's
    // v_dot2_f32_f16): pf_gemm_big's FP16 form (STRATA_VK_MIXDOT=0 leaves it off)
    bool mixdot = false;
    bool idot = false;   // VK_KHR_shader_integer_dot_product enabled: the _dot4 twins of the i-quant modules run
    bool dev_coherent = false;   // VK_AMD_device_coherent_memory enabled: pinned host memory can be device-uncached
    PFN_vkCmdWriteBufferMarkerAMD marker = nullptr;   // STRATA_VK_MARKERS=1: each dispatch notes its start and its end (marker_report)
    bool want_marks = false;
    HostAlloc marks;                                  // [kMarkSlots][2]: the last dispatch started and finished, a stream a slot
    PFN_vkGetMemoryHostPointerPropertiesEXT pfnGetMemoryHostPointerProperties = nullptr;
    bool map_placed = false;   // VK_EXT_map_memory_placed with memoryMapPlaced + memoryUnmapReserve (back_with_gtt)
    uint64_t placed_align = 4096;
    PFN_vkMapMemory2KHR pfnMapMemory2 = nullptr;
    PFN_vkUnmapMemory2KHR pfnUnmapMemory2 = nullptr;
    bool ext_subgroup_size_control = false;
    uint32_t min_sg = 32, max_sg = 64, max_shared = 0, min_bind_align = 64;
    uint64_t import_min_align = 4096;
    int cus = 0;
    bool integrated = false;
    bool device_lost = false;   // STRATA_VK_STALL's one-shot report (a lost device fails every later wait too)

    // ---- device
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfamily = 0;
    uint64_t vram_total = 0;
    uint64_t vram_used = 0;   // what THIS process allocated; the budget query adds the rest of the system
    bool budget_ext = false;
    bool bda = false;   // VK_EXT_buffer_device_address (core 1.2): fetch_blobs' blob tables need it (weight staging)

    // ---- pointers
    char* hole = nullptr;
    uint64_t hole_used = 0;
    std::map<uintptr_t, DevAlloc> dev_map;    // ordered: interior pointers resolve with upper_bound
    // the live allocations by VkDeviceAddress (base -> size): address_is_live / address_is_dead were a scan of
    // dev_map with a driver call per buffer, and the verify window asks for every plan pointer of every layer -
    // 14 of 25 stack samples of a decode (2026-12-05)
    std::map<uint64_t, uint64_t> bda_map;
    std::pair<uint64_t, uint64_t> freed[256] = {};   // the last freed ones (address, size), for fault_report
    uint64_t n_freed = 0;
    std::map<uintptr_t, HostAlloc> host_map;
    std::vector<DevAlloc> retire;                  // freed buffers awaiting a quiet device
    // the maps above are read on every recorded command and changed by allocations on any thread (maps_mu); the
    // retire list by any free (retire_mu); the stream list by stream_create / stream_destroy (streams_mu)
    std::shared_mutex maps_mu;
    std::mutex retire_mu;
    std::mutex streams_mu;

    // ---- pipelines
    vulkan::PipelineImpl pipelines[kShaderCount];
    bool pipe_created[kShaderCount] = {};
    int32_t pipe_result[kShaderCount] = {};        // VkResult, or -900 for the runtime's own refusal, 1 for "not selected"
    bool pin_applied[kShaderCount] = {};
    bool family_dot4[kFamilyCount] = {};
    int family_module[kFamilyCount] = {};

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout ppl = VK_NULL_HANDLE;
    // binding 0 of every set: the i-quant codebooks (shaders/iq_tables.glsl), device-local, written once at init
    VkBuffer iq_tab_buf = VK_NULL_HANDLE;
    VkDeviceMemory iq_tab_mem = VK_NULL_HANDLE;
    VkDescriptorPool static_pool = VK_NULL_HANDLE;
    VkDescriptorSet nobind_set = VK_NULL_HANDLE;   // for a dispatch with no bindings of its own (mmvq)
    VkCommandPool scratch_pool = VK_NULL_HANDLE;   // event / empty-submit command buffers
    // a command pool is externally synchronized: the scratch pool is used by every stream, and the copy stream
    // (stream_own_queue) records from the engine's planning thread while the window replays on another
    std::recursive_mutex scratch_mu;
    // the family's queues: [0] is `queue`; the others go to streams that ask for their own (stream_own_queue).  A queue
    // is externally synchronized, and the window's helper thread and the planning thread both submit: one lock each
    static constexpr uint32_t kMaxQueues = 4;
    VkQueue queues[kMaxQueues] = {};
    uint32_t n_queues = 1;
    std::mutex queue_mu[kMaxQueues];
    std::atomic<uint32_t> next_own{1};
    // a second queue FAMILY for streams that only copy (stream_own_queue): the SDMA engines (RADV exposes them with
    // RADV_EXPERIMENTAL=transfer_queue, which rt_init sets) or else the graphics ring - the engines CUDA and HIP
    // upload with, apart from the compute pipes the window runs on.
    uint32_t cfamily = UINT32_MAX;
    bool cfamily_xfer = false;   // transfer-only: no shaders, transfer access masks
    VkQueue cqueues[kMaxQueues] = {};
    uint32_t n_cqueues = 0;
    std::mutex cqueue_mu[kMaxQueues];
    VkCommandPool cscratch_pool = VK_NULL_HANDLE;
    uint32_t share_fams[2] = {0, 0};   // buffers are shared CONCURRENTLY between the two families
    // spent descriptor pools, reset and kept for the next segment.  Destroying one frees its buffer, and the kernel
    // clears a freed buffer's page-table entries only after every job of the process in flight - a spinning verify
    // window included - so every later submission, on any queue, waited for the window's spin (the DMA copies of
    // window 3 at layer 0: 4.5 s, the 6900, 2026-12-05).  STRATA_VK_DPOOL_RECYCLE=0 destroys them as before.
    std::mutex dpool_mu;
    std::vector<VkDescriptorPool> dpool_free;
    bool timeline = false;   // VkPhysicalDeviceVulkan12Features::timelineSemaphore, enabled
    // spent query pools by size, for the same reason as dpool_free (a RADV query pool owns a buffer): the per-command
    // stamps of STRATA_VK_PROFILE=2 and the timing events' stamps
    std::mutex qpool_mu;
    std::map<uint32_t, std::vector<VkQueryPool>> qpool_free;
    StreamImpl default_stream;
    std::vector<StreamImpl*> streams;              // created streams, for device_synchronize

    std::atomic<uint64_t> n_dispatches{0}, n_submits{0}, n_copies{0}, n_syncs{0}, n_replays{0};
    // bumped by every device free and host free/unregister: a graph's prerecorded command buffer names the buffers
    // its descriptors resolved to, so it is recorded again when this moved since (graph_launch)
    std::atomic<uint64_t> free_gen{0};
    std::atomic<uint64_t> n_prerec{0};   // graph recordings into a kept command buffer
    std::mutex mtx;
};

Runtime g_rts[kMaxCards];
std::atomic<int> g_n_cards{0};   // set once, by boot()
static thread_local Runtime* t_rt = &g_rts[0];
inline Runtime& cur_rt() { return *t_rt; }
#define g_rt cur_rt()
#define g_ready cur_rt().ready
struct OnCard {   // this card is the thread's current one until the end of the scope (null: no change)
    Runtime* was = t_rt;
    explicit OnCard(Runtime* r) { if (r != nullptr) t_rt = r; }
    ~OnCard() { t_rt = was; }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;
};
inline Runtime* rt_of(const StreamImpl* s) { return s != nullptr ? s->rt : nullptr; }
inline Runtime* rt_of(const EventImpl* e) { return e != nullptr ? e->rt : nullptr; }

std::mutex& queue_lock(VkQueue q) {
    for (uint32_t i = 1; i < g_rt.n_queues; ++i)
        if (g_rt.queues[i] == q) return g_rt.queue_mu[i];
    for (uint32_t i = 0; i < g_rt.n_cqueues; ++i)
        if (g_rt.cqueues[i] == q) return g_rt.cqueue_mu[i];
    return g_rt.queue_mu[0];
}
// the scratch pool for command buffers submitted to stream s's queue, and the share mode of every buffer
// STRATA_VK_QLOG=1: the timeline of the streams on their own queue (each command, submit and completion)
int qlog_level() {
    static const int v = [] { const char* e = std::getenv("STRATA_VK_QLOG"); return e ? std::atoi(e) : 0; }();
    return v;
}
bool qlog_on() { return qlog_level() > 0; }
VkQueryPool take_qpool(uint32_t n) {
    {
        std::lock_guard<std::mutex> lk(g_rt.qpool_mu);
        auto& v = g_rt.qpool_free[n];
        if (!v.empty()) {
            VkQueryPool q = v.back();
            v.pop_back();
            return q;
        }
    }
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = n;
    VkQueryPool q = VK_NULL_HANDLE;
    if (vkCreateQueryPool(g_rt.dev, &qi, nullptr, &q) != VK_SUCCESS) return VK_NULL_HANDLE;
    return q;
}
void give_qpool(VkQueryPool q, uint32_t n) {   // the user resets it (vkCmdResetQueryPool) before its next stamps
    if (q == VK_NULL_HANDLE) return;
    std::lock_guard<std::mutex> lk(g_rt.qpool_mu);
    g_rt.qpool_free[n].push_back(q);
}
VkCommandPool scratch_of(const StreamImpl* s) {
    return s != nullptr && s->fam != UINT32_MAX && g_rt.cscratch_pool != VK_NULL_HANDLE ? g_rt.cscratch_pool : g_rt.scratch_pool;
}
bool is_scratch(VkCommandPool p) { return p != VK_NULL_HANDLE && (p == g_rt.scratch_pool || p == g_rt.cscratch_pool); }
// A host function on a stream with a queue of its own runs on a worker thread, as cudaLaunchHostFunc does: the
// caller queues an empty submit that signals the stream's timeline and goes on; the worker waits for that value
// and calls the functions in order.  Draining inline made the engine's planning thread wait for each layer's
// uploads before flag B (the dispatch plan 9.4 ms a round against HIP's 0.13, 2026-12-05).  Stream syncs and
// queries wait for the functions queued so far.  STRATA_VK_ASYNC_HOSTFN=0 drains inline.
struct AsyncFns {
    VkSemaphore sem = VK_NULL_HANDLE;
    uint64_t queued = 0;                 // the last value a submit will signal (the recording thread's)
    std::atomic<uint64_t> done{0};       // the last value whose function has returned
    struct Job { uint64_t v; HostFn fn; void* arg; };
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::deque<Job> jobs;
    bool stop = false;
    std::thread th;
    void run() {
        for (;;) {
            Job j{};
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return stop || !jobs.empty(); });
                if (jobs.empty()) return;
                j = jobs.front();
                jobs.pop_front();
            }
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &sem;
            wi.pValues = &j.v;
            const VkResult r = vkWaitSemaphores(g_rt.dev, &wi, UINT64_MAX);
            if (r != VK_SUCCESS) std::fprintf(stderr, "strata vulkan: a host function's wait failed (%d)\n", int(r));
            if (j.fn) j.fn(j.arg);
            {
                std::lock_guard<std::mutex> lk(m);
                done.store(j.v);
            }
            cv_done.notify_all();
        }
    }
    void wait_all() {
        const uint64_t want = queued;
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return done.load() >= want; });
    }
    bool idle() const { return done.load() >= queued; }
};
AsyncFns* async_fns(StreamImpl* s) {
    if (s->afn || s->q == VK_NULL_HANDLE || !g_rt.timeline) return static_cast<AsyncFns*>(s->afn);
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_ASYNC_HOSTFN"); return !(e && e[0] == '0'); }();
    if (!on) return nullptr;
    auto* a = new AsyncFns();
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    ti.initialValue = 0;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    si.pNext = &ti;
    if (vkCreateSemaphore(g_rt.dev, &si, nullptr, &a->sem) != VK_SUCCESS) {
        delete a;
        return nullptr;
    }
    a->th = std::thread([a, r = t_rt] { t_rt = r; a->run(); });
    s->afn = a;
    return a;
}
void async_fns_wait(StreamImpl* s) {
    if (s && s->afn) static_cast<AsyncFns*>(s->afn)->wait_all();
}
void async_fns_destroy(StreamImpl* s) {
    OnCard on(rt_of(s));
    auto* a = static_cast<AsyncFns*>(s->afn);
    if (!a) return;
    {
        std::lock_guard<std::mutex> lk(a->m);
        a->stop = true;
    }
    a->cv.notify_all();
    a->th.join();
    vkDestroySemaphore(g_rt.dev, a->sem, nullptr);
    delete a;
    s->afn = nullptr;
}
void share_buffer(VkBufferCreateInfo& bi) {
    if (g_rt.cfamily == UINT32_MAX) return;
    bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
    bi.queueFamilyIndexCount = 2;
    bi.pQueueFamilyIndices = g_rt.share_fams;
}
std::mutex g_boot_mtx;

// ---- helpers ---------------------------------------------------------------------------------------------

Error fail(Error e) { set_last(e); return e; }

void vk_log(VkResult r, const char* what) {
    if (r != VK_SUCCESS && r != VK_NOT_READY)
        std::fprintf(stderr, "strata vulkan: %s failed (%d)\n", what, r);
}

uint32_t mem_find_type(const VkMemoryRequirements& req, VkMemoryPropertyFlags want) {
    for (uint32_t pass = 0; pass < 2; ++pass)   // exact set first, then any superset
        for (uint32_t i = 0; i < g_rt.memprops.memoryTypeCount; ++i) {
            const auto t = g_rt.memprops.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if (pass == 0 ? t == want : (t & want) == want) return i;
        }
    return UINT32_MAX;
}

#include "iq_tables_data.inc"

// The i-quant codebooks as a device buffer (shaders/iq_tables.glsl's IqTables block, binding 0 of every set),
// plus the static set a dispatch with no bindings uses.  Device-local AND host-visible (the BAR heap RADV always
// exposes), written once with the CPU: 11.2 KiB that every IQ dot reads through the GPU's caches.
bool create_iq_tables() {
    const VkDeviceSize bytes = sizeof(kIqTableWords);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    share_buffer(bi);
    if (vkCreateBuffer(g_rt.dev, &bi, nullptr, &g_rt.iq_tab_buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_rt.dev, g_rt.iq_tab_buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_find_type(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* mapped = nullptr;
    if (ai.memoryTypeIndex == UINT32_MAX || vkprof_alloc(g_rt.dev, &ai, nullptr, &g_rt.iq_tab_mem) != VK_SUCCESS ||
        vkBindBufferMemory(g_rt.dev, g_rt.iq_tab_buf, g_rt.iq_tab_mem, 0) != VK_SUCCESS ||
        vkMapMemory(g_rt.dev, g_rt.iq_tab_mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        return false;
    std::memcpy(mapped, kIqTableWords, sizeof(kIqTableWords));
    vkUnmapMemory(g_rt.dev, g_rt.iq_tab_mem);
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxBindings + 1};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &sz;
    if (vkCreateDescriptorPool(g_rt.dev, &pi, nullptr, &g_rt.static_pool) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sa.descriptorPool = g_rt.static_pool;
    sa.descriptorSetCount = 1;
    sa.pSetLayouts = &g_rt.dsl;
    if (vkAllocateDescriptorSets(g_rt.dev, &sa, &g_rt.nobind_set) != VK_SUCCESS) return false;
    const VkDescriptorBufferInfo tab{g_rt.iq_tab_buf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[kMaxBindings + 1];
    for (uint32_t i = 0; i <= kMaxBindings; ++i) {   // every slot defined (the shared-layout rule record_dispatch states)
        wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[i].dstSet = g_rt.nobind_set;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &tab;
    }
    vkUpdateDescriptorSets(g_rt.dev, kMaxBindings + 1, wr, 0, nullptr);
    return true;
}

// =========================================================================================================
// init: instance -> device selection (DRM nodes, never ordinals) -> logical device -> pipelines
// =========================================================================================================

// HIP's card numbering (what HIP_VISIBLE_DEVICES, `--gpu` and the Terminal's AMD card numbers mean): the KFD topology's GPU
// nodes in order, CPU nodes skipped, each naming its render node by drm_render_minor (serve/telemetry.py amd_device_dir reads
// the same table).  Empty when there is no KFD topology to read.
std::vector<int> hip_render_minors() {
    std::vector<int> out;
    const char* base = "/sys/class/kfd/kfd/topology/nodes";
    std::vector<int> nodes;
    for (int i = 0; i < 256; ++i) {
        char path[128];
        std::snprintf(path, sizeof path, "%s/%d/properties", base, i);
        FILE* f = std::fopen(path, "r");
        if (!f) {
            if (i > 0) break;
            continue;
        }
        long gfx = 0, simd = 0, minor = -1;
        char key[96];
        long long val = 0;
        while (std::fscanf(f, "%95s %lld", key, &val) == 2) {
            if (std::strcmp(key, "gfx_target_version") == 0) gfx = (long) val;
            else if (std::strcmp(key, "simd_count") == 0) simd = (long) val;
            else if (std::strcmp(key, "drm_render_minor") == 0) minor = (long) val;
        }
        std::fclose(f);
        if (gfx != 0 && simd != 0) out.push_back((int) minor);
    }
    return out;
}

// The cards ROCR_VISIBLE_DEVICES and then HIP_VISIBLE_DEVICES leave visible, in order: indexes into hip_render_minors().  Every
// card when neither is set; `bad` when a list names no card (not numbers, or past the last card).
std::vector<int> hip_visible_cards(size_t n_cards, bool* bad) {
    std::vector<int> order;
    for (size_t i = 0; i < n_cards; ++i) order.push_back((int) i);
    *bad = false;
    bool any = false;
    for (const char* name : {"ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"}) {
        const char* e = std::getenv(name);
        if (!e || !*e) continue;
        any = true;
        std::vector<int> next;
        const char* p = e;
        while (*p) {
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) { *bad = true; return {}; }   // a UUID or other form: not read here
            if (v >= 0 && v < (long) order.size()) next.push_back(order[(size_t) v]);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        order = next;
    }
    *bad = any && order.empty();
    return order;
}

// The cards of this process, g_rts[0..g_n_cards): the engine's card numbers.
bool select_physical(VkInstance instance) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    if (n == 0) {
        g_init_error = "no Vulkan device is present; Strata's Vulkan backend needs an AMD GPU on the Mesa "
                       "RADV driver (/dev/dri/renderD*)";
        return false;
    }
    std::vector<VkPhysicalDevice> all(n);
    vkEnumeratePhysicalDevices(instance, &n, all.data());

    std::vector<int> want;   // render minors, in card order
    bool by_node = false;
    if (const char* e = std::getenv("STRATA_VULKAN_RENDER_NODE"); e && *e) {   // renderD129, or a list: 128,129
        for (const char* d = e; *d;) {
            if (!std::isdigit(static_cast<unsigned char>(*d))) { ++d; continue; }
            char* end = nullptr;
            want.push_back((int) std::strtol(d, &end, 10));
            d = end;
        }
        by_node = !want.empty();
    }
    std::string want_name;
    if (const char* e = std::getenv("STRATA_VULKAN_DEVICE"); e && *e)
        want_name = ustr(e);
    // Without a STRATA_VULKAN_* choice the cards are HIP's: those HIP_VISIBLE_DEVICES (ROCR_VISIBLE_DEVICES) leaves visible, in
    // that order, so the Terminal's card numbers and its monitor mean the same card under this engine as under HIP.
    bool by_hip = false;
    if (!by_node && want_name.empty()) {
        const std::vector<int> minors = hip_render_minors();
        bool bad = false;
        std::vector<int> cards = hip_visible_cards(minors.size(), &bad);
        if (bad) {
            std::fprintf(stderr, "strata vulkan: HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES names no card this engine can read (a UUID, "
                                 "or a number past the last card): taking HIP's card 0; STRATA_VULKAN_RENDER_NODE picks one\n");
            cards.assign(1, 0);
        }
        for (int c : cards)
            if (c < (int) minors.size() && minors[(size_t) c] >= 0) want.push_back(minors[(size_t) c]);
        by_node = by_hip = !want.empty();
    }

    struct Cand { VkPhysicalDevice pd; int minor; std::string node, name; };
    std::vector<Cand> usable;
    int skipped = 0;
    for (uint32_t i = 0; i < n; ++i) {
        // One props2 query, two chained structs: the DRM nodes (device extension, nofeatures - filled without
        // enabling, measured on the test cards) and the driver name.  vk_common_GetPhysicalDeviceProperties2 copies
        // every chain node unconditionally, so both answers arrive in the same call.
        VkPhysicalDeviceDrmPropertiesEXT drm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        drm.pNext = &drv;
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &drm;
        vkGetPhysicalDeviceProperties2(all[i], &p2);
        if (!vulkan::is_hardware_device(p2.properties.vendorID, p2.properties.deviceID, p2.properties.deviceName,
                                        drv.driverName, drm.hasRender == VK_TRUE)) { ++skipped; continue; }
        char node[64] = "";
        if (drm.hasRender) std::snprintf(node, sizeof node, "/dev/dri/renderD%d", drm.renderMinor);
        usable.push_back({all[i], drm.hasRender ? static_cast<int>(drm.renderMinor) : -1, node, p2.properties.deviceName});
    }
    std::vector<Cand> cands;
    if (by_node) {
        for (size_t w = 0; w < want.size(); ++w) {
            const auto it = std::find_if(usable.begin(), usable.end(), [&](const Cand& c) { return c.minor == want[w]; });
            const bool twice = std::find(want.begin(), want.begin() + (std::ptrdiff_t) w, want[w]) != want.begin() + (std::ptrdiff_t) w;
            if (it != usable.end() && !twice) cands.push_back(*it);
            else if (it == usable.end() && want.size() > 1)
                std::fprintf(stderr, "strata vulkan: renderD%d is not a usable Vulkan device; leaving it out\n", want[w]);
        }
        if (cands.empty() && by_hip && !usable.empty()) {   // HIP's card is not a usable Vulkan device here: say so, then take what there is
            std::fprintf(stderr, "strata vulkan: HIP's card (renderD%d) is not a usable Vulkan device; taking the first one\n", want[0]);
            cands.push_back(usable.front());
            by_node = false;
        }
    } else if (!want_name.empty()) {
        for (const Cand& c : usable)
            if (cands.empty() && ustr(c.name).find(want_name) != std::string::npos) cands.push_back(c);
    } else {
        cands = usable;
        if (cands.size() > 1)
            std::fprintf(stderr, "strata vulkan: %zu usable AMD devices, the first is %s (%s); set "
                                 "STRATA_VULKAN_RENDER_NODE to pick\n",
                         cands.size(), cands.front().name.c_str(), cands.front().node.c_str());
    }
    if (cands.empty()) {
        char buf[640];
        std::snprintf(buf, sizeof buf,
                      "no usable Vulkan device among %u: Strata's Vulkan backend needs an AMD GPU on Mesa RADV "
                      "with its /dev/dri/renderD node readable (%d software or foreign device(s) skipped%s). "
                      "In a container: pass --device /dev/dri/renderDN and give the user access to it (render "
                      "group). Overrides: STRATA_VULKAN_RENDER_NODE / STRATA_VULKAN_DEVICE.",
                      n, skipped, (by_node || !want_name.empty()) ? "; the STRATA_VULKAN_* filter matched nothing" : "");
        g_init_error = buf;
        return false;
    }
#if defined(STRATA_VK_NEMOCHONK)
    cands.resize(1);   // the NemoChonk engine runs on one card
#endif
    if (cands.size() > (size_t) kMaxCards) cands.resize((size_t) kMaxCards);
    for (size_t k = 0; k < cands.size(); ++k) {
        g_rts[k].instance = instance;
        g_rts[k].phys = cands[k].pd;
        g_rts[k].render_node = cands[k].node;
        g_rts[k].vendor_name = cands[k].name;
        g_rts[k].default_stream.rt = &g_rts[k];
    }
    g_n_cards.store((int) cands.size());
    return true;
}

// Keep an AMD card out of runtime suspend while this process uses it.  amdgpu powers a card down after 5 s with no
// ioctl (autosuspend_delay_ms), also under a process holding live buffers; Strata's start-up has longer CPU-only
// phases (the expert arena: ~10 s), so every run suspended and resumed the card mid-way.  On the RX 7900 XTX the
// first verify window after that resume sometimes read an unmapped page of the driver's own memory (kernel log:
// gfxhub page fault, SQC (data), then a compute ring reset ~2 s later): "layer 8 never rang".  HIP does not see it:
// ROCm's KFD holds a runtime-PM reference for each process.  amdgpu wraps every ioctl in a runtime-PM get/put and
// marks the device busy, so one cheap query a second (the memory budget reads the kernel's VRAM usage) keeps the
// card up, as under HIP.  Held for the whole process that costs power at idle: the card never reaches its runtime
// suspend, about 25-30 W more at the wall on the RX 7900 XTX + RX 6900 XT computer (the same as under HIP).  So a
// server holds it from the start to READY, then while a request runs (the serve loop's busy flag, keep_awake_gate)
// and for 60 s after it (STRATA_VK_IDLE_SUSPEND_S=N); after that the card suspends and the next request's own ioctls
// wake it.  Waking costs that request about 1.7 s on the RX 7900 XTX (2.5 s instead of 0.85 s for a short chat; 57
// wake-ups, no fault, 2026-12-09), hence the 60 s: a conversation's next turn usually comes sooner.
// STRATA_VK_KEEP_AWAKE=0 never holds it, =1 holds it for the whole process (the old rule).
std::atomic<const std::atomic<bool>*> g_keep_awake_gate{nullptr};
bool keep_awake_always() {
    static const bool v = [] { const char* e = std::getenv("STRATA_VK_KEEP_AWAKE"); return e && e[0] == '1'; }();
    return v;
}
int keep_awake_idle_s() {
    static const int v = [] { const char* e = std::getenv("STRATA_VK_IDLE_SUSPEND_S"); return e && *e ? std::max(0, std::atoi(e)) : 60; }();
    return v;
}
struct KeepAwake {
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    std::thread t;
    ~KeepAwake() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
        if (t.joinable()) t.join();
    }
};
void start_keep_awake() {
    if (const char* e = std::getenv("STRATA_VK_KEEP_AWAKE"); e && e[0] == '0') return;
    VkPhysicalDeviceProperties pp{};
    vkGetPhysicalDeviceProperties(g_rt.phys, &pp);
    if (pp.vendorID != 0x1002 || !g_rt.budget_ext) return;
    static KeepAwake every[kMaxCards];
    KeepAwake& ka = every[t_rt - g_rts];
    if (ka.t.joinable()) return;
    ka.t = std::thread([&ka, phys = g_rt.phys] {
        std::unique_lock<std::mutex> lk(ka.m);
        auto last_work = std::chrono::steady_clock::now();   // start-up, or the last second a request ran
        while (!ka.cv.wait_for(lk, std::chrono::seconds(1), [&ka] { return ka.stop; })) {
            const std::atomic<bool>* gate = g_keep_awake_gate.load(std::memory_order_acquire);
            const auto now = std::chrono::steady_clock::now();
            if (!gate || keep_awake_always() || gate->load(std::memory_order_relaxed)) last_work = now;
            else if (now - last_work >= std::chrono::seconds(keep_awake_idle_s())) continue;   // idle long enough: let it suspend
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
            p2.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(phys, &p2);
        }
    });
}

// STRATA_VK_BIND_WATCH=<GPU address>: VK_EXT_device_address_binding_report.  Every bind and unbind of driver memory
// (the driver's own objects too: descriptor pools, command buffers' upload memory, shader code) that covers the
// address is printed with the object and a backtrace of the thread doing it.  A VM fault in the kernel log names a
// page; this names what was there and who freed it.  Off unless set.
uint64_t bind_watch_addr() {
    static const uint64_t a = [] { const char* e = std::getenv("STRATA_VK_BIND_WATCH"); return e ? std::strtoull(e, nullptr, 0) : 0ull; }();
    return a;
}
VKAPI_ATTR VkBool32 VKAPI_CALL bind_watch_cb(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT type,
                                              const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
    if (!(type & VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) || d == nullptr) return VK_FALSE;
    const VkDeviceAddressBindingCallbackDataEXT* b = nullptr;
    for (const VkBaseInStructure* p = static_cast<const VkBaseInStructure*>(d->pNext); p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT)
            b = reinterpret_cast<const VkDeviceAddressBindingCallbackDataEXT*>(p);
    if (b == nullptr) return VK_FALSE;
    if (d->objectCount && d->pObjects[0].objectType == VK_OBJECT_TYPE_COMMAND_BUFFER &&
        !(b->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT))
        unmapped_note(reinterpret_cast<VkCommandBuffer>(d->pObjects[0].objectHandle),
                      b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT);
    if (b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT && d->objectCount &&
        d->pObjects[0].objectType == VK_OBJECT_TYPE_COMMAND_BUFFER) {
        const VkFence f = inflight_fence(reinterpret_cast<VkCommandBuffer>(d->pObjects[0].objectHandle));
        const VkResult st = f != VK_NULL_HANDLE ? vkGetFenceStatus(g_rt.dev, f) : VK_SUCCESS;
        if (st != VK_SUCCESS) {
            std::fprintf(stderr, "vk bind-watch: *** command buffer 0x%llx is unmapped (0x%llx + %llu) while its submit is %s ***\n",
                         (unsigned long long) d->pObjects[0].objectHandle, (unsigned long long) b->baseAddress,
                         (unsigned long long) b->size, st == VK_NOT_READY ? "still running" : "in error");
            void* bt[32];
            const int n = backtrace(bt, 32);
            backtrace_symbols_fd(bt, n, 2);
        }
    }
    const uint64_t m = 0xFFFFFFFFFFFFull, w = bind_watch_addr() & m, lo = b->baseAddress & m;
    // STRATA_VK_BIND_WATCH_LOW=1: every mapping in the driver's 32-bit range too (one line each, no backtrace)
    static const char* low_env = std::getenv("STRATA_VK_BIND_WATCH_LOW");
    static const bool low = low_env != nullptr, low_all = low && low_env[0] == '2';   // =2: every range
    const bool hit = w >= lo && w < lo + b->size;
    if (!hit && low && (low_all || (lo >= 0x800000000000ull && lo < 0x800100000000ull)))
        std::fprintf(stderr, "vk bind-low %s 0x%llx + %llu%s type %d\n", b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT ? "BIND" : "UNBIND",
                     (unsigned long long) b->baseAddress, (unsigned long long) b->size,
                     (b->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) ? " internal" : "",
                     d->objectCount ? int(d->pObjects[0].objectType) : -1);
    if (!hit) return VK_FALSE;
    static const auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "vk bind-watch %.3f ms tid %ld: %s 0x%llx + %llu%s, object type %d handle 0x%llx\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), (long) gettid(),
                 b->bindingType == VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT ? "BIND" : "UNBIND",
                 (unsigned long long) b->baseAddress, (unsigned long long) b->size,
                 (b->flags & VK_DEVICE_ADDRESS_BINDING_INTERNAL_OBJECT_BIT_EXT) ? " (driver-internal)" : "",
                 d->objectCount ? int(d->pObjects[0].objectType) : -1,
                 d->objectCount ? (unsigned long long) d->pObjects[0].objectHandle : 0ull);
    void* bt[32];
    const int n = backtrace(bt, 32);
    backtrace_symbols_fd(bt, n, 2);
    return VK_FALSE;
}

void read_card();

// The instance and the cards (their properties, not yet their devices), once a process; under g_boot_mtx.
bool boot() {
    static bool tried = false, ok = false;
    if (tried) return ok;
    tried = true;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    app.pApplicationName = "strata";
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    // No instance extensions are enabled.  VK_EXT_physical_device_drm is a DEVICE-scope extension (vk.xml 1.4.350,
    // "type=device"): enabling it at vkCreateInstance is invalid and the loader refuses it (measured on Fedora 45,
    // loader 1.4.350, Mesa 26.2.7: VK_ERROR_EXTENSION_NOT_PRESENT).  It does not need enabling to be read: the
    // spec marks it nofeatures, and vkGetPhysicalDeviceProperties2 fills a chained VkPhysicalDeviceDrmPropertiesEXT
    // unconditionally (measured on the same box: RADV answers render=226:129 with a plain instance, llvmpipe
    // answers hasRender=VK_FALSE).  VK_EXT_external_memory_host, likewise device-scope, is enabled at the device.
    // RADV exposes the SDMA engines as a transfer-only family only on request (RADV_EXPERIMENTAL=transfer_queue,
    // Mesa 26.2; older Mesa read RADV_PERFTEST, which 26.2 still takes with a deprecation warning).  The copy streams
    // want them (cfamily): 18.5 against 18.1 tok/s on the compute family's second queue (Qwen3.8-Flash-Next, 64
    // tokens, --spec 2, the 6900, 2026-12-05).  Without them the copy family is the graphics one.  STRATA_VK_SDMA=0
    // leaves the environment alone.
    if (const char* sd = std::getenv("STRATA_VK_SDMA"); !(sd && sd[0] == '0')) {
        const char* pt = std::getenv("RADV_PERFTEST");
        const char* ex = std::getenv("RADV_EXPERIMENTAL");
        const bool asked = (pt && std::strstr(pt, "transfer_queue")) || (ex && std::strstr(ex, "transfer_queue"));
        if (!asked) {
            const std::string v = ex && *ex ? std::string(ex) + ",transfer_queue" : std::string("transfer_queue");
            setenv("RADV_EXPERIMENTAL", v.c_str(), 1);
        }
    }
    // RDNA4 (GFX12): RADV offers VK_AMD_device_coherent_memory only when the driconf option radv_device_coherent_memory is
    // on (Mesa 26.3).  Without it the hand-off words between the CPU and the GPU are GPU-cached host memory: a GPU poll
    // saw a CPU write ~1 s late and a GPU store never reached a polling CPU mid-dispatch, so every wait fell back to a
    // host callback - RX 9070 XT, IQ3_S decode 19.5 tok/s with the waits 20-33 ms a window, 26.8 with the option
    // (2026-12-07).  The option changes nothing on earlier generations, which expose the extension anyway; a value the
    // user set is kept.  STRATA_VK_HOST_UNCACHED=0 leaves it alone.
    if (const char* hu = std::getenv("STRATA_VK_HOST_UNCACHED"); !(hu && hu[0] == '0'))
        setenv("radv_device_coherent_memory", "true", 0);
    const char* watch_ext[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME};
    if (bind_watch_addr() != 0) {
        ici.enabledExtensionCount = 1;
        ici.ppEnabledExtensionNames = watch_ext;
    }
    VkInstance instance = VK_NULL_HANDLE;
    VkResult cr = vkCreateInstance(&ici, nullptr, &instance);
    if (cr == VK_SUCCESS && bind_watch_addr() != 0) {
        auto mk = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
        mi.pfnUserCallback = bind_watch_cb;
        VkDebugUtilsMessengerEXT msgr = VK_NULL_HANDLE;
        const bool ok = mk != nullptr && mk(instance, &mi, nullptr, &msgr) == VK_SUCCESS;
        std::fprintf(stderr, "strata vulkan: STRATA_VK_BIND_WATCH 0x%llx: %s\n", (unsigned long long) bind_watch_addr(),
                     ok ? "watching" : "the debug messenger could not be made");
    }
    if (cr != VK_SUCCESS) {
        g_init_error = "vkCreateInstance failed (" + std::to_string(cr) + "): " +
                       (cr == VK_ERROR_INITIALIZATION_FAILED || cr == VK_ERROR_INCOMPATIBLE_DRIVER
                            ? "is a Vulkan loader (libvulkan.so.1) and an ICD installed?" : "loader reported failure");
        return false;
    }
    if (!select_physical(instance)) return false;
    for (int k = 0; k < g_n_cards.load(); ++k) {
        OnCard on(&g_rts[k]);
        read_card();
    }
    ok = true;
    return true;
}

// ---- properties the runtime needs
void read_card() {
    VkPhysicalDeviceSubgroupSizeControlProperties sgc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceShaderIntegerDotProductProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    idp.pNext = &drv;
    sgc.pNext = &idp;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &sgc;
    vkGetPhysicalDeviceProperties2(g_rt.phys, &p2);
    g_rt.props = p2.properties;
    vkGetPhysicalDeviceMemoryProperties(g_rt.phys, &g_rt.memprops);
    g_rt.min_sg = sgc.minSubgroupSize;
    g_rt.max_sg = sgc.maxSubgroupSize;
    g_rt.subgroup_control = false;   // the feature bit is read after the device below
    g_rt.max_shared = p2.properties.limits.maxComputeSharedMemorySize;
    g_rt.min_bind_align = std::max<uint32_t>(p2.properties.limits.minStorageBufferOffsetAlignment, 4);
    g_rt.has_hw_dot4 = idp.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;
    g_rt.integrated = p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    char note[VK_MAX_DRIVER_NAME_SIZE + VK_MAX_DRIVER_INFO_SIZE + 2];
    std::snprintf(note, sizeof note, "%s %s", drv.driverName, drv.driverInfo);
    g_rt.driver_note = note;
    g_rt.gfx = vulkan::gfx_from_radv_name(g_rt.vendor_name.c_str());
    if (!*g_rt.gfx.c_str()) g_rt.gfx = vulkan::gfx_from_pci(g_rt.props.deviceID);
    g_rt.cus = vulkan::cu_count_for_name(g_rt.vendor_name.c_str());
    // VRAM: the DEVICE_LOCAL heap, budgeted through VK_EXT_memory_budget when the driver offers it.
    {
        uint32_t heap = 0;
        for (uint32_t i = 0; i < g_rt.memprops.memoryTypeCount; ++i)
            if (g_rt.memprops.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                heap = g_rt.memprops.memoryTypes[i].heapIndex;
                break;
            }
        g_rt.vram_total = g_rt.memprops.memoryHeaps[heap].size;
    }
}

// The current card's logical device, queues, layouts and pipelines; under g_boot_mtx.
bool open_card() {
    // ---- the compute queue
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_rt.phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(g_rt.phys, &nq, qf.data());
    bool found = false;
    // A COMPUTE-ONLY family first (an AMD compute ring, the queue HIP uses): the graphics ring's job timeout is 10 s on
    // amdgpu, and the verify window's GPU-side waits can legitimately hold a job while the CPU computes; the compute
    // rings' default is 60 s.  STRATA_VK_QUEUE=gfx keeps the first compute-capable family (the graphics queue).
    const char* qenv = std::getenv("STRATA_VK_QUEUE");
    const bool want_gfx = qenv != nullptr && std::strcmp(qenv, "gfx") == 0;
    for (uint32_t pass = want_gfx ? 1u : 0u; pass < 2 && !found; ++pass)
        for (uint32_t i = 0; i < nq; ++i) {
            const VkQueueFlags f = qf[i].queueFlags;
            if (!(f & VK_QUEUE_COMPUTE_BIT) || (pass == 0 && (f & VK_QUEUE_GRAPHICS_BIT))) continue;
            g_rt.qfamily = i;
            found = true;
            break;
        }
    if (!found) { g_init_error = "the selected Vulkan device offers no compute queue"; return false; }
    // the copy family: transfer-only first (SDMA), else the graphics family when the window runs on a compute one.
    // STRATA_VK_COPY_QUEUE=compute keeps the copy streams on the compute family's other queues.
    if (const char* cq = std::getenv("STRATA_VK_COPY_QUEUE"); !(cq && std::strcmp(cq, "compute") == 0)) {
        for (uint32_t i = 0; i < nq && g_rt.cfamily == UINT32_MAX; ++i) {
            const VkQueueFlags f = qf[i].queueFlags;
            if ((f & VK_QUEUE_TRANSFER_BIT) && !(f & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) && qf[i].queueCount > 0 &&
                qf[i].timestampValidBits > 0) {
                g_rt.cfamily = i;
                g_rt.cfamily_xfer = true;
            }
        }
        for (uint32_t i = 0; i < nq && g_rt.cfamily == UINT32_MAX; ++i)
            if (i != g_rt.qfamily && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qf[i].queueCount > 0) g_rt.cfamily = i;
    }

    // ---- logical device: subgroup pinning + (when present) external host memory and memory budget
    uint32_t n_ext = 0;
    vkEnumerateDeviceExtensionProperties(g_rt.phys, nullptr, &n_ext, nullptr);
    std::vector<VkExtensionProperties> dext(n_ext);
    vkEnumerateDeviceExtensionProperties(g_rt.phys, nullptr, &n_ext, dext.data());
    auto have_dev = [&](const char* nm) {
        for (const auto& e : dext)
            if (std::strcmp(e.extensionName, nm) == 0) return true;
        return false;
    };
    std::vector<const char*> denable;
    // Device-scope check only: VK_EXT_external_memory_host is a device extension, the physical device's own
    // list is the whole truth.
    g_rt.ext_external_memory_host = have_dev(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (g_rt.ext_external_memory_host) denable.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    g_rt.budget_ext = have_dev(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (g_rt.budget_ext) denable.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    // several cards: event timelines cross between them as file descriptors (peer_semaphore)
    if (g_n_cards.load() > 1) {
        g_rt.share_sem = have_dev(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
        if (g_rt.share_sem) denable.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    }

    // QUERY, then ENABLE: the query struct and the enable struct are different objects on purpose.  Passing the
    // queried struct itself into vkCreateDevice does not enable a pNext-chained feature reliably, so
    // subgroupSizeControl was reported as ENABLED here and as 0 by the driver (validation:
    // VUID-VkPipelineShaderStageRequiredSubgroupSizeCreateInfo-requiredSubgroupSize-02762, "maxSubgroupSize (0)"),
    // which means every pinned pipeline (all the 32-lane reductions this port depends on) was created with an
    // invalid pin - and the driver's behaviour there is not specified.
    VkPhysicalDeviceSubgroupSizeControlFeatures sgc_q{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT mmp_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    const bool have_placed = have_dev(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME) && have_dev(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
    VkPhysicalDeviceShaderIntegerDotProductFeatures idot_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    const bool have_idot = have_dev(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    VkPhysicalDeviceCoherentMemoryFeaturesAMD dcm_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};
    const bool have_dcm = have_dev(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
    idot_q.pNext = have_dcm ? &dcm_q : nullptr;
    mmp_q.pNext = have_idot ? static_cast<void*>(&idot_q) : have_dcm ? static_cast<void*>(&dcm_q) : nullptr;
    sgc_q.pNext = have_placed ? static_cast<void*>(&mmp_q) : have_idot ? static_cast<void*>(&idot_q)
                : have_dcm ? static_cast<void*>(&dcm_q) : nullptr;
    VkPhysicalDeviceVulkan12Features v12_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12_q.pNext = &sgc_q;
    VkPhysicalDeviceFeatures2 feats_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats_q.pNext = &v12_q;
    vkGetPhysicalDeviceFeatures2(g_rt.phys, &feats_q);
    const bool pin_ok_feature = sgc_q.subgroupSizeControl == VK_TRUE;
    VkPhysicalDeviceSubgroupSizeControlFeatures sgc_e{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    sgc_e.subgroupSizeControl = pin_ok_feature ? VK_TRUE : VK_FALSE;
    sgc_e.computeFullSubgroups = sgc_q.computeFullSubgroups;
    sgc_e.pNext = nullptr;
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.bufferDeviceAddress = v12_q.bufferDeviceAddress;
    v12.timelineSemaphore = v12_q.timelineSemaphore;   // the copy streams' asynchronous host functions (AsyncFns)
    g_rt.timeline = v12_q.timelineSemaphore == VK_TRUE;
    v12.pNext = pin_ok_feature ? &sgc_e : nullptr;
    // The queried v12 struct goes into vkCreateDevice verbatim (the pattern: request exactly what was
    // reported), so bufferDeviceAddress is enabled iff reported.  fetch_blobs' u64 blob tables are the
    // first users; the device-local allocations get the address bit accordingly.
    g_rt.bda = v12_q.bufferDeviceAddress == VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = g_rt.qfamily;
    qci.queueCount = std::min<uint32_t>(qf[g_rt.qfamily].queueCount, Runtime::kMaxQueues);   // [1..]: stream_own_queue's
    if (qci.queueCount < 1) qci.queueCount = 1;
    const float prios4[Runtime::kMaxQueues] = {prio, prio, prio, prio};
    qci.pQueuePriorities = prios4;
    VkDeviceQueueCreateInfo qcis[2] = {qci, qci};
    uint32_t n_qci = 1;
    if (g_rt.cfamily != UINT32_MAX) {
        qcis[1].queueFamilyIndex = g_rt.cfamily;
        qcis[1].queueCount = std::max<uint32_t>(1u, std::min<uint32_t>(qf[g_rt.cfamily].queueCount, Runtime::kMaxQueues));
        n_qci = 2;
    }
    // the ENABLE struct: the queried base features with the one pNext chain we mean to turn on
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats.features = feats_q.features;
    feats.pNext = &v12;
    // VK_EXT_map_memory_placed: driver memory mapped AT a given address (back_with_gtt puts GTT memory under the
    // caller's registered range, so the copy engine reads it with no staging and no per-submit userptr walk)
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT mmp_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    g_rt.map_placed = have_placed && mmp_q.memoryMapPlaced == VK_TRUE && mmp_q.memoryUnmapReserve == VK_TRUE;
    if (g_rt.map_placed) {
        mmp_e.memoryMapPlaced = VK_TRUE;
        mmp_e.memoryUnmapReserve = VK_TRUE;
        mmp_e.pNext = feats.pNext;
        feats.pNext = &mmp_e;
        denable.push_back(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
        denable.push_back(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME);
    }
    // VK_KHR_shader_integer_dot_product: OpSDot in the i-quant dots' _dot4 twins, enabled where the hardware has
    // the 4x8-bit signed dot (integerDotProduct4x8BitPackedSignedAccelerated, read above)
    VkPhysicalDeviceShaderIntegerDotProductFeatures idot_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    g_rt.idot = have_idot && idot_q.shaderIntegerDotProduct == VK_TRUE && g_rt.has_hw_dot4;
    if (g_rt.idot) {
        idot_e.shaderIntegerDotProduct = VK_TRUE;
        idot_e.pNext = feats.pNext;
        feats.pNext = &idot_e;
        denable.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    }
    // VK_KHR_shader_clock: the device's realtime clock in a shader (gpu_stamp.comp, STRATA_VERIFY_PROFILE's stage
    // stamps).  Queried on its own chain; enabled when the device clock is there.
    VkPhysicalDeviceShaderClockFeaturesKHR clk_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    if (have_dev(VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderClockFeaturesKHR clk_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &clk_q;
        vkGetPhysicalDeviceFeatures2(g_rt.phys, &f2);
        g_rt.clock = clk_q.shaderDeviceClock == VK_TRUE;
    }
    if (g_rt.clock) {
        clk_e.shaderDeviceClock = VK_TRUE;
        clk_e.pNext = feats.pNext;
        feats.pNext = &clk_e;
        denable.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    }
    // VK_KHR_cooperative_matrix: the matrix cores (RDNA3 / RDNA4 WMMA) for the prompt's products.  Its shaders use the
    // Vulkan memory model and 8- / 16-bit arithmetic, so those features come on with it, only when it does.
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    {
        const char* e = std::getenv("STRATA_VK_COOPMAT");
        const bool want = !(e && e[0] == '0') && have_dev(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
                          v12_q.vulkanMemoryModel == VK_TRUE && v12_q.shaderInt8 == VK_TRUE && v12_q.shaderFloat16 == VK_TRUE;
        if (want) {
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &cm_q;
            vkGetPhysicalDeviceFeatures2(g_rt.phys, &f2);
            VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &cmp;
            vkGetPhysicalDeviceProperties2(g_rt.phys, &p2);
            auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(g_rt.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            uint32_t n = 0;
            if (cm_q.cooperativeMatrix == VK_TRUE && (cmp.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                get != nullptr && get(g_rt.phys, &n, nullptr) == VK_SUCCESS && n > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> rows(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                if (get(g_rt.phys, &n, rows.data()) == VK_SUCCESS)
                    for (const auto& r : rows) {
                        if (r.MSize != 16 || r.NSize != 16 || r.KSize != 16 || r.scope != VK_SCOPE_SUBGROUP_KHR ||
                            r.saturatingAccumulation)
                            continue;
                        if (r.AType == VK_COMPONENT_TYPE_SINT8_KHR && r.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            r.CType == VK_COMPONENT_TYPE_SINT32_KHR && r.ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                            g_rt.cm_s8 = true;
                        if (r.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && r.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            r.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && r.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                            g_rt.cm_f16 = true;
                    }
                g_rt.cm = g_rt.cm_s8 || g_rt.cm_f16;
            }
            if (!g_rt.cm) g_rt.cm_s8 = g_rt.cm_f16 = false;
        }
    }
    if (g_rt.cm) {
        v12.vulkanMemoryModel = VK_TRUE;
        v12.vulkanMemoryModelDeviceScope = v12_q.vulkanMemoryModelDeviceScope;
        v12.shaderInt8 = VK_TRUE;
        v12.shaderFloat16 = VK_TRUE;
        cm_e.cooperativeMatrix = VK_TRUE;
        cm_e.pNext = feats.pNext;
        feats.pNext = &cm_e;
        denable.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
#ifdef VK_VALVE_shader_mixed_float_dot_product   // headers 1.4.3xx; older ones build without it
    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE md_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};
    {
        const char* e = std::getenv("STRATA_VK_MIXDOT");
        // only on a card without float16 matrices (RDNA2): its one user, pf_gemm_big, runs only there
        if (!(e && e[0] == '0') && !g_rt.cm && have_dev(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME) &&
            v12_q.shaderFloat16 == VK_TRUE) {
            VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE md_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f2.pNext = &md_q;
            vkGetPhysicalDeviceFeatures2(g_rt.phys, &f2);
            g_rt.mixdot = md_q.shaderMixedFloatDotProductFloat16AccFloat32 == VK_TRUE;
        }
    }
    if (g_rt.mixdot) {
        v12.shaderFloat16 = VK_TRUE;
        md_e.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
        md_e.pNext = feats.pNext;
        feats.pNext = &md_e;
        denable.push_back(VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME);
    }
#endif
    // VK_AMD_device_coherent_memory: pinned host memory the GPU does not cache, so a dispatch can poll a word the CPU
    // raises (wait_spin.comp) and the CPU sees the GPU's stores without a fence.  STRATA_VK_HOST_UNCACHED=0: off.
    VkPhysicalDeviceCoherentMemoryFeaturesAMD dcm_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD};
    {
        const char* e = std::getenv("STRATA_VK_HOST_UNCACHED");
        g_rt.dev_coherent = have_dcm && dcm_q.deviceCoherentMemory == VK_TRUE && !(e && e[0] == '0');
    }
    if (g_rt.dev_coherent) {
        dcm_e.deviceCoherentMemory = VK_TRUE;
        dcm_e.pNext = feats.pNext;
        feats.pNext = &dcm_e;
        denable.push_back(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
    }
    // VK_EXT_subgroup_size_control must be ENABLED for maxSubgroupSize to be reported and for a pin to be legal.
    // It was never added to denable, so the property query (which runs before the device) read 0 and every pinned
    // pipeline was created from a 0-range (validation: requiredSubgroupSize-02762, "maxSubgroupSize (0)").
    {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(g_rt.phys, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> avail(n);
        if (n != 0) vkEnumerateDeviceExtensionProperties(g_rt.phys, nullptr, &n, avail.data());
        bool has = false;
        for (const auto& e : avail)
            if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) has = true;
        if (has) denable.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        g_rt.ext_subgroup_size_control = has;
    }
    VkPhysicalDeviceAddressBindingReportFeaturesEXT abr_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT};
    if (bind_watch_addr() != 0 && have_dev(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME)) {
        abr_e.reportAddressBinding = VK_TRUE;
        abr_e.pNext = feats.pNext;
        feats.pNext = &abr_e;
        denable.push_back(VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
    }
    // VK_EXT_device_fault: after a page fault on the card the driver can name the address (fault_report); no cost before
    VkPhysicalDeviceFaultFeaturesEXT flt_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    if (have_dev(VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &flt_e;
        vkGetPhysicalDeviceFeatures2(g_rt.phys, &f2);
        flt_e.deviceFaultVendorBinary = VK_FALSE;
        flt_e.pNext = nullptr;
        if (flt_e.deviceFault == VK_TRUE) {
            flt_e.pNext = feats.pNext;
            feats.pNext = &flt_e;
            denable.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        }
    }
#if defined(STRATA_VK_NEMOCHONK)
    // the NemoChonk engine's shaders (nemochonk/shaders) read bytes, halves and bf16 words through 8- and 16-bit
    // buffer references and compute in fp16 / int8: those features come on in its own build of this runtime only
    VkPhysicalDeviceVulkan11Features v11_e{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    {
        VkPhysicalDeviceVulkan11Features v11_q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &v11_q;
        vkGetPhysicalDeviceFeatures2(g_rt.phys, &f2);
        v11_e.storageBuffer16BitAccess = v11_q.storageBuffer16BitAccess;
        v11_e.uniformAndStorageBuffer16BitAccess = v11_q.uniformAndStorageBuffer16BitAccess;
        v11_e.pNext = feats.pNext;
        feats.pNext = &v11_e;
        v12.storageBuffer8BitAccess = v12_q.storageBuffer8BitAccess;
        v12.uniformAndStorageBuffer8BitAccess = v12_q.uniformAndStorageBuffer8BitAccess;
        v12.shaderInt8 = v12_q.shaderInt8;
        v12.shaderFloat16 = v12_q.shaderFloat16;
    }
#endif
    bool markers = false;
    if (const char* e = std::getenv("STRATA_VK_MARKERS"); e && e[0] == '1' && have_dev(VK_AMD_BUFFER_MARKER_EXTENSION_NAME)) {
        denable.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        markers = true;
    }
    g_rt.want_marks = markers;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feats;
    dci.queueCreateInfoCount = n_qci;
    dci.pQueueCreateInfos = qcis;
    dci.enabledExtensionCount = static_cast<uint32_t>(denable.size());
    dci.ppEnabledExtensionNames = denable.data();
    if (const VkResult r = vkCreateDevice(g_rt.phys, &dci, nullptr, &g_rt.dev); r != VK_SUCCESS) {
        g_init_error = "vkCreateDevice failed on " + g_rt.vendor_name + " (" + std::to_string(r) + ")";
        return false;
    }
    vkGetDeviceQueue(g_rt.dev, g_rt.qfamily, 0, &g_rt.queue);
    g_rt.n_queues = qci.queueCount;
    for (uint32_t i = 0; i < g_rt.n_queues; ++i) vkGetDeviceQueue(g_rt.dev, g_rt.qfamily, i, &g_rt.queues[i]);
    if (n_qci == 2) {
        g_rt.n_cqueues = qcis[1].queueCount;
        for (uint32_t i = 0; i < g_rt.n_cqueues; ++i) vkGetDeviceQueue(g_rt.dev, g_rt.cfamily, i, &g_rt.cqueues[i]);
        g_rt.share_fams[0] = g_rt.qfamily;
        g_rt.share_fams[1] = g_rt.cfamily;
    }
    g_rt.subgroup_control = pin_ok_feature;
    if (g_rt.share_sem) {
        g_rt.pfnGetSemaphoreFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(vkGetDeviceProcAddr(g_rt.dev, "vkGetSemaphoreFdKHR"));
        g_rt.pfnImportSemaphoreFd =
            reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(vkGetDeviceProcAddr(g_rt.dev, "vkImportSemaphoreFdKHR"));
        g_rt.share_sem = g_rt.pfnGetSemaphoreFd != nullptr && g_rt.pfnImportSemaphoreFd != nullptr;
    }
    if (g_rt.map_placed) {
        VkPhysicalDeviceMapMemoryPlacedPropertiesEXT mpp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        q.pNext = &mpp;
        vkGetPhysicalDeviceProperties2(g_rt.phys, &q);
        if (mpp.minPlacedMemoryMapAlignment > 0) g_rt.placed_align = mpp.minPlacedMemoryMapAlignment;
        g_rt.pfnMapMemory2 = reinterpret_cast<PFN_vkMapMemory2KHR>(vkGetDeviceProcAddr(g_rt.dev, "vkMapMemory2KHR"));
        g_rt.pfnUnmapMemory2 = reinterpret_cast<PFN_vkUnmapMemory2KHR>(vkGetDeviceProcAddr(g_rt.dev, "vkUnmapMemory2KHR"));
        if (!g_rt.pfnMapMemory2 || !g_rt.pfnUnmapMemory2) g_rt.map_placed = false;
    }

    if (g_rt.ext_external_memory_host) {   // the alignment imported host ranges must respect
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT mh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        q.pNext = &mh;
        vkGetPhysicalDeviceProperties2(g_rt.phys, &q);
        if (mh.minImportedHostPointerAlignment > 0) g_rt.import_min_align = mh.minImportedHostPointerAlignment;
        g_rt.pfnGetMemoryHostPointerProperties =
            reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(g_rt.dev, "vkGetMemoryHostPointerPropertiesEXT"));
    }

    // the PROT_NONE VA hole every device pointer lives in (see the memory model at the top)
    g_rt.hole = static_cast<char*>(
        ::mmap(nullptr, kVaHole, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (g_rt.hole == MAP_FAILED) { g_rt.hole = nullptr; g_init_error = "the device-pointer VA reservation failed"; return false; }

    // descriptor set layout (set 0, bindings 1..kMaxBindings storage buffers - the .comp files' layout) +
    // pipeline layout.  Every pipeline binds the whole layout; a shader that declares fewer bindings simply
    // leaves the later ones unwritten (legal: an unwritten binding is only an error to READ it).
    {
        VkDescriptorSetLayoutBinding b[kMaxBindings + 1];
        for (int i = 0; i <= static_cast<int>(kMaxBindings); ++i) {   // 0 = the codebooks, 1..8 = the call's
            b[i] = {};
            b[i].binding = static_cast<uint32_t>(i);
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = kMaxBindings + 1;
        li.pBindings = b;
        vk_log(vkCreateDescriptorSetLayout(g_rt.dev, &li, nullptr, &g_rt.dsl), "vkCreateDescriptorSetLayout");
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushSize};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &g_rt.dsl;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pc;
        vk_log(vkCreatePipelineLayout(g_rt.dev, &pl, nullptr, &g_rt.ppl), "vkCreatePipelineLayout");
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = g_rt.qfamily;
        vk_log(vkCreateCommandPool(g_rt.dev, &pi, nullptr, &g_rt.scratch_pool), "vkCreateCommandPool(scratch)");
        if (g_rt.cfamily != UINT32_MAX) {
            pi.queueFamilyIndex = g_rt.cfamily;
            vk_log(vkCreateCommandPool(g_rt.dev, &pi, nullptr, &g_rt.cscratch_pool), "vkCreateCommandPool(copy scratch)");
        }
        if (!create_iq_tables()) {
            g_init_error = "the i-quant codebook buffer could not be created in device-local host-visible memory";
            return false;
        }
    }

    // ---- the pipeline registry: create every family at init and RECORD every outcome (a kernel that
    // cannot be created on this device - a 64 KiB-LDS sampler on a 32 KiB device - is a visible init fact,
    // not a crash at first use; dispatching a failed pipeline reports kErrorUnsupported with the reason).
    for (int f = 0; f < kFamilyCount; ++f) {
        const int generic = kFamilies[f];
        int dot4 = -1;
        for (int i = 0; i < kShaderCount; ++i)
            if (kShaders[i].dot4 && std::strcmp(kShaders[i].base, kShaders[generic].base) == 0) dot4 = i;
        const bool use_dot4 = g_rt.has_hw_dot4 && dot4 >= 0;
        const int chosen = use_dot4 ? dot4 : generic;
        g_rt.family_dot4[f] = use_dot4;
        g_rt.family_module[f] = chosen;
        const ShaderEntry& s = kShaders[chosen];
        const uint32_t pin = kShaders[generic].pin;   // twins pin identically (kShaders keeps that invariant)

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT pin_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
        pin_ci.requiredSubgroupSize = pin;
        VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = s.bytes;
        sm.pCode = reinterpret_cast<const uint32_t*>(s.spv);
        VkResult r = vkCreateShaderModule(g_rt.dev, &sm, nullptr, &st.module);
        if (r != VK_SUCCESS) { g_rt.pipe_created[chosen] = false; g_rt.pipe_result[chosen] = static_cast<int32_t>(r); continue; }
        st.pName = "main";
        const uint32_t declared = vulkan::declared_subgroup_size(s.spv, s.bytes);
        bool ok_pin = pin == 0;
        if (pin && declared && declared != pin)
            ok_pin = false;   // module and host disagree - refuse rather than reduce at a mystery width
        else if (pin && g_rt.min_sg <= pin && pin <= g_rt.max_sg) {
            if (g_rt.subgroup_control) st.pNext = &pin_ci;   // else the 32-lane workgroup itself caps the subgroup
            ok_pin = true;
        }
        if (!ok_pin) {
            g_rt.pipe_result[chosen] = -900;   // the runtime's own refusal code (negative: no VkResult collides)
        } else {
            g_rt.pin_applied[chosen] = st.pNext != nullptr;
            VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cp.stage = st;
            cp.layout = g_rt.ppl;
            r = vkCreateComputePipelines(g_rt.dev, VK_NULL_HANDLE, 1, &cp, nullptr, &g_rt.pipelines[chosen].p);
            g_rt.pipe_created[chosen] = r == VK_SUCCESS;
            g_rt.pipe_result[chosen] = static_cast<int32_t>(r);
            if (r == VK_SUCCESS) {
                g_rt.pipelines[chosen].shader = chosen;
                g_rt.pipelines[chosen].family = f;
            }
        }
        vkDestroyShaderModule(g_rt.dev, st.module, nullptr);
        if (dot4 >= 0 && !use_dot4) g_rt.pipe_result[dot4] = 1;   // sentinel: module built fine, not selected
    }

    if (std::getenv("STRATA_VULKAN_DEBUG"))
        std::fprintf(stderr, "strata vulkan: %s [%s] on %s, driver %s, dot4=%d pin=%d hostmem=%d lds=%u\n",
                     g_rt.vendor_name.c_str(), g_rt.gfx.empty() ? "unidentified" : g_rt.gfx.c_str(),
                     g_rt.render_node.empty() ? "?" : g_rt.render_node.c_str(), g_rt.driver_note.c_str(),
                     int(g_rt.has_hw_dot4), int(g_rt.subgroup_control), int(g_rt.ext_external_memory_host),
                     g_rt.max_shared);
    start_keep_awake();
    g_ready = true;
    return true;
}

// The current card, ready for work: set up at its first use.
bool rt_init() {
    if (g_ready) return true;
    std::lock_guard<std::mutex> lock(g_boot_mtx);
    if (g_ready) return true;
    if (g_rt.failed) return false;
    if (boot() && open_card()) return true;
    g_rt.failed = true;
    return false;
}

// =========================================================================================================
// pointer resolution
// =========================================================================================================

bool in_hole(const void* p) {
    return g_rt.hole && reinterpret_cast<const char*>(p) >= g_rt.hole &&
           reinterpret_cast<const char*>(p) < g_rt.hole + kVaHole;
}

// the card whose device memory p points into (each card has a hole of its own), or null: not device memory
Runtime* dev_owner(const void* p) {
    if (in_hole(p)) return t_rt;
    for (int k = 0; k < g_n_cards.load(std::memory_order_relaxed); ++k) {
        const char* h = g_rts[k].ready.load(std::memory_order_acquire) ? g_rts[k].hole : nullptr;
        if (h != nullptr && static_cast<const char*>(p) >= h && static_cast<const char*>(p) < h + kVaHole) return &g_rts[k];
    }
    return nullptr;
}

// The device allocation containing a pointer - interior arena pointers included (that is the point of
// keying the map on base addresses and searching it with upper_bound).
const DevAlloc* find_dev(const void* p, uint64_t* off_out, uint64_t* room_out) {
    if (!in_hole(p)) return nullptr;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::shared_lock<std::shared_mutex> ml(g_rt.maps_mu);
    auto it = g_rt.dev_map.upper_bound(a);
    if (it == g_rt.dev_map.begin()) return nullptr;
    --it;
    if (a >= it->first + it->second.size) return nullptr;
    if (off_out) *off_out = a - it->first;
    if (room_out) *room_out = it->first + it->second.size - a;
    return &it->second;
}

// The allocation BASE and byte offset of a device OR pinned-host pointer.  Descriptor bindings take a base plus
// an offset that must meet minStorageBufferOffsetAlignment; a row pointer into a packed embedding table is 2100 B
// in, so kernels that read a table carry the byte offset in a push constant and bind the base (embed_rows.comp,
// gpu::vulkan::buffer_base).
const HostAlloc* find_host(const void* p, uint64_t* off_out);   // below
bool pointer_base(const void* p, const void** base_out, uint64_t* off_out) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (!in_hole(p)) (void) find_host(p, nullptr);   // another card's pinned memory gets its view here first
    std::shared_lock<std::shared_mutex> ml(g_rt.maps_mu);
    if (in_hole(p)) {
        auto it = g_rt.dev_map.upper_bound(a);
        if (it != g_rt.dev_map.begin()) {
            --it;
            if (a < it->first + it->second.size) {
                if (base_out) *base_out = reinterpret_cast<const void*>(it->first);
                if (off_out) *off_out = a - it->first;
                return true;
            }
        }
    }
    auto it = g_rt.host_map.upper_bound(a);
    if (it != g_rt.host_map.begin()) {
        --it;
        if (a < it->first + it->second.size) {
            if (base_out) *base_out = reinterpret_cast<const void*>(it->first);
            if (off_out) *off_out = a - it->first;
            return true;
        }
    }
    return false;
}

bool adopt_host(uintptr_t a);   // below, with the rest of the host model

HostAlloc* find_host_mut(const void* p, uint64_t* off_out) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (int pass = 0; pass < 2; ++pass) {
        {
            std::shared_lock<std::shared_mutex> ml(g_rt.maps_mu);
            auto it = g_rt.host_map.upper_bound(a);
            if (it != g_rt.host_map.begin()) {
                --it;
                if (a < it->first + it->second.size) {
                    if (off_out) *off_out = a - it->first;
                    return &it->second;
                }
            }
        }
        if (pass != 0 || g_n_cards.load(std::memory_order_relaxed) < 2 || !adopt_host(a)) return nullptr;
    }
    return nullptr;
}
const HostAlloc* find_host(const void* p, uint64_t* off_out) { return find_host_mut(p, off_out); }

void import_host_shadow(HostAlloc& h);   // defined below, with the rest of the host model

// The imported shadow is created on the first bind, never at registration.  RADV charges every submit for
// each imported host range it holds: a 2.66 MB blocking copy from inside a registered region measured
// 33 ms at 2 GiB, 104 ms at 8 GiB and 274 ms at 24 GiB (vkQueueSubmit, not the fence wait), while the same
// copy from unregistered memory is 1.0 ms.  The engine registers its 46.84 GiB expert arena and then only
// ever copies out of it, so importing it eagerly cost ~435 ms per fill copy.  The
// shadow is needed for exactly one thing - binding a host pointer to a kernel - so that is when it is made.
bool ensure_host_shadow(HostAlloc& h) {
    if (h.buf != VK_NULL_HANDLE) return true;
    if (h.no_bind || !g_rt.ext_external_memory_host) return false;
    import_host_shadow(h);
    return h.buf != VK_NULL_HANDLE;
}

bool host_span(const HostAlloc& h, uint64_t off, VkBuffer* buf, uint64_t* boff, uint64_t* room);   // below

// A kernel binding must be device memory or pinned host memory with an imported shadow.  Anything else is
// refused at the dispatch - never bound as garbage, never silently skipped.
bool resolve_bind(const void* p, VkBuffer* buf, VkDeviceSize* off) {
    uint64_t o = 0, room = 0;
    if (const DevAlloc* d = find_dev(p, &o, &room)) {
        if (o % g_rt.min_bind_align) return false;   // would violate the descriptor offset rule - say so loudly
        *buf = d->buf; *off = static_cast<VkDeviceSize>(o);
        return true;
    }
    if (HostAlloc* h = find_host_mut(p, &o)) {
        if (h->gtt_chunk != 0) {   // GTT-backed: the chunk holding p (a binding must not cross a chunk's end)
            uint64_t bo = 0, rm = 0;
            VkBuffer b = VK_NULL_HANDLE;
            if (!host_span(*h, o, &b, &bo, &rm) || (bo % g_rt.min_bind_align)) return false;
            *buf = b; *off = static_cast<VkDeviceSize>(bo);
            return true;
        }
        if (!ensure_host_shadow(*h)) return false;   // no shadow (no ext): refuse, never read stale
        if (o % g_rt.min_bind_align) return false;
        *buf = h->buf; *off = static_cast<VkDeviceSize>(o);
        return true;
    }
    return false;
}

// The raw u64 device address of a device pointer (fetch_blobs' blob tables, weight staging): vkGetBufferDeviceAddress
// of the mapped VkBuffer plus the offset inside it.  Device-local allocations carry the address bit when
// the device advertises bufferDeviceAddress; anything else - unknown pointer, pinned host shadow (host
// imports and addressable allocations do not mix) - is refused with false, never a made-up number.
bool device_address_of(const void* p, uint64_t* out) {
    if (!g_rt.bda || !p) return false;
    uint64_t o = 0, room = 0;
    const DevAlloc* d = find_dev(p, &o, &room);
    if (!d) return false;
    if (!d->bda) return false;
    if (out) *out = d->bda + o;
    return true;
}

bool bda_live(uint64_t a) {
    std::shared_lock<std::shared_mutex> ml(g_rt.maps_mu);
    auto it = g_rt.bda_map.upper_bound(a);
    if (it == g_rt.bda_map.begin()) return false;
    --it;
    return a < it->first + it->second;
}

// Is a 64-bit value a VkDeviceAddress that no live allocation contains?  Used by the replay audit
// (STRATA_VK_AUDIT=1): a captured graph bakes push constants, so a pointer that was live at capture and freed
// before the replay is a stale address - the card then reads it and faults with no message.  Only called for
// values that look like a BDA address (a hole-range value would not: those are never put in a push block).
bool address_is_dead(uint64_t a) {
    if (!g_rt.bda || a == 0) return false;
    return !bda_live(a);
}

// =========================================================================================================
// buffers and staging
// =========================================================================================================


Error alloc_device_buffer(void** p, size_t bytes) {
    if (!p || !bytes) return fail(kErrorInvalidValue);
    // 256-byte rounding, plus one 4 KiB page of slack at the top.  The slack is not laziness: a GGUF block is
    // not a multiple of 4 (Q6_K's is 210 bytes), and the shared dot transcription reads a 32-bit word at a byte
    // address, so the last block's last field touches up to 3 bytes past the tensor.  cudaMalloc's own slack
    // hid that on CUDA; a VkBuffer ends exactly where its size says, and reading past it is a VM fault that
    // kills the context with no message (the window's first replay did exactly that on output.weight, Q6_K,
    // 521,472,000 bytes = a whole number of 256-byte grana).  One page covers every block format's tail; the
    // kernel header's contract is unchanged, this only keeps the over-read in bounds.
    // ADD a page; do not round up TO a page.  `((x + 4095) & ~4095)` is the IDENTITY when the tensor is already
    // page-aligned - which every GGUF tensor of a 210-byte-block format is (Q6_K 2560x10240 = 21,504,000 B), so
    // the first version of this line gave exactly the zero slack it was written to remove, and the window
    // faulted at the buffer's last byte.
    const uint64_t size = ((bytes + 255) & ~255ull) + 4096ull;
    if (g_rt.hole_used + size > kVaHole) return fail(kErrorMemoryAllocation);   // the 256 GiB hole is full
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;   // dispatch_indirect's arguments live in ordinary device memory
    VkMemoryAllocateFlagsInfo addr_flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    if (g_rt.bda) {   // raw u64 addresses for fetch_blobs' blob tables (weight staging); the bit is what makes them valid
        bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        addr_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    }
    DevAlloc d;
    share_buffer(bi);
    if (vkCreateBuffer(g_rt.dev, &bi, nullptr, &d.buf) != VK_SUCCESS) return fail(kErrorMemoryAllocation);
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_rt.dev, d.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (g_rt.bda) ai.pNext = &addr_flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_find_type(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vkprof_alloc(g_rt.dev, &ai, nullptr, &d.mem) != VK_SUCCESS) {
        vkDestroyBuffer(g_rt.dev, d.buf, nullptr);
        return fail(kErrorMemoryAllocation);   // real VRAM exhaustion - the same error CUDA reports
    }
    if (vkBindBufferMemory(g_rt.dev, d.buf, d.mem, 0) != VK_SUCCESS) {
        vkprof_free(g_rt.dev, d.mem, nullptr);
        vkDestroyBuffer(g_rt.dev, d.buf, nullptr);
        return fail(kErrorMemoryAllocation);
    }
    d.size = size;
    if (g_rt.bda) {
        VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bai.buffer = d.buf;
        d.bda = vkGetBufferDeviceAddress(g_rt.dev, &bai);
        if (d.bda) {
            std::unique_lock<std::shared_mutex> ml(g_rt.maps_mu);
            g_rt.bda_map[d.bda] = size;
        }
    }
    // STRATA_VK_ALLOC_LOG=1: every device allocation with the BDA range it will own.  A VM fault names an
    // address; matching it against this list identifies the buffer (its size and range) without a debugger.
    static const bool alloc_log = std::getenv("STRATA_VK_ALLOC_LOG") != nullptr;
    // STRATA_VK_ALLOC_SIZE=<bytes>: a backtrace for allocations of exactly that size (which buffer is this?)
    static const long alloc_size = [] { const char* e = std::getenv("STRATA_VK_ALLOC_SIZE"); return e ? std::atol(e) : 0L; }();
    if (alloc_size > 0 && (long) size >= alloc_size - 4096 && (long) size <= alloc_size + 4096) {
        std::fprintf(stderr, "vk alloc of %llu (asked %zu) - who:\n", (unsigned long long) size, bytes);
        void* bt[24];
        const int n = backtrace(bt, 24);
        backtrace_symbols_fd(bt, n, 2);
    }
    if (alloc_log && g_rt.bda) {
        VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bai.buffer = d.buf;
        const VkDeviceAddress ba = vkGetBufferDeviceAddress(g_rt.dev, &bai);
        std::fprintf(stderr, "vk alloc %p size %llu bda 0x%llx-0x%llx\n", (const void*) (g_rt.hole + g_rt.hole_used),
                     (unsigned long long) size, (unsigned long long) ba, (unsigned long long) (ba + size));
    }
    std::unique_lock<std::shared_mutex> ml(g_rt.maps_mu);
    const void* ptr = g_rt.hole + g_rt.hole_used;   // PROT_NONE: the address is a token, not a CPU view
    g_rt.hole_used += size;
    g_rt.dev_map[reinterpret_cast<uintptr_t>(ptr)] = d;
    g_rt.vram_used += req.size;
    ml.unlock();
    *p = const_cast<void*>(ptr);
    return kSuccess;
}

// The shadow buffer that lets a kernel bind pinned host memory directly (VK_EXT_external_memory_host).
// Failure here is survivable: the memory stays tracked and copyable; only direct binding refuses later.
void import_host_shadow(HostAlloc& h) {
    if (!g_rt.ext_external_memory_host) return;
    VkExternalMemoryBufferCreateInfo eb{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    eb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &eb;
    bi.size = h.size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    share_buffer(bi);
    if (vkCreateBuffer(g_rt.dev, &bi, nullptr, &h.buf) != VK_SUCCESS) { h.buf = VK_NULL_HANDLE; return; }
    vkprof_import(h.size);
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_rt.dev, h.buf, &req);
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = h.base;   // the span comes from VkMemoryAllocateInfo::allocationSize (1.4 headers)
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &imp;
    ai.allocationSize = h.size;
    // A HOST-POINTER IMPORT MUST USE A TYPE THE IMPORT SUPPORTS (VUID-VkMemoryAllocateInfo-memoryTypeIndex-01744):
    // the index has to come from vkGetMemoryHostPointerPropertiesEXT, not from the buffer's own requirements.
    // Picking from req.memoryTypeBits chose a DEVICE_LOCAL type (2) for a host range whose allowed set was 0x20,
    // so every pinned-host binding read memory the GPU never saw - the shape of "right tokens sometimes".
    VkMemoryHostPointerPropertiesEXT hpp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    uint32_t type_index = UINT32_MAX;
    if (g_rt.pfnGetMemoryHostPointerProperties != nullptr &&
        g_rt.pfnGetMemoryHostPointerProperties(g_rt.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                               h.base, &hpp) == VK_SUCCESS) {
        for (uint32_t i = 0; i < g_rt.memprops.memoryTypeCount; ++i) {
            if (!(hpp.memoryTypeBits & (1u << i))) continue;
            const auto f = g_rt.memprops.memoryTypes[i].propertyFlags;
            if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) { type_index = i; break; }
            if (type_index == UINT32_MAX) type_index = i;
        }
    }
    ai.memoryTypeIndex = type_index;
    if (type_index == UINT32_MAX || vkprof_alloc(g_rt.dev, &ai, nullptr, &h.mem) != VK_SUCCESS ||
        vkBindBufferMemory(g_rt.dev, h.buf, h.mem, 0) != VK_SUCCESS) {
        if (h.mem) vkprof_free(g_rt.dev, h.mem, nullptr);
        vkDestroyBuffer(g_rt.dev, h.buf, nullptr);
        h.mem = VK_NULL_HANDLE;
        h.buf = VK_NULL_HANDLE;
    }
}

void gtt_release(HostAlloc& h, bool keep);
void destroy_host_shadow(HostAlloc& h) {
    if (h.foreign) {   // imports: the memory and its mapping are the owner's
        if (h.mem) vkprof_free(g_rt.dev, h.mem, nullptr);
        if (h.buf) vkDestroyBuffer(g_rt.dev, h.buf, nullptr);
        h = HostAlloc{};
        return;
    }
    if (h.gtt_chunk != 0) gtt_release(h, !h.owned);   // a registration hands the caller its bytes back
    if (h.driver && h.mem) vkUnmapMemory(g_rt.dev, h.mem);   // driver memory: this IS the allocation
    if (h.mem) vkprof_free(g_rt.dev, h.mem, nullptr);
    if (h.buf) vkDestroyBuffer(g_rt.dev, h.buf, nullptr);
    h = HostAlloc{};
}

// The cudaHostAlloc / cudaHostRegister core (the public host_alloc_raw / host_register funnel here).
// owned=true: the runtime mmaps page-aligned memory and hands back that address (the CPU keeps it; the
// device sees it through the imported shadow - identity, as pinned memory means on CUDA).  owned=false:
// caller-owned memory is tracked.  Neither imports anything here: the shadow is made at the first kernel
// bind (ensure_host_shadow), because holding an imported range costs every submit a scan of it.  A pointer
// RADV will not import still degrades to nothing - tracked and copyable, direct binding refused later.
// An OWNED pinned allocation (cudaHostAlloc) comes from the driver - host-visible, coherent, cached when the
// device offers it - and is mapped, instead of mmap + a host-pointer import.  An imported host range is a
// userptr BO: amdgpu re-validates its pages on every command submission, so one 322 MiB import (the token
// embedding in mapped host memory) measured 1.46 ms per vkQueueSubmit over a decode's ~2400 submits per token
// (STRATA_VK_PROFILE, RX 6900 XT, 2026-12-05).  Driver memory has no such per-submit cost.  Caller-owned
// registrations (cudaHostRegister) still import, lazily.  STRATA_VK_HOST_DRIVER=0 restores mmap + import; a
// request the driver refuses (above maxMemoryAllocationSize, GTT exhausted) falls back to it silently.
bool host_alloc_driver(size_t sz, HostAlloc* h) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_HOST_DRIVER"); return !(e && e[0] == '0'); }();
    if (!on) return false;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sz;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    // a device address too (host_device_address): a kernel can then read pinned host memory at addresses it computes
    // itself - kv_stream's copy of the K/V blocks its resolve chose on the device
    VkMemoryAllocateFlagsInfo addr_flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    if (g_rt.bda) {
        bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        addr_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    }
    VkBuffer buf = VK_NULL_HANDLE;
    share_buffer(bi);
    if (vkCreateBuffer(g_rt.dev, &bi, nullptr, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_rt.dev, buf, &req);
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t ti = UINT32_MAX;
    // device-uncached first (VK_AMD_device_coherent_memory): CPU-cached, never in the GPU's caches - the hand-off
    // words, plans and rows the CPU and GPU pass each other mid-window are seen at once on both sides
    if (g_rt.dev_coherent) {
        const VkMemoryPropertyFlags uc = hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
                                         VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
        for (uint32_t i = 0; i < g_rt.memprops.memoryTypeCount && ti == UINT32_MAX; ++i) {
            const auto f = g_rt.memprops.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & uc) == uc && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ti = i;
        }
    }
    const bool uncached_type = ti != UINT32_MAX;
    for (uint32_t i = 0; i < g_rt.memprops.memoryTypeCount && ti == UINT32_MAX; ++i) {   // cached, not device-local
        const auto f = g_rt.memprops.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u << i)) && (f & (hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) == (hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) &&
            !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            ti = i;
    }
    if (ti == UINT32_MAX) ti = mem_find_type(req, hv);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (g_rt.bda) ai.pNext = &addr_flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ti;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (ti == UINT32_MAX || vkprof_alloc(g_rt.dev, &ai, nullptr, &mem) != VK_SUCCESS ||
        vkBindBufferMemory(g_rt.dev, buf, mem, 0) != VK_SUCCESS ||
        vkMapMemory(g_rt.dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || mapped == nullptr) {
        if (mem) vkprof_free(g_rt.dev, mem, nullptr);
        vkDestroyBuffer(g_rt.dev, buf, nullptr);
        return false;
    }
    std::memset(mapped, 0, sz);   // mmap's anonymous pages were zero; keep that contract
    h->base = mapped;
    h->buf = buf;
    h->mem = mem;
    h->driver = true;
    h->dev_uncached = uncached_type;
    return true;
}

// ---- GTT-backed pinned ranges ------------------------------------------------------------------------------------
// A large registration (the 46.84 GiB expert arena) is copied from all through a decode: the PCIe share of the
// misses and the adaptive tier's swaps are DMA copies out of it.  Importing it as a host pointer makes the kernel
// walk every page of it at every submit (274 ms at 24 GiB, see ensure_host_shadow), and without an import each copy
// went through a staging memcpy on the CPU, ~4 GB/s, inside the dispatch plan.  When the range is anonymous memory
// that holds nothing yet (cudaHostRegister before any page is touched, as PinnedArena does), its pages are replaced
// by driver memory (GTT, CPU-cached) mapped at the same addresses with VK_EXT_map_memory_placed: the CPU sees the
// same pointers, and the copy engine reads the memory directly.  STRATA_VK_HOST_GTT=0 turns it off.
// 2 GiB: under maxMemoryAllocationSize / maxBufferSize (4 GiB on RADV).  STRATA_VK_GTT_CHUNK_MIB sets another size
// (vulkan_runtime_test uses it to put chunk boundaries inside a small range).
const uint64_t kGttChunk = [] {
    const char* e = std::getenv("STRATA_VK_GTT_CHUNK_MIB");
    const uint64_t mib = e ? std::strtoull(e, nullptr, 10) : 0;
    return mib > 0 && mib <= 2048 ? mib << 20 : 2ull << 30;
}();
constexpr uint64_t kGttMin = 256ull << 20;          // smaller ranges keep the old model

// every page of [base, base+bytes) belongs to private anonymous mappings (no file, read-write) and none is resident:
// the content is zeros, so replacing the pages loses nothing
bool anon_untouched(uintptr_t base, uint64_t bytes) {
    std::FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return false;
    const uintptr_t end = base + bytes;
    uintptr_t covered = base;
    char line[512];
    bool ok = true;
    while (ok && std::fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0, off = 0, inode = 0;
        char perms[8] = {0}, dev[16] = {0};
        if (std::sscanf(line, "%llx-%llx %7s %llx %15s %llu", &lo, &hi, perms, &off, dev, &inode) != 6) continue;
        if (hi <= base || lo >= end) continue;
        if (lo > covered || inode != 0 || std::strncmp(perms, "rw-p", 4) != 0) ok = false;
        const char* path = std::strchr(line, '/');
        if (path != nullptr) ok = false;
        covered = std::max<uintptr_t>(covered, uintptr_t(hi));
    }
    std::fclose(f);
    if (!ok || covered < end) return false;
    const uint64_t pages = bytes / 4096;
    std::vector<unsigned char> vec(size_t(std::min<uint64_t>(pages, 1ull << 20)));
    for (uint64_t at = 0; at < pages; at += vec.size()) {
        const uint64_t n = std::min<uint64_t>(vec.size(), pages - at);
        if (mincore(reinterpret_cast<void*>(base + at * 4096), size_t(n * 4096), vec.data()) != 0) return false;
        for (uint64_t i = 0; i < n; ++i)
            if (vec[size_t(i)] & 1) return false;
    }
    return true;
}

// chunk i back to ordinary anonymous memory at the same address; keep = carry the bytes over
void gtt_release_chunk(HostAlloc& h, size_t i, bool keep) {
    OnCard on(h.gcard.empty() ? t_rt : h.gcard[i]);
    const uint64_t at = uint64_t(i) * h.gtt_chunk;
    const uint64_t n = std::min<uint64_t>(h.gtt_chunk, h.size - at);
    char* addr = static_cast<char*>(h.base) + at;
    void* tmp = MAP_FAILED;
    if (keep) {
        tmp = mmap(nullptr, size_t(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (tmp != MAP_FAILED) std::memcpy(tmp, addr, size_t(n));
    }
    if (h.gmem[i] != VK_NULL_HANDLE) {
        VkMemoryUnmapInfoKHR ui{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR};
        ui.memory = h.gmem[i];
        ui.flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT;   // the range stays reserved: nothing else lands in it meanwhile
        g_rt.pfnUnmapMemory2(g_rt.dev, &ui);
    }
    if (tmp != MAP_FAILED) {
        if (mremap(tmp, size_t(n), size_t(n), MREMAP_MAYMOVE | MREMAP_FIXED, addr) == MAP_FAILED) {
            std::memcpy(mmap(addr, size_t(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0), tmp,
                        size_t(n));
            munmap(tmp, size_t(n));
        }
    } else {
        mmap(addr, size_t(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    }
    if (h.gmem[i] != VK_NULL_HANDLE) vkprof_free(g_rt.dev, h.gmem[i], nullptr);
    if (h.gbuf[i] != VK_NULL_HANDLE) vkDestroyBuffer(g_rt.dev, h.gbuf[i], nullptr);
    h.gmem[i] = VK_NULL_HANDLE;
    h.gbuf[i] = VK_NULL_HANDLE;
}

void gtt_release(HostAlloc& h, bool keep) {
    for (size_t i = 0; i < h.gbuf.size(); ++i) gtt_release_chunk(h, i, keep);
    h.gbuf.clear();
    h.gmem.clear();
    h.gcard.clear();
    h.gtt_chunk = 0;
}

// THE GTT BUDGET.  amdgpu lets a process allocate more driver (GTT) memory than the kernel's GTT limit - by default half
// of the RAM - and fails the first command submission that needs it all resident: "radv/amdgpu: Not enough memory for
// command submission", then device lost.  A 64 GB computer has a 31 GiB limit and the expert arena alone is 46.84 GiB
// (RX 9070 XT box, 2026-12-07).  So a range is backed only up to what the host heap's budget has left, keeping
// STRATA_VK_GTT_RESERVE_MIB (default 6144) for the driver memory allocated after it - the K/V host copy, the staging
// pool, cudaHostAlloc buffers.  A range that does not fit is backed in part: its first chunks, the rest staged by the
// CPU (the copy path checks that a direct copy lies inside the backed part).
uint64_t gtt_room(uint32_t heap) {
    static const uint64_t reserve = [] {
        const char* e = std::getenv("STRATA_VK_GTT_RESERVE_MIB");
        return (e ? std::strtoull(e, nullptr, 10) : 6144ull) << 20;
    }();
    uint64_t total = g_rt.memprops.memoryHeaps[heap].size, used = 0;
    if (g_rt.budget_ext) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        p2.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(g_rt.phys, &p2);
        if (budget.heapBudget[heap] > 0) {
            total = budget.heapBudget[heap];
            used = budget.heapUsage[heap];
        }
    }
    return total > used + reserve ? total - used - reserve : 0;
}

// the bytes of a GTT-backed range that are backed: its first gbuf.size() chunks
uint64_t gtt_backed(const HostAlloc& h) {
    return h.gtt_chunk == 0 ? 0 : std::min<uint64_t>(h.size, uint64_t(h.gbuf.size()) * h.gtt_chunk);
}

// Which card copies which part of the next large registration: {end offset, card}, ascending (host_cards_next).  A layer
// split's expert arena: each layer's experts are the memory of the card that runs the layer, so every card's copy engine
// reads its own directly.
std::mutex g_plan_mu;
std::vector<std::pair<uint64_t, int>> g_cards_plan;
Runtime* plan_card(const std::vector<std::pair<uint64_t, int>>& plan, uint64_t at) {
    for (const auto& p : plan)
        if (at < p.first) return p.second >= 0 && p.second < g_n_cards.load() ? &g_rts[p.second] : t_rt;
    return plan.empty() || plan.back().second < 0 || plan.back().second >= g_n_cards.load() ? t_rt : &g_rts[plan.back().second];
}

bool back_with_gtt(HostAlloc& h) {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_HOST_GTT"); return !(e && e[0] == '0'); }();
    const uintptr_t base = reinterpret_cast<uintptr_t>(h.base);
    if (!on || !g_rt.map_placed || h.size < kGttMin || (base % g_rt.placed_align) || (h.size % g_rt.placed_align) ||
        (kGttChunk % g_rt.placed_align))
        return false;
    if (!anon_untouched(base, h.size)) return false;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    std::vector<std::pair<uint64_t, int>> plan;
    if (g_n_cards.load() > 1) {
        std::lock_guard<std::mutex> lk(g_plan_mu);
        plan = g_cards_plan;
    }
    for (const auto& p : plan) {   // every card of it ready and able, else the plain way
        if (p.second < 0 || p.second >= g_n_cards.load()) { plan.clear(); break; }
        OnCard on(&g_rts[p.second]);
        if (!rt_init() || !g_rt.map_placed || (base % g_rt.placed_align) || (h.size % g_rt.placed_align)) { plan.clear(); break; }
    }
    // smaller chunks under a plan: the one that holds a boundary is one card's, the other stages its share of it
    const uint64_t chunk = plan.empty() ? kGttChunk : std::min<uint64_t>(kGttChunk, 256ull << 20);
    size_t n_chunks = size_t((h.size + chunk - 1) / chunk);
    {   // the budget: whole chunks while the host heap has room
        uint32_t heap = UINT32_MAX;
        for (uint32_t t = 0; t < g_rt.memprops.memoryTypeCount && heap == UINT32_MAX; ++t) {
            const auto f = g_rt.memprops.memoryTypes[t].propertyFlags;
            if ((f & want) == want && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) heap = g_rt.memprops.memoryTypes[t].heapIndex;
        }
        const uint64_t room = heap == UINT32_MAX ? 0 : gtt_room(heap);
        const size_t fit = size_t(std::min<uint64_t>(n_chunks, room / chunk));
        if (fit < n_chunks)
            std::fprintf(stderr, "strata vulkan: %.2f GiB of pinned memory, %.2f GiB of it backed by driver memory: the GPU's "
                                 "share of system memory (GTT, %.1f GiB left) is smaller; copies from the rest are staged by "
                                 "the CPU (raising the kernel's GTT limit, ttm.pages_limit, lets all of it be backed)\n",
                         double(h.size) / 1073741824.0, double(uint64_t(fit) * chunk) / 1073741824.0,
                         double(room) / 1073741824.0);
        if (fit == 0) return false;
        n_chunks = fit;
    }
    h.gtt_chunk = chunk;
    h.gbuf.assign(n_chunks, VK_NULL_HANDLE);
    h.gmem.assign(n_chunks, VK_NULL_HANDLE);
    if (!plan.empty()) {
        h.gcard.resize(n_chunks);
        for (size_t i = 0; i < n_chunks; ++i) h.gcard[i] = plan_card(plan, uint64_t(i) * chunk + chunk / 2);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n_chunks; ++i) {
        const uint64_t n = std::min<uint64_t>(chunk, h.size - uint64_t(i) * chunk);
        OnCard on_card(h.gcard.empty() ? t_rt : h.gcard[i]);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = n;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        share_buffer(bi);
        bool ok = vkCreateBuffer(g_rt.dev, &bi, nullptr, &h.gbuf[i]) == VK_SUCCESS;
        VkMemoryRequirements req{};
        uint32_t ti = UINT32_MAX;
        if (ok) {
            vkGetBufferMemoryRequirements(g_rt.dev, h.gbuf[i], &req);
            for (uint32_t t = 0; t < g_rt.memprops.memoryTypeCount && ti == UINT32_MAX; ++t) {
                const auto f = g_rt.memprops.memoryTypes[t].propertyFlags;
                if ((req.memoryTypeBits & (1u << t)) && (f & want) == want && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ti = t;
            }
            ok = ti != UINT32_MAX && req.size == n;   // the mapping must be exactly the chunk
        }
        if (ok) {
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = n;
            ai.memoryTypeIndex = ti;
            ok = vkprof_alloc(g_rt.dev, &ai, nullptr, &h.gmem[i]) == VK_SUCCESS &&
                 vkBindBufferMemory(g_rt.dev, h.gbuf[i], h.gmem[i], 0) == VK_SUCCESS;
        }
        if (ok) {
            VkMemoryMapPlacedInfoEXT pi{VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
            pi.pPlacedAddress = reinterpret_cast<void*>(base + uint64_t(i) * chunk);
            VkMemoryMapInfoKHR mi{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR};
            mi.pNext = &pi;
            mi.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
            mi.memory = h.gmem[i];
            mi.offset = 0;
            mi.size = VK_WHOLE_SIZE;
            void* got = nullptr;
            ok = g_rt.pfnMapMemory2(g_rt.dev, &mi, &got) == VK_SUCCESS && got == pi.pPlacedAddress;
            if (!ok && got != nullptr) {   // mapped somewhere else: undo that mapping only
                VkMemoryUnmapInfoKHR ui{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR};
                ui.memory = h.gmem[i];
                g_rt.pfnUnmapMemory2(g_rt.dev, &ui);
            }
        }
        if (!ok) {
            // chunks 0..i-1 are mapped in place; chunk i is not (its pages are still the caller's)
            if (h.gmem[i] != VK_NULL_HANDLE) vkprof_free(g_rt.dev, h.gmem[i], nullptr);
            if (h.gbuf[i] != VK_NULL_HANDLE) vkDestroyBuffer(g_rt.dev, h.gbuf[i], nullptr);
            h.gbuf.resize(i);
            h.gmem.resize(i);
            if (!h.gcard.empty()) h.gcard.resize(i);
            gtt_release(h, false);   // zeros then and zeros now
            std::fprintf(stderr, "strata vulkan: %.2f GiB of pinned memory could not be backed by driver memory "
                                 "(chunk %zu of %zu); its copies are staged by the CPU\n",
                         double(h.size) / 1073741824.0, i, n_chunks);
            return false;
        }
    }
    static const bool say = std::getenv("STRATA_VK_PROFILE") != nullptr;
    if (say)
        std::fprintf(stderr, "strata vulkan profile: %.2f GiB of pinned memory backed by driver memory in %zu chunks, %.0f ms\n",
                     double(h.size) / 1073741824.0, n_chunks,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// ---- pinned memory on the other cards --------------------------------------------------------------------------------
// CUDA's pinned memory is every card's.  Here an allocation belongs to the card whose driver made it.  Another card stages
// its copies of it, and does not bind it.  (Sharing the allocation as a dma-buf gave direct copies, but then the kernel holds
// back EVERY submission of the importing card while the exporting card runs one: with a 60 ms spin on an RX 7900 XTX an
// unrelated fill on an RX 6900 XT took 55 ms, 0.14 ms without.  A layer split's cards must run at the same time.)
// A large registration can be spread over the cards instead (host_cards_next): each copies its own part directly.
// A plain registration (no driver memory behind it) is imported from its host pointer on each card, with no such tie:
// memory that kernels of two cards bind is registered, not allocated.
std::mutex g_adopt_mu;

// The current card's view of the pinned range around `a`, when another card holds one.
bool adopt_host(uintptr_t a) {
    std::lock_guard<std::mutex> lk(g_adopt_mu);
    for (int k = 0; k < g_n_cards.load(); ++k) {
        Runtime& o = g_rts[k];
        if (&o == t_rt || !o.ready.load(std::memory_order_acquire)) continue;
        HostAlloc h;
        {
            std::shared_lock<std::shared_mutex> ml(o.maps_mu);
            auto it = o.host_map.upper_bound(a);
            if (it == o.host_map.begin()) continue;
            --it;
            const HostAlloc& s = it->second;
            if (a >= it->first + s.size || s.foreign) continue;
            h.base = s.base;
            h.size = s.size;
            h.no_bind = s.driver || s.gtt_chunk != 0;
            if (!s.gcard.empty()) {   // the chunks that are this card's own memory (host_cards_next)
                h.gtt_chunk = s.gtt_chunk;
                h.gbuf.assign(s.gbuf.size(), VK_NULL_HANDLE);
                for (size_t i = 0; i < s.gbuf.size(); ++i)
                    if (s.gcard[i] == t_rt) h.gbuf[i] = s.gbuf[i];
            }
        }
        h.foreign = true;
        std::unique_lock<std::shared_mutex> ml(g_rt.maps_mu);
        g_rt.host_map.emplace(reinterpret_cast<uintptr_t>(h.base), h);   // (another thread's view of it stays: g_adopt_mu orders them)
        return true;
    }
    return false;
}

// can the copy engine of this card read [off, off + bytes) of a pinned range directly?
bool host_direct(const HostAlloc& h, uint64_t off, uint64_t bytes) {
    if (h.buf != VK_NULL_HANDLE) return off + bytes <= h.size;
    if (bytes == 0 || off + bytes > gtt_backed(h)) return false;
    if (h.foreign || !h.gcard.empty())   // each chunk it touches this card's
        for (uint64_t i = off / h.gtt_chunk; i <= (off + bytes - 1) / h.gtt_chunk; ++i)
            if (h.foreign ? h.gbuf[size_t(i)] == VK_NULL_HANDLE : h.gcard[size_t(i)] != t_rt) return false;
    return true;
}

// the card that allocated or registered the pinned range starting at `a` (the current one when none did)
Runtime* host_owner(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    auto owns = [a](Runtime& r) {
        std::shared_lock<std::shared_mutex> ml(r.maps_mu);
        auto it = r.host_map.find(a);
        return it != r.host_map.end() && !it->second.foreign;
    };
    if (g_n_cards.load(std::memory_order_relaxed) < 2 || owns(g_rt)) return t_rt;
    for (int k = 0; k < g_n_cards.load(); ++k)
        if (g_rts[k].ready.load(std::memory_order_acquire) && owns(g_rts[k])) return &g_rts[k];
    return t_rt;
}

// the other cards' views of the range starting at `a`, before its owner lets go of it
void sync_all();
void drop_views(const void* p) {
    for (int k = 0; k < g_n_cards.load(std::memory_order_relaxed); ++k) {
        if (&g_rts[k] == t_rt || !g_rts[k].ready.load(std::memory_order_acquire)) continue;
        OnCard on(&g_rts[k]);
        std::unique_lock<std::shared_mutex> ml(g_rt.maps_mu);
        auto it = g_rt.host_map.find(reinterpret_cast<uintptr_t>(p));
        if (it == g_rt.host_map.end() || !it->second.foreign) continue;
        ml.unlock();
        g_rt.n_syncs.fetch_add(1);
        sync_all();
        destroy_host_shadow(it->second);
        g_rt.free_gen.fetch_add(1);
        ml.lock();
        g_rt.host_map.erase(it);
    }
}

// the buffer and offset under host offset `off` of a pinned range, and the bytes from there to the end of that buffer
bool host_span(const HostAlloc& h, uint64_t off, VkBuffer* buf, uint64_t* boff, uint64_t* room) {
    if (h.gtt_chunk != 0) {
        const size_t i = size_t(off / h.gtt_chunk);
        if (i >= h.gbuf.size() || h.gbuf[i] == VK_NULL_HANDLE || (!h.foreign && !h.gcard.empty() && h.gcard[i] != t_rt)) return false;
        *buf = h.gbuf[i];
        *boff = off % h.gtt_chunk;
        *room = std::min<uint64_t>(h.gtt_chunk, h.size - uint64_t(i) * h.gtt_chunk) - *boff;
        return true;
    }
    if (h.buf == VK_NULL_HANDLE || off >= h.size) return false;
    *buf = h.buf;
    *boff = off;
    *room = h.size - off;
    return true;
}

Error host_alloc_common(void** p, size_t bytes, bool owned, unsigned flags) {
    (void) flags;   // portable/mapped are the model itself here; read-only registration is not enforced
    if (!p || !bytes) return kErrorInvalidValue;
    const size_t sz = (bytes + 4095) & ~static_cast<size_t>(4095);
    void* base = nullptr;
    HostAlloc h;
    if (owned && host_alloc_driver(sz, &h)) {
        base = h.base;   // driver memory, mapped: the buffer the kernels bind is the allocation itself
    } else if (owned) {
        base = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) return kErrorMemoryAllocation;
    } else {
        base = *p;   // the caller's own address stays the key and the CPU address
    }
    h.base = base;
    h.size = sz;
    h.owned = owned;
    if (!h.driver) (void) back_with_gtt(h);   // large and untouched: driver memory in place (see above)
    {
        std::unique_lock<std::shared_mutex> ml(g_rt.maps_mu);
        g_rt.host_map[reinterpret_cast<uintptr_t>(base)] = h;
    }
    *p = base;
    return kSuccess;
}

// THE STAGING POOL.  A staged copy used to allocate, map and free its own VkDeviceMemory: the kernel allocated and
// zeroed the pages, the memcpy faulted them in, and the retire unmapped them - a 2.66 MB expert blob went up at
// ~4 GB/s (the PCIe probe's 4.1 GB/s; the adaptive tier's blocking slot fills were 17 of 23 stack samples of a
// decode, 2026-12-05).  Chunks are now kept, mapped and touched, in power-of-two classes from 1 MiB, and handed
// back when their Submit retires (the GPU is done with them).  Uploads are write-combined (CPU streaming writes; cached on RX 9000, see alloc_staging_raw);
// readbacks come from CACHED memory - a CPU read of write-combined memory is uncached, one load at a time.
constexpr int kStageClasses = 8;                     // 1 MiB .. 128 MiB (kStageChunk is 64 MiB)
constexpr uint64_t kStagePoolCap = 512ull << 20;     // pooled upload bytes kept beyond that are freed
// Downloads keep a budget of their own: the uploads fill the shared one at start (the 497 MiB of a session's first
// upload), and a conversation checkpoint's 112 MB download then allocated 15 staging buffers each save (~30 ms of a
// 60 ms save on an RX 7900 XTX).  Small: the staging memory is GTT, which some computers are short of.
constexpr uint64_t kStagePoolCapDown = 128ull << 20;
struct StagePool {
    std::mutex m;
    std::vector<StagedChunk> free_[2][kStageClasses];
    uint64_t pooled[2] = {0, 0};   // uploads, downloads
};
StagePool& stage_pool() { static StagePool p[kMaxCards]; return p[t_rt - g_rts]; }
int stage_class(uint64_t bytes) {
    int k = 0;
    while (k < kStageClasses - 1 && (1ull << (20 + k)) < bytes) ++k;
    return (1ull << (20 + k)) >= bytes ? k : -1;
}

Error alloc_staging_raw(StagedChunk* s, uint64_t bytes, bool down) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    share_buffer(bi);
    if (vkCreateBuffer(g_rt.dev, &bi, nullptr, &s->buf) != VK_SUCCESS) return kErrorMemoryAllocation;
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(g_rt.dev, s->buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Uploads from CACHED memory on RX 9000 (gfx12): the Qwen4 Compact .strata prompt of 3,965 tokens 1,469 -> 1,380 ms (RX 9070 XT, two runs
    // each, 2026-12-19); RX 7900 XTX the same, RX 6900 XT ~30 ms of 3,460 faster, so the other cards keep write-combined uploads.
    // STRATA_VK_STAGE_UP_CACHED=1 / 0: cached / write-combined on every card.
    static const int up_env = [] { const char* e = std::getenv("STRATA_VK_STAGE_UP_CACHED"); return e && *e ? int(e[0] == '1') : -1; }();
    const bool up_cached = up_env >= 0 ? up_env == 1 : g_rt.gfx.rfind("gfx12", 0) == 0;
    ai.memoryTypeIndex = down || up_cached ? mem_find_type(req, hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : UINT32_MAX;
    if (ai.memoryTypeIndex == UINT32_MAX) ai.memoryTypeIndex = mem_find_type(req, hv);
    if (ai.memoryTypeIndex == UINT32_MAX || vkprof_alloc(g_rt.dev, &ai, nullptr, &s->mem) != VK_SUCCESS ||
        vkBindBufferMemory(g_rt.dev, s->buf, s->mem, 0) != VK_SUCCESS ||
        vkMapMemory(g_rt.dev, s->mem, 0, bytes, 0, &s->mapped) != VK_SUCCESS) {
        if (s->mem) vkprof_free(g_rt.dev, s->mem, nullptr);
        vkDestroyBuffer(g_rt.dev, s->buf, nullptr);
        *s = StagedChunk{};
        return kErrorMemoryAllocation;
    }
    s->bytes = bytes;
    s->down = down;
    return kSuccess;
}

Error alloc_staging(StagedChunk* s, uint64_t bytes, bool down) {
    const int k = stage_class(bytes);
    if (k < 0) return alloc_staging_raw(s, bytes, down);
    StagePool& p = stage_pool();
    {
        std::lock_guard<std::mutex> lk(p.m);
        auto& fl = p.free_[down ? 1 : 0][k];
        if (!fl.empty()) {
            *s = fl.back();
            fl.pop_back();
            p.pooled[down ? 1 : 0] -= s->bytes;
            return kSuccess;
        }
    }
    const Error e = alloc_staging_raw(s, 1ull << (20 + k), down);
    if (e != kSuccess) return e;
    std::memset(s->mapped, 0, s->bytes);   // fault the pages in once, here, not in every copy
    s->cls = k;
    return kSuccess;
}

void destroy_staging(StagedChunk* s) {
    if (s->mapped) vkUnmapMemory(g_rt.dev, s->mem);
    if (s->buf) vkDestroyBuffer(g_rt.dev, s->buf, nullptr);
    if (s->mem) vkprof_free(g_rt.dev, s->mem, nullptr);
    *s = StagedChunk{};
}

// A chunk that comes back to a full pool makes room by giving back pooled chunks of a LARGER class (largest first)
// rather than being freed itself: the session's first upload leaves the pool full of large chunks that nothing
// asks for again, and the prompt path's small staged copies (~200 1 MiB chunks a 2K prompt on an RX 7900 XTX, all
// in flight at once) were then allocated and freed every prompt - a GTT allocation and its page-table update beside
// the running prompt, which went with prompts that stalled ~0.9 s on that card (2026-12-08).  The pool's cap holds;
// once the large chunks are gone, the small ones are kept and the prompt path allocates nothing.
// STRATA_VK_STAGE_TRIM=0: the old behaviour (a chunk that does not fit is freed).
void free_staging(StagedChunk* s) {
    std::vector<StagedChunk> drop;
    if (s->cls >= 0) {
        static const bool trim = [] { const char* e = std::getenv("STRATA_VK_STAGE_TRIM"); return !(e && e[0] == '0'); }();
        StagePool& p = stage_pool();
        std::unique_lock<std::mutex> lk(p.m);
        const int d = s->down ? 1 : 0;
        const uint64_t cap = s->down ? kStagePoolCapDown : kStagePoolCap;
        for (int k = kStageClasses - 1; trim && k > s->cls && p.pooled[d] + s->bytes > cap; --k) {
            auto& fl = p.free_[d][k];
            while (!fl.empty() && p.pooled[d] + s->bytes > cap) {
                p.pooled[d] -= fl.back().bytes;
                drop.push_back(fl.back());
                fl.pop_back();
            }
        }
        if (p.pooled[d] + s->bytes <= cap) {
            p.free_[d][s->cls].push_back(*s);
            p.pooled[d] += s->bytes;
            *s = StagedChunk{};
            lk.unlock();
            for (auto& c : drop) destroy_staging(&c);
            return;
        }
    }
    for (auto& c : drop) destroy_staging(&c);
    destroy_staging(s);
}

// =========================================================================================================
// recording, submits, retirement
// =========================================================================================================

StreamImpl& STR(Stream s) { return s ? *s : g_rt.default_stream; }

// STRATA_VK_PROFILE's GPU side: a timestamp at the top of each segment and one at its bottom, read when the
// segment retires, so the profile can tell GPU work from submit-to-fence latency.
constexpr uint32_t kTsPairs = 4096;
constexpr uint32_t kCmdStamps = 8192;   // a whole verify window (one segment with GPU-side waits)
int ts_begin(VkCommandBuffer cb) {
    if (!vkprof_on()) return -1;
    if (g_rt.ts_pool == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2 * kTsPairs;
        if (vkCreateQueryPool(g_rt.dev, &qi, nullptr, &g_rt.ts_pool) != VK_SUCCESS) return -1;
    }
    const int slot = int(g_rt.ts_next++ % kTsPairs);
    vkCmdResetQueryPool(cb, g_rt.ts_pool, 2u * uint32_t(slot), 2);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_rt.ts_pool, 2u * uint32_t(slot));
    return slot;
}
void ts_end(VkCommandBuffer cb, int slot) {
    if (slot < 0 || g_rt.ts_pool == VK_NULL_HANDLE) return;
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_rt.ts_pool, 2u * uint32_t(slot) + 1u);
}
void ts_read(int slot) {
    if (slot < 0 || g_rt.ts_pool == VK_NULL_HANDLE) return;
    uint64_t t[2] = {0, 0};
    if (vkGetQueryPoolResults(g_rt.dev, g_rt.ts_pool, 2u * uint32_t(slot), 2, sizeof t, t, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS || t[1] < t[0])
        return;
    g_vkprof.gpu_ns += (unsigned long long) (double(t[1] - t[0]) * double(g_rt.props.limits.timestampPeriod));
    g_vkprof.gpu_n += 1;
}

VkCommandBuffer cur_cb(StreamImpl* s) {
    if (!s->cb) {
        if (!s->pool) {
            VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pi.queueFamilyIndex = s->fam != UINT32_MAX ? s->fam : g_rt.qfamily;
            vk_log(vkCreateCommandPool(g_rt.dev, &pi, nullptr, &s->pool), "vkCreateCommandPool");
        }
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = s->pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vkAllocateCommandBuffers(g_rt.dev, &ai, &s->cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = s->persist ? 0u : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(s->cb, &bi);
        s->ts_slot = ts_begin(s->cb);
        if (vkprof_level() >= 2) {
            s->cmd_pool = take_qpool(kCmdStamps);
            if (s->cmd_pool != VK_NULL_HANDLE) {
                vkCmdResetQueryPool(s->cb, s->cmd_pool, 0, kCmdStamps);
                vkCmdWriteTimestamp(s->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->cmd_pool, 0);
            }
            s->cmd_names.clear();
        }
    }
    return s->cb;
}

// A recorded command that follows one which wrote memory is given a full memory barrier.  Vulkan orders the
// EXECUTION of commands on a queue but never makes one command's writes visible to the next command's reads
// without a dependency, and that is observable: the native_expert_grouped path (gate/up -> SwiGLU + q8_1 ->
// down) read stale q8_1 blocks on a chiplet card (RDNA3, one L2 per MCD) while the same binary was bit-exact on
// a single-die one (RDNA2).  Every recorded command here writes, so the rule is one barrier before each, which
// is what a correct-first port costs; nothing is batched away yet.  HOST_WRITE covers the staging memcpy a
// host-to-device copy reads back.
VkCommandBuffer begin_write(StreamImpl* s) {
#if defined(STRATA_VK_NEMOCHONK)
    const bool skip = s->skip_barrier && s->cb != VK_NULL_HANDLE;   // never across a submit
    s->skip_barrier = false;
    VkCommandBuffer cb = cur_cb(s);
    if (s->wrote && !skip) {
#else
    VkCommandBuffer cb = cur_cb(s);
    if (s->wrote) {
#endif
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        // HOST_WRITE is in the source mask because the engine publishes its plan / doorbell / PLE rows into
        // PINNED HOST memory that kernels read through the imported alias, and those stores happen on the CPU
        // between dispatches without any Vulkan call.  Without them in the dependency the batched submit reads a
        // half-written plan - the fault that only STRATA_VK_STALL (one command per submit) hid, because each
        // submit there begins a fresh command buffer with its own barrier.
        // ALL -> ALL over memory.  The narrow form above names shader/transfer/host stages and their accesses;
        // that is enough for a producer/consumer pair, but NOT for the pattern the expert path uses: one kernel
        // WRITES the address table (`rebase_ptrs` -> ptr[k] = base + k * blob) and the next reads those numbers as
        // POINTERS to dereference, so the dependency has to cover memory-dependent execution, not only the
        // accesses the mask happens to name.  A card-specific fault (u7h: the same binary clean on NAVI31 and
        // faulting on NAVI21 whenever more than one command is in flight - STALL, which submits and waits per
        // command, never faults) is the signature of a missing dependency of this kind.
        // HOST_WRITE is only supported by VK_PIPELINE_STAGE_HOST_BIT, which ALL_COMMANDS does NOT expand to
        // (VUID-vkCmdPipelineBarrier-srcAccessMask-02815) - so the first version of this barrier was invalid AND
        // did not order the engine's host-written plan/doorbell rows at all.  Two barriers: host writes, then a
        // memory-wide device dependency.
        {
            VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            hb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT |
                               VK_ACCESS_MEMORY_WRITE_BIT;
            if (!s->xfer) hb.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        }
        {
            VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb2.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb2.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                 &mb2, 0, nullptr, 0, nullptr);
        }
    }
    s->wrote = true;
    return cb;
}

VkDescriptorSet take_set(StreamImpl* s) {
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &g_rt.dsl;
    if (!s->dpools.empty()) {   // the current pool first; it takes a while to fill (256 sets)
        ai.descriptorPool = s->dpools.back();
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(g_rt.dev, &ai, &set) == VK_SUCCESS) return set;
    }
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 256;
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 * (kMaxBindings + 1)};
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &sz;
    VkDescriptorPool np = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(g_rt.dpool_mu);
        if (!g_rt.dpool_free.empty()) {
            np = g_rt.dpool_free.back();
            g_rt.dpool_free.pop_back();
        }
    }
    if (np == VK_NULL_HANDLE && vkCreateDescriptorPool(g_rt.dev, &pi, nullptr, &np) != VK_SUCCESS) return VK_NULL_HANDLE;
    s->dpools.push_back(np);
    ai.descriptorPool = np;
    VkDescriptorSet set = VK_NULL_HANDLE;
    vk_log(vkAllocateDescriptorSets(g_rt.dev, &ai, &set), "vkAllocateDescriptorSets");
    return set;
}

// The device work of a dispatch: pipeline + push constants + up to kMaxBindings storage-buffer bindings.  A
// binding naming memory the runtime does not own refuses the WHOLE launch (loud, with the reason) - never
// records a half-bound kernel.
bool ensure_module_pipeline(int idx, int32_t& result_out);   // below
// A Pipeline names a module (kShaders' index), whichever card it was looked up on: the module to run on this card is its
// own choice of the family (a card with and one without the 4x8-bit dot differ), else that module, built here on demand.
int shader_here(int idx) {
    if (g_rt.pipe_created[idx] || g_n_cards.load(std::memory_order_relaxed) < 2) return idx;
    for (int f = 0; f < kFamilyCount; ++f) {
        const int m = g_rt.family_module[f];
        if (std::strcmp(kShaders[m].base, kShaders[idx].base) != 0 || !g_rt.pipe_created[m]) continue;
        for (int k = 0; k < g_n_cards.load(); ++k)
            if (g_rts[k].ready.load(std::memory_order_acquire) && g_rts[k].family_module[f] == idx) return m;
    }
    int32_t res = 0;
    (void) ensure_module_pipeline(idx, res);
    return idx;
}

// STRATA_VK_MARKERS=1 (a debug switch, off by default): which dispatch the card was in when a window stopped.  The command processor writes a
// dispatch's number before it starts and after it ends into pinned memory, which outlives the queue's reset; marker_report names them.
constexpr uint32_t kMarkSlots = 256, kMarkRing = 1u << 18;
struct Mark { const char* name; uint32_t groups[3]; uint32_t pc[6]; };
bool markers_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_MARKERS"); return e && e[0] == '1'; }();
    return on;
}
std::vector<Mark>& mark_ring() { static std::vector<Mark> v(markers_on() ? kMarkRing : 1); return v; }
// a graph's prerecorded commands run for the whole session: their names are kept, under numbers with the top bit set
constexpr uint32_t kMarkKept = 0x80000000u;
std::mutex g_kept_mu;
std::vector<Mark>& kept_marks() { static std::vector<Mark> v; return v; }
Mark mark_of(uint32_t id) {
    if ((id & kMarkKept) == 0) return mark_ring()[id % kMarkRing];
    std::lock_guard<std::mutex> lk(g_kept_mu);
    const uint32_t i = id & ~kMarkKept;
    return i < kept_marks().size() ? kept_marks()[i] : Mark{};
}
std::atomic<uint32_t> g_mark_no{1}, g_mark_slot{0};
void marker_report(std::FILE* f) {
    if (g_rt.marker == nullptr || g_rt.marks.base == nullptr) return;
    const volatile uint32_t* w = static_cast<const volatile uint32_t*>(g_rt.marks.base);
    for (uint32_t i = 0; i < kMarkSlots; ++i) {
        const uint32_t a = w[2 * i], b = w[2 * i + 1];
        if (a == 0) continue;
        for (const uint32_t id : {a, b}) {
            const Mark m = mark_of(id);
            std::fprintf(f, "strata vulkan: stream %u %s dispatch %u: %s, groups %u x %u x %u, push %u %u %u %u %u %u%s\n", i, id == a && a != b ? "STARTED" : "finished", id,
                         m.name ? m.name : "-", m.groups[0], m.groups[1], m.groups[2], m.pc[0], m.pc[1], m.pc[2], m.pc[3], m.pc[4], m.pc[5],
                         a != b && id == a ? " (not finished)" : "");
            if (a == b) break;
        }
    }
}

// the marker buffer, on a card's first dispatch (the allocator is up by then)
void marks_open() {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (!g_rt.want_marks) return;
    if (host_alloc_driver(kMarkSlots * 8, &g_rt.marks))
        g_rt.marker = reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(vkGetDeviceProcAddr(g_rt.dev, "vkCmdWriteBufferMarkerAMD"));
    g_rt.want_marks = false;
    std::fprintf(stderr, "strata vulkan: dispatch markers %s\n", g_rt.marker != nullptr ? "on" : "not available");
}

bool record_dispatch(StreamImpl* s, const Rec& r, std::string* why) {
    if (g_rt.want_marks) marks_open();
    const int shader = shader_here(r.shader);
    vulkan::PipelineImpl& pl = g_rt.pipelines[shader];
    if (!g_rt.pipe_created[shader]) {
        if (why) *why = std::string("pipeline '") + kShaders[r.shader].name + "' is not available on this device";
        return false;
    }
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorBufferInfo bi[kMaxBindings];
    if (r.n_bind) {
        set = take_set(s);
        if (!set) {
            if (why) *why = "descriptor allocation failed - launch refused";
            return false;
        }
        for (uint32_t i = 0; i < r.n_bind; ++i) {
            if (!resolve_bind(r.bind[i], &bi[i].buffer, &bi[i].offset)) {
                if (why)
                    *why = std::string("binding ") + std::to_string(i + 1) +
                           " is not device memory or importable pinned host memory - launch refused";
                return false;
            }
            bi[i].range = VK_WHOLE_SIZE;
        }
        // EVERY binding the shared layout declares must be a valid descriptor, not only the ones this call
        // binds: the layout is ONE object for the whole engine (bindings 1..kMaxBindings), so every pipeline's
        // set advertises all of them, and a shader that reads a slot the host did not fill reads an undefined
        // descriptor - reported as VUID-vkCmdDispatch-None-08114 (Binding 3) and acted on as a VM fault at a
        // nonsense address.  The unused slots point at the first buffer this call does bind, so they are
        // always defined.
        VkWriteDescriptorSet wr[kMaxBindings + 1];
        VkDescriptorBufferInfo dummy = bi[0];
        const VkDescriptorBufferInfo tab{g_rt.iq_tab_buf, 0, VK_WHOLE_SIZE};
        for (uint32_t i = 0; i < kMaxBindings; ++i) {
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = set;
            wr[i].dstBinding = 1 + i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo = i < r.n_bind ? &bi[i] : &dummy;
        }
        wr[kMaxBindings] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr[kMaxBindings].dstSet = set;
        wr[kMaxBindings].dstBinding = 0;
        wr[kMaxBindings].descriptorCount = 1;
        wr[kMaxBindings].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[kMaxBindings].pBufferInfo = &tab;
        vkUpdateDescriptorSets(g_rt.dev, kMaxBindings + 1, wr, 0, nullptr);
    }
    VkCommandBuffer cb = begin_write(s);
    // A PINNED HOST binding was written by the CPU, possibly since the last barrier was recorded (the engine
    // publishes its plan, doorbell payload and PLE rows between dispatches).  Vulkan does not order a host store
    // against later device reads without an explicit host->shader dependency, and one barrier per segment is not
    // enough: the store can land mid-segment.  So a dispatch that binds host memory takes its own barrier, which
    // is also what the CUDA stream gets from cudaMemcpyAsync.  (A fault that only STRATA_VK_STALL - one command
    // per submit, hence one barrier each - hid is this class.)
    bool binds_host = false;
    for (uint32_t i = 0; i < r.n_bind && !binds_host; ++i)
        binds_host = r.bind[i] != nullptr && impl::find_host(r.bind[i], nullptr) != nullptr;
    if (binds_host) {
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hb, 0,
                             nullptr, 0, nullptr);
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl.p);
    if (r.pc_bytes) vkCmdPushConstants(cb, g_rt.ppl, VK_SHADER_STAGE_COMPUTE_BIT, 0, r.pc_bytes, r.pc);
    // a dispatch with no bindings of its own still gets binding 0 (the codebooks): the static all-tables set
    if (!r.n_bind) set = g_rt.nobind_set;
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_rt.ppl, 0, 1, &set, 0, nullptr);
    uint32_t mark = 0;
    VkDeviceSize mark_at = 0;
    if (g_rt.marker != nullptr) {
        if (s->mark_slot < 0) s->mark_slot = int(g_mark_slot.fetch_add(1) % kMarkSlots);
        mark_at = VkDeviceSize(s->mark_slot) * 8;
        Mark m{kShaders[r.shader].name, {r.indirect ? 0u : r.groups[0], r.groups[1], r.groups[2]}, {}};
        std::memcpy(m.pc, r.pc, std::min<size_t>(sizeof m.pc, r.pc_bytes));
        if (s->persist) {
            std::lock_guard<std::mutex> lk(g_kept_mu);
            mark = kMarkKept | uint32_t(kept_marks().size());
            kept_marks().push_back(m);
        } else {
            mark = g_mark_no.fetch_add(1) & ~kMarkKept;
            mark_ring()[mark % kMarkRing] = m;
        }
        g_rt.marker(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_rt.marks.buf, mark_at, mark);
    }
    if (r.indirect != nullptr) {
        // the arguments are written by an earlier dispatch; the stream's barrier between commands (all commands ->
        // all commands, memory write -> memory read) covers the indirect-command read
        uint64_t o = 0, room = 0;
        const DevAlloc* d = find_dev(r.indirect, &o, &room);
        if (d == nullptr || (o % 4) != 0 || room < 12) {
            if (why) *why = "the indirect arguments are not 4-byte aligned device memory with 12 bytes - launch refused";
            return false;
        }
        vkCmdDispatchIndirect(cb, d->buf, static_cast<VkDeviceSize>(o));
    } else {
        vkCmdDispatch(cb, r.groups[0], r.groups[1], r.groups[2]);
    }
    if (mark != 0) g_rt.marker(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, g_rt.marks.buf, mark_at + 4, mark);
    g_rt.n_dispatches.fetch_add(1);
    return true;
}

// One staged chunk and its copy, both directions.  The chunk lives until its Submit retires; a D2H chunk
// lands into its host destination in drain_submit(), after the fence proved the copy finished.
// STRATA_VK_COPY_STATS: how the host<->device copies went (direct from pinned memory, or staged by the CPU)
struct CopyStats {
    std::atomic<uint64_t> direct_n{0}, direct_b{0}, staged_n{0}, staged_b{0}, staged_ns{0};
    static bool on() { static const bool v = std::getenv("STRATA_VK_COPY_STATS") != nullptr; return v; }
    ~CopyStats() {
        if (!on()) return;
        std::fprintf(stderr, "strata vulkan: copies direct %llu (%.1f MiB), staged %llu (%.1f MiB, %.1f ms in the CPU copy)\n",
                     (unsigned long long) direct_n.load(), direct_b.load() / 1048576.0, (unsigned long long) staged_n.load(),
                     staged_b.load() / 1048576.0, staged_ns.load() / 1e6);
    }
};
CopyStats g_copy_stats;

// SMALL UPLOADS SHARE A CHUNK.  Each staged upload used to take a pooled chunk of its own, 1 MiB at least, and a
// queued batch keeps every chunk until its submit retires: the 1,289 expert slots a 3,965-token prompt lent (a
// Qwen4 Compact .strata blob is up to three pieces) took ~3,900 chunks, ~4 GB of fresh GTT past the pool's
// 512 MiB, and the refill ran at 3 GB/s - 468 ms where HIP takes 93 (RX 9070 XT, 2026-12-19).  An upload up to
// half of STRATA_VK_STAGE_PACK_MIB (8) now goes into the open segment's shared chunk (16-byte steps); 0: a chunk each.
uint64_t stage_pack_bytes() {
    static const uint64_t v = [] {
        const char* e = std::getenv("STRATA_VK_STAGE_PACK_MIB");
        const long long m = e ? std::atoll(e) : 8;
        return m > 0 && m <= 64 ? (uint64_t) m << 20 : 0ull;
    }();
    return v;
}

// THE COPY WORKERS.  A queued expert fill's source stays as it is until its stream is submitted (host_source_stable), so the CPU's
// copy into staging need not run on the recording thread: one thread copied ~7.5 GB/s and the refill of the 1,289 slots a
// 3,965-token prompt lent took 177-196 ms (RX 9070 XT, Qwen4 Compact .strata; HIP 90, ROCm DMAs a pageable source by locking its
// pages).  STRATA_VK_STAGE_THREADS (4) workers take pieces of up to 512 KiB; 0: on the recording thread.  submit_stream waits for a
// segment's pieces before it submits.  With 128 MiB submit steps the refill went 157.6-158.2 -> 143.5-145.2 ms (2 and 8 workers the same).
thread_local int t_stable_src = 0;
struct CopyWorkers {
    struct Job { char* dst; const char* src; size_t n; std::atomic<int>* pending; };
    std::mutex m;
    std::condition_variable cv, done;
    std::deque<Job> q;
    std::vector<std::thread> th;
    static int count() {
        static const int v = [] {
            const char* e = std::getenv("STRATA_VK_STAGE_THREADS");
            const int n = e ? std::atoi(e) : 4;
            return n < 0 ? 0 : (n > 16 ? 16 : n);
        }();
        return v;
    }
    void start() {   // under m
        for (int i = int(th.size()); i < count(); ++i)
            th.emplace_back([this] {
                for (;;) {
                    Job j{};
                    {
                        std::unique_lock<std::mutex> lk(m);
                        cv.wait(lk, [this] { return !q.empty(); });
                        j = q.front();
                        q.pop_front();
                    }
                    std::memcpy(j.dst, j.src, j.n);
                    if (j.pending->fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(m);
                        done.notify_all();
                    }
                }
            }).detach();
    }
    void copy(StreamImpl* s, char* dst, const char* src, size_t n) {
        constexpr size_t kPiece = 512u << 10;
        {
            std::lock_guard<std::mutex> lk(m);
            if (th.empty()) start();
            for (size_t o = 0; o < n; o += kPiece) {
                s->mc_pending.fetch_add(1, std::memory_order_relaxed);
                q.push_back(Job{dst + o, src + o, std::min(kPiece, n - o), &s->mc_pending});
            }
        }
        cv.notify_all();
    }
    void wait(StreamImpl* s) {
        if (s->mc_pending.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(m);
        done.wait(lk, [s] { return s->mc_pending.load(std::memory_order_acquire) == 0; });
    }
};
CopyWorkers& copy_workers() { static CopyWorkers* w = new CopyWorkers(); return *w; }   // never destroyed: detached threads use it
// the CPU's side of a staged upload: on a copy worker for a stable source of 64 KiB or more, else here
void stage_upload(StreamImpl* s, void* dst, const void* src, uint64_t bytes) {
    if (t_stable_src > 0 && bytes >= (64u << 10) && CopyWorkers::count() > 0)
        copy_workers().copy(s, static_cast<char*>(dst), static_cast<const char*>(src), (size_t) bytes);
    else
        std::memcpy(dst, src, bytes);
}

bool record_staged_copy(StreamImpl* s, const DevAlloc* dev, uint64_t dev_off, const void* host, uint64_t bytes,
                        bool to_device) {
    const auto t0 = CopyStats::on() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (to_device && stage_pack_bytes() != 0 && bytes <= stage_pack_bytes() / 2) {
        uint64_t at = (s->up_used + 15) & ~15ull;
        if (s->up_pack == nullptr || at + bytes > s->up_pack->bytes) {
            StagedChunk* pc = new StagedChunk();
            if (alloc_staging(pc, stage_pack_bytes(), false) != kSuccess) { delete pc; return false; }
            s->pend_chunks.push_back(pc);
            s->up_pack = pc;
            at = 0;
        }
        VkCommandBuffer cb = begin_write(s);
        stage_upload(s, static_cast<char*>(s->up_pack->mapped) + at, host, bytes);
        const VkBufferCopy cpy{at, dev_off, bytes};
        vkCmdCopyBuffer(cb, s->up_pack->buf, dev->buf, 1, &cpy);
        s->up_used = at + bytes;
        s->up_pending += bytes;
        g_rt.n_copies.fetch_add(1);
        if (CopyStats::on()) {
            g_copy_stats.staged_n.fetch_add(1);
            g_copy_stats.staged_b.fetch_add(bytes);
            g_copy_stats.staged_ns.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::steady_clock::now() - t0).count()));
        }
        return true;
    }
    StagedChunk* sc = new StagedChunk();
    if (alloc_staging(sc, std::max<uint64_t>(bytes, 4), !to_device) != kSuccess) { delete sc; return false; }
    VkCommandBuffer cb = begin_write(s);
    if (to_device) {
        stage_upload(s, sc->mapped, host, bytes);
        const VkBufferCopy cpy{0, dev_off, bytes};
        vkCmdCopyBuffer(cb, sc->buf, dev->buf, 1, &cpy);
        s->pend_chunks.push_back(sc);
        s->up_pending += bytes;
    } else {
        const VkBufferCopy cpy{dev_off, 0, bytes};
        vkCmdCopyBuffer(cb, dev->buf, sc->buf, 1, &cpy);
        s->pend_d2h.push_back(PendingCopy{sc, bytes, const_cast<void*>(host)});
    }
    g_rt.n_copies.fetch_add(1);
    if (CopyStats::on()) {
        g_copy_stats.staged_n.fetch_add(1);
        g_copy_stats.staged_b.fetch_add(bytes);
        g_copy_stats.staged_ns.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - t0).count()));
    }
    return true;
}

bool record_d2d(StreamImpl* s, const void* dst, const void* src, uint64_t bytes) {
    uint64_t doff = 0, soff = 0;
    const DevAlloc* d = find_dev(dst, &doff, nullptr);
    const DevAlloc* sr = find_dev(src, &soff, nullptr);
    if (!d || !sr || (doff % 4) || (soff % 4)) return false;   // buffer copy offsets are word multiples
    const VkBufferCopy cpy{soff, doff, bytes};
    vkCmdCopyBuffer(begin_write(s), sr->buf, d->buf, 1, &cpy);
    g_rt.n_copies.fetch_add(1);
    return true;
}

bool record_fill(StreamImpl* s, const Rec& r) {
    uint64_t off = 0;
    const DevAlloc* d = find_dev(r.dst, &off, nullptr);
    if (!d || off + r.bytes > d->size) return false;
    if ((off % 4) || (r.bytes % 4)) return false;   // vkCmdFillBuffer is word granular; the engine is aligned
    const uint32_t v = r.value & 0xFFu;
    vkCmdFillBuffer(begin_write(s), d->buf, static_cast<VkDeviceSize>(off), static_cast<VkDeviceSize>(r.bytes),
                    (v << 24) | (v << 16) | (v << 8) | v);
    return true;
}

void submit_stream(StreamImpl* s, bool force);   // below
bool lazy_landed(EventImpl* e, bool wait);          // below, with the events

// STRATA_VK_GPU_EVENTS=0: the fence path (every cross-stream wait blocks the host until the event's work is done)
bool gpu_events() {
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_GPU_EVENTS"); return !(e && e[0] == '0'); }();
    return on && g_rt.timeline;
}
// the host side of a GPU-side event: has its last record's work completed / wait for it
bool ev_done(const EventImpl* e) {
    OnCard on(rt_of(e));
    uint64_t now = 0;
    return vkGetSemaphoreCounterValue(g_rt.dev, e->tsem, &now) == VK_SUCCESS && now >= e->tval;
}
// the event's timeline on the current card, when another card's queue signals it; null: the host waits instead
VkSemaphore peer_semaphore(EventImpl* e) {
    VkSemaphore& mine = e->peer_sem[t_rt - g_rts];
    if (mine != VK_NULL_HANDLE) return mine;
    Runtime& o = *e->rt;
    if (!o.share_sem || !g_rt.share_sem) return VK_NULL_HANDLE;
    VkSemaphoreGetFdInfoKHR gi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    gi.semaphore = e->tsem;
    gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    int fd = -1;
    if (o.pfnGetSemaphoreFd(o.dev, &gi, &fd) != VK_SUCCESS || fd < 0) return VK_NULL_HANDLE;
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    ci.pNext = &ti;
    VkSemaphore s = VK_NULL_HANDLE;
    if (vkCreateSemaphore(g_rt.dev, &ci, nullptr, &s) != VK_SUCCESS) { ::close(fd); return VK_NULL_HANDLE; }
    VkImportSemaphoreFdInfoKHR im{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    im.semaphore = s;
    im.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    im.fd = fd;
    if (g_rt.pfnImportSemaphoreFd(g_rt.dev, &im) != VK_SUCCESS) {
        ::close(fd);
        vkDestroySemaphore(g_rt.dev, s, nullptr);
        return VK_NULL_HANDLE;
    }
    mine = s;
    return s;
}
void ev_wait_host(const EventImpl* e) {
    OnCard on(rt_of(e));
    if (e->tsem == VK_NULL_HANDLE || e->tval == 0) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &e->tsem;
    wi.pValues = &e->tval;
    const VkResult r = vkWaitSemaphores(g_rt.dev, &wi, UINT64_MAX);
    if (r != VK_SUCCESS) std::fprintf(stderr, "strata vulkan: an event's wait failed (%d)\n", int(r));
}
// Write `value` to a word of mapped host memory from the stream's queue, after the work recorded before it, and submit.
bool record_host_word(StreamImpl* s, uint32_t* word, uint32_t value) {
    std::lock_guard<std::recursive_mutex> lk(s->mu);
    uint64_t hoff = 0;
    const HostAlloc* ha = find_host(word, &hoff);
    if (!ha || (hoff % 4)) return false;
    VkBuffer hb = VK_NULL_HANDLE;
    uint64_t bo = 0, room = 0;
    if (!host_span(*ha, hoff, &hb, &bo, &room) || room < 4) return false;
    vkCmdUpdateBuffer(begin_write(s), hb, static_cast<VkDeviceSize>(bo), 4, &value);
    submit_stream(s, false);
    return !g_rt.device_lost;
}

void stamp_bind(StreamImpl& s, const char* shader, void* p, uint64_t base, uint64_t room) {
    if (s.stamps.size() >= 4096) return;   // bounded: a window has a few thousand commands
    s.stamps.push_back(BindStamp{shader, p, base, room});
}

void drain_submit(Submit& sub) {
    ts_read(sub.ts_slot);
    if (sub.cmd_pool != VK_NULL_HANDLE) {
        const uint32_t n = uint32_t(sub.cmd_names.size()) + 1u;
        std::vector<uint64_t> t(n, 0);
        if (n > 1 && vkGetQueryPoolResults(g_rt.dev, sub.cmd_pool, 0, n, n * sizeof(uint64_t), t.data(),
                                           sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            std::lock_guard<std::mutex> lk(g_cmdprof_mu);
            for (uint32_t i = 0; i + 1 < n; ++i) {
                if (t[i + 1] < t[i]) continue;
                auto& c = g_cmdprof[sub.cmd_names[i]];
                c.first += double(t[i + 1] - t[i]) * double(g_rt.props.limits.timestampPeriod) / 1e6;
                c.second += 1;
            }
        }
        give_qpool(sub.cmd_pool, kCmdStamps);
    }
    for (PendingCopy& pc : sub.d2h) {   // the fence proved the copy landed; now finish it on the CPU
        std::memcpy(pc.dst, pc.chunk->mapped, pc.bytes);
        free_staging(pc.chunk);
        delete pc.chunk;
    }
    for (StagedChunk* sc : sub.chunks) { free_staging(sc); delete sc; }
    if (sub.keep) {   // a graph's prerecording: the graph frees its cb and pools (graph_exec_destroy)
        if (sub.fence) destroy_fence(g_rt.dev, sub.fence, nullptr);
        sub = Submit{};
        return;
    }
    if (sub.cb) {
        if (is_scratch(sub.cb_pool)) {
            std::lock_guard<std::recursive_mutex> lk(g_rt.scratch_mu);
            vkFreeCommandBuffers(g_rt.dev, sub.cb_pool, 1, &sub.cb);
        } else {
            vkFreeCommandBuffers(g_rt.dev, sub.cb_pool, 1, &sub.cb);
        }
    }
    static const bool recycle = [] { const char* e = std::getenv("STRATA_VK_DPOOL_RECYCLE"); return !(e && e[0] == '0'); }();
    if (recycle && !sub.dpools.empty()) {
        for (VkDescriptorPool p : sub.dpools) vkResetDescriptorPool(g_rt.dev, p, 0);
        std::lock_guard<std::mutex> lk(g_rt.dpool_mu);
        g_rt.dpool_free.insert(g_rt.dpool_free.end(), sub.dpools.begin(), sub.dpools.end());
    } else {
        for (VkDescriptorPool p : sub.dpools) vkDestroyDescriptorPool(g_rt.dev, p, nullptr);
    }
    if (sub.fence) destroy_fence(g_rt.dev, sub.fence, nullptr);
    sub = Submit{};
}

// the streams, the default one first, as they are now (stream_create / stream_destroy change the list on any thread)
std::vector<StreamImpl*> streams_now(bool with_default) {
    std::lock_guard<std::mutex> lk(g_rt.streams_mu);
    std::vector<StreamImpl*> v;
    v.reserve(g_rt.streams.size() + 1);
    if (with_default) v.push_back(&g_rt.default_stream);
    v.insert(v.end(), g_rt.streams.begin(), g_rt.streams.end());
    return v;
}

void retire_locked() {
    // A freed device buffer may still be referenced by submitted work, AND by work already RECORDED into a
    // command buffer that has not been submitted yet: `outstanding` only counts submits.  A descriptor recorded
    // into s->cb names the buffer, so destroying it in that window leaves the GPU reading a freed VA - which is
    // the VM fault the window hits at a small address, and why it is intermittent (it depends on whether a
    // free lands between a record and its submit).  Quiet means: no outstanding submits AND no open command
    // buffer holding recorded work.
    // A stream another thread holds is busy, not quiet: try its lock, never wait for it (this runs inside other locks).
    std::lock_guard<std::mutex> rl(g_rt.retire_mu);
    if (!g_rt.retire.empty()) {
        for (StreamImpl* s : streams_now(true)) {
            std::unique_lock<std::recursive_mutex> sl(s->mu, std::try_to_lock);
            if (!sl.owns_lock() || s->cb != VK_NULL_HANDLE || !s->outstanding.empty() || s->landing.load() > 0) return;
        }
        for (DevAlloc& d : g_rt.retire) {
            if (d.buf) vkDestroyBuffer(g_rt.dev, d.buf, nullptr);
            if (d.mem) vkprof_free(g_rt.dev, d.mem, nullptr);
        }
        g_rt.retire.clear();
    }
}

// End the open command buffer and queue it with a fence; everything recorded since the last submit moves
// into the new Submit and stays alive until its fence retires.  `force` (event_record) creates the queue
// point even when nothing was recorded.
void submit_stream(StreamImpl* s, bool force = false) {
    OnCard on(rt_of(s));
    std::lock_guard<std::recursive_mutex> lk(s->mu);
    if (s->capturing) return;   // captured operations never touch the queue
    copy_workers().wait(s);     // the segment's staging copies (stage_upload) are in place before the GPU reads them
    bool submit_failed = false;   // set when the recording could not be closed; the caller checks g_rt.device_lost
    if (!s->cb && s->pend_chunks.empty() && s->pend_d2h.empty() && s->ev_sigs.empty() && s->ev_waits.empty() && !force) {
        retire_locked();
        return;
    }
    Submit sub;
    if (s->cb) {
        // A RECORDING THAT FAILED MUST NOT BE SUBMITTED.  vkEndCommandBuffer returns a VkResult, and a command
        // buffer whose recording ended badly (`VK_ERROR_OUT_OF_DEVICE_MEMORY` from a descriptor write, a
        // validation-tripped call) must never reach vkQueueSubmit: that is a DEVICE LOST with nothing in the
        // driver to say why - exactly the failure this replay was dying of.
        ts_end(s->cb, s->ts_slot);
        const VkResult er = vkEndCommandBuffer(s->cb);
        if (er != VK_SUCCESS) {
            std::fprintf(stderr, "strata vulkan: vkEndCommandBuffer failed (%d) - dropping this segment instead "
                                 "of submitting a malformed command buffer\n", int(er));
            vkFreeCommandBuffers(g_rt.dev, s->pool, 1, &s->cb);
            s->cb = nullptr;
            s->wrote = false;
            submit_failed = true;
            return;
        }
        sub.cb = s->cb;
        sub.cb_pool = s->pool;
        sub.ts_slot = s->ts_slot;
        s->ts_slot = -1;
        sub.cmd_pool = s->cmd_pool;
        s->cmd_pool = VK_NULL_HANDLE;
        sub.cmd_names.swap(s->cmd_names);
        s->cb = nullptr;
    } else {   // nothing recorded but a queue point is wanted: an empty scratch command buffer
        std::lock_guard<std::recursive_mutex> lk(g_rt.scratch_mu);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = scratch_of(s);
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        vkAllocateCommandBuffers(g_rt.dev, &ai, &sub.cb);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(sub.cb, &bi);
        vkEndCommandBuffer(sub.cb);
        sub.cb_pool = scratch_of(s);
    }
    sub.chunks.swap(s->pend_chunks);
    s->up_pack = nullptr;   // the shared upload chunk goes with this submit
    s->up_used = 0;
    s->up_pending = 0;
    sub.d2h.swap(s->pend_d2h);
    if (!s->stamps.empty()) sub.stamps.swap(s->stamps);
    sub.dpools.swap(s->dpools);
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    const VkResult fr = vkCreateFence(g_rt.dev, &fi, nullptr, &sub.fence);
    if (fr != VK_SUCCESS || sub.fence == VK_NULL_HANDLE) {
        std::fprintf(stderr, "strata vulkan: vkCreateFence failed (%d) - the segment cannot be submitted\n", int(fr));
        return;   // the cb/pools stay owned by `sub`, which is a local: nothing else to do
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &sub.cb;
    VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    // the timeline signals (a host function's, the events') and waits (the events') this segment carries
    std::vector<VkSemaphore> sig_s, wait_s;
    std::vector<uint64_t> sig_v, wait_v;
    std::vector<VkPipelineStageFlags> wait_st;
    if (s->sig_sem != VK_NULL_HANDLE) {
        sig_s.push_back(s->sig_sem);
        sig_v.push_back(s->sig_val);
    }
    for (const auto& p : s->ev_sigs) { sig_s.push_back(p.first); sig_v.push_back(p.second); }
    for (const auto& p : s->ev_waits) {
        wait_s.push_back(p.first);
        wait_v.push_back(p.second);
        wait_st.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    if (!sig_s.empty() || !wait_s.empty()) {
        tsi.signalSemaphoreValueCount = uint32_t(sig_v.size());
        tsi.pSignalSemaphoreValues = sig_v.data();
        tsi.waitSemaphoreValueCount = uint32_t(wait_v.size());
        tsi.pWaitSemaphoreValues = wait_v.data();
        si.pNext = &tsi;
        si.signalSemaphoreCount = uint32_t(sig_s.size());
        si.pSignalSemaphores = sig_s.data();
        si.waitSemaphoreCount = uint32_t(wait_s.size());
        si.pWaitSemaphores = wait_s.data();
        si.pWaitDstStageMask = wait_st.data();
    }
    const VkResult qs = vkprof_submit(s->q ? s->q : g_rt.queue, 1, &si, sub.fence);
    if (qs == VK_SUCCESS) s->sig_sem = VK_NULL_HANDLE;   // sent: the caller sees it cleared (else it drains inline)
    s->ev_sigs.clear();    // (a failed submit is a lost device: nothing would ever signal them)
    s->ev_waits.clear();
    if ((s->q && qlog_on()) || qlog_level() >= 2)
        std::fprintf(stderr, "vk qlog %.6f submit %p fence %p tid %ld q%s\n", vkprof_now() / 1e9, (void*) s,
                     (void*) sub.fence, (long) gettid(), s->q ? "own" : "0");
    // A LOST DEVICE is sticky: every later submit fails, the engine's doorbells never ring again, and the window
    // dies as "#267 timed out at layer N" - which reads like a hang and is really the GPU having faulted.  Mark
    // it so the replay and the caller can say so.
    if (qs == VK_ERROR_DEVICE_LOST) {
        g_rt.device_lost = true;
        std::fprintf(stderr, "strata vulkan: DEVICE LOST on submit (the window cannot continue)\n");
    }
    if (qs != VK_SUCCESS) {
        std::fprintf(stderr, "strata vulkan: vkQueueSubmit failed (%d); this stream's last commands:",
                     static_cast<int>(qs));
        for (int i = 7; i >= 0; --i) {
            if (s->recent_n <= static_cast<unsigned>(i)) continue;
            const unsigned at = (s->recent_n - 1u - static_cast<unsigned>(i)) & 7u;
            if (s->recent[at] != nullptr) std::fprintf(stderr, " %s", s->recent[at]);
            else std::fprintf(stderr, " kind%d", s->recent_kind[at]);
        }
        std::fprintf(stderr, "\n");
        if (!sub.stamps.empty()) {
            // the submit's own bindings, grouped: a fault is reported on the NEXT submit, so these are the
            // candidates for the page the driver named (RADV prints it just before this line)
            std::fprintf(stderr, "strata vulkan: this submit bound %zu buffers; their ends (last 16):\n",
                         sub.stamps.size());
            for (size_t i = sub.stamps.size() > 16 ? sub.stamps.size() - 16 : 0; i < sub.stamps.size(); ++i) {
                const BindStamp& b = sub.stamps[i];
                std::fprintf(stderr, "  %s bind %p end 0x%llx\n", b.shader, b.ptr,
                             (unsigned long long) (b.base + b.size));
            }
        }
    } else {
        vk_log(qs, "vkQueueSubmit");
    }
    s->outstanding.push_back(std::move(sub));
    g_rt.n_submits.fetch_add(1);
    retire_locked();
}

// Reap retired submits from the front (one queue: completion order == submit order).
void drain_stream(StreamImpl* s, bool block) {
    OnCard on(rt_of(s));
    std::unique_lock<std::recursive_mutex> lk(s->mu);
    while (!s->outstanding.empty()) {
        const VkFence f = s->outstanding.front().fence;
        const VkResult st = vkGetFenceStatus(g_rt.dev, f);
        if (st == VK_NOT_READY) {
            if (!block) break;
            // wait with the lock released (one level: a caller that holds it keeps it); the fence outlives the wait
            ++s->fence_waiters[f];
            lk.unlock();
            vkprof_wait(g_rt.dev, 1, &f, VK_TRUE, UINT64_MAX);
            lk.lock();
            if (--s->fence_waiters[f] == 0) {
                s->fence_waiters.erase(f);
                const auto z = std::find(s->zombie_fences.begin(), s->zombie_fences.end(), f);
                if (z != s->zombie_fences.end()) {   // another thread retired its submit meanwhile
                    destroy_fence(g_rt.dev, f, nullptr);
                    s->zombie_fences.erase(z);
                }
            }
            continue;   // the front again: this submit, or the next if another thread retired it
        }
        if (st != VK_SUCCESS) {   // a fence that ended in an error is not a finished submit: say so
            std::fprintf(stderr, "strata vulkan: a submit's fence reports %d (%s)\n", int(st),
                         st == VK_ERROR_DEVICE_LOST ? "device lost" : "error");
            vkprof_wait(g_rt.dev, 1, &f, VK_TRUE, UINT64_MAX);
        }
        if (s->q && qlog_on())
            std::fprintf(stderr, "vk qlog %.6f done %p fence %p (%s) tid %ld\n", vkprof_now() / 1e9, (void*) s, (void*) f,
                         st == VK_SUCCESS ? "already" : "waited", (long) gettid());
        Submit sub = std::move(s->outstanding.front());
        s->outstanding.erase(s->outstanding.begin());
        if (s->fence_waiters.count(sub.fence) != 0) {   // still waited on: its last waiter destroys it
            s->zombie_fences.push_back(sub.fence);
            sub.fence = VK_NULL_HANDLE;
        }
        // the command buffer goes back to the stream's pool under the lock (a pool is externally synchronized: the
        // next recording allocates from it); the host half - D2H landings, staging, timestamps - runs outside it
        if (!sub.keep && sub.cb) {
            if (is_scratch(sub.cb_pool)) {
                std::lock_guard<std::recursive_mutex> sl(g_rt.scratch_mu);
                vkFreeCommandBuffers(g_rt.dev, sub.cb_pool, 1, &sub.cb);
            } else {
                vkFreeCommandBuffers(g_rt.dev, sub.cb_pool, 1, &sub.cb);
            }
            sub.cb = VK_NULL_HANDLE;
        }
        s->landing.fetch_add(1);
        lk.unlock();
        drain_submit(sub);
        s->landing.fetch_sub(1);
        lk.lock();
    }
    // blocking: every submit retired before this returns has also landed, on whichever thread retired it
    if (block)
        while (s->landing.load() > 0) {
            lk.unlock();
            std::this_thread::yield();
            lk.lock();
        }
    lk.unlock();
    retire_locked();
}

void drain_all(bool block) {
    const std::vector<StreamImpl*> all = streams_now(true);
    for (StreamImpl* s : all) submit_stream(s);
    for (StreamImpl* s : all) drain_stream(s, block);
    if (block)
        for (StreamImpl* s : all)
            if (s != &g_rt.default_stream) async_fns_wait(s);
}

// Wait for everything queued anywhere (the point of device_synchronize and of a blocking sync).
void sync_all() {
    drain_all(true);   // submits everything first, then blocks on every fence in order
}

// =========================================================================================================
// the one operation funnel: during capture a Rec is appended, eagerly it executes now
// =========================================================================================================

Error exec_rec_inner(StreamImpl* s, const Rec& r);
Error exec_rec(StreamImpl* s, const Rec& r) {
    std::lock_guard<std::recursive_mutex> lk(s->mu);
    if (s->q && qlog_on())
        std::fprintf(stderr, "vk qlog %.6f rec %p kind %d bytes %llu dst %p src %p\n", vkprof_now() / 1e9, (void*) s,
                     int(r.kind), (unsigned long long) r.bytes, r.dst, (const void*) r.src);
    const Error e = exec_rec_inner(s, r);
    if (s->cmd_pool != VK_NULL_HANDLE && s->cb != VK_NULL_HANDLE && s->cmd_names.size() + 1 < kCmdStamps) {
        const char* nm = nullptr;
        switch (r.kind) {
            case Rec::kDispatch: nm = kShaders[r.shader].name; break;
            case Rec::kCopyH2D: nm = "(copy H2D)"; break;
            case Rec::kCopyD2H: nm = "(copy D2H)"; break;
            case Rec::kCopyD2D: nm = "(copy D2D)"; break;
            case Rec::kFill: nm = "(fill)"; break;
            default: break;
        }
        if (nm != nullptr) {
            s->cmd_names.push_back(nm);
            vkCmdWriteTimestamp(s->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, s->cmd_pool,
                                uint32_t(s->cmd_names.size()));
        }
    }
    return e;
}
Error exec_rec_inner(StreamImpl* s, const Rec& r) {
    {
        const unsigned at = s->recent_n & 7u;
        s->recent[at] = r.kind == Rec::kDispatch ? kShaders[r.shader].name : nullptr;
        s->recent_kind[at] = int(r.kind);
        s->recent_n += 1u;
    }
    // STRATA_VK_STAMP=1: remember what each dispatched command binds, with the extent of each buffer, so a VM
    // fault (which names one page) can be attributed to a dispatch and an argument.  Cleared when the segment
    // is submitted (submit_stream) and reported by that submit's failure path.
    static const bool stamp = std::getenv("STRATA_VK_STAMP") != nullptr;
    if (stamp && r.kind == Rec::kDispatch) {
        for (uint32_t b = 0; b < r.n_bind; ++b) {
            uint64_t base = 0, room = 0;
            const void* p = const_cast<const void*>(r.bind[b]);
            if (p == nullptr) continue;
            if (strata::gpu::vulkan::allocation_range(p, &base, &room))
                stamp_bind(*s, kShaders[r.shader].name, r.bind[b], base, room);
        }
    }
    switch (r.kind) {
        case Rec::kDispatch: {
            std::string why;
            if (s->xfer) {   // stream_own_queue put it on the SDMA family: only copies run there
                std::fprintf(stderr, "strata vulkan: dispatch %s on a copy-only stream\n", kShaders[r.shader].name);
                return fail(kErrorUnsupported);
            }
            if (!record_dispatch(s, r, &why)) {
                std::fprintf(stderr, "strata vulkan: dispatch %s: %s\n", kShaders[r.shader].name, why.c_str());
                return fail(kErrorUnsupported);
            }
            return kSuccess;
        }
        case Rec::kCopyH2D:
        case Rec::kCopyD2H: {
            const bool to_dev = r.kind == Rec::kCopyH2D;
            const void* dev = to_dev ? r.dst : r.src;
            const void* host = to_dev ? r.src : r.dst;
            uint64_t off = 0;
            const DevAlloc* d = find_dev(dev, &off, nullptr);
            if (!d) return fail(kErrorInvalidValue);
            if (off % 4) return fail(kErrorInvalidValue);   // word multiples, as vkCmdCopyBuffer demands
            // PINNED host memory with a buffer of its own (driver-allocated cudaHostAlloc, or an imported range):
            // the copy engine reads or writes it directly - no staging chunk, no CPU memcpy on either side, as a
            // CUDA DMA from pinned memory.  CUDA's rule for that memory holds: the host side is not touched until
            // the copy completes.  Pageable memory keeps the staged path below.  STRATA_VK_DIRECT_COPY=0: staged.
            static const bool direct = [] { const char* e = std::getenv("STRATA_VK_DIRECT_COPY"); return !e || e[0] != '0'; }();
            uint64_t hoff = 0;
            const HostAlloc* ha = direct ? find_host(host, &hoff) : nullptr;
            if (ha != nullptr && host_direct(*ha, hoff, r.bytes)) {
                VkCommandBuffer cb = begin_write(s);
                for (uint64_t done = 0; done < r.bytes;) {   // one region per chunk the range crosses
                    VkBuffer hb = VK_NULL_HANDLE;
                    uint64_t bo = 0, room = 0;
                    if (!host_span(*ha, hoff + done, &hb, &bo, &room)) return fail(kErrorInvalidValue);
                    const uint64_t n = std::min<uint64_t>(room, r.bytes - done);
                    const VkBufferCopy cpy = to_dev ? VkBufferCopy{bo, off + done, n} : VkBufferCopy{off + done, bo, n};
                    vkCmdCopyBuffer(cb, to_dev ? hb : d->buf, to_dev ? d->buf : hb, 1, &cpy);
                    done += n;
                }
                g_rt.n_copies.fetch_add(1);
                if (CopyStats::on()) { g_copy_stats.direct_n.fetch_add(1); g_copy_stats.direct_b.fetch_add(r.bytes); }
                return kSuccess;
            }
            // A staged upload reads its source here, on the CPU.  Pinned memory that another card is still writing (the
            // stream waits for that card's event) is read after the wait, as a DMA would.
            if (to_dev && s->peer_wait && find_host(host, nullptr) != nullptr) {
                submit_stream(s, true);
                drain_stream(s, true);
                s->peer_wait = false;
            }
            // A large copy in pieces, each its own submit, so the CPU's side of one piece (filling it, or landing
            // it at retire) runs while the copy engine moves the next; in one submit the two ran in turn.  RX 7900
            // XTX, 112 MiB to or from pageable memory: down 42 -> 12.4 ms, up 20 -> 12.8 ms (8 MiB pieces; 16 MiB
            // gave back most of the download's gain).  With the downloads' own pool budget (kStagePoolCapDown) the
            // server's conversation checkpoint save went from ~100 to 16 ms, HIP's time.  STRATA_VK_STAGE_PIECE_MIB=0:
            // one submit.
            static const uint64_t piece = [] {
                const char* e = std::getenv("STRATA_VK_STAGE_PIECE_MIB");
                const long long m = e ? std::atoll(e) : 8;
                return m > 0 ? (uint64_t) m << 20 : 0ull;
            }();
            const bool pieces = piece > 0 && piece < kStageChunk && r.bytes > 2 * piece && !s->persist;
            const uint64_t step = pieces ? piece : kStageChunk;
            for (uint64_t done = 0; done < r.bytes;) {
                const uint64_t n = std::min<uint64_t>(step, r.bytes - done);
                if (!record_staged_copy(s, d, off + done, static_cast<const char*>(host) + done, n, to_dev))
                    return fail(kErrorMemoryAllocation);
                done += n;
                if (pieces && done < r.bytes) submit_stream(s);
            }
            // A long queued batch of uploads (the lent slots' refill) is submitted every STRATA_VK_STAGE_FLUSH_MIB (128) of
            // staged bytes, so its chunks retire and come back to the pool while the CPU fills the next ones; held to the
            // end, every chunk of the batch was a fresh allocation.  0: submitted when the stream is.  The 9070's refill of
            // 1,289 slots (1.46 GB): steps of 8 MiB 263 ms, 32 177, 64 157, 128 144-145, 256 143-144, 512 143, none 177.
            static const uint64_t flush = [] {
                const char* e = std::getenv("STRATA_VK_STAGE_FLUSH_MIB");
                const long long m = e ? std::atoll(e) : 128;
                return m > 0 ? (uint64_t) m << 20 : 0ull;
            }();
            if (to_dev && flush != 0 && s->up_pending >= flush && !s->persist && !s->capturing) submit_stream(s);
            return kSuccess;
        }
        case Rec::kCopyD2D:
            return record_d2d(s, r.dst, r.src, r.bytes) ? kSuccess : fail(kErrorInvalidValue);
        case Rec::kCopyH2H:
            submit_stream(s);          // ordered after the stream's preceding work (a sync point; rare)
            drain_stream(s, true);
            std::memcpy(r.dst, r.src, r.bytes);
            g_rt.n_copies.fetch_add(1);
            return kSuccess;
        case Rec::kFill: {
            if (!find_dev(r.dst, nullptr, nullptr) && find_host(r.dst, nullptr)) {
                submit_stream(s);          // pinned host memory (CUDA's memset target too): ordered on the CPU
                drain_stream(s, true);     // side after the stream's preceding work, as kCopyH2H is
                std::memset(r.dst, static_cast<int>(r.value & 0xFFu), r.bytes);
                return kSuccess;
            }
            return record_fill(s, r) ? kSuccess : fail(kErrorInvalidValue);
        }
        case Rec::kHostFn:
            // CUDA runs a host function after the stream's preceding work.  The engine uses these for its
            // doorbell waits (wait_flag_ge and friends), which SPIN until a flag the engine's own service
            // thread raises.  Draining is right: the GPU must have finished the preceding work before the wait
            // is consulted.  But the drain must not leave the queue empty of work the flag-raiser needs - and
            // more importantly the spin must not be able to outlive the window.  The wait functions are already
            // bounded (wait_handoff has a timeout; the flag waits read a word the release path sets to
            // UINT32_MAX), so a spin here ends when release_gpu_waits runs.  Keep the drain, then call.
            if (AsyncFns* a = async_fns(s)) {
                // the signal rides on the submit of the work recorded before it: one vkQueueSubmit, not two
                const uint64_t v = a->queued + 1;
                s->sig_sem = a->sem;
                s->sig_val = v;
                submit_stream(s, true);
                const bool sent = s->sig_sem == VK_NULL_HANDLE && !g_rt.device_lost;
                s->sig_sem = VK_NULL_HANDLE;
                if (sent) {
                    {
                        std::lock_guard<std::mutex> lk(a->m);
                        a->jobs.push_back({v, r.fn, r.fn_arg});
                        a->queued = v;
                    }
                    a->cv.notify_one();
                    return kSuccess;
                }
                // the signal could not be queued: fall through to the inline drain
            }
            submit_stream(s);
            drain_stream(s, true);
            async_fns_wait(s);   // functions queued earlier run first
            if (r.fn) r.fn(r.fn_arg);
            return kSuccess;
        case Rec::kWaitEvent:
            if (r.event != nullptr && r.event->lazy && r.event->recorded && r.event->lazy_st != nullptr) {
                // a timing-only event carries no GPU signal: the host waits for its stamp (never on the prompt's path)
                submit_stream(s);
                if (r.event->lazy_st != s) lazy_landed(r.event, true);
                return kSuccess;
            }
            if (r.event != nullptr && r.event->rt != nullptr && r.event->rt != t_rt) {   // another card's event
                EventImpl* e = r.event;
                submit_stream(s);
                if (!e->recorded) return kSuccess;
                if (e->tsem != VK_NULL_HANDLE && e->cap_owner == nullptr) {
                    if (e->lands) {   // a staged download before it: its bytes reach the host memory at retire, on the CPU
                        OnCard on(e->rt);
                        sync_all();
                        return kSuccess;
                    }
                    std::lock_guard<std::recursive_mutex> lk(e->rt->scratch_mu);
                    if (ev_done(e)) return kSuccess;
                    if (const VkSemaphore sem = peer_semaphore(e)) {
                        s->ev_waits.emplace_back(sem, e->tval);
                        s->peer_wait = true;
                    } else {
                        ev_wait_host(e);
                    }
                    return kSuccess;
                }
                OnCard on(e->rt);
                if (e->cap_owner == nullptr && e->fence != VK_NULL_HANDLE) vkprof_wait(g_rt.dev, 1, &e->fence, VK_TRUE, UINT64_MAX);
                else sync_all();   // recorded inside a graph: it has no queue point of its own
                return kSuccess;
            }
            if (r.event != nullptr && r.event->tsem != VK_NULL_HANDLE && r.event->cap_owner == nullptr) {
                // an eager record (gpu_events): the next submit of this stream waits for its value on the GPU; the
                // work recorded so far goes first, in its own segment, so it does not wait
                uint64_t val = 0;
                VkSemaphore sem = VK_NULL_HANDLE;
                {
                    std::lock_guard<std::recursive_mutex> lk(g_rt.scratch_mu);
                    val = r.event->tval;
                    sem = r.event->tsem;
                }
                uint64_t now = 0;
                if (vkGetSemaphoreCounterValue(g_rt.dev, sem, &now) == VK_SUCCESS && now >= val) return kSuccess;
                submit_stream(s);
                s->ev_waits.emplace_back(sem, val);
                return kSuccess;
            }
            // The event's queue point has to be created by THIS replay, not inherited.  `event_record` during a
            // CAPTURE only marks the event (there is no queue yet), so replaying the wait found either no fence
            // or - worse - the fence of an earlier, already-destroyed queue point, and waiting on that is a
            // device loss.  Order instead: submit everything recorded so far, then record the event's own queue
            // point and wait for THAT fence.
            submit_stream(s);
            if (r.event != nullptr) {
                std::lock_guard<std::recursive_mutex> lk(g_rt.scratch_mu);
                if (r.event->fence == VK_NULL_HANDLE) {
                    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                    ai.commandPool = scratch_of(s);
                    r.event->cb_pool = ai.commandPool;
                    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                    ai.commandBufferCount = 1;
                    if (vkAllocateCommandBuffers(g_rt.dev, &ai, &r.event->cb) == VK_SUCCESS) {
                        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                        vkBeginCommandBuffer(r.event->cb, &bi);
                        vkEndCommandBuffer(r.event->cb);
                        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                        if (vkCreateFence(g_rt.dev, &fi, nullptr, &r.event->fence) == VK_SUCCESS) r.event->recorded = true;
                    }
                }
                if (r.event->recorded && r.event->fence != VK_NULL_HANDLE) {
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &r.event->cb;
                    // no fence reuse across replays: submit this point with a NEW fence and let the old one be
                    // waited for first (it was submitted by the previous replay of this same node)
                    vk_log(vkprof_submit(s->q ? s->q : g_rt.queue, 1, &si, r.event->fence), "vkQueueSubmit(event)");
                    vkprof_wait(g_rt.dev, 1, &r.event->fence, VK_TRUE, UINT64_MAX);
                }
            }
            return kSuccess;
    }
    return fail(kErrorInvalidValue);
}

Error enqueue(Stream s, const Rec& r) {
    OnCard on(rt_of(s));
    StreamImpl& st = STR(s);
    std::lock_guard<std::recursive_mutex> lk(st.mu);
    // STRATA_VK_TRACE=1: name every recorded command as it is recorded or replayed.  A capture that dies has no
    // backtrace on a machine without a debugger; the last line names the shader (or the copy) it died in.
    static const bool trace = std::getenv("STRATA_VK_TRACE") != nullptr;
    if (trace) {
        if (r.kind == Rec::kDispatch)
            std::fprintf(stderr, "vk trace: %s %s grid %ux%ux%u capture %d\n",
                         st.capturing ? "record" : "run", kShaders[r.shader].name, r.groups[0], r.groups[1],
                         r.groups[2], st.capturing ? 1 : 0);
        else
            std::fprintf(stderr, "vk trace: %s kind %d bytes %llu capture %d\n", st.capturing ? "record" : "run",
                         int(r.kind), (unsigned long long) r.bytes, st.capturing ? 1 : 0);
    }
    if (st.capturing) { st.recs->push_back(r); return kSuccess; }
    // STRATA_VK_STALL=1: queue and WAIT for every command on its own.  A GPU fault only surfaces at a later
    // submit, so the usual async stream names the wrong command; this makes the failing submit contain exactly
    // the command that faulted (a diagnostic, not a mode to measure in).
    static const bool stall = std::getenv("STRATA_VK_STALL") != nullptr;
    const Error e = exec_rec(&st, r);
    if (stall) {
        submit_stream(&st);
        drain_stream(&st, true);
    }
    return e;
}

}  // namespace impl

// =========================================================================================================
// the strata::gpu::vulkan surface (vulkan.hpp): registry + device facts for tests and the device report,
// and the one dispatch entry the kernel headers call
// =========================================================================================================

namespace vulkan {

int shader_count() { return impl::kShaderCount; }

const ShaderEntryInfo& shader_info(int i) {
    static ShaderEntryInfo info[impl::kShaderCount] = {};
    const int j = std::max(0, std::min(i, impl::kShaderCount - 1));
    const impl::ShaderEntry& s = impl::kShaders[j];
    info[j] = ShaderEntryInfo{s.name, s.base, s.spv, s.bytes, s.dot4, s.pin};
    return info[j];
}

int pipeline_count() { return impl::kFamilyCount; }

// Filled from the init-time registry; safe before init (every family then reads created = false).
const PipelineInfo* pipeline_by_name(const char* family) {
    if (!family) return nullptr;
    static PipelineInfo info[impl::kFamilyCount] = {};
    for (int f = 0; f < impl::kFamilyCount; ++f) {
        const int gen = impl::kFamilies[f];
        if (std::strcmp(impl::kShaders[gen].base, family) != 0) continue;
        const int m = impl::g_rt.family_module[f];
        info[f] = PipelineInfo{impl::kShaders[gen].base,
                               impl::g_rt.pipe_created[m],
                               impl::g_rt.pipe_result[m],
                               impl::kShaders[gen].pin,
                               impl::g_rt.pin_applied[m],
                               impl::g_rt.family_dot4[f],
                               impl::kShaders[m].name};
        return &info[f];
    }
    return nullptr;
}

bool device_has_hw_dot4() { return impl::g_rt.has_hw_dot4; }
bool device_has_mixed_dot2() { return impl::g_ready && impl::g_rt.mixdot; }
void host_source_stable(bool on) { impl::t_stable_src += on ? 1 : (impl::t_stable_src > 0 ? -1 : 0); }
bool device_has_coopmat(bool s8, bool f16) { return impl::g_ready && (!s8 || impl::g_rt.cm_s8) && (!f16 || impl::g_rt.cm_f16) && impl::g_rt.cm; }
namespace {
std::mutex g_hwo_mu;
std::vector<const void*> g_hwo;
}  // namespace
bool device_has_clock() { return impl::g_ready && impl::g_rt.clock; }
float device_timestamp_period() { return impl::g_ready ? impl::g_rt.props.limits.timestampPeriod : 0.0f; }

// The engine's DMA stream (the verify window's PCIe share) on a queue of its own: on the window's queue its uploads,
// and the host function raising flag B after them, wait behind the window - which, with GPU-side waits, spins on
// flag B (a deadlock until the spin's bound).  Only for a stream whose ordering with others goes through the host
// (flags, event queries and stream syncs), as that one's does: a cross-stream event wait is a host wait here.  Call it
// before the stream is used; a copy-family stream takes copies and host functions only (a dispatch is refused).
bool stream_write_word(Stream s, uint32_t* host_word, uint32_t value) {
    impl::OnCard on_card(impl::rt_of(s));
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_FLAG_WRITE"); return !(e && e[0] == '0'); }();
    if (!on || !s || !impl::g_ready || !host_word) return false;
    StreamImpl* st = s;
    if (st->q == VK_NULL_HANDLE || st->capturing) return false;
    return impl::record_host_word(st, host_word, value);
}

void keep_awake_gate(const std::atomic<bool>* busy) { impl::g_keep_awake_gate.store(busy, std::memory_order_release); }

#if defined(STRATA_VK_NEMOCHONK)
void stream_skip_next_barrier(Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (!impl::g_ready) return;
    StreamImpl& st = impl::STR(s);
    std::lock_guard<std::recursive_mutex> lk(st.mu);
    if (!st.capturing) st.skip_barrier = true;
}
#endif

bool stream_own_queue(Stream s) {
    impl::OnCard on_card(impl::rt_of(s));
    auto& rt = impl::g_rt;
    if (!impl::g_ready || s == nullptr || (rt.n_queues < 2 && rt.n_cqueues == 0)) return false;
    static const bool on = [] { const char* e = std::getenv("STRATA_VK_COPY_QUEUE"); return !(e && e[0] == '0'); }();
    if (!on) return false;
    if (s->q != VK_NULL_HANDLE) return true;
    impl::submit_stream(s);
    impl::drain_stream(s, true);
    // the copy family's queues in turn, else the compute family's 1..n-1; streams past them share (each queue has a lock)
    const uint32_t k = rt.next_own.fetch_add(1) - 1;
    if (rt.n_cqueues > 0) {
        if (s->pool) {   // its pool belongs to the other family: a new one is made at the next record
            vkDestroyCommandPool(rt.dev, s->pool, nullptr);
            s->pool = VK_NULL_HANDLE;
        }
        s->q = rt.cqueues[k % rt.n_cqueues];
        s->fam = rt.cfamily;
        s->xfer = rt.cfamily_xfer;
    } else {
        s->q = rt.queues[1 + k % (rt.n_queues - 1)];
    }
    if (vkprof_on())
        std::fprintf(stderr, "strata vulkan profile: stream %p on its own queue (%s family %u)\n", (void*) s,
                     s->fam == UINT32_MAX ? "compute" : (s->xfer ? "transfer" : "graphics"), s->fam == UINT32_MAX ? rt.qfamily : s->fam);
    return true;
}
void host_wait_only(const void* word) {
    std::lock_guard<std::mutex> lk(g_hwo_mu);
    g_hwo.push_back(word);
}
bool is_host_wait_only(const void* word) {
    std::lock_guard<std::mutex> lk(g_hwo_mu);
    for (const void* w : g_hwo)
        if (w == word) return true;
    return false;
}
bool host_gpu_coherent(const void* p) {
    if (!impl::g_ready || p == nullptr) return false;
    const impl::HostAlloc* h = impl::find_host(p, nullptr);
    // Another card's word is never polled here: its driver memory is not bound, and a registration is cached.
    return h != nullptr && !h->foreign && (h->dev_uncached || (cached_waits() && h->driver));
}
// No device-uncached memory type (RDNA4's RADV): the hand-off words are ordinary driver memory, which a GPU wait polls
// with atomic reads (wait_spin_atomic).  STRATA_VK_CACHED_WAITS=1 turns it on (experiment).
bool cached_waits() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_VK_CACHED_WAITS");
        return e != nullptr && e[0] == '1';
    }();
    return on && impl::g_ready && !impl::g_rt.dev_coherent;
}
const char* device_render_node() { return impl::g_rt.render_node.c_str(); }
const char* device_vendor_name() { return impl::g_rt.vendor_name.c_str(); }

}  // namespace vulkan

namespace impl {
// The tests' per-module hook (vulkan::pipeline_module; the dot4 variant parity test runs both twins of a dot4
// family).  Init's registry (rt_init) creates ONE module per family; this creates any module on demand
// under exactly the same rules - same pin, same refusal codes - and caches the outcome in that module's
// registry slot.  A family's selection is untouched: pipeline_for() never sees a test-created pipeline.
bool ensure_module_pipeline(int idx, int32_t& result_out) {
    if (idx < 0 || idx >= kShaderCount) { result_out = -1; return false; }
    static std::mutex build_mu;   // two cards' threads may ask at once
    std::lock_guard<std::mutex> build_lock(build_mu);
    if (g_rt.pipe_result[idx] == -900) { result_out = -900; return false; }   // the device refused the pin
    if (g_rt.pipe_created[idx]) { result_out = g_rt.pipe_result[idx]; return true; }
    {   // a cooperative-matrix module where the device lacks what it declares: never handed to the driver
        const uint32_t nd = kShaders[idx].needs;
        if (((nd & kNeedCmS8) && !g_rt.cm_s8) || ((nd & kNeedCmF16) && !g_rt.cm_f16)) {
            g_rt.pipe_result[idx] = -901;
            result_out = -901;
            return false;
        }
    }
    // a generic module with a hardware-dot4 twin takes the twin's SPIR-V when the device runs it (STRATA_VK_DOT4=0:
    // the portable byte loop).  The slot stays the generic one: callers look modules up by name.
    static const bool dot4_on = [] { const char* e = std::getenv("STRATA_VK_DOT4"); return !(e && e[0] == '0'); }();
    int src = idx;
    if (g_rt.idot && dot4_on && !kShaders[idx].dot4)
        for (int i = 0; i < kShaderCount; ++i)
            if (kShaders[i].dot4 && i != idx && std::strcmp(kShaders[i].base, kShaders[idx].name) == 0 &&
                std::strcmp(kShaders[idx].base, kShaders[idx].name) == 0 && kShaders[i].pin == kShaders[idx].pin &&
                std::strncmp(kShaders[i].name, "gemv_", 5) != 0)
                src = i;
    const ShaderEntry& s = kShaders[src];
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT pin_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT};
    pin_ci.requiredSubgroupSize = s.pin;
    VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    st.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = s.bytes;
    sm.pCode = reinterpret_cast<const uint32_t*>(s.spv);
    VkResult r = vkCreateShaderModule(g_rt.dev, &sm, nullptr, &st.module);
    if (r != VK_SUCCESS) {
        g_rt.pipe_result[idx] = static_cast<int32_t>(r);
        result_out = static_cast<int32_t>(r);
        return false;
    }
    st.pName = "main";
    const uint32_t declared = vulkan::declared_subgroup_size(s.spv, s.bytes);
    bool ok_pin = s.pin == 0;
    if (s.pin && declared && declared != s.pin) ok_pin = false;
    else if (s.pin && g_rt.min_sg <= s.pin && s.pin <= g_rt.max_sg) {
        if (g_rt.subgroup_control) st.pNext = &pin_ci;
        ok_pin = true;
    }
    if (!ok_pin) {
        vkDestroyShaderModule(g_rt.dev, st.module, nullptr);
        g_rt.pipe_result[idx] = -900;
        result_out = -900;
        return false;
    }
    g_rt.pin_applied[idx] = st.pNext != nullptr;
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = st;
    cp.layout = g_rt.ppl;
    r = vkCreateComputePipelines(g_rt.dev, VK_NULL_HANDLE, 1, &cp, nullptr, &g_rt.pipelines[idx].p);
    strata::core::progress_beat();   // an empty shader cache compiles for a minute or more: work, not a hang (the 60 s watchdog)
    vkDestroyShaderModule(g_rt.dev, st.module, nullptr);
    if (r == VK_SUCCESS) g_rt.pipelines[idx].shader = idx;   // .family stays -1: not a family's chosen module
    g_rt.pipe_created[idx] = r == VK_SUCCESS;
    g_rt.pipe_result[idx] = static_cast<int32_t>(r);
    result_out = static_cast<int32_t>(r);
    return r == VK_SUCCESS;
}
}  // namespace impl

namespace vulkan {

Pipeline pipeline_for(const char* family, std::string& err) {
    err.clear();
    if (!impl::g_ready) { err = g_init_error.empty() ? "the Vulkan runtime is not initialised" : g_init_error; return nullptr; }
    for (int f = 0; f < impl::kFamilyCount; ++f) {
        const int gen = impl::kFamilies[f];
        if (std::strcmp(impl::kShaders[gen].base, family) != 0) continue;
        const int m = impl::g_rt.family_module[f];
        if (!impl::g_rt.pipe_created[m]) {
            const int32_t r = impl::g_rt.pipe_result[m];
            err = std::string("kernel '") + family + "' could not be created on this device (" +
                  (r == -900 ? "subgroup-size pin refused: the module needs 32 and the device range is " +
                                    std::to_string(impl::g_rt.min_sg) + ".." + std::to_string(impl::g_rt.max_sg)
                               : "VkResult " + std::to_string(r)) +
                  ")";
            return nullptr;
        }
        return &impl::g_rt.pipelines[m];
    }
    err = std::string("no kernel family named '") + family + "' in the Vulkan shader set";
    return nullptr;
}

Pipeline pipeline_module(int shader_index, std::string& err) {
    err.clear();
    if (!impl::g_ready) { err = g_init_error.empty() ? "the Vulkan runtime is not initialised" : g_init_error; return nullptr; }
    int32_t res = 0;
    if (!impl::ensure_module_pipeline(shader_index, res)) {
        err = std::string("module ") +
              (shader_index >= 0 && shader_index < impl::kShaderCount ? impl::kShaders[shader_index].name : "?") +
              " could not be created on this device (" +
              (res == -900 ? "subgroup-size pin refused: the module needs 32 and the device range is " +
                                std::to_string(impl::g_rt.min_sg) + ".." + std::to_string(impl::g_rt.max_sg)
               : res == -901 ? std::string("the device has no cooperative matrices of the shape it uses")
                           : "VkResult " + std::to_string(res)) +
              ")";
        return nullptr;
    }
    return &impl::g_rt.pipelines[shader_index];
}

Error dispatch(Stream s, Pipeline p, const void* pc, uint32_t pc_bytes, const void* const* bindings,
               uint32_t n_bindings, Grid groups, Grid local) {
    if (!impl::g_ready) { set_last(kErrorUnsupported); return kErrorUnsupported; }
    if (!p || p->shader < 0) { set_last(kErrorInvalidValue); return kErrorInvalidValue; }
    if (pc_bytes > impl::kPushSize || (n_bindings && !bindings) || n_bindings > impl::kMaxBindings) {
        set_last(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    // The workgroup size belongs to the SPIR-V module (local_size_x); a caller that disagrees is a bug in the
    // kernel header, so it is refused rather than silently launched at the module's size.
    const impl::ShaderEntry& se = impl::kShaders[p->shader];
    if (local.x != 0 && local.x != se.local) { set_last(kErrorInvalidValue); return kErrorInvalidValue; }
    impl::Rec r;
    r.kind = impl::Rec::kDispatch;
    r.shader = p->shader;
    r.pc_bytes = pc_bytes;
    if (pc && pc_bytes) std::memcpy(r.pc, pc, pc_bytes);
    for (uint32_t i = 0; i < n_bindings; ++i) r.bind[i] = const_cast<void*>(bindings[i]);
    r.n_bind = n_bindings;
    r.groups[0] = groups.x ? groups.x : 1;
    r.groups[1] = groups.y ? groups.y : 1;
    r.groups[2] = groups.z ? groups.z : 1;
    return impl::enqueue(s, r);
}

Error dispatch_indirect(Stream s, Pipeline p, const void* pc, uint32_t pc_bytes, const void* const* bindings,
                        uint32_t n_bindings, const void* args, Grid local) {
    if (!impl::g_ready) { set_last(kErrorUnsupported); return kErrorUnsupported; }
    if (!p || p->shader < 0 || args == nullptr) { set_last(kErrorInvalidValue); return kErrorInvalidValue; }
    if (pc_bytes > impl::kPushSize || (n_bindings && !bindings) || n_bindings > impl::kMaxBindings) {
        set_last(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    const impl::ShaderEntry& se = impl::kShaders[p->shader];
    if (local.x != 0 && local.x != se.local) { set_last(kErrorInvalidValue); return kErrorInvalidValue; }
    uint64_t o = 0, room = 0;
    if (impl::find_dev(args, &o, &room) == nullptr || (o % 4) != 0 || room < 12) {
        set_last(kErrorInvalidValue);
        return kErrorInvalidValue;
    }
    impl::Rec r;
    r.kind = impl::Rec::kDispatch;
    r.shader = p->shader;
    r.pc_bytes = pc_bytes;
    if (pc && pc_bytes) std::memcpy(r.pc, pc, pc_bytes);
    for (uint32_t i = 0; i < n_bindings; ++i) r.bind[i] = const_cast<void*>(bindings[i]);
    r.n_bind = n_bindings;
    r.indirect = args;
    return impl::enqueue(s, r);
}

bool device_address(const void* device_pointer, uint64_t* out) {
    impl::OnCard on(impl::dev_owner(device_pointer));
    if (!impl::g_ready) return false;
    return impl::device_address_of(device_pointer, out);
}

// The device address of a byte of PINNED HOST memory the driver allocated (cudaHostAlloc's driver memory), and the
// bytes from it to the end of that allocation.  False for every other pointer - device memory (device_address),
// a registered or imported host range, a GTT-chunked range - so a caller keeps its other route for those.
bool host_device_address(const void* host_pointer, uint64_t* out, uint64_t* room) {
    if (!impl::g_ready || !impl::g_rt.bda || host_pointer == nullptr) return false;
    (void) impl::find_host(host_pointer, nullptr);   // another card's allocation gets its view here first
    const uintptr_t a = reinterpret_cast<uintptr_t>(host_pointer);
    std::shared_lock<std::shared_mutex> ml(impl::g_rt.maps_mu);
    auto it = impl::g_rt.host_map.upper_bound(a);
    if (it == impl::g_rt.host_map.begin()) return false;
    --it;
    const impl::HostAlloc& h = it->second;
    if (!h.driver || h.buf == VK_NULL_HANDLE || a >= it->first + h.size) return false;
    VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bi.buffer = h.buf;
    const VkDeviceAddress base = vkGetBufferDeviceAddress(impl::g_rt.dev, &bi);
    if (base == 0) return false;
    *out = uint64_t(base) + uint64_t(a - it->first);
    if (room) *room = uint64_t(it->first + h.size - a);
    return true;
}

void host_cards_next(const std::vector<std::pair<uint64_t, int>>& ends) {
    std::lock_guard<std::mutex> lk(impl::g_plan_mu);
    impl::g_cards_plan = ends;
}

bool host_backed_prefix(const void* host_pointer, uint64_t* bytes) {
    if (!impl::g_ready || host_pointer == nullptr || bytes == nullptr) return false;
    uint64_t off = 0;
    const impl::HostAlloc* h = impl::find_host(host_pointer, &off);
    if (h == nullptr || h->gtt_chunk == 0) return false;
    const uint64_t backed = impl::gtt_backed(*h);
    *bytes = backed > off ? backed - off : 0;
    return true;
}

bool buffer_base(const void* device_pointer, const void** base, uint64_t* offset) {
    impl::OnCard on(impl::dev_owner(device_pointer));
    if (!impl::g_ready) return false;
    return impl::pointer_base(device_pointer, base, offset);
}

// The converse of address_is_dead: is this a VkDeviceAddress that some live allocation contains?
void fault_report(std::FILE* f) {
    if (!impl::g_ready || f == nullptr) return;
    impl::marker_report(f);
    const auto get = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(vkGetDeviceProcAddr(impl::g_rt.dev, "vkGetDeviceFaultInfoEXT"));
    VkDeviceFaultCountsEXT n{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    if (get == nullptr || get(impl::g_rt.dev, &n, nullptr) != VK_SUCCESS || n.addressInfoCount == 0) {
        std::fprintf(f, "strata vulkan: the driver names no faulting address\n");
        return;
    }
    std::vector<VkDeviceFaultAddressInfoEXT> at(n.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor(n.vendorInfoCount);
    VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = at.data();
    info.pVendorInfos = vendor.data();
    n.vendorBinarySize = 0;
    if (get(impl::g_rt.dev, &n, &info) < 0) return;
    for (uint32_t i = 0; i < n.addressInfoCount; ++i)
        std::fprintf(f, "strata vulkan: the card faulted at 0x%llx (+- %llu, type %d), %s\n", (unsigned long long) at[i].reportedAddress,
                     (unsigned long long) at[i].addressPrecision, (int) at[i].addressType,
                     impl::bda_live(at[i].reportedAddress) ? "inside a live allocation" : "in no live allocation");
    // what lies around that address, and which freed allocation held it
    std::shared_lock<std::shared_mutex> ml(impl::g_rt.maps_mu);
    for (uint32_t i = 0; i < n.addressInfoCount; ++i) {
        const uint64_t a = at[i].reportedAddress;
        auto hi = impl::g_rt.bda_map.upper_bound(a);
        if (hi != impl::g_rt.bda_map.begin()) {
            const auto lo = std::prev(hi);
            std::fprintf(f, "strata vulkan: below it: 0x%llx, %llu bytes, its end %lld bytes before the address\n", (unsigned long long) lo->first,
                         (unsigned long long) lo->second, (long long) (a - lo->first - lo->second));
        }
        if (hi != impl::g_rt.bda_map.end())
            std::fprintf(f, "strata vulkan: above it: 0x%llx, %llu bytes, %llu bytes after the address\n", (unsigned long long) hi->first,
                         (unsigned long long) hi->second, (unsigned long long) (hi->first - a));
        for (uint64_t k = 0; k < 256 && k < impl::g_rt.n_freed; ++k) {
            const auto& d = impl::g_rt.freed[(impl::g_rt.n_freed - 1 - k) % 256];
            if (a + 4096 >= d.first && a < d.first + d.second + 4096)
                std::fprintf(f, "strata vulkan: freed allocation 0x%llx, %llu bytes, held it (%llu frees ago)\n", (unsigned long long) d.first,
                             (unsigned long long) d.second, (unsigned long long) k);
        }
    }
}

bool address_is_live(uint64_t a) {
    if (a == 0) return false;
    if (impl::g_ready && impl::g_rt.bda && impl::bda_live(a)) return true;
    for (int k = 0; k < impl::g_n_cards.load(); ++k) {   // another card's (a layer split's plans)
        impl::OnCard on(&impl::g_rts[k]);
        if (impl::g_ready && impl::g_rt.bda && impl::bda_live(a)) return true;
    }
    return false;
}

bool allocation_range(const void* p, uint64_t* base, uint64_t* bytes) {
    impl::OnCard on(impl::dev_owner(p));
    if (!impl::g_ready || p == nullptr) return false;
    uint64_t off = 0, room = 0;
    if (const impl::DevAlloc* d = impl::find_dev(p, &off, &room)) {
        uint64_t a = 0;
        if (!impl::device_address_of(p, &a)) return false;
        if (base) *base = a - off;
        if (bytes) *bytes = room;
        return true;
    }
    uint64_t hoff = 0;
    if (const impl::HostAlloc* h = impl::find_host(p, &hoff)) {
        if (base) *base = reinterpret_cast<uint64_t>(p) - hoff;
        if (bytes) *bytes = h->size;
        return true;
    }
    return false;
}

int card() { return int(impl::t_rt - impl::g_rts); }

Stats stats() {
    Stats st{};
    for (int k = 0; k < impl::g_n_cards.load(); ++k) {
        const impl::Runtime& r = impl::g_rts[k];
        st.dispatches += r.n_dispatches.load();
        st.submits += r.n_submits.load();
        st.graph_recordings += r.n_prerec.load();
        st.copies += r.n_copies.load();
        st.host_syncs += r.n_syncs.load();
        st.graph_replays += r.n_replays.load();
    }
    return st;
}

}  // namespace vulkan

// =========================================================================================================
// the public runtime surface (strata/gpu/runtime.hpp; vulkan_compat forwards the CUDA names here)
// =========================================================================================================

void* host_view(const void*) { return nullptr; }   // a device allocation has no CPU view (see the model above)

Error get_last_error() { Error e = g_last_error; g_last_error = kSuccess; return e; }
Error peek_last_error() { return g_last_error; }

const char* error_string(Error e) {
    switch (e) {
        case kSuccess: return "no error";
        case kNotReady: return "not ready";
        case kErrorInvalidValue: return "invalid value";
        case kErrorMemoryAllocation: return "memory allocation failed";
        case kErrorUnsupported: return "unsupported on the Vulkan backend";
        case kErrorLaunchFailure: return "launch failure";
        case kErrorPeerAccessAlreadyEnabled: return "peer access already enabled";
    }
    return "unknown error";
}

// ---- device queries --------------------------------------------------------------------------------------

Error get_device(int* dev) {
    if (!dev) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    *dev = int(impl::t_rt - impl::g_rts);
    return kSuccess;
}

Error set_device(int dev) {
    // the thread's current card, as cudaSetDevice: 0..device_count-1 in select_physical's order
    if (dev == 0 && impl::t_rt == &impl::g_rts[0]) return kSuccess;   // (card 0 is set up by the first call that needs it)
    if (dev < 0 || dev >= impl::kMaxCards) return impl::fail(kErrorInvalidValue);
    {
        std::lock_guard<std::mutex> lk(impl::g_boot_mtx);
        impl::OnCard on(&impl::g_rts[0]);
        if (!impl::boot() || dev >= impl::g_n_cards.load()) return impl::fail(kErrorInvalidValue);
    }
    impl::Runtime* was = impl::t_rt;
    impl::t_rt = &impl::g_rts[dev];
    if (impl::rt_init()) return kSuccess;
    impl::t_rt = was;
    return impl::fail(kErrorUnsupported);
}

Error device_count(int* n) {
    if (!n) return impl::fail(kErrorInvalidValue);
    *n = impl::rt_init() ? impl::g_n_cards.load() : 0;   // 0 with g_init_error worded for the device report when there is no device
    return kSuccess;
}

Error device_synchronize() {
    if (!impl::g_ready) return kSuccess;
    g_last_error = kSuccess;
    impl::g_rt.n_syncs.fetch_add(1);
    impl::sync_all();
    return kSuccess;
}

Error mem_get_info(size_t* free_b, size_t* total_b) {
    if (!free_b || !total_b) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    // free, as hipMemGetInfo gives it: what this process may still allocate, after what every other program on the card holds.  RADV's heap budget is
    // the heap less the other programs' VRAM; its usage is this process's.  (Taking max(heap, budget) as the total dropped the other programs: the
    // picture reader's 1.2 GB, started before the engine, was not seen, the expert cache filled the card, and decode on an RX 7900 XTX fell from 75
    // to 21 tok/s; 2026-12-09.)  total stays the card's size.
    uint64_t total = impl::g_rt.vram_total, used = impl::g_rt.vram_used;
    uint64_t room = used < total ? total - used : 0;
    if (impl::g_rt.budget_ext) {
        uint32_t heap = 0;
        for (uint32_t i = 0; i < impl::g_rt.memprops.memoryTypeCount; ++i)
            if (impl::g_rt.memprops.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                heap = impl::g_rt.memprops.memoryTypes[i].heapIndex;
                break;
            }
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        p2.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(impl::g_rt.phys, &p2);
        if (budget.heapBudget[heap] > 0) {
            total = std::max<uint64_t>(total, budget.heapBudget[heap]);
            room = budget.heapUsage[heap] < budget.heapBudget[heap] ? budget.heapBudget[heap] - budget.heapUsage[heap] : 0;
        }
    }
    *total_b = static_cast<size_t>(total);
    *free_b = static_cast<size_t>(room);
    return kSuccess;
}

Error get_device_properties(DeviceProp* p, int dev) {
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    if (!p || dev < 0 || dev >= impl::g_n_cards.load()) return impl::fail(kErrorInvalidValue);
    impl::OnCard on(&impl::g_rts[dev]);   // its properties are read at start-up: no device is made for them
    std::snprintf(p->name, sizeof p->name, "%s", impl::g_rt.vendor_name.c_str());
    std::snprintf(p->gcnArchName, sizeof p->gcnArchName, "%s", impl::g_rt.gfx.c_str());   // "gfx1030" or ""
    p->major = 0;
    p->minor = 0;   // no CUDA compute capability on Vulkan; device.cu's Vulkan branch does not gate on it
    p->warpSize = impl::g_rt.min_sg ? static_cast<int>(impl::g_rt.min_sg) : 32;
    p->multiProcessorCount = impl::g_rt.cus;
    p->totalGlobalMem = static_cast<size_t>(impl::g_rt.vram_total);
    p->integrated = impl::g_rt.integrated ? 1 : 0;
    return kSuccess;
}

Error device_integrated(int* v, int dev) {
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    if (!v || dev < 0 || dev >= impl::g_n_cards.load()) return impl::fail(kErrorInvalidValue);
    impl::OnCard on(&impl::g_rts[dev]);
    *v = impl::g_rt.integrated ? 1 : 0;
    return kSuccess;
}

Error device_sm_count(int* v, int dev) {
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    if (!v || dev < 0 || dev >= impl::g_n_cards.load()) return impl::fail(kErrorInvalidValue);
    impl::OnCard on(&impl::g_rts[dev]);
    *v = impl::g_rt.cus;
    return kSuccess;
}

Error device_clock_khz(int* v, int dev) {
    // Vulkan exposes no clock query; generate.cpp's fallback (1800000 kHz) takes over on this error, the same
    // way it does on a driver that refuses the NV/hip clock attribute.
    (void) v;
    (void) dev;
    return impl::fail(kErrorUnsupported);
}

Error runtime_version(int* v) {
    if (!v) return impl::fail(kErrorInvalidValue);
    *v = 0;   // the Metal runtime's precedent: the CUDA/Metal/HIP version numbers have no Vulkan meaning
    return kSuccess;
}

Error device_can_access_peer(int* v, int dev, int peer) {
    if (!v) return impl::fail(kErrorInvalidValue);
    (void) dev;
    (void) peer;
    *v = 0;   // no direct copies between cards: callers go through pinned host memory, which every card sees (adopt_host)
    return kSuccess;
}

Error device_enable_peer_access(int peer, unsigned flags) {
    (void) peer;
    (void) flags;
    return impl::fail(kErrorUnsupported);
}

const char* device_gfx(int dev) {
    if (dev < 0 || dev >= impl::kMaxCards || (dev == 0 && !impl::g_rts[0].ready)) return "";
    return impl::g_rts[dev].gfx.c_str();   // "" past the last card
}

// ---- memory -----------------------------------------------------------------------------------------------

Error malloc_device_raw(void** p, size_t bytes) {
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    return impl::alloc_device_buffer(p, bytes);
}

Error free_device(void* p) {
    impl::OnCard on(impl::dev_owner(p));
    if (!impl::g_ready) return p ? impl::fail(kErrorInvalidValue) : kSuccess;
    if (!p) return kSuccess;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::unique_lock<std::shared_mutex> ml(impl::g_rt.maps_mu);
    if (auto it = impl::g_rt.dev_map.find(a); it != impl::g_rt.dev_map.end()) {
        impl::g_rt.free_gen.fetch_add(1);
        {
            std::lock_guard<std::mutex> rl(impl::g_rt.retire_mu);
            impl::g_rt.retire.push_back(it->second);   // a submitted cb may still reference it: destroy at quiet
        }
        if (it->second.bda) {
            impl::g_rt.freed[impl::g_rt.n_freed++ % 256] = {it->second.bda, it->second.size};
            impl::g_rt.bda_map.erase(it->second.bda);
        }
        impl::g_rt.dev_map.erase(it);
        ml.unlock();
        impl::retire_locked();
        return kSuccess;
    }
    ml.unlock();
    bool host = false;
    {
        impl::OnCard own(impl::host_owner(p));
        std::shared_lock<std::shared_mutex> hl(impl::g_rt.maps_mu);
        host = impl::g_rt.host_map.find(a) != impl::g_rt.host_map.end();
    }
    if (host) return free_host(p);   // cudaFree allows this
    return impl::fail(kErrorInvalidValue);   // interior or foreign pointer: CUDA refuses this too
}

Error host_alloc_raw(void** p, size_t bytes, unsigned flags) {
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    return impl::host_alloc_common(p, bytes, true, flags);
}

Error free_host(void* p) {
    if (!p) return kSuccess;
    impl::OnCard on(impl::host_owner(p));
    if (!impl::g_ready) return impl::fail(kErrorInvalidValue);
    impl::drop_views(p);
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::unique_lock<std::shared_mutex> ml(impl::g_rt.maps_mu);
    auto it = impl::g_rt.host_map.find(a);
    if (it == impl::g_rt.host_map.end()) return impl::fail(kErrorInvalidValue);
    ml.unlock();   // (the node stays: only its owner frees it)
    impl::g_rt.n_syncs.fetch_add(1);
    impl::sync_all();   // the shadow may be bound by in-flight work: quiet the device before letting go
    const bool owned = it->second.owned && !it->second.driver;   // destroy_host_shadow zeroes the record; driver
                                                                   // memory is freed by it, never munmapped
    void* base = it->second.base;
    const size_t sz = static_cast<size_t>(it->second.size);
    impl::destroy_host_shadow(it->second);   // drop the import BEFORE the pages go away
    if (owned) ::munmap(base, sz);
    impl::g_rt.free_gen.fetch_add(1);
    ml.lock();
    impl::g_rt.host_map.erase(it);
    return kSuccess;
}

Error pointer_device(const void* p, int* dev) {
    if (!dev) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    const impl::Runtime* o = impl::dev_owner(p);
    if (o == nullptr) return impl::fail(kErrorInvalidValue);   // host memory, or not this runtime's
    *dev = int(o - impl::g_rts);
    return kSuccess;
}

Error host_device_pointer_raw(void** dev, void* host) {
    if (!dev || !host) return impl::fail(kErrorInvalidValue);
    if (!impl::g_ready) return impl::fail(kErrorUnsupported);
    const impl::HostAlloc* h = impl::find_host(host, nullptr);
    if (h == nullptr || h->no_bind) return impl::fail(kErrorInvalidValue);   // another card's driver memory: no address here
    *dev = host;   // identity: the CPU address and the device address are one (pinned / imported memory)
    return kSuccess;
}

Error host_register(void* p, size_t bytes, unsigned flags) {
    if (!p || !bytes) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    void* io = p;
    const Error e = impl::host_alloc_common(&io, bytes, false, flags);
    return e == kSuccess && io == p ? kSuccess : impl::fail(kErrorInvalidValue);
}

Error host_unregister(void* p) {
    impl::OnCard on(impl::host_owner(p));
    if (!impl::g_ready || !p) return impl::fail(kErrorInvalidValue);
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::unique_lock<std::shared_mutex> ml(impl::g_rt.maps_mu);
    auto it = impl::g_rt.host_map.find(a);
    if (it == impl::g_rt.host_map.end()) return impl::fail(kErrorInvalidValue);
    if (it->second.owned) return impl::fail(kErrorInvalidValue);   // cudaHostAlloc'd: free_host is the way out
    ml.unlock();
    impl::drop_views(p);
    impl::g_rt.n_syncs.fetch_add(1);
    impl::sync_all();
    impl::destroy_host_shadow(it->second);   // the caller's memory itself is left exactly as found
    impl::g_rt.free_gen.fetch_add(1);
    ml.lock();
    impl::g_rt.host_map.erase(it);
    return kSuccess;
}

Error memset_common(void* p, int value, size_t bytes, Stream s, bool block) {
    if (!bytes) return kSuccess;
    impl::OnCard on(s ? s->rt : impl::dev_owner(p));
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    impl::Rec r;
    r.kind = impl::Rec::kFill;
    r.dst = p;
    r.value = static_cast<uint32_t>(value) & 0xFFu;
    r.bytes = bytes;
    const Error e = impl::enqueue(s, r);   // vkCmdFillBuffer is word-granular: a mis-sized fill refuses loudly
    if (e == kSuccess && block) impl::sync_all();
    return e;
}

Error memset_device(void* p, int value, size_t bytes) { return memset_common(p, value, bytes, nullptr, true); }
Error memset_async(void* p, int value, size_t bytes, Stream s) { return memset_common(p, value, bytes, s, false); }

// DeviceArena's Vulkan branch (device.cu) calls this at arena init.  It is deliberately a DISPATCH of the
// poison_fill kernel, not vkCmdFillBuffer: it is the first device work the process ever runs, so the first device check's
// "the queue works" is proven by the same path every later kernel takes.
Error poison_fill(void* device_pointer, size_t bytes, Stream s) {
    impl::OnCard on(s ? s->rt : impl::dev_owner(device_pointer));
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    if (!device_pointer || !bytes) return impl::fail(kErrorInvalidValue);
    const uint32_t words = static_cast<uint32_t>((bytes + 3) / 4);
    struct { uint32_t count, pattern; } pc{words, impl::kPoisonWord};
    impl::Rec r;
    r.kind = impl::Rec::kDispatch;
    r.shader = 0;   // kShaders[0] == poison_fill
    r.pc_bytes = sizeof pc;
    std::memcpy(r.pc, &pc, sizeof pc);
    r.bind[0] = device_pointer;
    r.n_bind = 1;
    r.groups[0] = (words + 255) / 256;
    const Error e = impl::enqueue(s, r);
    if (e == kSuccess) impl::submit_stream(&impl::STR(s));   // queued now; the caller syncs when it reads back
    return e;
}

// ---- copies ------------------------------------------------------------------------------------------------

namespace impl {
// `height` rows of `width` bytes between a card's memory and `host` (pinned, rows packed), or between two buffers of one
// card (`host` null), in one copy command; the stream's card is the current one.
Error copy_rows(Stream s, void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    if (!rt_init()) return fail(kErrorUnsupported);
    StreamImpl* st = &STR(s);
    if (st->capturing) return fail(kErrorUnsupported);
    uint64_t doff = 0, soff = 0;
    const DevAlloc* d = find_dev(dst, &doff, nullptr);
    const DevAlloc* f = find_dev(src, &soff, nullptr);
    const HostAlloc* h = !d ? find_host(dst, &doff) : !f ? find_host(src, &soff) : nullptr;
    if ((!d && !f) || ((!d || !f) && h == nullptr) || (width | dpitch | spitch | doff | soff) % 4) return fail(kErrorInvalidValue);
    std::lock_guard<std::recursive_mutex> lk(st->mu);
    std::vector<VkBufferCopy> regions;
    regions.reserve(height);
    VkBuffer hb = VK_NULL_HANDLE;
    if (h != nullptr) {   // the bounce buffer: driver memory, one buffer
        uint64_t bo = 0, room = 0;
        const uint64_t at = d ? soff : doff, need = (d ? spitch : dpitch) * (height - 1) + width;
        if (!host_direct(*h, at, need) || !host_span(*h, at, &hb, &bo, &room) || room < need) return fail(kErrorUnsupported);
        (d ? soff : doff) = bo;
    }
    for (size_t r = 0; r < height; ++r) regions.push_back(VkBufferCopy{soff + r * spitch, doff + r * dpitch, width});
    vkCmdCopyBuffer(begin_write(st), f ? f->buf : hb, d ? d->buf : hb, uint32_t(regions.size()), regions.data());
    g_rt.n_copies.fetch_add(1);
    return kSuccess;
}

// Rows from one card's memory to another's, after the work queued on `s` (a stream of either card, or null).  There are
// no direct copies between cards here: the bytes go through a pinned buffer of each card, a part at a time, and the
// call returns when they have arrived, so whatever is queued on `s` next comes after them.
Error card_to_card(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, Stream s) {
    constexpr size_t kVia = size_t(32) << 20;
    static std::mutex mu;
    static void* vias[kMaxCards] = {};
    Runtime* const to = dev_owner(dst);
    Runtime* const from = dev_owner(src);
    if (!to || !from || width == 0 || height == 0) return fail(kErrorInvalidValue);
    if (s != nullptr) {
        if (s->capturing) return fail(kErrorUnsupported);
        stream_synchronize(s);
    } else {
        OnCard on(from);
        sync_all();
    }
    std::lock_guard<std::mutex> lk(mu);
    static Stream lane[kMaxCards] = {};
    for (Runtime* r : {from, to}) {
        OnCard on(r);
        if (!rt_init()) return fail(kErrorUnsupported);
        if (Stream& l = lane[r - g_rts]; l == nullptr)
            if (const Error e = stream_create(&l, 0); e != kSuccess) return e;
        if (void*& v = vias[r - g_rts]; v == nullptr)
            if (const Error e = host_alloc_raw(&v, kVia, 0); e != kSuccess) return e;
    }
    void* const out = vias[from - g_rts];
    void* const in = vias[to - g_rts];
    if (width > kVia) {   // a row longer than the buffer: in parts
        for (size_t r = 0; r < height; ++r)
            for (size_t at = 0; at < width; at += kVia) {
                const size_t n = std::min(kVia, width - at);
                const char* sp = static_cast<const char*>(src) + r * spitch + at;
                char* dp = static_cast<char*>(dst) + r * dpitch + at;
                Error e;
                { OnCard on(from); e = copy_rows(lane[from - g_rts], out, n, sp, n, n, 1); }
                if (e == kSuccess) e = stream_synchronize(lane[from - g_rts]);
                if (e == kSuccess) { std::memcpy(in, out, n); OnCard on(to); e = copy_rows(lane[to - g_rts], dp, n, in, n, n, 1); }
                if (e == kSuccess) e = stream_synchronize(lane[to - g_rts]);
                if (e != kSuccess) return e;
            }
        return kSuccess;
    }
    for (size_t r = 0, step = std::min(height, kVia / width); r < height; r += step) {
        const size_t n = std::min(step, height - r);
        Error e;
        { OnCard on(from); e = copy_rows(lane[from - g_rts], out, width, static_cast<const char*>(src) + r * spitch, spitch, width, n); }
        if (e == kSuccess) e = stream_synchronize(lane[from - g_rts]);
        if (e == kSuccess) { std::memcpy(in, out, width * n); OnCard on(to); e = copy_rows(lane[to - g_rts], static_cast<char*>(dst) + r * dpitch, dpitch, in, width, width, n); }
        if (e == kSuccess) e = stream_synchronize(lane[to - g_rts]);
        if (e != kSuccess) return e;
    }
    return kSuccess;
}
}  // namespace impl

Error memcpy_common(void* dst, const void* src, size_t bytes, CopyKind k, Stream s, bool block) {
    if (!bytes) return kSuccess;
    if (!dst || !src) return impl::fail(kErrorInvalidValue);
    impl::Runtime* const dst_rt = impl::dev_owner(dst);
    impl::Runtime* const src_rt = impl::dev_owner(src);
    impl::OnCard on(s ? s->rt : dst_rt ? dst_rt : src_rt);   // no stream: the default stream of the device pointer's card
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    const bool dst_dev = dst_rt != nullptr, src_dev = src_rt != nullptr;
    if (dst_dev && src_dev && dst_rt != src_rt) {   // between two cards: a blocking copy through the host, no peer copies
        if (k != kDeviceToDevice && k != kCopyDefault) return impl::fail(kErrorInvalidValue);
        return impl::card_to_card(dst, bytes, src, bytes, bytes, 1, s);
    }
    impl::Rec r;
    r.dst = dst;
    r.src = src;
    r.bytes = bytes;
    switch (k) {
        case kHostToHost:
            if (dst_dev || src_dev) return impl::fail(kErrorInvalidValue);
            r.kind = impl::Rec::kCopyH2H;
            break;
        case kHostToDevice:
            if (!dst_dev || src_dev) return impl::fail(kErrorInvalidValue);
            r.kind = impl::Rec::kCopyH2D;
            break;
        case kDeviceToHost:
            if (!src_dev || dst_dev) return impl::fail(kErrorInvalidValue);
            r.kind = impl::Rec::kCopyD2H;
            break;
        case kDeviceToDevice:
            if (!dst_dev || !src_dev) return impl::fail(kErrorInvalidValue);
            r.kind = impl::Rec::kCopyD2D;
            break;
        case kCopyDefault:   // direction from the pointers, as cudaMemcpyAsync's Default kind means
            if (dst_dev && src_dev) r.kind = impl::Rec::kCopyD2D;
            else if (dst_dev) r.kind = impl::Rec::kCopyH2D;
            else if (src_dev) r.kind = impl::Rec::kCopyD2H;
            else r.kind = impl::Rec::kCopyH2H;
            break;
        default:
            return impl::fail(kErrorInvalidValue);
    }
    const Error e = impl::enqueue(s, r);
    if (e == kSuccess && block) impl::sync_all();   // the D2H landing memcpy runs at fence retire, before return
    return e;
}

Error memcpy_sync(void* dst, const void* src, size_t bytes, CopyKind k) {
    return memcpy_common(dst, src, bytes, k, nullptr, true);
}
Error memcpy_async(void* dst, const void* src, size_t bytes, CopyKind k, Stream s) {
    return memcpy_common(dst, src, bytes, k, s, false);
}

Error memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, CopyKind k, Stream s) {
    // Between device buffers (a layer split's prompt taps, on one card or from one to another).  Host memory: refused, no
    // path of the engine asks for it.
    if (width == 0 || height == 0) return kSuccess;
    impl::Runtime* const to = dst ? impl::dev_owner(dst) : nullptr;
    impl::Runtime* const from = src ? impl::dev_owner(src) : nullptr;
    if (!to || !from || (k != kDeviceToDevice && k != kCopyDefault)) return impl::fail(kErrorUnsupported);
    if (width > dpitch || width > spitch) return impl::fail(kErrorInvalidValue);
    if (to != from) return impl::card_to_card(dst, dpitch, src, spitch, width, height, s);
    impl::OnCard on(s ? s->rt : to);
    return impl::copy_rows(s, dst, dpitch, src, spitch, width, height);
}

Error memcpy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream s) {
    for (int d : {dst_dev, src_dev})   // the pointers name their cards; a card that is not there is still an error
        if (d < 0 || d >= std::max(1, impl::g_n_cards.load())) return impl::fail(kErrorUnsupported);
    return memcpy_async(dst, src, bytes, kCopyDefault, s);
}

// ---- streams ------------------------------------------------------------------------------------------------

Error stream_create(Stream* s, unsigned flags) {
    (void) flags;   // kStreamNonBlocking is a no-op here: all streams share one ordered queue (see the STREAMS note at the top)
    if (!s) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    *s = new StreamImpl();
    (*s)->rt = impl::t_rt;
    std::lock_guard<std::mutex> lk(impl::g_rt.streams_mu);
    impl::g_rt.streams.push_back(*s);
    return kSuccess;
}

Error stream_destroy(Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (!s) return kSuccess;   // cudaStreamDestroy(NULL) is success on CUDA too
    if (!impl::g_ready) return impl::fail(kErrorUnsupported);
    impl::g_rt.n_syncs.fetch_add(1);
    impl::sync_all();   // queued work must retire before its pools go away
    impl::async_fns_destroy(s);
    {
        std::lock_guard<std::mutex> lk(impl::g_rt.streams_mu);
        auto& v = impl::g_rt.streams;
        v.erase(std::remove(v.begin(), v.end(), s), v.end());
    }
    if (s->pool) vkDestroyCommandPool(impl::g_rt.dev, s->pool, nullptr);
    delete s;
    return kSuccess;
}

Error stream_synchronize(Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (!impl::g_ready) return kSuccess;
    g_last_error = kSuccess;
    impl::g_rt.n_syncs.fetch_add(1);
    impl::submit_stream(&impl::STR(s));
    impl::drain_stream(&impl::STR(s), true);
    impl::async_fns_wait(&impl::STR(s));
    return kSuccess;
}

Error stream_query(Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (!impl::g_ready) return kSuccess;
    StreamImpl& st = impl::STR(s);
    if (st.replaying.load(std::memory_order_acquire) != 0) return kNotReady;   // graph_launch is still recording
    std::unique_lock<std::recursive_mutex> lk(st.mu, std::try_to_lock);
    if (!lk.owns_lock()) return kNotReady;   // another thread is queueing or retiring here: a query never waits
    impl::drain_stream(&st, false);
    if (st.afn && !static_cast<impl::AsyncFns*>(st.afn)->idle()) return kNotReady;
    if (st.outstanding.empty() && !st.cb && st.pend_chunks.empty() && st.pend_d2h.empty() && st.ev_waits.empty() &&
        st.ev_sigs.empty())
        return kSuccess;
    return kNotReady;
}

Error stream_wait_event(Stream s, Event e, unsigned flags) {
    impl::OnCard on(impl::rt_of(s));
    (void) flags;
    if (!e) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    // CUDA's cross-stream capture: a stream that waits on an event recorded in an OPEN capture joins it - what it
    // enqueues from here on is recorded into that capture's graph, not run now.  Until 2026-12-05 the waiting stream
    // ran its work eagerly at capture time and the graph never had it: the verify window's shared expert
    // (STRATA_SH_STREAM, on by default off HIP) ran once during the capture and was missing from every replay, so
    // every decode window read a stale shared-expert output (layer 0's tap 57% off HIP's, garbage tokens).
    // Inside one capture the wait itself records nothing: the replay runs the whole graph in recording order on
    // the single queue, so everything recorded before the event is already ahead of everything after the wait.
    StreamImpl& st = impl::STR(s);
    StreamImpl* owner = e->cap_owner;
    if (owner != nullptr && owner->capturing && owner->cap_gen == e->cap_gen) {
        if (!st.capturing) {
            impl::submit_stream(&st);   // its eager work before the join keeps its place ahead of the graph
            st.capturing = true;
            st.recs = owner->recs;
            st.cap_owner = owner;
            st.cap_gen = owner->cap_gen;
            owner->joined.push_back(&st);
            return kSuccess;
        }
        if (st.cap_owner == owner) return kSuccess;
    }
    impl::Rec r;
    r.kind = impl::Rec::kWaitEvent;
    r.event = e;
    return impl::enqueue(s, r);
}

Error launch_host_func(Stream s, HostFn fn, void* arg) {
    impl::OnCard on(impl::rt_of(s));
    if (!fn) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    impl::Rec r;
    r.kind = impl::Rec::kHostFn;
    r.fn = fn;
    r.fn_arg = arg;
    return impl::enqueue(s, r);
}

// ---- events -------------------------------------------------------------------------------------------------

Error event_create(Event* e, unsigned flags) {
    if (!e) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    auto* ev = new EventImpl();
    ev->timing = (flags & kEventDisableTiming) == 0;
    // STRATA_PREFILL_TIMING=1 recorded each of its marks as an event of its own, and an event record is a queue submit
    // here (60-70 us on an RX 9070 XT whose expert arena is in GTT): ~6,900 of the 8,955 compute submits of a 16K Qwen4
    // prompt were marks, and the expert issuer thread waited behind them for the shared locks (its "host staging" 382 ms
    // with the marks, 12 ms without).  A lazy mark is a timestamp in the open command buffer.  STRATA_VK_LAZY_MARKS=0: as before.
    // Default on RDNA4 (RADV's "GFX12" names) only: on an RX 9070 XT every stage matched the eager marks but that staging
    // and the prompt ran 5213 -> 5418 tok/s with the marks on (16K, 2026-12-22).  An RX 7900 XTX streams no expert here
    // and was not faster (5490 eager, 5442 lazy).  On an RX 6900 XT the lazy GDN split was wrong (conv+gates 503 /
    // recurrence 155 ms against 105 / 559, the sum the same, cause not found).  STRATA_VK_LAZY_MARKS=1 / 0 forces it.
    static const int lazy_env = [] {
        const char* v = std::getenv("STRATA_VK_LAZY_MARKS");
        return v && v[0] != '\0' ? int(v[0] != '0') : -1;
    }();
    const bool lazy_ok = lazy_env >= 0 ? lazy_env == 1 : std::strstr(impl::g_rt.props.deviceName, "GFX12") != nullptr;
    ev->rt = impl::t_rt;
    ev->lazy = lazy_ok && ev->timing && (flags & kEventLazyTiming) != 0;
    *e = ev;
    return kSuccess;
}

Error event_destroy(Event e) {
    impl::OnCard on(impl::rt_of(e));
    if (!e) return kSuccess;
    if (impl::g_ready && e->fence) {
        vkprof_wait(impl::g_rt.dev, 1, &e->fence, VK_TRUE, UINT64_MAX);
        std::lock_guard<std::recursive_mutex> lk(impl::g_rt.scratch_mu);
        if (e->cb) vkFreeCommandBuffers(impl::g_rt.dev, e->cb_pool ? e->cb_pool : impl::g_rt.scratch_pool, 1, &e->cb);
        destroy_fence(impl::g_rt.dev, e->fence, nullptr);
    }
    if (impl::g_ready && e->tsem != VK_NULL_HANDLE) {
        impl::ev_wait_host(e);
        vkDestroySemaphore(impl::g_rt.dev, e->tsem, nullptr);
        for (int k = 0; k < impl::kMaxCards; ++k)
            if (e->peer_sem[k] != VK_NULL_HANDLE) vkDestroySemaphore(impl::g_rts[k].dev, e->peer_sem[k], nullptr);
    }
    if (impl::g_ready && e->qp) impl::give_qpool(e->qp, 1);
    delete e;
    return kSuccess;
}

// CUDA's rule: the event sees everything queued on the stream before the record.  One queue gives it for
// free: flush the stream's open work, then queue this event's own (empty) command buffer behind it.
Error event_record(Event e, Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (!e) return impl::fail(kErrorInvalidValue);
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    if (e->rt != impl::t_rt) {   // an event belongs to a card; one never recorded may still move
        if (e->recorded || e->fence || e->tsem || e->qp) return impl::fail(kErrorInvalidValue);
        e->rt = impl::t_rt;
    }
    StreamImpl& st = impl::STR(s);
    std::lock_guard<std::recursive_mutex> stream_lock(st.mu);
    if (st.capturing) {   // replay order on the single queue preserves it
        e->recorded = true;
        e->cap_owner = st.cap_owner;
        e->cap_gen = st.cap_owner ? st.cap_owner->cap_gen : 0;
        return kSuccess;
    }
    e->cap_owner = nullptr;
    if (e->lazy && e->fence == VK_NULL_HANDLE && e->tsem == VK_NULL_HANDLE) {
        // a timing-only event: the stamp after everything recorded on the stream so far, in the same command buffer
        if (e->qp == VK_NULL_HANDLE) e->qp = impl::take_qpool(1);
        if (e->qp != VK_NULL_HANDLE) {
            VkCommandBuffer cb = impl::cur_cb(&st);
            vkCmdResetQueryPool(cb, e->qp, 0, 1);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                                 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->qp, 0);
            e->stamped = true;
            e->lazy_st = &st;
            e->when = std::chrono::steady_clock::now();
            e->recorded = true;
            return kSuccess;
        }
        e->lazy = false;   // no query pool: an ordinary event from here on
    }
    if (impl::gpu_events() && e->fence == VK_NULL_HANDLE) {
        // GPU-side: the stream's next submit (made now) signals the event's timeline at the next value, after
        // everything recorded on the stream so far
        std::lock_guard<std::recursive_mutex> lk(impl::g_rt.scratch_mu);
        VkQueue q = st.q ? st.q : impl::g_rt.queue;
        bool ok = true;
        if (e->tsem == VK_NULL_HANDLE) {
            VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            ti.initialValue = 0;
            VkExportSemaphoreCreateInfo xi{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
            xi.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
            if (impl::g_rt.share_sem) ti.pNext = &xi;   // several cards: another one's queue may wait for it (peer_semaphore)
            VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            ci.pNext = &ti;
            ok = vkCreateSemaphore(impl::g_rt.dev, &ci, nullptr, &e->tsem) == VK_SUCCESS;
            if (!ok) e->tsem = VK_NULL_HANDLE;
        } else if (e->tq != q && !impl::ev_done(e)) {
            impl::ev_wait_host(e);   // a timeline's values rise in the order they are signalled: across queues, in turn
        }
        if (ok) {
            e->stamped = false;
            if (e->timing) {
                if (e->qp == VK_NULL_HANDLE) e->qp = impl::take_qpool(1);
                if (e->qp != VK_NULL_HANDLE) {
                    VkCommandBuffer cb = impl::cur_cb(&st);
                    vkCmdResetQueryPool(cb, e->qp, 0, 1);
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                         nullptr, 0, nullptr, 0, nullptr);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->qp, 0);
                    e->stamped = true;
                }
            }
            ++e->tval;
            e->tq = q;
            st.ev_sigs.emplace_back(e->tsem, e->tval);
            impl::submit_stream(&st, true);
            e->when = std::chrono::steady_clock::now();
            e->recorded = true;
            e->lands = false;
            if (impl::g_n_cards.load(std::memory_order_relaxed) > 1)
                for (const impl::Submit& sb : st.outstanding) e->lands = e->lands || !sb.d2h.empty();
            return kSuccess;
        }
    }
    impl::submit_stream(&st);
    std::lock_guard<std::recursive_mutex> lk(impl::g_rt.scratch_mu);
    if (e->fence) {   // re-record: the old queue point is done with (CUDA waits before replacing)
        vkprof_wait(impl::g_rt.dev, 1, &e->fence, VK_TRUE, UINT64_MAX);
        if (e->cb) vkFreeCommandBuffers(impl::g_rt.dev, e->cb_pool ? e->cb_pool : impl::g_rt.scratch_pool, 1, &e->cb);
        destroy_fence(impl::g_rt.dev, e->fence, nullptr);
        e->cb = VK_NULL_HANDLE;
        e->fence = VK_NULL_HANDLE;
    }
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = impl::scratch_of(&st);
    e->cb_pool = ai.commandPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(impl::g_rt.dev, &ai, &e->cb) != VK_SUCCESS) return impl::fail(kErrorMemoryAllocation);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(e->cb, &bi);
    e->stamped = false;
    if (e->timing) {
        if (e->qp == VK_NULL_HANDLE) e->qp = impl::take_qpool(1);
        if (e->qp != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(e->cb, e->qp, 0, 1);
            // the barrier's first scope is every command submitted earlier on this queue: the stamp follows them
            vkCmdPipelineBarrier(e->cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                 nullptr, 0, nullptr, 0, nullptr);
            vkCmdWriteTimestamp(e->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->qp, 0);
            e->stamped = true;
        }
    }
    vkEndCommandBuffer(e->cb);
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(impl::g_rt.dev, &fi, nullptr, &e->fence) != VK_SUCCESS) return impl::fail(kErrorMemoryAllocation);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &e->cb;
    impl::vk_log(vkprof_submit(st.q ? st.q : impl::g_rt.queue, 1, &si, e->fence), "vkQueueSubmit(event)");
    e->when = std::chrono::steady_clock::now();
    e->recorded = true;
    return kSuccess;
}

namespace impl {
// a lazy timing event's stamp: its stream's open work submitted now, then that stream's submits retired (wait) or
// polled.  Not the query's availability: the pool still holds the last record's stamp until the reset in the new one runs.
bool lazy_landed(EventImpl* e, bool wait) {
    OnCard on(rt_of(e->lazy_st));
    StreamImpl* st = e->lazy_st;
    submit_stream(st);
    drain_stream(st, wait);
    std::lock_guard<std::recursive_mutex> lk(st->mu);
    return st->outstanding.empty();
}
}  // namespace impl

Error event_query(Event e) {
    impl::OnCard on(impl::rt_of(e));
    if (!e) return impl::fail(kErrorInvalidValue);
    if (e->lazy && e->recorded && e->lazy_st != nullptr) return impl::lazy_landed(e, false) ? kSuccess : kNotReady;
    if (e->recorded && e->tsem != VK_NULL_HANDLE && e->cap_owner == nullptr && e->fence == VK_NULL_HANDLE)
        return impl::ev_done(e) ? kSuccess : kNotReady;
    if (!e->recorded || !e->fence) return kSuccess;   // never recorded (or captured): trivially "complete"
    return vkGetFenceStatus(impl::g_rt.dev, e->fence) == VK_SUCCESS ? kSuccess : kNotReady;
}

Error event_synchronize(Event e) {
    impl::OnCard on(impl::rt_of(e));
    if (!e) return impl::fail(kErrorInvalidValue);
    if (e->lazy && e->recorded && e->lazy_st != nullptr) {
        impl::g_rt.n_syncs.fetch_add(1);
        impl::lazy_landed(e, true);
        return kSuccess;
    }
    if (e->recorded && e->tsem != VK_NULL_HANDLE && e->cap_owner == nullptr && e->fence == VK_NULL_HANDLE) {
        impl::g_rt.n_syncs.fetch_add(1);
        impl::ev_wait_host(e);
        return kSuccess;
    }
    if (!e->recorded || !e->fence) return kSuccess;
    if (!impl::g_ready) return impl::fail(kErrorUnsupported);
    impl::g_rt.n_syncs.fetch_add(1);
    vkprof_wait(impl::g_rt.dev, 1, &e->fence, VK_TRUE, UINT64_MAX);
    return kSuccess;
}

Error event_elapsed_ms(float* ms, Event a, Event b) {
    if (!ms || !a || !b) return impl::fail(kErrorInvalidValue);
    if (!a->recorded || !b->recorded || !a->timing || !b->timing) return impl::fail(kErrorUnsupported);
    impl::OnCard on(impl::rt_of(a));
    if (!impl::g_ready) return impl::fail(kErrorUnsupported);
    if (a->rt != b->rt) return impl::fail(kErrorInvalidValue);   // two cards' clocks
    for (EventImpl* x : {a, b})
        if (x->lazy && x->lazy_st != nullptr) impl::lazy_landed(x, true);
    if (a->fence) vkprof_wait(impl::g_rt.dev, 1, &a->fence, VK_TRUE, UINT64_MAX);
    if (b->fence) vkprof_wait(impl::g_rt.dev, 1, &b->fence, VK_TRUE, UINT64_MAX);
    impl::ev_wait_host(a);
    impl::ev_wait_host(b);
    // GPU timestamps when both events carry one (timing events recorded outside a capture); otherwise host
    // timestamps around the queue points, an approximation of the GPU-side delta.
    if (a->stamped && b->stamped) {
        uint64_t ta = 0, tb = 0;
        if (vkGetQueryPoolResults(impl::g_rt.dev, a->qp, 0, 1, 8, &ta, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            vkGetQueryPoolResults(impl::g_rt.dev, b->qp, 0, 1, 8, &tb, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            *ms = static_cast<float>((double(tb) - double(ta)) * double(impl::g_rt.props.limits.timestampPeriod) / 1e6);
            return kSuccess;
        }
    }
    const auto dt = std::chrono::duration<double, std::milli>(b->when - a->when);
    *ms = static_cast<float>(dt.count());
    return kSuccess;
}

// ---- graphs (the Rec model: capture records, launch re-encodes - the Metal runtime's approach) ---------------

struct GraphImpl { std::vector<impl::Rec> recs; };
struct GraphExecImpl {
    std::vector<impl::Rec> recs;
    // the replay recorded once into a kept command buffer (graph_launch, STRATA_VK_PREREC): a launch is then one
    // vkQueueSubmit, as cudaGraphLaunch is, instead of ~2000 records (5 ms of an idle card a decode window)
    VkCommandBuffer pre_cb = VK_NULL_HANDLE;
    VkCommandPool pre_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> pre_dpools;
    StreamImpl* pre_stream = nullptr;
    impl::Runtime* pre_rt = nullptr;   // pre_stream's card (the stream may be gone by the time this is freed)
    uint64_t pre_gen = 0;
    bool pre_bad = false;   // holds a node a kept recording cannot (a host-side step): replay as before
    ~GraphExecImpl();
};

Error begin_capture(Stream s) {
    if (!impl::rt_init()) return impl::fail(kErrorUnsupported);
    if (!s) return impl::fail(kErrorUnsupported);   // CUDA refuses capture of the legacy default stream
    StreamImpl& st = impl::STR(s);
    if (st.capturing) return impl::fail(kErrorInvalidValue);
    static std::atomic<uint64_t> gen{0};
    st.capturing = true;
    st.recs = new std::vector<impl::Rec>();
    st.cap_owner = &st;
    st.cap_gen = ++gen;
    st.joined.clear();
    return kSuccess;
}

Error end_capture(Stream s, Graph* g) {
    if (!s || !g) return impl::fail(kErrorInvalidValue);
    StreamImpl& st = impl::STR(s);
    if (!st.capturing || !st.recs || st.cap_owner != &st) return impl::fail(kErrorInvalidValue);
    for (StreamImpl* j : st.joined) {   // the joined streams leave with it (CUDA requires them joined back by now)
        j->capturing = false;
        j->recs = nullptr;
        j->cap_owner = nullptr;
    }
    st.joined.clear();
    st.capturing = false;
    st.cap_owner = nullptr;
    auto* graph = new GraphImpl();
    graph->recs.swap(*st.recs);
    delete st.recs;
    st.recs = nullptr;
    *g = graph;
    return kSuccess;
}

Error graph_node_count(Graph g, size_t* n) {
    if (!g || !n) return impl::fail(kErrorInvalidValue);
    *n = g->recs.size();
    return kSuccess;
}

Error graph_instantiate(GraphExec* x, Graph g) {
    if (!x || !g) return impl::fail(kErrorInvalidValue);
    *x = new GraphExecImpl{g->recs};   // the values (push constants, pointers) are baked here, as CUDA bakes them
    if (std::getenv("STRATA_VK_REPLAY_LOG") != nullptr) {   // what each window graph holds
        size_t nd = 0, nc = 0, no = 0;
        for (const impl::Rec& r : g->recs) (r.kind == impl::Rec::kDispatch ? nd : r.kind == impl::Rec::kCopyD2D ? nc : no)++;
        std::fprintf(stderr, "vk graph %p instantiated: %zu nodes (%zu dispatches, %zu D2D copies, %zu other)\n", (void*) *x,
                     g->recs.size(), nd, nc, no);
    }
    return kSuccess;
}

namespace {
// Free a graph's kept recording once nothing in flight uses it (its stream drained: the queue is in order).
void drop_prerec(GraphExecImpl* x) {
    if (x->pre_cb == VK_NULL_HANDLE) return;
    impl::OnCard on(x->pre_rt);
    if (impl::g_ready && x->pre_stream != nullptr) {
        // only a live stream (a destroyed one was synchronized on its way out, and its memory is gone)
        bool live = x->pre_stream == &impl::g_rt.default_stream;
        for (StreamImpl* t : impl::streams_now(false)) live = live || t == x->pre_stream;
        if (live) {
            impl::submit_stream(x->pre_stream);
            impl::drain_stream(x->pre_stream, true);
        } else {
            x->pre_pool = VK_NULL_HANDLE;   // stream_destroy destroyed its pool, and the cb with it
        }
    }
    if (impl::g_ready) {
        if (x->pre_pool != VK_NULL_HANDLE) vkFreeCommandBuffers(impl::g_rt.dev, x->pre_pool, 1, &x->pre_cb);
        for (VkDescriptorPool p : x->pre_dpools) vkResetDescriptorPool(impl::g_rt.dev, p, 0);
        std::lock_guard<std::mutex> lk(impl::g_rt.dpool_mu);
        impl::g_rt.dpool_free.insert(impl::g_rt.dpool_free.end(), x->pre_dpools.begin(), x->pre_dpools.end());
    }
    x->pre_cb = VK_NULL_HANDLE;
    x->pre_pool = VK_NULL_HANDLE;
    x->pre_dpools.clear();
    x->pre_stream = nullptr;
}

// Queue the kept recording after the stream's earlier work, with a fence the stream's sync and query wait on.
Error submit_prerec(GraphExecImpl* x, StreamImpl& st) {
    std::lock_guard<std::recursive_mutex> lk(st.mu);
    impl::submit_stream(&st);   // the work recorded before the launch goes first (its own segment)
    impl::Submit sub;
    sub.keep = true;
    sub.cb = x->pre_cb;
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkCreateFence(impl::g_rt.dev, &fi, nullptr, &sub.fence) != VK_SUCCESS) return impl::fail(kErrorLaunchFailure);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &sub.cb;
    const VkResult qs = vkprof_submit(st.q ? st.q : impl::g_rt.queue, 1, &si, sub.fence);
    if (qs != VK_SUCCESS) {
        if (qs == VK_ERROR_DEVICE_LOST) impl::g_rt.device_lost = true;
        std::fprintf(stderr, "strata vulkan: vkQueueSubmit of a prerecorded graph failed (%d)\n", int(qs));
        destroy_fence(impl::g_rt.dev, sub.fence, nullptr);
        return impl::fail(kErrorLaunchFailure);
    }
    st.outstanding.push_back(std::move(sub));
    st.wrote = true;   // what the stream records next is ordered after the graph by its barrier
    impl::g_rt.n_submits.fetch_add(1);
    impl::g_rt.n_replays.fetch_add(1);
    impl::retire_locked();
    return kSuccess;
}
}  // namespace

GraphExecImpl::~GraphExecImpl() { drop_prerec(this); }

namespace {
// STRATA_VK_PREREC (default on; 0 = re-record every launch), off under every per-node diagnostic
bool prerec_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_VK_PREREC");
        const bool diag = std::getenv("STRATA_VK_STALL") || std::getenv("STRATA_VK_TRACE") || std::getenv("STRATA_VK_AUDIT") ||
                          std::getenv("STRATA_VK_SKIP_FROM") || std::getenv("STRATA_VK_SKIP_FROM2") ||
                          std::getenv("STRATA_VK_NODE_LOG") || std::getenv("STRATA_VK_SPLIT_N") ||
                          std::getenv("STRATA_VK_PROFILE") || std::getenv("STRATA_VK_STAMP");
        return !(e && e[0] == '0') && !diag;
    }();
    return on;
}
}  // namespace

bool graph_launch_queues_only(GraphExec x, Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (x == nullptr || s == nullptr || !impl::g_ready || !prerec_enabled() || x->pre_bad) return false;
    const StreamImpl& st = impl::STR(s);
    if (st.capturing || st.xfer || impl::g_rt.device_lost) return false;
    if (x->pre_cb != VK_NULL_HANDLE) return true;
    for (const impl::Rec& r : x->recs)   // the first launch records it: only GPU nodes may be in it
        if (r.kind != impl::Rec::kDispatch && r.kind != impl::Rec::kCopyD2D) return false;
    return true;
}

Error graph_launch(GraphExec x, Stream s) {
    impl::OnCard on(impl::rt_of(s));
    if (!x) {
        std::fprintf(stderr, "strata vulkan: graph_launch with NO exec (the window was never captured)\n");
        return impl::fail(kErrorInvalidValue);
    }
    if (!impl::g_ready) return impl::fail(kErrorUnsupported);
    // STRATA_VK_STALL=1 also stalls a REPLAY: node by node, queue and wait, so a fault names its node.  The
    // window runs as one captured graph, where "the submit that failed" is the whole window otherwise.
    static const bool stall = std::getenv("STRATA_VK_STALL") != nullptr;
    static const bool trace = std::getenv("STRATA_VK_TRACE") != nullptr;
    // STRATA_VK_SPLIT_N=K: submit and wait at every K-th node only.  Bisects "one submit per command works, one
    // submit for the segment does not" without slowing the whole replay down.
    static const long split_n = [] { const char* e = std::getenv("STRATA_VK_SPLIT_N"); return e ? std::atol(e) : 0L; }();
    // The replay records on the launching thread (the engine's helper) while the engine polls the stream from its
    // own: stream_query reports kNotReady until it returns, and stays off the stream's state meanwhile.
    struct Replaying {
        std::atomic<int>& n;
        explicit Replaying(std::atomic<int>& c) : n(c) { n.fetch_add(1, std::memory_order_acq_rel); }
        ~Replaying() { n.fetch_sub(1, std::memory_order_acq_rel); }
    } replaying(impl::STR(s).replaying);
    std::lock_guard<std::recursive_mutex> launch_lock(impl::STR(s).mu);   // a drain elsewhere waits for the whole launch
    const auto replay_t0 = std::chrono::steady_clock::now();
    // STRATA_VK_PREREC (default on; 0 = re-record every launch): record the graph once into a kept command buffer
    // and submit that.  Off under every per-node diagnostic above and below, and for a graph with a node that
    // needs the host mid-replay (a host function, an event wait, a host copy, staging).
    {
        const bool prerec_on = prerec_enabled();
        StreamImpl& st = impl::STR(s);
        if (prerec_on && !x->pre_bad && !st.capturing && !st.xfer && !impl::g_rt.device_lost) {
            if (x->pre_cb != VK_NULL_HANDLE && (x->pre_stream != &st || x->pre_gen != impl::g_rt.free_gen.load()))
                drop_prerec(x);
            if (x->pre_cb == VK_NULL_HANDLE) {
                bool plain = true;
                for (const impl::Rec& r : x->recs)
                    if (r.kind != impl::Rec::kDispatch && r.kind != impl::Rec::kCopyD2D) plain = false;
                if (!plain) {
                    x->pre_bad = true;
                } else {
                    impl::submit_stream(&st);   // the kept cb holds the graph and nothing else
                    const uint64_t gen = impl::g_rt.free_gen.load();
                    const size_t out0 = st.outstanding.size();
                    st.persist = true;
                    st.wrote = true;   // the first node gets the full barrier (host writes, earlier submits)
                    Error e = kSuccess;
                    for (const impl::Rec& r : x->recs) {
                        e = impl::enqueue(s, r);
                        if (e != kSuccess) break;
                    }
                    st.persist = false;
                    const bool clean = e == kSuccess && st.cb != VK_NULL_HANDLE && st.outstanding.size() == out0 &&
                                       st.pend_chunks.empty() && st.pend_d2h.empty() && st.ts_slot < 0 &&
                                       st.cmd_pool == VK_NULL_HANDLE && st.sig_sem == VK_NULL_HANDLE;
                    if (std::getenv("STRATA_VK_REPLAY_LOG") != nullptr)   // how the kept recording ended
                        std::fprintf(stderr, "vk prerec %p: e=%d cb=%d outstanding %zu (was %zu) chunks %zu d2h %zu ts %d cmdpool %d sig %d\n",
                                     (void*) x, int(e), int(st.cb != VK_NULL_HANDLE), st.outstanding.size(), out0, st.pend_chunks.size(),
                                     st.pend_d2h.size(), st.ts_slot, int(st.cmd_pool != VK_NULL_HANDLE), int(st.sig_sem != VK_NULL_HANDLE));
                    if (!clean || vkEndCommandBuffer(st.cb) != VK_SUCCESS) {
                        // not keepable after all: what was recorded runs once as an ordinary segment
                        x->pre_bad = true;
                        if (e != kSuccess) return e;
                        if (clean) {   // ended but failed to end cleanly: drop it rather than submit it
                            vkFreeCommandBuffers(impl::g_rt.dev, st.pool, 1, &st.cb);
                            st.cb = VK_NULL_HANDLE;
                            std::fprintf(stderr, "strata vulkan: a graph's recording could not be closed\n");
                            return impl::fail(kErrorLaunchFailure);
                        }
                        impl::g_rt.n_replays.fetch_add(1);
                        impl::submit_stream(&st);
                        return kSuccess;
                    }
                    x->pre_cb = st.cb;
                    x->pre_pool = st.pool;
                    x->pre_dpools.swap(st.dpools);
                    x->pre_stream = &st;
                    x->pre_rt = impl::t_rt;
                    x->pre_gen = gen;
                    st.cb = VK_NULL_HANDLE;
                    impl::g_rt.n_prerec.fetch_add(1);
                    static const bool say = std::getenv("STRATA_VK_REPLAY_LOG") != nullptr;
                    if (say)
                        std::fprintf(stderr, "vk prerec: %zu nodes recorded in %.3f ms (recording %llu)\n", x->recs.size(),
                                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - replay_t0).count(),
                                     (unsigned long long) impl::g_rt.n_prerec.load());
                }
            }
            if (x->pre_cb != VK_NULL_HANDLE) return submit_prerec(x, st);
        }
    }
    size_t node = 0;
    for (const impl::Rec& r : x->recs) {
        if (trace) {
            if (r.kind == impl::Rec::kDispatch)
                std::fprintf(stderr, "vk trace: replay node %zu %s grid %ux%ux%u\n", node,
                             impl::kShaders[r.shader].name, r.groups[0], r.groups[1], r.groups[2]);
            else
                std::fprintf(stderr, "vk trace: replay node %zu kind %d bytes %llu\n", node, int(r.kind),
                             (unsigned long long) r.bytes);
        }
        // The node's own name BEFORE it runs: the fault aborts inside the driver, so the last "RUNNING" line is
        // the culprit (the plain trace names a node only after it returned).
        if (trace && stall && r.kind == impl::Rec::kDispatch)
            std::fprintf(stderr, "vk trace: RUNNING node %zu %s\n", node, impl::kShaders[r.shader].name);
        // STRATA_VK_AUDIT=1: before each replayed node, check every 8-byte value in its push block that looks
        // like a VkDeviceAddress against the live allocations.  A captured graph bakes pointers; one that was
        // live at capture and freed before the replay is a stale address the card would fault on silently.
        static const bool audit = std::getenv("STRATA_VK_AUDIT") != nullptr;
        if (audit && r.kind == impl::Rec::kDispatch && r.pc_bytes >= 8) {
            for (uint32_t off = 0; off + 8 <= r.pc_bytes; off += 8) {
                uint64_t v = 0;
                std::memcpy(&v, r.pc + off, 8);
                // A BDA address is 0xffff....; a value in the low range that a push block holds as a pointer
                // is the real fault (a null or truncated base).  Report both kinds.
                if (v == 0) continue;
                if (v < 0x100000ull) {
                    std::fprintf(stderr, "vk audit: node %zu %s push+%u = 0x%llx looks like a LOW/truncated "
                                         "device address\n", node, impl::kShaders[r.shader].name, off,
                                 (unsigned long long) v);
                    continue;
                }
                if (v < 0xFFFF000000000000ull) continue;   // not a BDA-space address (they start 0xffff...)
                if (impl::address_is_dead(v))
                    std::fprintf(stderr,
                                 "vk audit: node %zu %s push+%u = 0x%llx is NOT in any live allocation (stale)\n",
                                 node, impl::kShaders[r.shader].name, off, (unsigned long long) v);
            }
        }
        // STRATA_VK_SKIP_FROM=<n>: stop the replay before node n.  With a hang, "does the window still hang with
        // everything past n gone" bisects the culprit in O(log nodes) with no privileges; the same hook doubles
        // as a check that the first n nodes alone are sound.
        static const long skip_from = [] { const char* e = std::getenv("STRATA_VK_SKIP_FROM"); return e ? std::atol(e) : -1L; }();
        // STRATA_VK_SKIP_FROM2: same, but only on the SECOND and later replays - the first window runs complete so
        // the cross-window state is real, and only the window under test is truncated.  Without this the hook cut
        // the first window too, which changes the state the second window sees and confounds the bisect.
        static const bool skip2_only = std::getenv("STRATA_VK_SKIP_FROM2") != nullptr;
        const long skip_limit = skip2_only ? std::atol(std::getenv("STRATA_VK_SKIP_FROM2")) : skip_from;
        const bool skip_active = (skip_from >= 0 && !skip2_only) || (skip2_only && impl::g_rt.n_replays.load() >= 1);
        if (skip_limit >= 0 && skip_active && node >= size_t(skip_limit)) {
            std::fprintf(stderr, "vk replay: stopped before node %zu (skip %ld) of %zu\n", node,
                         skip_limit, x->recs.size());
            impl::submit_stream(&impl::STR(s));
            impl::drain_stream(&impl::STR(s), true);
            return kSuccess;
        }
        // STRATA_VK_NODE_LOG: name node and device state as the replay advances, so the FIRST window that dies
        // says which node it died on rather than only that some window did.
        static const bool node_log = std::getenv("STRATA_VK_NODE_LOG") != nullptr;
        if (node_log)
            std::fprintf(stderr, "vk node %zu/%zu %s\n", node, x->recs.size(),
                         r.kind == impl::Rec::kDispatch ? impl::kShaders[r.shader].name : "non-dispatch");
        if (impl::g_rt.device_lost) {
            std::fprintf(stderr, "strata vulkan: replay stopped before node %zu (%s): the device was lost\n", node,
                         r.kind == impl::Rec::kDispatch ? impl::kShaders[r.shader].name : "non-dispatch");
            return impl::fail(kErrorLaunchFailure);
        }
        const Error e = impl::enqueue(s, r);   // capture-safe: launching into a capturing stream re-records
        if (e != kSuccess) {
            // A failed node SILENTLY TRUNCATES the replay: the engine still waits for the whole window, sees
            // nothing more ring, and reports #267 "timed out" with every flag raised - which is exactly what the
            // trace showed (no GPU breadcrumb, RELEASE-DRAINED in 0.0 ms).  Name the node and the reason.
            std::fprintf(stderr, "strata vulkan: graph replay stopped at node %zu (%s) with error %d\n", node,
                         r.kind == impl::Rec::kDispatch ? impl::kShaders[r.shader].name : "non-dispatch", int(e));
            return e;
        }
        if (stall || (split_n > 0 && (node % size_t(split_n)) == 0)) {
            impl::submit_stream(&impl::STR(s));
            impl::drain_stream(&impl::STR(s), true);
            // The fence has completed, so the device has run MY command; if it faulted, the driver resets the
            // context, and the NEXT submit fails.  A device-lost query here attributes the fault to this node.
            if (impl::g_rt.dev) {
                const VkResult dc = vkDeviceWaitIdle(impl::g_rt.dev);
                if (dc != VK_SUCCESS)
                    std::fprintf(stderr, "vk trace: NODE %zu FAULTED (%s)\n", node,
                                 r.kind == impl::Rec::kDispatch ? impl::kShaders[r.shader].name : "non-dispatch");
            }
        }
        ++node;
    }
    impl::g_rt.n_replays.fetch_add(1);
    impl::submit_stream(&impl::STR(s));   // the whole graph is one submit segment
    {
        static const bool rt = std::getenv("STRATA_VK_REPLAY_LOG") != nullptr;
        if (rt) {
            size_t bufs = 0;
            for (const auto& kv : impl::g_rt.dev_map) { (void) kv; ++bufs; }
            std::fprintf(stderr, "vk replay done: %zu nodes in %.3f ms, live buffers %zu, retired %zu, submits %llu\n", node,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - replay_t0).count(),
                         bufs, impl::g_rt.retire.size(), (unsigned long long) impl::g_rt.n_submits.load());
        }
    }
    {
        static const bool rt = std::getenv("STRATA_VK_REPLAY_LOG") != nullptr;
        if (rt)
            std::fprintf(stderr, "vk replay: %zu nodes, submits so far %llu, dispatches %llu\n", node,
                         (unsigned long long) impl::g_rt.n_submits.load(),
                         (unsigned long long) impl::g_rt.n_dispatches.load());
    }
    return kSuccess;
}

Error graph_upload(GraphExec, Stream) { return kSuccess; }   // the prerecording happens at the first launch
Error graph_destroy(Graph g) { delete g; return kSuccess; }
Error graph_exec_destroy(GraphExec x) { delete x; return kSuccess; }

}  // namespace strata::gpu

