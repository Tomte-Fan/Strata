// tools/vision/own/vit_vulkan.cpp - the VitGpu class (vit_gpu.h) on an AMD Radeon through Vulkan (Mesa RADV): the picture reader beside the AMD Vulkan
// engine (engine/vulkan), with no ROCm.  The program is strata-vision-vulkan (tools/vision/CMakeLists.txt, STRATA_VISION_VULKAN).
//
// The same host flow as vit_gpu.cu (CUDA / HIP) and vit_sycl.cpp, and the numbers of vit_gpu.cu's default kind (K_HF): every 16-bit matrix is held as
// float16 (a BF16 matrix becomes F16 unless a weight lies beyond F16's range, vit_f16.h; that matrix and every float32 one stay float32), the activations
// are float32, a product's input is written as float16 clamped to +-65,504, the products accumulate in float32.  The patch embedding is float32 throughout.
// The attention is vit_gpu.cu's unfused path: per chunk of queries S = Q K^T as float16 (q already times 1/sqrt(head size)), a float32 softmax into
// float16 probabilities, O = P V; v is written transposed per head (vt[h * hd + j][token]) so P V has the shape of every other product here
// (Y = X W^T, W row-major).
//
// The products run on the matrix cores (VK_KHR_cooperative_matrix, float16 x float16 -> float32; vk/gemm_cm.comp) where the card has them (RX 7000 / 9000),
// else on the plain kernel (vk/gemm.comp; the RX 6000).  STRATA_VIT_VK_COOPMAT=0 takes the plain kernel everywhere (a diagnostic).
//
// The card is the engine's (engine/vulkan/src/gpu/runtime.cpp select_physical): STRATA_VULKAN_RENDER_NODE (renderD128 or 128) or STRATA_VULKAN_DEVICE (a
// name), else the first card HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES leave visible in HIP's numbering (the KFD topology), else HIP's card 0; only AMD
// cards on RADV with a render node count.  Buffers are addressed by their device address (no descriptor sets); each shader takes its buffers in its push
// constants.  An encode is recorded as one command buffer per layer (a submit never runs long enough to meet the kernel's GPU timeout), waited for once.
#include "vit_gpu.h"
#include "vit_f16.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "vk_gemm_spv.h"
#include "vk_gemm_cm_spv.h"
#include "vk_gemm_cm64_spv.h"
#include "vk_layernorm_spv.h"
#include "vk_patch_post_spv.h"
#include "vk_qkv_rope_spv.h"
#include "vk_rowops_spv.h"
#include "vk_softmax_spv.h"

namespace strata_vit {

namespace {

enum Kind { K_F32 = 0, K_F16 = 1 };

struct Buf {
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    VkDeviceAddress a = 0;
    size_t bytes = 0;
    void* map = nullptr;
};

struct DevW {            // a weight matrix [rows = out][cols = in] on the device
    uint64_t a = 0;
    Kind kind = K_F16;
    int rows = 0, cols = 0;
};

struct DevLayer {
    uint64_t ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0, qkv_b = 0, o_b = 0, up_b = 0, down_b = 0;
    DevW qkv, o, up, down;
};

// push blocks (std430 push constants: 8-byte addresses first, then 4-byte values)
struct PcGemm { uint64_t x, w, y; int32_t M, N, K, ldx, ldw, ldy, bsx, bsw, bsy, flags; };
struct PcLn { uint64_t x, w, b, out; float eps; int32_t D, kind; };
struct PcPatch { uint64_t x, bias, pos; int32_t G, pw, ph, nbx, D; };
struct PcQkv { uint64_t y, bias, q, k, vt; int32_t row0, nbx, heads, hd, ldv; float theta_scale, qscale; };
struct PcSoft { uint64_t s; int32_t n, ld; };
struct PcRow { uint64_t x, y, bias, out; int32_t n, op, kind; };

std::string upper(std::string s) {
    for (char& c : s) c = (char) std::toupper((unsigned char) c);
    return s;
}

// HIP's card numbering: the KFD topology's GPU nodes in order, each naming its render node (engine/vulkan runtime.cpp hip_render_minors)
std::vector<int> hip_render_minors() {
    std::vector<int> out;
    for (int i = 0; i < 256; ++i) {
        char path[128];
        std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%d/properties", i);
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

// the first card ROCR_VISIBLE_DEVICES and then HIP_VISIBLE_DEVICES leave visible: an index into hip_render_minors(), -1 when neither is set, -2 when a
// list names no card (engine/vulkan runtime.cpp hip_visible_first).  "-1" (what the reader's CPU mode sets) names none.
int hip_visible_first(size_t n_cards) {
    std::vector<int> order;
    for (size_t i = 0; i < n_cards; ++i) order.push_back((int) i);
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
            if (end == p) return -2;
            if (v >= 0 && v < (long) order.size()) next.push_back(order[(size_t) v]);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
        order = next;
    }
    if (!any) return -1;
    return order.empty() ? -2 : order.front();
}

struct Pipe {
    VkPipeline p = VK_NULL_HANDLE;
    uint32_t pc_bytes = 0;
};

}  // namespace

struct VitGpuImpl {
    VitGeometry g;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    float ts_period = 1.0f;
    std::vector<VkCommandBuffer> cmds;
    uint32_t mem_dev = UINT32_MAX, mem_host = UINT32_MAX;
    bool coopmat = false;
    std::string card;
    Pipe p_gemm, p_gemm_cm, p_gemm_cm64, p_ln, p_patch, p_qkv, p_soft, p_row;

    std::vector<Buf> weights;
    Buf staging;                          // host-visible: uploads and the read-back
    size_t bytes = 0, work_bytes = 0;

    uint64_t patch_w = 0, patch_b = 0, pos = 0, post_w = 0, post_b = 0, mm0_b = 0, mm2_b = 0;
    DevW mm0, mm2;
    std::vector<DevLayer> layers;

    int cap_patches = 0;
    Buf b_x, b_pm, b_y, b_a, b_f, b_q, b_k, b_vt, b_ctx, b_s, b_out;
    size_t s_elems = 0;
    int kRows = 4096;
    size_t kScoreElems = (size_t) 32 << 20;   // float16 scores of one attention chunk: 64 MB (STRATA_VIT_SCORES, M elements, overrides)

    VkCommandBuffer cur = VK_NULL_HANDLE;
    size_t n_cmd = 0;
    // STRATA_VIT_PROF: a timestamp after each stage, summed per stage name
    bool prof = false;
    uint32_t n_ts = 0;
    std::vector<int> ts_stage;

    ~VitGpuImpl() {
        if (dev) {
            vkDeviceWaitIdle(dev);
            free_work();
            for (Buf& b : weights) free_buf(b);
            free_buf(staging);
            for (Pipe* p : {&p_gemm, &p_gemm_cm, &p_gemm_cm64, &p_ln, &p_patch, &p_qkv, &p_soft, &p_row})
                if (p->p) vkDestroyPipeline(dev, p->p, nullptr);
            if (layout) vkDestroyPipelineLayout(dev, layout, nullptr);
            if (qpool) vkDestroyQueryPool(dev, qpool, nullptr);
            if (fence) vkDestroyFence(dev, fence, nullptr);
            if (pool) vkDestroyCommandPool(dev, pool, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst) vkDestroyInstance(inst, nullptr);
    }

    void free_buf(Buf& b) {
        if (b.map) vkUnmapMemory(dev, b.m);
        if (b.b) vkDestroyBuffer(dev, b.b, nullptr);
        if (b.m) vkFreeMemory(dev, b.m, nullptr);
        b = Buf{};
    }
    void free_work() {
        for (Buf* b : {&b_x, &b_pm, &b_y, &b_a, &b_f, &b_q, &b_k, &b_vt, &b_ctx, &b_s, &b_out}) free_buf(*b);
        bytes -= work_bytes;
        work_bytes = 0;
    }

    bool make_buf(Buf& out, size_t n, bool host, std::string& err) {
        n = std::max<size_t>(n, 256);
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = n;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bi, nullptr, &out.b) != VK_SUCCESS) { err = "GPU memory: cannot create a buffer"; return false; }
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, out.b, &req);
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = &fi;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = host ? mem_host : mem_dev;
        if (!(req.memoryTypeBits & (1u << ai.memoryTypeIndex)) || vkAllocateMemory(dev, &ai, nullptr, &out.m) != VK_SUCCESS) {
            vkDestroyBuffer(dev, out.b, nullptr);
            out = Buf{};
            err = "GPU memory: out of device memory";
            return false;
        }
        vkBindBufferMemory(dev, out.b, out.m, 0);
        VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        da.buffer = out.b;
        out.a = vkGetBufferDeviceAddress(dev, &da);
        out.bytes = n;
        if (host && vkMapMemory(dev, out.m, 0, VK_WHOLE_SIZE, 0, &out.map) != VK_SUCCESS) { err = "cannot map host memory"; free_buf(out); return false; }
        return true;
    }

    bool ensure_staging(size_t n, std::string& err) {
        if (staging.bytes >= n) return true;
        free_buf(staging);
        return make_buf(staging, std::max<size_t>(n, (size_t) 64 << 20), true, err);
    }

    // one-off commands (uploads during the load): record, submit, wait
    VkCommandBuffer begin_once() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer c = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(dev, &ai, &c);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(c, &bi);
        return c;
    }
    bool end_once(VkCommandBuffer c, std::string& err) {
        vkEndCommandBuffer(c);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        vkResetFences(dev, 1, &fence);
        VkResult r = vkQueueSubmit(queue, 1, &si, fence);
        if (r == VK_SUCCESS) r = vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkFreeCommandBuffers(dev, pool, 1, &c);
        if (r != VK_SUCCESS) { err = "the GPU failed (VkResult " + std::to_string((int) r) + ")"; return false; }
        return true;
    }
    bool upload(const Buf& dst, const void* src, size_t n, std::string& err) {
        const size_t chunk = (size_t) 64 << 20;
        if (!ensure_staging(std::min(n, chunk), err)) return false;
        for (size_t off = 0; off < n; off += chunk) {
            const size_t len = std::min(chunk, n - off);
            std::memcpy(staging.map, (const char*) src + off, len);
            VkCommandBuffer c = begin_once();
            VkBufferCopy cp{0, off, len};
            vkCmdCopyBuffer(c, staging.b, dst.b, 1, &cp);
            if (!end_once(c, err)) return false;
        }
        return true;
    }
    bool weight(uint64_t& addr, const void* src, size_t n, std::string& err) {
        Buf b;
        if (!make_buf(b, n, false, err)) return false;
        weights.push_back(b);
        bytes += b.bytes;
        addr = b.a;
        return upload(b, src, n, err);
    }
    bool upload_f32(uint64_t& dst, const Gguf& gg, const std::string& name, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t) { err = "the mmproj file lacks the tensor " + name; return false; }
        std::vector<float> h((size_t) t->nelem());
        if (!gg.read_f32(*t, h.data(), err)) return false;
        return weight(dst, h.data(), h.size() * 4, err);
    }
    // F16 as stored; BF16 as F16 unless a weight lies beyond F16's range (then float32, as every F32 matrix); Q8_0 as F16 (vit_gpu.cu)
    bool upload_matrix(DevW& w, const Gguf& gg, const std::string& name, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + name; return false; }
        w.cols = (int) t->ne[0];
        w.rows = (int) t->ne[1];
        const size_t n = (size_t) t->nelem();
        if (t->type == GT_F16) {
            std::vector<uint16_t> raw(n);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            w.kind = K_F16;
            return weight(w.a, raw.data(), n * 2, err);
        }
        bool as16 = t->type != GT_F32;
        if (t->type == GT_BF16) {
            std::vector<uint16_t> raw(n);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            as16 = bf16_matrix_fits_f16(bf16_count_beyond_f16(raw.data(), (long long) n));
        }
        std::vector<float> f(n);
        if (!gg.read_f32(*t, f.data(), err)) return false;
        if (!as16) {
            w.kind = K_F32;
            return weight(w.a, f.data(), n * 4, err);
        }
        std::vector<uint16_t> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = f32_to_f16(f[i]);
        w.kind = K_F16;
        return weight(w.a, h.data(), n * 2, err);
    }
    static uint16_t f32_to_f16(float f) {   // round to nearest even, as the GPU's conversion
        uint32_t x;
        std::memcpy(&x, &f, 4);
        const uint32_t sign = (x >> 16) & 0x8000u;
        x &= 0x7fffffffu;
        if (x > 0x7f800000u) return (uint16_t) (sign | 0x7e00u);
        if (x >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);            // rounds to infinity
        if (x < 0x38800000u) {                                                // a subnormal or zero
            if (x < 0x33000000u) return (uint16_t) sign;
            const uint32_t e = x >> 23, m = (x & 0x7fffffu) | 0x800000u;
            const uint32_t shift = 126u - e;                                  // 14 .. 24
            uint32_t r = m >> shift;
            const uint32_t rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1u);
            if (rem > halfway || (rem == halfway && (r & 1u))) ++r;
            return (uint16_t) (sign | r);
        }
        uint32_t r = ((x - 0x38000000u) >> 13);
        const uint32_t rem = x & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }

    bool make_pipe(Pipe& p, const unsigned char* spv, size_t len, uint32_t pc_bytes, bool pin32, std::string& err) {
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize = len;
        si.pCode = (const uint32_t*) spv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &si, nullptr, &mod) != VK_SUCCESS) { err = "cannot create a shader module"; return false; }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        rs.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.pNext = pin32 ? &rs : nullptr;
        ci.stage.flags = pin32 ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = layout;
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.p);
        vkDestroyShaderModule(dev, mod, nullptr);
        if (r != VK_SUCCESS) { err = "cannot create a compute pipeline (VkResult " + std::to_string((int) r) + ")"; return false; }
        p.pc_bytes = pc_bytes;
        return true;
    }

    // ---- the device ----
    static bool pick(VkInstance inst, VkPhysicalDevice& out, std::string& card, std::string& why) {
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        if (n == 0) { why = "no Vulkan device"; return false; }
        std::vector<VkPhysicalDevice> all(n);
        vkEnumeratePhysicalDevices(inst, &n, all.data());
        int want_node = -1;
        bool by_node = false;
        if (const char* e = std::getenv("STRATA_VULKAN_RENDER_NODE"); e && *e) {
            const char* d = e;
            while (*d && !std::isdigit((unsigned char) *d)) ++d;
            if (*d) { want_node = std::atoi(d); by_node = true; }
        }
        std::string want_name;
        if (const char* e = std::getenv("STRATA_VULKAN_DEVICE"); e && *e) want_name = upper(e);
        if (!by_node && want_name.empty()) {
            const std::vector<int> minors = hip_render_minors();
            const int first = hip_visible_first(minors.size());
            if (first == -2) { why = "HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES name no card"; return false; }
            const int idx = first < 0 ? 0 : first;
            if (idx < (int) minors.size() && minors[(size_t) idx] >= 0) { want_node = minors[(size_t) idx]; by_node = true; }
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (VkPhysicalDevice pd : all) {
                VkPhysicalDeviceDrmPropertiesEXT drm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
                VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
                drm.pNext = &drv;
                VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                p2.pNext = &drm;
                vkGetPhysicalDeviceProperties2(pd, &p2);
                if (!drm.hasRender || p2.properties.vendorID != 0x1002 || upper(drv.driverName).find("RADV") == std::string::npos) continue;
                if (pass == 0 && by_node && (int) drm.renderMinor != want_node) continue;
                if (pass == 0 && !want_name.empty() && upper(p2.properties.deviceName).find(want_name) == std::string::npos) continue;
                if (p2.properties.apiVersion < VK_API_VERSION_1_3) continue;
                out = pd;
                card = std::string(p2.properties.deviceName) + " (renderD" + std::to_string(drm.renderMinor) + ")";
                return true;
            }
            if (!by_node && want_name.empty()) break;      // nothing chosen: no second pass
        }
        why = "no AMD card on the Mesa RADV Vulkan driver (Vulkan 1.3) with a readable /dev/dri/renderD node";
        return false;
    }

    static bool make_instance(VkInstance& inst, std::string& why) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "strata-vision-vulkan";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        const VkResult r = vkCreateInstance(&ci, nullptr, &inst);
        if (r != VK_SUCCESS) { why = "no Vulkan driver (vkCreateInstance: " + std::to_string((int) r) + ")"; inst = VK_NULL_HANDLE; return false; }
        return true;
    }

    bool init(std::string& err) {
        if (!make_instance(inst, err)) return false;
        if (!pick(inst, phys, card, err)) return false;
        // features: 16-bit storage and arithmetic, 64-bit integers, buffer device addresses; for the matrix cores also the memory model, subgroup size
        // control (the product kernels pin 32) and float16 cooperative matrices of 16 x 16 x 16
        VkPhysicalDeviceVulkan11Features q11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features q12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features q13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        q11.pNext = &q12;
        q12.pNext = &q13;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &q11;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        if (!q11.storageBuffer16BitAccess || !q12.shaderFloat16 || !q12.bufferDeviceAddress || !f2.features.shaderInt64) {
            err = "the card's Vulkan driver lacks 16-bit storage, float16, 64-bit integers or buffer device addresses";
            return false;
        }
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
        auto has = [&](const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        {
            const char* e = std::getenv("STRATA_VIT_VK_COOPMAT");
            VkPhysicalDeviceSubgroupSizeControlProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            p2.pNext = &sgp;
            vkGetPhysicalDeviceProperties2(phys, &p2);
            const bool pin_ok = q13.subgroupSizeControl && q13.computeFullSubgroups && sgp.minSubgroupSize <= 32 && sgp.maxSubgroupSize >= 32 &&
                                (sgp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
            if (!(e && e[0] == '0') && pin_ok && q12.vulkanMemoryModel && has(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
                VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
                VkPhysicalDeviceFeatures2 g2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                g2.pNext = &cmq;
                vkGetPhysicalDeviceFeatures2(phys, &g2);
                auto get = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
                uint32_t n = 0;
                if (cmq.cooperativeMatrix && get && get(phys, &n, nullptr) == VK_SUCCESS && n > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> rows(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                    if (get(phys, &n, rows.data()) == VK_SUCCESS)
                        for (const auto& r : rows)
                            if (r.MSize == 16 && r.NSize == 16 && r.KSize == 16 && r.scope == VK_SCOPE_SUBGROUP_KHR && !r.saturatingAccumulation &&
                                r.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && r.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                r.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && r.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                coopmat = true;
                }
            }
        }
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
        qfam = UINT32_MAX;
        for (uint32_t i = 0; i < nq; ++i)
            if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].timestampValidBits > 0 && (qfam == UINT32_MAX || !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)))
                qfam = i;
        if (qfam == UINT32_MAX) { err = "the card has no compute queue"; return false; }
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 ef{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        ef.features.shaderInt64 = VK_TRUE;
        ef.pNext = &e11;
        e11.pNext = &e12;
        e12.pNext = &e13;
        e11.storageBuffer16BitAccess = VK_TRUE;
        e12.shaderFloat16 = VK_TRUE;
        e12.bufferDeviceAddress = VK_TRUE;
        std::vector<const char*> dext;
        if (coopmat) {
            e12.vulkanMemoryModel = VK_TRUE;
            e12.vulkanMemoryModelDeviceScope = q12.vulkanMemoryModelDeviceScope;
            e13.subgroupSizeControl = VK_TRUE;
            e13.computeFullSubgroups = VK_TRUE;
            ecm.cooperativeMatrix = VK_TRUE;
            e13.pNext = &ecm;
            dext.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &ef;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = (uint32_t) dext.size();
        dci.ppEnabledExtensionNames = dext.data();
        const VkResult r = vkCreateDevice(phys, &dci, nullptr, &dev);
        if (r != VK_SUCCESS) { dev = VK_NULL_HANDLE; err = "cannot open the card (vkCreateDevice: " + std::to_string((int) r) + ")"; return false; }
        vkGetDeviceQueue(dev, qfam, 0, &queue);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if (mem_dev == UINT32_MAX && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) mem_dev = i;
        }
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {     // host memory the CPU reads fast (cached), else any host-coherent type
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            if ((f & want) == want && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { mem_host = i; break; }
        }
        for (uint32_t i = 0; i < mp.memoryTypeCount && mem_host == UINT32_MAX; ++i) {
            const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) mem_host = i;
        }
        if (mem_dev == UINT32_MAX || mem_host == UINT32_MAX) { err = "the card has no device-local or host-visible memory type"; return false; }
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = qfam;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(dev, &pci, nullptr, &pool) != VK_SUCCESS) { err = "cannot create a command pool"; return false; }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vkCreateFence(dev, &fci, nullptr, &fence) != VK_SUCCESS) { err = "cannot create a fence"; return false; }
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lci.pushConstantRangeCount = 1;
        lci.pPushConstantRanges = &pr;
        if (vkCreatePipelineLayout(dev, &lci, nullptr, &layout) != VK_SUCCESS) { err = "cannot create a pipeline layout"; return false; }
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys, &props);
        ts_period = props.limits.timestampPeriod;
        if (!make_pipe(p_gemm, vk_gemm_spv, vk_gemm_spv_len, sizeof(PcGemm), false, err) ||
            !make_pipe(p_ln, vk_layernorm_spv, vk_layernorm_spv_len, sizeof(PcLn), false, err) ||
            !make_pipe(p_patch, vk_patch_post_spv, vk_patch_post_spv_len, sizeof(PcPatch), false, err) ||
            !make_pipe(p_qkv, vk_qkv_rope_spv, vk_qkv_rope_spv_len, sizeof(PcQkv), false, err) ||
            !make_pipe(p_soft, vk_softmax_spv, vk_softmax_spv_len, sizeof(PcSoft), false, err) ||
            !make_pipe(p_row, vk_rowops_spv, vk_rowops_spv_len, sizeof(PcRow), false, err))
            return false;
        if (coopmat && (!make_pipe(p_gemm_cm, vk_gemm_cm_spv, vk_gemm_cm_spv_len, sizeof(PcGemm), true, err) ||
                        !make_pipe(p_gemm_cm64, vk_gemm_cm64_spv, vk_gemm_cm64_spv_len, sizeof(PcGemm), true, err)))
            return false;
        if (const char* e = std::getenv("STRATA_VIT_PROF"); e && *e) {
            prof = true;
            VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp.queryCount = 8192;
            if (vkCreateQueryPool(dev, &qp, nullptr, &qpool) != VK_SUCCESS) prof = false;
        }
        return true;
    }

    bool size_buffers(int patches, std::string& err) {
        if (patches <= cap_patches) return true;
        vkDeviceWaitIdle(dev);
        free_work();
        cap_patches = 0;
        const size_t N = (size_t) patches, D = (size_t) g.width, F = (size_t) std::max(g.ffn, g.merger_hidden);
        const size_t Np = (N + 7) / 8 * 8, K0 = (size_t) 3 * g.patch * g.patch;
        const size_t R = std::min<size_t>(N, (size_t) kRows);
        s_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
        auto mk = [&](Buf& b, size_t n) {
            if (!make_buf(b, n, false, err)) return false;
            bytes += b.bytes;
            work_bytes += b.bytes;
            return true;
        };
        // the product inputs (b_a, b_f) are sized for float32: a matrix held as float32 takes a float32 input
        const bool ok = mk(b_x, N * D * 4) && mk(b_pm, N * K0 * 4) && mk(b_y, R * std::max<size_t>(3 * D, F) * 4) && mk(b_a, R * D * 4) &&
                        mk(b_f, R * F * 4) && mk(b_q, Np * D * 2) && mk(b_k, Np * D * 2) && mk(b_vt, D * Np * 2) && mk(b_ctx, N * D * 2) &&
                        mk(b_s, s_elems * 2) && mk(b_out, (N / 4) * (size_t) g.out_dim * 4) &&
                        ensure_staging(std::max(N * K0 * 4, (N / 4) * (size_t) g.out_dim * 4), err);
        if (!ok) { free_work(); return false; }
        cap_patches = patches;
        return true;
    }

    // ---- recording ----
    void barrier(VkCommandBuffer c) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void next_cmd() {
        if (cur) vkEndCommandBuffer(cur);
        if (n_cmd == cmds.size()) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer c = VK_NULL_HANDLE;
            vkAllocateCommandBuffers(dev, &ai, &c);
            cmds.push_back(c);
        }
        cur = cmds[n_cmd++];
        vkResetCommandBuffer(cur, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cur, &bi);
        barrier(cur);     // the commands of the earlier submits are in this barrier's first scope (submission order)
    }
    void stamp(int stage) {
        if (!prof || n_ts >= 8192) return;
        vkCmdWriteTimestamp(cur, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, n_ts++);
        ts_stage.push_back(stage);
    }
    template <class P> void dispatch(const Pipe& p, const P& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        static_assert(sizeof(P) <= 128, "push block");
        vkCmdBindPipeline(cur, VK_PIPELINE_BIND_POINT_COMPUTE, p.p);
        vkCmdPushConstants(cur, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(P), &pc);
        vkCmdDispatch(cur, gx, gy, gz);
        barrier(cur);
    }
    // Y = X W^T (see vk/gemm.comp), batched over gz; the matrix cores when both operands are float16 and every row starts 16-byte aligned
    void gemm(uint64_t x, uint64_t w, uint64_t y, int kin, int kout, int M, int N, int K, int ldx, int ldw, int ldy, int batch = 1, int bsx = 0, int bsw = 0,
              int bsy = 0) {
        PcGemm pc{x, w, y, M, N, K, ldx, ldw, ldy, bsx, bsw, bsy, (kin == K_F16 ? 1 : 0) | (kout == K_F16 ? 2 : 0)};
        const bool aligned = K % 8 == 0 && ldx % 8 == 0 && ldw % 8 == 0 && bsx % 8 == 0 && bsw % 8 == 0 && x % 16 == 0 && w % 16 == 0;
        if (coopmat && kin == K_F16 && aligned) {
            const bool narrow = N <= 64;
            const uint32_t bn = narrow ? 64u : 128u;
            dispatch(narrow ? p_gemm_cm64 : p_gemm_cm, pc, (uint32_t) ((N + bn - 1) / bn), (uint32_t) ((M + 127) / 128), (uint32_t) batch);
        } else {
            dispatch(p_gemm, pc, (uint32_t) ((N + 63) / 64), (uint32_t) ((M + 63) / 64), (uint32_t) batch);
        }
    }
    void gemm_w(const DevW& w, uint64_t x, int M, uint64_t y) { gemm(x, w.a, y, w.kind, K_F32, M, w.rows, w.cols, w.cols, w.cols, w.rows); }
    void layernorm(uint64_t x, uint64_t w, uint64_t b, uint64_t out, int kind, int rows) {
        dispatch(p_ln, PcLn{x, w, b, out, g.eps, g.width, kind}, (uint32_t) rows);
    }
    void rowop(int op, uint64_t x, uint64_t y, uint64_t bias, uint64_t out, int n, int kind, int rows) {
        dispatch(p_row, PcRow{x, y, bias, out, n, op, kind}, (uint32_t) rows);
    }
};

VitGpu::VitGpu() : impl_(new VitGpuImpl()) {}
VitGpu::~VitGpu() = default;
size_t VitGpu::device_bytes() const { return impl_->bytes; }
bool VitGpu::device_loaded() const { return !impl_->layers.empty(); }
void VitGpu::unload_device() { impl_.reset(new VitGpuImpl()); }      // the whole device goes: its weights, work buffers, pipelines and heaps (encode's submits are waited for)
bool VitGpu::reload_device(const Gguf& gg, const VitGeometry& g, int max_patches, std::string& err) {
    if (device_loaded()) return true;
    if (load(gg, g, 0, max_patches, err)) return true;
    unload_device();      // a load that stopped half way holds nothing and does not count as loaded
    return false;
}

bool VitGpu::available(std::string& why) {
    VkInstance inst = VK_NULL_HANDLE;
    if (!VitGpuImpl::make_instance(inst, why)) return false;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    std::string card;
    const bool ok = VitGpuImpl::pick(inst, pd, card, why);
    vkDestroyInstance(inst, nullptr);
    return ok;
}

std::string VitGpu::arch_name() { return ""; }      // (only the HIP reader checks its build's architectures; SPIR-V runs on every card RADV drives)

bool VitGpu::load(const Gguf& gg, const VitGeometry& g, int device, int max_patches, std::string& err) {
    unload_device();
    VitGpuImpl& m = *impl_;
    (void) device;          // the card is chosen as the engine chooses it (pick)
    std::string why;
    if (!vit_geometry_supported(g, why)) { err = "this tower is not supported: " + why; return false; }
    m.g = g;
    if (!m.init(err)) return false;
    {   // the patch embedding: the two temporal taps summed, kept in float32 (a small matrix)
        const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
        if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
        std::vector<float> w0((size_t) t0->nelem()), w1;
        if (!gg.read_f32(*t0, w0.data(), err)) return false;
        if (g.patch_taps == 2) {
            const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
            w1.resize(w0.size());
            if (!t1 || !gg.read_f32(*t1, w1.data(), err)) { if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1"; return false; }
            for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
        }
        if (!m.weight(m.patch_w, w0.data(), w0.size() * 4, err)) return false;
    }
    if (!m.upload_f32(m.patch_b, gg, "v.patch_embd.bias", err) || !m.upload_f32(m.pos, gg, "v.position_embd.weight", err) ||
        !m.upload_f32(m.post_w, gg, "v.post_ln.weight", err) || !m.upload_f32(m.post_b, gg, "v.post_ln.bias", err) ||
        !m.upload_matrix(m.mm0, gg, "mm.0.weight", err) || !m.upload_f32(m.mm0_b, gg, "mm.0.bias", err) ||
        !m.upload_matrix(m.mm2, gg, "mm.2.weight", err) || !m.upload_f32(m.mm2_b, gg, "mm.2.bias", err))
        return false;
    m.layers.assign((size_t) g.layers, DevLayer{});
    for (int il = 0; il < g.layers; ++il) {
        DevLayer& L = m.layers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!m.upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !m.upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
            !m.upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !m.upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
            !m.upload_matrix(L.qkv, gg, p + "attn_qkv.weight", err) || !m.upload_f32(L.qkv_b, gg, p + "attn_qkv.bias", err) ||
            !m.upload_matrix(L.o, gg, p + "attn_out.weight", err) || !m.upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
            !m.upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !m.upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
            !m.upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !m.upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
            return false;
    }
    if (const char* e = std::getenv("STRATA_VIT_ROWS")) { const int v = std::atoi(e); if (v >= 16) m.kRows = v; }
    if (const char* e = std::getenv("STRATA_VIT_SCORES")) { const int v = std::atoi(e); if (v >= 1) m.kScoreElems = (size_t) v << 20; }
    std::fprintf(stderr, "strata-vision: Vulkan on %s, products on the %s\n", m.card.c_str(), m.coopmat ? "matrix cores (float16)" : "plain kernel");
    return m.size_buffers(std::max(max_patches, 16), err);
}

bool VitGpu::encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    if (img.w <= 0 || img.h <= 0 || img.w % g.align() != 0 || img.h % g.align() != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
    if (g.head_dim > kVitGpuMaxHeadDim || g.head_dim % 8 != 0) { err = "this head size is not handled by the GPU attention"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2;
    const int Np = (N + 7) / 8 * 8;
    nx = pw / 2;
    ny = ph / 2;
    if (!m.size_buffers(N, err)) return false;
    const int K0 = 3 * P * P;
    {   // the patch matrix [N][K0], channel-major per patch, tokens in 2x2-merge order, built on the host
        float* pm = (float*) m.staging.map;
        const size_t plane = (size_t) img.w * img.h;
        for (int t = 0; t < N; ++t) {
            const int b = t / 4, r = t % 4, py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
            float* a = pm + (size_t) t * K0;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < P; ++ky)
                    std::memcpy(a + (size_t) c * P * P + (size_t) ky * P, &img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) px * P], (size_t) P * sizeof(float));
        }
    }
    m.n_cmd = 0;
    m.cur = VK_NULL_HANDLE;
    m.n_ts = 0;
    m.ts_stage.clear();
    m.next_cmd();
    if (m.prof) vkCmdResetQueryPool(m.cur, m.qpool, 0, 8192);
    {
        VkBufferCopy cp{0, 0, (VkDeviceSize) N * K0 * 4};
        vkCmdCopyBuffer(m.cur, m.staging.b, m.b_pm.b, 1, &cp);
        vkCmdFillBuffer(m.cur, m.b_vt.b, 0, VK_WHOLE_SIZE, 0);     // v^T's padding columns N .. Np-1 (P V's inner dimension) are zeros
        m.barrier(m.cur);
    }
    m.stamp(0);
    m.gemm(m.b_pm.a, m.patch_w, m.b_x.a, K_F32, K_F32, N, D, K0, K0, K0, D);
    m.dispatch(m.p_patch, PcPatch{m.b_x.a, m.patch_b, m.pos, g.pos_grid, pw, ph, nbx, D}, (uint32_t) N);
    m.stamp(1);

    const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2));
    const float kq_scale = 1.0f / std::sqrt((float) HD);
    const int R = std::min(m.kRows, N);
    const int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, m.s_elems / ((size_t) H * Np)));
    for (const DevLayer& L : m.layers) {
        m.next_cmd();
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows_ = std::min(R, N - r0);
            m.layernorm(m.b_x.a + (uint64_t) r0 * D * 4, L.ln1_w, L.ln1_b, m.b_a.a, L.qkv.kind, rows_);
            m.gemm_w(L.qkv, m.b_a.a, rows_, m.b_y.a);
            m.dispatch(m.p_qkv, PcQkv{m.b_y.a, L.qkv_b, m.b_q.a, m.b_k.a, m.b_vt.a, r0, nbx, H, HD, Np, theta_scale, kq_scale}, (uint32_t) rows_);
        }
        m.stamp(2);
        // per chunk of queries: S[h][q][key] = Q K^T (float16), softmax in place, O = P V^T^T into the context rows (float16, the o-projection's input)
        for (int q0 = 0; q0 < N; q0 += QC) {
            const int qc = std::min(QC, N - q0);
            m.gemm(m.b_q.a + (uint64_t) q0 * D * 2, m.b_k.a, m.b_s.a, K_F16, K_F16, qc, N, HD, D, D, Np, H, HD, HD, qc * Np);
            m.stamp(8);
            m.dispatch(m.p_soft, PcSoft{m.b_s.a, N, Np}, (uint32_t) (H * qc));
            m.stamp(9);
            m.gemm(m.b_s.a, m.b_vt.a, m.b_ctx.a + (uint64_t) q0 * D * 2, K_F16, K_F16, qc, HD, Np, Np, Np, D, H, qc * Np, HD * Np, HD);
            m.stamp(10);
        }
        for (int r0 = 0; r0 < N; r0 += R) {      // the output projection: the context rows are already its float16 input
            const int rows_ = std::min(R, N - r0);
            uint64_t in = m.b_ctx.a + (uint64_t) r0 * D * 2;
            if (L.o.kind == K_F32) {             // a float32 matrix takes float32 rows: the context rows widened
                m.rowop(3, in, 0, 0, m.b_a.a, D, K_F32, rows_);
                in = m.b_a.a;
            }
            m.gemm(in, L.o.a, m.b_y.a, L.o.kind, K_F32, rows_, L.o.rows, L.o.cols, D, L.o.cols, L.o.rows);
            m.rowop(0, m.b_x.a + (uint64_t) r0 * D * 4, m.b_y.a, L.o_b, 0, D, 0, rows_);
        }
        m.stamp(4);
        for (int r0 = 0; r0 < N; r0 += R) {      // the feed-forward block
            const int rows_ = std::min(R, N - r0);
            m.layernorm(m.b_x.a + (uint64_t) r0 * D * 4, L.ln2_w, L.ln2_b, m.b_a.a, L.up.kind, rows_);
            m.gemm_w(L.up, m.b_a.a, rows_, m.b_y.a);
            m.rowop(1, 0, m.b_y.a, L.up_b, m.b_f.a, F, L.down.kind, rows_);
            m.gemm_w(L.down, m.b_f.a, rows_, m.b_y.a);
            m.rowop(0, m.b_x.a + (uint64_t) r0 * D * 4, m.b_y.a, L.down_b, 0, D, 0, rows_);
        }
        m.stamp(5);
    }
    m.next_cmd();
    const int M = N / 4, RM = std::max(1, R / 4);
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rows_ = std::min(RM, M - r0);
        m.layernorm(m.b_x.a + (uint64_t) r0 * 4 * D * 4, m.post_w, m.post_b, m.b_a.a, m.mm0.kind, rows_ * 4);
        m.gemm_w(m.mm0, m.b_a.a, rows_, m.b_y.a);
        m.rowop(1, 0, m.b_y.a, m.mm0_b, m.b_f.a, g.merger_hidden, m.mm2.kind, rows_);
        m.gemm_w(m.mm2, m.b_f.a, rows_, m.b_out.a + (uint64_t) r0 * g.out_dim * 4);
        m.rowop(2, 0, m.b_out.a + (uint64_t) r0 * g.out_dim * 4, m.mm2_b, 0, g.out_dim, 0, rows_);
    }
    m.stamp(6);
    {
        VkBufferCopy cp{0, 0, (VkDeviceSize) M * g.out_dim * 4};
        vkCmdCopyBuffer(m.cur, m.b_out.b, m.staging.b, 1, &cp);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(m.cur, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    m.stamp(7);
    vkEndCommandBuffer(m.cur);
    m.cur = VK_NULL_HANDLE;
    std::vector<VkSubmitInfo> subs(m.n_cmd, VkSubmitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO});
    for (size_t i = 0; i < m.n_cmd; ++i) {
        subs[i].commandBufferCount = 1;
        subs[i].pCommandBuffers = &m.cmds[i];
    }
    vkResetFences(m.dev, 1, &m.fence);
    VkResult r = VK_SUCCESS;
    for (size_t i = 0; i < m.n_cmd && r == VK_SUCCESS; ++i) r = vkQueueSubmit(m.queue, 1, &subs[i], i + 1 == m.n_cmd ? m.fence : VK_NULL_HANDLE);
    if (r == VK_SUCCESS) r = vkWaitForFences(m.dev, 1, &m.fence, VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) { err = "the GPU failed (VkResult " + std::to_string((int) r) + ")"; return false; }
    rows.resize((size_t) M * g.out_dim);
    std::memcpy(rows.data(), m.staging.map, rows.size() * 4);
    if (m.prof && m.n_ts > 1) {
        std::vector<uint64_t> t(m.n_ts);
        vkGetQueryPoolResults(m.dev, m.qpool, 0, m.n_ts, t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        double pt[11] = {0};
        for (uint32_t i = 1; i < m.n_ts; ++i) pt[m.ts_stage[i]] += (double) (t[i] - t[i - 1]) * m.ts_period * 1e-6;
        std::fprintf(stderr, "vit-prof N=%d (%s): patch-embed %.2f, ln+qkv %.2f, attention %.2f (S product %.2f, softmax %.2f, PV product %.2f), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                     N, m.coopmat ? "matrix cores" : "plain", pt[1], pt[2], pt[8] + pt[9] + pt[10], pt[8], pt[9], pt[10], pt[4], pt[5], pt[6], pt[7]);
    }
    return true;
}

}  // namespace strata_vit
