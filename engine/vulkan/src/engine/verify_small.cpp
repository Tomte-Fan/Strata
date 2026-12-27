// src/engine/verify_small.cpp - the verify window's small kernels on Vulkan: broadcast_streams,
// copy_row_to_first, copy_rows_strided, map_ids, res_patch, force_token and scatter_rows_f32 over
// shaders/vw_small.comp.
//
// Every one is a copy or a gather - no arithmetic - so the module's gate is bitwise.  The grid shapes are the
// CUDA's where they matter (broadcast one block a token row, scatter one block a row, map_ids one block), and the
// grid-stride walks keep the CUDA's own index math.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

Pipeline module_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "vw_small") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan verify small: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan verify small: shader 'vw_small' is not in the embedded set\n");
        std::exit(1);
    }
    return p;
}

[[noreturn]] void refuse(const char* what, const std::string& why) {
    std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    std::exit(1);
}

uint64_t addr(const void* p, const char* what) {
    uint64_t a = 0;
    if (!device_address(p, &a) || (a % 4u) != 0) refuse(what, "a pointer is not a 4-byte aligned device allocation");
    return a;
}

// A pointer the CUDA code may pass as mapped pinned host memory (cudaHostAlloc with cudaHostAllocMapped, where CUDA's
// device pointer is the host pointer): its device address, or the device memory's.  The pairs res_patch reads come
// from generate.cpp's res_pairs_alloc, written by the host just before the launch on the same stream.
uint64_t addr_or_host(const void* p, const char* what) {
    uint64_t a = 0, room = 0;
    if ((device_address(p, &a) || host_device_address(p, &a, &room)) && (a % 4u) == 0) return a;
    refuse(what, "a pointer is not a 4-byte aligned device allocation or mapped pinned memory");
}

struct PcSmall {
    int32_t mode, hc, n_tok, pad0;
    int64_t n, n2, n3;
    uint64_t p0, p1, p2, p3;
};
static_assert(sizeof(PcSmall) == 72, "vw_small.comp's push block");

void run(PcSmall pc, Grid g, const char* what, void* stream) {
    const Error e = dispatch((Stream) stream, module_pipe(), &pc, sizeof pc, nullptr, 0, g, Grid{256, 1, 1});
    if (e != kSuccess) refuse(what, "dispatch failed (" + std::to_string(int(e)) + ")");
}

uint32_t blocks(int64_t n, int64_t cap = 65535) {
    const int64_t b = (n + 255) / 256;
    return static_cast<uint32_t>(b <= 0 ? 1 : (b < cap ? b : cap));
}

}  // namespace

// verify_kernels.cu:1735
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    if (n_embd <= 0 || hc <= 0 || n_tok <= 0) return;
    const char* what = "broadcast_streams";
    PcSmall pc{};
    pc.mode = 0;
    pc.hc = hc;
    pc.n_tok = n_tok;
    pc.n = n_embd;
    pc.p0 = addr(x, what);
    pc.p1 = addr(R, what);
    Grid g;
    g.x = blocks(n_embd * hc);
    g.y = static_cast<uint32_t>(n_tok);
    run(pc, g, what, stream);
}

// verify_kernels.cu:1697
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    const char* what = "copy_row_to_first";
    PcSmall pc{};
    pc.mode = 1;
    pc.n = a_n;
    pc.n2 = b_n;
    pc.n3 = c_n;
    pc.p0 = addr(row_dev, what);
    pc.p1 = addr(a, what);
    pc.p2 = addr(b, what);
    pc.p3 = addr(c, what);
    Grid g;
    g.x = 16;   // the CUDA's own dispatch: 16 blocks of 256, each walking its stride
    run(pc, g, what, stream);
}

// verify_kernels.cu:1720
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    const char* what = "copy_rows_strided";
    if ((w & 3) || (src_w & 3) || src_w < w) refuse(what, "widths must be multiples of 4 floats with src_w >= w");
    PcSmall pc{};
    pc.mode = 2;
    pc.n = w / 4;        // w4
    pc.n2 = rows;
    pc.n3 = src_w / 4;   // src_w4
    pc.p0 = addr(dst, what);
    pc.p1 = addr(src, what);
    Grid g;
    g.x = blocks(rows * (w / 4), 256);
    run(pc, g, what, stream);
}

// verify_kernels.cu:1760
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    if (n <= 0) return;
    const char* what = "map_ids";
    PcSmall pc{};
    pc.mode = 3;
    pc.n = n;
    pc.p0 = addr(ids, what);
    pc.p1 = addr(table, what);
    Grid g;
    run(pc, g, what, stream);   // one block: the CUDA's own shape
}

// verify_kernels.cu:1766
void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    const char* what = "res_patch";
    PcSmall pc{};
    pc.mode = 4;
    pc.n = n;
    pc.p0 = addr(table, what);
    pc.p1 = addr_or_host(pairs, what);
    Grid g;
    g.x = blocks(n, 64);
    run(pc, g, what, stream);
}

// verify_kernels.cu:1773
void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    const char* what = "force_token";
    PcSmall pc{};
    pc.mode = 5;
    pc.n = j;
    pc.p0 = addr(tok, what);
    pc.p1 = addr_or_host(force, what);   // mapped host memory, read when the kernel runs
    Grid g;
    run(pc, g, what, stream);   // one thread writes
}

// elementwise.cu:271
void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    const char* what = "scatter_rows_f32";
    if ((width & 3) != 0) refuse(what, "width must be a multiple of 4 floats");
    PcSmall pc{};
    pc.mode = 6;
    pc.n = width / 4;
    pc.p0 = addr(src, what);
    pc.p1 = addr(dst, what);
    pc.p2 = addr(rows, what);
    Grid g;
    g.x = static_cast<uint32_t>(n);
    run(pc, g, what, stream);
}


// verify_kernels.cu:777 - the resident experts' address table: entry k is `dst2[k]` when the caller's table has it,
// else base + k * blob_bytes.  One block of 128 threads, as the CUDA launches it.
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2) {
    if (ptr == nullptr || n == nullptr) return;
    const char* what = "rebase_ptrs";
    PcSmall pc{};
    pc.mode = 7;
    pc.n = blob_bytes;
    pc.n3 = dst2 != nullptr ? 16 : 0;   // dst2 is the plan's kStagingBlobs-long override block (see the shader)
    pc.p0 = addr(ptr, what);
    pc.p1 = addr(n, what);
    pc.p2 = addr(base, what);
    if (dst2 != nullptr) pc.p3 = addr(dst2, what);
    {
        // The measured line: what this call actually writes.  A fault whose address is a small number means a
        // small base + a small offset, so print both sides rather than infer them (u7f: 0x4e000..0x105000).
        static const bool dbg = std::getenv("STRATA_VK_DEBUG_REBASE") != nullptr;
        if (dbg) {
            uint64_t p0r = 0, p2r = 0, p3r = 0;
            (void) allocation_range(ptr, &p0r, nullptr);
            (void) allocation_range(base, &p2r, nullptr);
            if (dst2 != nullptr) (void) allocation_range(dst2, &p3r, nullptr);
            std::fprintf(stderr,
                         "vk rebase: base 0x%llx (room %llu) bytes %lld table 0x%llx dst2 0x%llx -> last entry "
                         "0x%llx\n",
                         (unsigned long long) pc.p2, (unsigned long long) [&] {
                             uint64_t r = 0;
                             (void) allocation_range(base, nullptr, &r);
                             return r;
                         }(),
                         (long long) blob_bytes, (unsigned long long) pc.p0, (unsigned long long) pc.p3,
                         (unsigned long long) (pc.p2 + 15ull * uint64_t(blob_bytes)));
            (void) p0r;
            (void) p2r;
            (void) p3r;
        }
    }
    Grid g;
    run(pc, g, what, stream);   // one block: the CUDA's own shape (thread k writes entry k, k < *n)
}


// the five-argument form is the CUDA's own wrapper: the same call with no caller table
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr);
}

// verify_kernels.cu:1780 - an empty dispatch, used by STRATA_DUMMY_NODES to price one graph node.  One workgroup
// of 32 that does nothing; no buffer, no arithmetic.
void gpu_noop(void* stream) {
    PcSmall pc{};
    pc.mode = 8;   // the no-op arm of vw_small.comp
    Grid g;
    run(pc, g, "gpu_noop", stream);
}

// verify_kernels.cu:1781 - the GPU clock into buf[i], for the window's stage timings.  With VK_KHR_shader_clock a
// one-thread dispatch (gpu_stamp.comp) writes the device's realtime clock in ns, after the commands before it, and a
// captured window replays it; otherwise a HOST timestamp read at record time (a diagnostic only: a captured window
// then shows its capture's times).
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (buf == nullptr) return;
    if (gpu::vulkan::device_has_clock()) {
        static Pipeline p = [] {
            for (int k = 0; k < gpu::vulkan::shader_count(); ++k)
                if (std::strcmp(gpu::vulkan::shader_info(k).name, "gpu_stamp") == 0) {
                    std::string err;
                    return gpu::vulkan::pipeline_module(k, err);
                }
            return Pipeline(nullptr);
        }();
        uint64_t a = 0;
        if (p != nullptr && gpu::vulkan::device_address(buf + i, &a) && a % 8 == 0) {
            struct { uint64_t addr, mul, div; } pc{a, uint64_t(gpu::vulkan::device_timestamp_period() * 1000.0f + 0.5f), 1000};
            if (gpu::vulkan::dispatch((Stream) stream, p, &pc, sizeof pc, nullptr, 0, Grid{1, 1, 1}, Grid{1, 1, 1}) == gpu::kSuccess)
                return;
        }
    }
    static const auto t0 = std::chrono::steady_clock::now();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    // A pinned-host target is written directly (the engine reads it back on the CPU); a device target takes a
    // one-word copy.
    uint64_t room = 0;
    const bool host_target = gpu::vulkan::allocation_range(buf, nullptr, &room) == false;
    if (host_target) {
        buf[i] = static_cast<uint64_t>(ns);
        return;
    }
    (void) gpu::memcpy_async(buf + i, &ns, sizeof ns, gpu::kHostToDevice, (Stream) stream);
}

}  // namespace strata::kernels
