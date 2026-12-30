// src/engine/staging.cpp - the weight-staging seams: the copies that move host-written bytes into VRAM on
// the compute queue (plan v0.3 P3 handoff path, 143-amdk doorbell variants).  CUDA references in the .comp
// files' headers; this file mirrors the CUDA host functions' argument checks, block counts and abort messages
// exactly, so the same broken caller is refused with the same words on both backends.
//
// A binding is bound AT the argument pointer (the runtime resolves the device-pointer token to its buffer and
// folds the offset into the descriptor), which is what lets the shaders index from 0 and this file push only
// the plain scalars.  `void* stream` is the gpu::Stream the engine carries everywhere (nullptr = default).
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

using strata::gpu::Error;
using strata::gpu::kSuccess;
using strata::gpu::Stream;
using namespace strata::gpu::vulkan;

// The pipeline of one embedded module.  rt_init creates only the family modules (the set the device report lists);
// the staging modules are created on demand by ensure_module_pipeline and cached there, so this lookup is
// just the name -> registry-index scan.  A module missing from the embedded set is a build bug: say so and
// stop, as the CUDA side's missing-symbol link error does.
Pipeline module_pipe(const char* name) {
    static thread_local std::map<std::string, Pipeline> cache;
    if (const auto it = cache.find(name); it != cache.end()) return it->second;
    Pipeline p = nullptr;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, name) != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::fprintf(stderr, "vulkan staging: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    if (!p) {
        std::fprintf(stderr, "vulkan staging: shader '%s' is not in the embedded set\n", name);
        std::exit(1);
    }
    cache.emplace(name, p);
    return p;
}

// check_launch() on the CUDA side: a dispatch that does not even enqueue means the runtime or the engine is
// broken, not that data is wrong - the same abort the CUDA build takes.
void launched(const char* what, Error e) {
    if (e != kSuccess) {
        std::fprintf(stderr, "vulkan %s: dispatch failed (%d)\n", what, int(e));
        std::exit(1);
    }
}

// The push blocks, word-for-word the shaders' `layout(push_constant)` structs.
struct PcI32 { uint32_t wait, unless, val, n; };
struct PcF32 { uint32_t has_skip, val, n4; };
struct PcRows { uint32_t wait, val, row4, pad0; };
struct PcIndexed { int32_t stride; uint32_t n, pad0, pad1; uint64_t src; };

inline Grid groups(uint32_t x) { Grid g; g.x = x; return g; }
inline Grid grid_local(uint32_t x) { Grid g; g.x = x; return g; }

}  // namespace

// =========================================================================================================
// elementwise.hpp: copy_from_mapped, copy_i32_from_mapped; verify_kernels.hpp: the unless / or-zero /
// wait-doorbell variants and the row copies.
// =========================================================================================================

void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_from_mapped: n must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const int64_t n4 = n / 4;
    if (n4 > 0xffffffffll) {
        std::fprintf(stderr, "copy_from_mapped: n=%lld exceeds the u32 float4 push field\n", (long long) n);
        std::exit(1);
    }
    const uint32_t blocks = (uint32_t) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    const PcF32 pc{0u, 0u, uint32_t(n4)};
    const void* binds[2] = {src, dst};
    launched("copy_from_mapped", dispatch((Stream) stream, module_pipe("copy_f32_mapped"), &pc, sizeof pc,
                                          binds, 2, groups(blocks), grid_local(256)));
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n > 0xffffffffll) {
        std::fprintf(stderr, "copy_i32_from_mapped: n=%lld exceeds the u32 push field\n", (long long) n);
        std::exit(1);
    }
    const unsigned bx = (unsigned) ((n + 127) / 128 < 64 ? (n + 127) / 128 : 64);
    const PcI32 pc{0u, 0u, 0u, uint32_t(n)};
    const void* binds[2] = {src, dst};
    launched("copy_i32_from_mapped", dispatch((Stream) stream, module_pipe("copy_i32_mapped"), &pc, sizeof pc,
                                              binds, 2, groups(bx ? bx : 1), grid_local(128)));
}

// =========================================================================================================
// verify_kernels.hpp side.
// =========================================================================================================

void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip,
                                 uint32_t value, void* stream) {
    if (n <= 0) return;
    if (n > 0x7ffffffdll) {
        std::fprintf(stderr, "copy_i32_from_mapped_unless: n=%lld exceeds the CUDA int range\n", (long long) n);
        std::exit(1);
    }
    const PcI32 pc{0u, 1u, value, uint32_t(n)};
    const void* binds[3] = {src, dst, skip};
    launched("copy_i32_from_mapped_unless", dispatch((Stream) stream, module_pipe("copy_i32_mapped"), &pc,
                                                     sizeof pc, binds, 3, groups(1), grid_local(128)));
}

void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    if (n4 > 0xffffffffll) {
        std::fprintf(stderr, "copy_or_zero_from_mapped: n=%lld exceeds the u32 float4 push field\n", (long long) n);
        std::exit(1);
    }
    const uint32_t blocks = (uint32_t) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    const PcF32 pc{1u, value, uint32_t(n4)};
    const void* binds[3] = {src, dst, skip};
    launched("copy_or_zero_from_mapped", dispatch((Stream) stream, module_pipe("copy_f32_mapped"), &pc,
                                                  sizeof pc, binds, 3, groups(blocks), grid_local(256)));
}

void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    // CUDA launches the 1x128 spin kernel even for n <= 0 (the doorbell still has to be consumed); mirror that.
    if (n > 0x7ffffffdll) {
        std::fprintf(stderr, "wait_copy_i32_from_mapped: n=%lld exceeds the CUDA int range\n", (long long) n);
        std::exit(1);
    }
    const PcI32 pc{1u, 0u, value, uint32_t(n)};
    const void* binds[3] = {src, dst, flag};
    launched("wait_copy_i32_from_mapped", dispatch((Stream) stream, module_pipe("copy_i32_mapped"), &pc,
                                                   sizeof pc, binds, 3, groups(1), grid_local(128)));
}

void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const PcRows pc{0u, 0u, uint32_t(width / 4), 0u};
    const void* binds[4] = {src, dst, hit_rows, count};
    launched("copy_rows_from_mapped", dispatch((Stream) stream, module_pipe("copy_rows_mapped"), &pc, sizeof pc,
                                               binds, 4, groups(uint32_t(rows)), grid_local(128)));
}

void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped_after: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const PcRows pc{1u, value, uint32_t(width / 4), 0u};
    const void* binds[5] = {src, dst, hit_rows, count, flag};
    launched("copy_rows_from_mapped_after", dispatch((Stream) stream, module_pipe("copy_rows_mapped"), &pc,
                                                     sizeof pc, binds, 5, groups(uint32_t(rows)), grid_local(128)));
}

// copy_indexed - the PLE history row gather (verify_kernels.cu:1751, grid min(ceil(n/256),64) x 256, both
// sides device memory).  The chosen row index stays on the device: the shader reads *index and copies
// src[index*stride .. +n) into dst[0 .. n), or does nothing when the index is negative.  CUDA reaches the
// row with a size_t; this port passes src's VkDeviceAddress in the push block and the shader indexes it
// through GL_EXT_buffer_reference (SSBO indices are 32-bit, idx * stride is not bounded to fit them).
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    if (n > 0xffffffffll) {
        std::fprintf(stderr, "copy_indexed: n=%lld exceeds the u32 push field\n", (long long) n);
        std::exit(1);
    }
    uint64_t src_addr = 0;
    if (!device_address(src, &src_addr)) {
        std::fprintf(stderr, "copy_indexed: src is not a live device allocation\n");
        std::exit(1);
    }
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    const PcIndexed pc{int32_t(stride), uint32_t(n), 0u, 0u, src_addr};
    const void* binds[2] = {dst, index};
    launched("copy_indexed", dispatch((Stream) stream, module_pipe("copy_indexed"), &pc, sizeof pc, binds, 2,
                                      groups(blocks ? blocks : 1), grid_local(256)));
}

// =========================================================================================================
// fetch_blobs - the blob gather through tables of RAW ADDRESSES (verify_kernels.cu:760, grid 48*8 x 256).
// CUDA stores live device VAs in the tables and dereferences them in the kernel; here the engine's device
// pointers are hole tokens, so the host port reads the table back (memcpy_sync first, so a device-side
// writer on the shared queue - the verify pass' rebase_ptrs - is complete), maps every token to its
// VkDeviceAddress, and uploads the translated table to a scratch buffer that belongs to the port.  Each
// (table, cap) gets its own scratch: the verify pass calls with stable arena slices, the set stays small,
// and two call sites can never overwrite each other's table before the GPU reads it.
//
// A nonzero entry that is not a live allocation passes through untranslated: the kernel only touches k < *n,
// so an unused slot holding a stale token must not abort the launch (the CUDA kernel ignores it the same
// way); a stale token inside the live range was a use-after-free on CUDA as well.
// Eager-path contract: a table whose CONTENTS change between two calls must be the same pointer+cap (the
// re-translation reads it fresh each call).  Table writes must be host-side or complete before the call.
// =========================================================================================================

namespace {

std::map<const void*, std::vector<uint64_t>> g_translated_host;   // the host copy of the last translation

const uint64_t* translated_host(const void* scratch_key, int cap) {
    auto it = g_translated_host.find(scratch_key);
    return it == g_translated_host.end() ? nullptr : it->second.data();
}

void* translated_table(const void* table, int cap) {
    static PerCard<std::map<std::pair<const void*, int>, void*>> scratch_;
    auto& scratch = scratch_.here();
    void*& out = scratch[std::make_pair(table, cap)];
    // STRATA_VK_TABLE_STATS: how many translations, how many produced DIFFERENT bytes than the previous one for
    // the same (table, cap).  A captured launch bakes `out`, so a table whose contents move between calls is
    // served stale on every replay after the first - the count says whether that is happening here.
    static const bool stats = std::getenv("STRATA_VK_TABLE_STATS") != nullptr;
    static std::map<std::pair<const void*, int>, std::vector<uint64_t>> previous;
    static std::map<std::pair<const void*, int>, long> calls, changed;
    std::vector<uint64_t> host((size_t) cap);
    if (gpu::memcpy_sync(host.data(), table, (size_t) cap * 8, gpu::kCopyDefault) != kSuccess) {
        std::fprintf(stderr, "fetch_blobs: the blob table could not be read back\n");
        std::exit(1);
    }
    static std::map<std::pair<const void*, int>, bool> reported;
    bool& said = reported[std::make_pair(table, cap)];
    size_t untranslated = 0;
    uint64_t first = 0;
    size_t misaligned = 0;
    for (auto& v : host) {
        if (v == 0) continue;
        uint64_t addr = 0;
        if (device_address(reinterpret_cast<const void*>(v), &addr)) {
            if ((addr % 16u) != 0) ++misaligned;   // BlobU4 (buffer_reference_align = 16)
            v = addr;
            continue;
        }
        // ALREADY A DEVICE ADDRESS.  The engine's plan is written by two producers: one publishes tokens
        // (cache_base + slot * blob), another (this table's own translated copy) publishes addresses, and a table
        // can carry either.  A value that is a live VkDeviceAddress is exactly what the shader needs, so it is
        // kept as it is - passing it "through" as a token made the shader dereference a number that was already
        // an address, which is the VM fault the window hit right after this launch (u7g: 0x3000..0x105000).
        if (address_is_live(v)) continue;
        if (untranslated == 0) first = v;
        ++untranslated;
    }
    if (misaligned != 0) {
        std::fprintf(stderr,
                     "fetch_blobs: %zu blob addresses are not 16-byte aligned, which BlobU4 requires (align 16)\n",
                     misaligned);
        std::exit(1);
    }
    // STRATA_VK_FETCH_DUMP: what the BAKED table actually contains at (re)translation time.  A captured launch
    // binds this snapshot forever after, so an all-zero table here means every later replay dereferences
    // zeros - the GPUVM read fault at a small page (0x6000, 0x1a000 = uint4 offset into BlobU4(0)) the walk
    // kept hitting, with the faulting shader named in the ring dump as iq_down/iq_gu (the blob-table readers).
    static const bool fdump = std::getenv("STRATA_VK_FETCH_DUMP") != nullptr;
    if (fdump) {
        size_t nz = 0, from_token = 0, raw_bda = 0;
        uint64_t s0 = 0, s1 = 0;
        size_t shown = 0;
        for (size_t k = 0; k < host.size(); ++k) {
            const uint64_t v = host[k];
            if (v == 0) { ++nz; continue; }
            if (shown < 2) { if (shown == 0) s0 = v; else s1 = v; ++shown; }
            if (device_address(reinterpret_cast<const void*>(v), nullptr)) { ++from_token; continue; }
            ++raw_bda;
        }
        std::fprintf(stderr, "vk table dump %p cap %d: %zu zero, %zu token, %zu raw-bda; entries[0..1]=0x%llx,0x%llx\n",
                     table, cap, nz, from_token, raw_bda, (unsigned long long) s0, (unsigned long long) s1);
    }
    if (untranslated != 0 && !said) {
        said = true;
        std::fprintf(stderr,
                     "fetch_blobs: table %p cap %d: %zu of %d live entries are NOT device allocations (first "
                     "0x%llx); passing them through means the shader dereferences them as device addresses\n",
                     table, cap, untranslated, cap, (unsigned long long) first);
    }
    if (out == nullptr && gpu::malloc_device_raw(&out, (size_t) cap * 8) != kSuccess) {
        std::fprintf(stderr, "fetch_blobs: the translated-table allocation failed\n");
        std::exit(1);
    }
    if (gpu::memcpy_sync(out, host.data(), (size_t) cap * 8, gpu::kHostToDevice) != kSuccess) {
        std::fprintf(stderr, "fetch_blobs: the translated table could not be uploaded\n");
        std::exit(1);
    }
    if (stats) {
        const auto key = std::make_pair(table, cap);
        ++calls[key];
        auto prev = previous.find(key);
        if (prev != previous.end() && prev->second != host) ++changed[key];
        previous[key] = host;
        std::fprintf(stderr, "vk fetch_blobs: table %p cap %d -> call %ld, %ld of them changed the bytes\n", table,
                     cap, calls[key], changed[key]);
    }
    g_translated_host[out] = host;   // the values the shader will read, for fetch_blobs' own audit
    return out;
}

}  // namespace

// `blocks` (engine 0.2.37, STRATA_PCIE_FETCH_OVERLAP's side-stream copy): an explicit workgroup count, 1..384, that
// keeps the copy small beside the hit GEMVs; 0 or anything else keeps the work-sized grid.  The shader strides by
// gl_NumWorkGroups, so the bytes written do not depend on it.
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream, const unsigned long long* dst2, int blocks) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
    if (blob_bytes / 16 > 0xffffffffll) {
        std::fprintf(stderr, "fetch_blobs: blob size %lld exceeds the u32 push field\n", (long long) blob_bytes);
        std::exit(1);
    }
    uint64_t probe = 0;
    if (!device_address(dst, &probe)) {
        std::fprintf(stderr, "fetch_blobs: this device offers no bufferDeviceAddress for the blob tables\n");
        std::exit(1);
    }
    // The kernel reads bsrc.h[k] for k < *n and bdst.v[k * per + off] for the same k, and *n lives in DEVICE
    // memory: CUDA trusts the caller to pass a count its table holds, and a count past `cap` there read past the
    // table and dereferenced whatever followed.  Here that is a VM fault on the card with no message (seen once:
    // a TCP fault at 0x3a000 from a table entry read past its end), so the port enforces the precondition the
    // kernel states: read the count back and refuse a count the table does not cover.
    int32_t hcount = 0;   // the same count the shader will read, kept for sizing and timing
    {
        int32_t count = 0;
        if (gpu::memcpy_sync(&count, n, sizeof count, gpu::kCopyDefault) != kSuccess) {
            std::fprintf(stderr, "fetch_blobs: the blob count could not be read back\n");
            std::exit(1);
        }
        hcount = count;
        if (count < 0 || count > cap) {
            std::fprintf(stderr,
                         "fetch_blobs: *n is %d but the table holds %d entries (blob %lld bytes); the kernel "
                         "would index past the table\n",
                         count, cap, (long long) blob_bytes);
            std::exit(1);
        }
        if (count == 0) return;
    }
    const void* tsrc = translated_table(src, cap);
    const void* tdst2 = dst2 != nullptr ? translated_table(dst2, cap) : nullptr;
    // Every entry the kernel will DEREFERENCE must be a live device address on THIS card: a value that is merely
    // inside the 256 GiB VA hole is not enough, because hole tokens and the cards' BDA ranges are different
    // spaces.  A card-specific fault on this shader (u7h: one binary, clean on NAVI31, 191 faults on NAVI21) is
    // exactly what an entry carried over from another device's allocation looks like.
    {
        int32_t count = 0;
        const uint64_t* table_host = translated_host(tsrc, cap);
        if (table_host != nullptr && gpu::memcpy_sync(&count, n, sizeof count, gpu::kCopyDefault) == kSuccess &&
            count > 0) {
            for (int64_t k = 0; k < count && k < cap; ++k) {
                if (table_host[size_t(k)] == 0 || address_is_live(table_host[size_t(k)])) continue;
                std::fprintf(stderr,
                             "fetch_blobs: entry %lld = 0x%llx is not a live device address on this card; the "
                             "kernel would read it as a blob (%d entries, cap %d, blob %lld B)\n",
                             (long long) k, (unsigned long long) table_host[size_t(k)], count, cap,
                             (long long) blob_bytes);
                std::exit(1);
            }
        }
    }
    struct Pc {
        uint32_t per, has_dst2, max_blobs, pad0;
    } pc{uint32_t(blob_bytes / 16), dst2 != nullptr ? 1u : 0u, uint32_t(cap), 0u};
    // `dst` is `stage` (a kStagingBlobs-sized buffer) and the kernel's fallback writes `bdst.v[k * per + off]` for
    // k < *n: a *n larger than the staging buffer's blob count overruns it, which is the same defect the CUDA
    // would have and the port refuses by name instead of faulting on the card.
    {
        uint64_t room = 0;
        int32_t count = 0;
        if (allocation_range(dst, nullptr, &room) && gpu::memcpy_sync(&count, n, sizeof count, gpu::kCopyDefault) == kSuccess &&
            count > 0 && uint64_t(count) * uint64_t(blob_bytes) > room) {
            std::fprintf(stderr,
                         "fetch_blobs: %d blobs of %lld bytes need %llu but the destination holds %llu (the "
                         "fallback target would run past it)\n",
                         count, (long long) blob_bytes, (unsigned long long) (uint64_t(count) * uint64_t(blob_bytes)),
                         (unsigned long long) room);
            std::exit(1);
        }
    }
    const void* binds[4] = {tsrc, n, dst, tdst2 != nullptr ? tdst2 : tsrc};   // the dummy is never read
    // CUDA launches this with a fixed grid 48*8 x 256 (98k threads).  On amdgpu that is safe only while the copy
    // stays under the 10 s job timeout; a big fetch (many blobs x blob_bytes) on a small grid striding over
    // scattered addresses is the one shape that can cross it, and a crossed timeout is a HARD RECOVERY - a
    // DEVICE LOST with an empty vm_fault.log, which is exactly how the walk was dying (the ring dump's last
    // DISPATCH was this shader at grid 384).  The shader strides by gl_NumWorkGroups, so any grid is correct;
    // size it to the work instead (the loop still handles the remainder).
    const uint64_t units = uint64_t(hcount > 0 ? hcount : 0) * uint64_t(blob_bytes / 16);
    const uint32_t gx = (blocks > 0 && blocks <= 384)
        ? uint32_t(blocks) : uint32_t(std::min<uint64_t>(65535, std::max<uint64_t>(384, (units + 255) / 256)));
    static const bool ft = std::getenv("STRATA_VK_FETCH_TIMING") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    launched("fetch_blobs", dispatch((Stream) stream, module_pipe("fetch_blobs"), &pc, sizeof pc, binds, 4,
                                     groups(gx), grid_local(256)));
    if (ft) {
        gpu::stream_synchronize((Stream) stream);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "vk fetch_blobs: %d blobs x %lld B = %.1f MiB, grid %u, %.1f ms\n", hcount,
                     (long long) blob_bytes, double(hcount > 0 ? hcount : 0) * double(blob_bytes) / 1048576.0, gx,
                     ms);
    }
}

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream, const unsigned long long* dst2) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, dst2, 0);
}

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr, 0);
}

}  // namespace strata::kernels
