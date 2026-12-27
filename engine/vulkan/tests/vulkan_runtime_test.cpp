// engine/vulkan/tests/vulkan_runtime_test.cpp - the runtime model itself on a real device.
//
// vk_smoke.cpp asks "are the numbers right"; this asks "is the RUNTIME honest": the fake device-pointer
// space, the copy paths, pinned host memory, streams, events and graph capture behave the way the host
// code assumes, including every refusal (an interior free, a non-word copy offset, a 2-D copy) that must
// be a loud error and never a silent approximation.  SKIPs with 77 where there is no AMD/RADV device.
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"

using namespace strata::gpu;
using namespace strata::gpu::vulkan;

static int g_fail = 0;
static int g_checks = 0;
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                        \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)
#define CHECK_OK(expr)                                                                          \
    do {                                                                                        \
        ++g_checks;                                                                             \
        const Error e_ = (expr);                                                                \
        if (e_ != kSuccess) {                                                                   \
            std::printf("FAIL %s:%d  %s -> Error %d\n", __FILE__, __LINE__, #expr, int(e_));   \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)
#define CHECK_ERR(expr, want)                                                                   \
    do {                                                                                        \
        ++g_checks;                                                                             \
        const Error e_ = (expr);                                                                \
        if (e_ != (want)) {                                                                     \
            std::printf("FAIL %s:%d  %s -> Error %d, want %d\n", __FILE__, __LINE__, #expr,    \
                        int(e_), int(want));                                                    \
            ++g_fail;                                                                           \
        }                                                                                       \
    } while (0)

// The whole point of the PROT_NONE VA hole: a CPU read of a device pointer must fault, not read garbage.
// Checked in a child so the test process survives its own success.
static bool deref_faults(void* p) {
    fflush(nullptr);
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        volatile int v = *static_cast<volatile int*>(p);   // must SIGSEGV
        (void) v;
        _exit(0);                                          // surviving would be the bug
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV;
}

static void host_fn_flag(void* arg) { *static_cast<int*>(arg) = 42; }

int main() {
    setenv("STRATA_VK_GTT_CHUNK_MIB", "128", 0);   // chunk boundaries inside the back_with_gtt test's 384 MiB range
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vulkan_runtime_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;   // ctest SKIP_RESULT
    }
    std::printf("vulkan_runtime_test: on \"%s\" (%s)\n", device_vendor_name(), device_render_node());

    // ---- device facts --------------------------------------------------------------------------------------
    {
        int dev = -1;
        CHECK_OK(get_device(&dev));
        CHECK(dev >= 0);
        DeviceProp prop{};
        CHECK_OK(get_device_properties(&prop, dev));
        CHECK(std::strlen(prop.name) > 0);
        CHECK(prop.warpSize == 32);
        CHECK(prop.totalGlobalMem >= (size_t(1) << 30));
        int sc = -1;
        CHECK_OK(device_sm_count(&sc, dev));
        CHECK(sc > 0);   // the CU table must yield a count for a selected card
        int clk = 0;
        CHECK_ERR(device_clock_khz(&clk, dev), kErrorUnsupported);   // generate.cpp has its own fallback
        int v = -1;
        CHECK_OK(device_can_access_peer(&v, dev, dev));   // single-device model: never able
        CHECK(v == 0);
        CHECK(caps().unified_memory == false);
    }

    // ---- mem_get_info: sane numbers, free <= total ----------------------------------------------------------
    {
        size_t free_b = 0, total_b = 0;
        CHECK_OK(mem_get_info(&free_b, &total_b));
        CHECK(total_b >= (size_t(1) << 30));
        CHECK(free_b <= total_b);
    }

    // ---- a blocking copy's cost, and the registered-host-region trap -----------------------------------------
    //
    // The expert cache fill is thousands of blocking host-to-device copies of one expert blob, and on an RX 6900 XT it
    // ran at 4 MB/s.  The cost was not the transfer: vkQueueSubmit itself was 435 ms per
    // 2 MB copy, because RADV charges every submit for each ImportedHost memory range the device holds - measured
    // at 33 ms per copy beside a 2 GiB registered range, 104 ms at 8 GiB and 274 ms at 24 GiB, against 1.0 ms
    // from plain host memory.  The engine registers its 46.84 GiB expert arena and then only copies out of it, so
    // the runtime now imports a host range on its first kernel bind (ensure_host_shadow) and not at registration.
    //
    // The copies are printed, and one relative check guards the fix: copying from a registered-but-never-bound
    // region must not cost much more than copying from a plain vector.  The comparison is against this machine in
    // this process, so it is not a performance claim; before the fix the ratio here was ~33x.
    {
        const size_t blob = 2662400;   // 2.66 MB, the flagship pack's largest expert blob
        std::vector<unsigned char> host(blob);
        for (size_t i = 0; i < blob; i += 64) host[i] = static_cast<unsigned char>(i / 64);
        void* dev = nullptr;
        CHECK_OK(malloc_device_raw(&dev, blob));
        auto per_copy_ms = [&](const void* src, int reps) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) CHECK_OK(memcpy_sync(dev, src, blob, kHostToDevice));
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        };
        const double plain_ms = per_copy_ms(host.data(), 16);
        std::printf("vulkan_runtime_test: blocking H2D %.2f MB from plain host memory: %.1f MB/s (%.2f ms/copy)\n",
                    double(blob) / 1e6, double(blob) / 1e6 / (plain_ms / 1e3), plain_ms);
        void* hreg = nullptr;
        if (host_alloc_raw(&hreg, size_t(2) << 30, 0) == kSuccess) {   // 2 GiB, registered, never bound to a kernel
            std::memset(hreg, 7, size_t(2) << 30);
            const double reg_ms = per_copy_ms(hreg, 8);
            std::printf("vulkan_runtime_test: blocking H2D %.2f MB from inside a 2 GiB registered host region: "
                        "%.1f MB/s (%.2f ms/copy, %.1fx plain)\n",
                        double(blob) / 1e6, double(blob) / 1e6 / (reg_ms / 1e3), reg_ms, reg_ms / plain_ms);
            CHECK(reg_ms <= 12.0 * plain_ms);   // an eagerly imported range cost 33x here
            CHECK_OK(free_host(hreg));
        }
        CHECK_OK(free_device(dev));
    }

    // ---- the device-pointer model --------------------------------------------------------------------------
    {
        void* p = nullptr;
        CHECK_OK(malloc_device_raw(&p, 4096));
        CHECK(p != nullptr);
        CHECK_ERR(free_device(reinterpret_cast<char*>(p) + 2049), kErrorInvalidValue);   // interior, not word-aligned
        CHECK_ERR(free_device(reinterpret_cast<char*>(p) + 1024), kErrorInvalidValue);   // interior, aligned: still refused
        CHECK(host_view(p) == nullptr);   // a device allocation has no CPU view

        // copies at interior word-aligned offsets resolve to the owning buffer (DeviceArena does this)
        std::vector<float> up(64), down(64, 0.0f);
        for (int i = 0; i < 64; ++i) up[i] = float(i) * 0.5f;
        CHECK_OK(memcpy_sync(static_cast<char*>(p) + 256, up.data(), up.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(down.data(), static_cast<char*>(p) + 256, down.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(down.data(), up.data(), up.size() * 4) == 0);

        // a non-word offset is refused loudly, never approximated
        CHECK_ERR(memcpy_sync(static_cast<char*>(p) + 257, up.data(), 8, kHostToDevice), kErrorInvalidValue);

        CHECK(deref_faults(p));   // SIGSEGV in a child: the anti-alias promise

        CHECK_OK(free_device(p));
        CHECK_ERR(free_device(p), kErrorInvalidValue);   // double free is an error, not a use-after-free
    }

    // ---- pinned host memory: identity pointer, CPU-visible, copyable, memset-able ---------------------------
    {
        void* h = nullptr;
        CHECK_OK(host_alloc_raw(&h, 4096, kHostAllocMapped));
        CHECK(h != nullptr);
        std::vector<float> up(100);
        for (int i = 0; i < 100; ++i) up[i] = float(i);
        std::memcpy(h, up.data(), up.size() * 4);   // the CPU address is the CUDA-visible address

        void* d = nullptr;
        CHECK_OK(malloc_device_raw(&d, 4096));
        CHECK_OK(memcpy_sync(d, h, up.size() * 4, kHostToDevice));   // from pinned memory
        CHECK_OK(memcpy_sync(static_cast<char*>(h) + 1024, d, up.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(static_cast<char*>(h) + 1024, up.data(), up.size() * 4) == 0);
        CHECK_OK(memset_device(static_cast<char*>(h) + 1024, 0x5A, 256));   // CUDA memsets pinned memory too
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && static_cast<unsigned char*>(h)[1024 + i] == 0x5A;
        CHECK(ok);

        void* dev_alias = nullptr;
        CHECK_OK(host_device_pointer_raw(&dev_alias, h));
        CHECK(dev_alias == h);   // identity: one address, both sides (like pinned CUDA memory)

        CHECK_OK(free_device(h));   // a host base routed to free_device follows the CUDA convention here
        CHECK_OK(free_device(d));

        // host_register over ordinary memory: tracked, copyable; unregister must not fault
        std::vector<float> reg(1000, 3.25f);
        CHECK_OK(host_register(reg.data(), reg.size() * 4, kHostRegisterMapped));
        void* d2 = nullptr;
        CHECK_OK(malloc_device_raw(&d2, reg.size() * 4));
        CHECK_OK(memcpy_sync(d2, reg.data(), reg.size() * 4, kHostToDevice));
        std::vector<float> back(1000, 0.0f);
        CHECK_OK(memcpy_sync(back.data(), d2, reg.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(back.data(), reg.data(), reg.size() * 4) == 0);
        CHECK_OK(host_unregister(reg.data()));
        CHECK_ERR(host_unregister(reg.data()), kErrorInvalidValue);   // unregistering twice is an error
        CHECK_OK(free_device(d2));
    }

    // ---- a large untouched registration is backed by driver memory in place (back_with_gtt) -------------------
    // The chunk size is 128 MiB here (STRATA_VK_GTT_CHUNK_MIB, set at the top of main), so a 384 MiB range has two
    // chunk boundaries inside it: copies across them, the CPU view, and unregistering (the caller's bytes come back
    // in ordinary memory at the same address) are checked.  Whether the driver took the range is printed: without
    // VK_EXT_map_memory_placed the range keeps the staged model and every check still holds.
    {
        const size_t bytes = size_t(384) << 20, chunk = size_t(128) << 20;
        void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(m != MAP_FAILED);
        CHECK_OK(host_register(m, bytes, kHostRegisterMapped | kHostRegisterPortable));
        bool driver_backed = false;
        if (std::FILE* f = std::fopen("/proc/self/maps", "r")) {
            char line[512];
            while (std::fgets(line, sizeof line, f)) {
                unsigned long long lo = 0, hi = 0;
                if (std::sscanf(line, "%llx-%llx", &lo, &hi) == 2 && lo <= (unsigned long long) (uintptr_t) m &&
                    hi > (unsigned long long) (uintptr_t) m && std::strstr(line, "/dev/dri") != nullptr)
                    driver_backed = true;
            }
            std::fclose(f);
        }
        std::printf("vulkan_runtime_test: a 384 MiB untouched registration is %s\n",
                    driver_backed ? "backed by driver memory in place" : "NOT driver-backed (staged copies)");
        unsigned char* b = static_cast<unsigned char*>(m);
        const size_t span = size_t(1) << 20;
        const size_t src_at = chunk - span / 2, dst_at = 2 * chunk - span / 4;   // each crosses a boundary
        for (size_t i = 0; i < span; ++i) b[src_at + i] = static_cast<unsigned char>((i * 131u + 7u) & 0xFF);
        void* d = nullptr;
        CHECK_OK(malloc_device_raw(&d, span));
        CHECK_OK(memcpy_sync(d, b + src_at, span, kHostToDevice));
        CHECK_OK(memcpy_sync(b + dst_at, d, span, kDeviceToHost));
        CHECK(std::memcmp(b + dst_at, b + src_at, span) == 0);
        // async copies on a stream, then the CPU reads after the sync (CUDA's rule for pinned memory)
        Stream st = nullptr;
        CHECK_OK(stream_create(&st, kStreamNonBlocking));
        CHECK_OK(memset_device(b + 4096, 0, span));
        CHECK_OK(memcpy_async(b + 4096, d, span, kDeviceToHost, st));
        CHECK_OK(stream_synchronize(st));
        CHECK(std::memcmp(b + 4096, b + src_at, span) == 0);
        CHECK_OK(stream_destroy(st));
        CHECK_OK(host_unregister(m));
        CHECK(std::memcmp(b + dst_at, b + src_at, span) == 0);   // the bytes survive the unregister
        CHECK(b[3 * chunk - 1] == 0);
        b[bytes - 1] = 1;                                           // and the range is still ordinary writable memory
        CHECK_OK(free_device(d));
        CHECK(munmap(m, bytes) == 0);
    }

    // ---- unsupported corners report, never guess -------------------------------------------------------------
    {
        void* a = nullptr; void* b = nullptr;
        CHECK_OK(malloc_device_raw(&a, 1024));
        CHECK_OK(malloc_device_raw(&b, 1024));
        CHECK_OK(memcpy_2d_async(a, 64, b, 64, 32, 8, kDeviceToDevice));   // rows between device buffers
        CHECK_ERR(memcpy_2d_async(a, 16, b, 64, 32, 8, kDeviceToDevice), kErrorInvalidValue);   // wider than its pitch
        CHECK_OK(memcpy_peer_async(a, 0, b, 0, 64));   // same-device peer spelling behaves as a plain copy
        CHECK_ERR(memcpy_peer_async(a, 0, b, 8, 64), kErrorUnsupported);   // a card past the last slot is never there
        CHECK_OK(free_device(a));
        CHECK_OK(free_device(b));
    }

    // ---- two streams: ordered per stream, work lands independently ------------------------------------------
    {
        std::string err;
        Pipeline p = pipeline_for("subgroup_reduce", err);
        CHECK(p != nullptr);
        const int rows = 8, cols = 40;
        std::vector<float> src(size_t(rows) * cols);
        for (size_t i = 0; i < src.size(); ++i) src[i] = float(i % 17) - 8.0f;
        void* ds = nullptr; void* d1 = nullptr; void* d2 = nullptr;
        CHECK_OK(malloc_device_raw(&ds, src.size() * 4));
        CHECK_OK(malloc_device_raw(&d1, size_t(rows) * 4));
        CHECK_OK(malloc_device_raw(&d2, size_t(rows) * 4));
        CHECK_OK(memcpy_sync(ds, src.data(), src.size() * 4, kHostToDevice));

        Stream s1 = nullptr, s2 = nullptr;
        CHECK_OK(stream_create(&s1, kStreamNonBlocking));
        CHECK_OK(stream_create(&s2, kStreamNonBlocking));
        const int pc[2] = {rows, cols};
        const void* binds_a[2] = {ds, d1};
        CHECK_OK(dispatch(s1, p, pc, sizeof pc, binds_a, 2, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
        int flag = 0;
        CHECK_OK(launch_host_func(s2, host_fn_flag, &flag));
        CHECK_OK(memset_async(d2, 0, size_t(rows) * 4, s2));
        CHECK_OK(stream_synchronize(s1));
        CHECK_OK(stream_synchronize(s2));
        CHECK_OK(stream_query(s1));   // after a synchronize, query reports idle
        CHECK(flag == 42);
        const void* binds_b[2] = {ds, d2};
        CHECK_OK(dispatch(s2, p, pc, sizeof pc, binds_b, 2, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
        CHECK_OK(stream_synchronize(s2));
        std::vector<float> o1(size_t(rows), 0.0f), o2(size_t(rows), -1.0f);
        CHECK_OK(memcpy_sync(o1.data(), d1, size_t(rows) * 4, kDeviceToHost));
        CHECK_OK(memcpy_sync(o2.data(), d2, size_t(rows) * 4, kDeviceToHost));
        bool same = true;
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += double(src[size_t(r) * cols + c]);
            same = same && std::fabs(double(o1[r]) - acc) < 1e-3 * std::max(1.0, std::fabs(acc));
            same = same && std::fabs(double(o2[r]) - acc) < 1e-3 * std::max(1.0, std::fabs(acc));
        }
        CHECK(same);
        CHECK_OK(stream_destroy(s1));
        CHECK_OK(stream_destroy(s2));

        // ---- events: record / wait / elapsed ------------------------------------------------------------------
        Event e1 = nullptr, e2 = nullptr;
        CHECK_OK(event_create(&e1));
        CHECK_OK(event_create(&e2, kEventDisableTiming));
        Stream s3 = nullptr;
        CHECK_OK(stream_create(&s3, 0));
        CHECK_OK(event_record(e1, s3));
        void* d3 = nullptr;
        CHECK_OK(malloc_device_raw(&d3, size_t(rows) * 4));
        const void* binds[2] = {ds, d3};
        CHECK_OK(dispatch(s3, p, pc, sizeof pc, binds, 2, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
        CHECK_OK(event_record(e2, s3));
        CHECK_OK(event_synchronize(e2));
        CHECK_OK(event_query(e2));
        CHECK_OK(stream_wait_event(nullptr, e2));   // default stream ordered after the recorded work
        std::vector<float> o3(size_t(rows), 0.0f);
        CHECK_OK(memcpy_sync(o3.data(), d3, size_t(rows) * 4, kDeviceToHost));
        double acc = 0.0;
        for (int c = 0; c < cols; ++c) acc += double(src[c]);
        CHECK(std::fabs(double(o3[0]) - acc) < 1e-3 * std::max(1.0, std::fabs(acc)));
        float ms = -1.0f;
        CHECK(event_elapsed_ms(&ms, e1, e2) == kSuccess ? ms >= 0.0f : true);   // timing off e2 is allowed to refuse
        CHECK_OK(event_destroy(e1));
        CHECK_OK(event_destroy(e2));
        CHECK_OK(stream_destroy(s3));
        CHECK_OK(free_device(d3));
    }

    // ---- graphs: capture, instantiate, launch, verify (the CUDA graph rule the engine relies on) --------------
    {
        std::string err;
        Pipeline p = pipeline_for("subgroup_reduce", err);
        CHECK(p != nullptr);
        const int rows = 4, cols = 32;
        std::vector<float> src(size_t(rows) * cols);
        for (size_t i = 0; i < src.size(); ++i) src[i] = float((i * i) % 13) * 0.25f;
        void* ds = nullptr; void* dout = nullptr;
        CHECK_OK(malloc_device_raw(&ds, src.size() * 4));
        CHECK_OK(malloc_device_raw(&dout, size_t(rows) * 4));
        CHECK_OK(memcpy_sync(ds, src.data(), src.size() * 4, kHostToDevice));
        CHECK_OK(memset_device(dout, 0, size_t(rows) * 4));   // zero so a no-op launch would show

        Stream cap = nullptr;
        CHECK_OK(stream_create(&cap, 0));
        const int pc[2] = {rows, cols};
        const void* binds[2] = {ds, dout};

        CHECK_OK(begin_capture(cap));
        CHECK_OK(dispatch(cap, p, pc, sizeof pc, binds, 2, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
        Graph g = nullptr;
        CHECK_OK(end_capture(cap, &g));
        CHECK(g != nullptr);
        size_t nodes = 0;
        CHECK_OK(graph_node_count(g, &nodes));
        CHECK(nodes == 1);
        GraphExec x = nullptr;
        CHECK_OK(graph_instantiate(&x, g));
        CHECK_OK(graph_upload(x, nullptr));
        CHECK_OK(graph_launch(x, cap));
        CHECK_OK(stream_synchronize(cap));
        std::vector<float> got(size_t(rows), 0.0f);
        CHECK_OK(memcpy_sync(got.data(), dout, size_t(rows) * 4, kDeviceToHost));
        bool ok = true;
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += double(src[size_t(r) * cols + c]);
            ok = ok && std::fabs(double(got[r]) - acc) < 1e-3 * std::max(1.0, std::fabs(acc));
        }
        CHECK(ok);
        // Launched again it is one submit of the kept recording (STRATA_VK_PREREC): it reads the inputs as they
        // are NOW.  A free anywhere moves the runtime's free generation, and the next launch records it again.
        auto sums_ok = [&](float scale) {
            std::vector<float> out(size_t(rows), 0.0f);
            CHECK_OK(memcpy_sync(out.data(), dout, size_t(rows) * 4, kDeviceToHost));
            bool good = true;
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) acc += double(src[size_t(r) * cols + c]) * scale;
                good = good && std::fabs(double(out[r]) - acc) < 1e-3 * std::max(1.0, std::fabs(acc));
            }
            return good;
        };
        {
            std::vector<float> src2(src.size());
            for (size_t i = 0; i < src.size(); ++i) src2[i] = src[i] * 2.0f;
            CHECK_OK(memcpy_sync(ds, src2.data(), src2.size() * 4, kHostToDevice));
            CHECK_OK(memset_device(dout, 0, size_t(rows) * 4));
            const uint64_t rec0 = stats().graph_recordings;
            CHECK_OK(graph_launch(x, cap));
            CHECK_OK(stream_synchronize(cap));
            CHECK(sums_ok(2.0f));
            CHECK(stats().graph_recordings == rec0);   // the kept recording, not a new one
            void* tmp = nullptr;
            CHECK_OK(malloc_device_raw(&tmp, 4096));
            CHECK_OK(free_device(tmp));
            CHECK_OK(memset_device(dout, 0, size_t(rows) * 4));
            CHECK_OK(graph_launch(x, cap));
            CHECK_OK(stream_synchronize(cap));
            CHECK(sums_ok(2.0f));
            const char* pre = std::getenv("STRATA_VK_PREREC");
            if (!(pre && pre[0] == '0')) CHECK(stats().graph_recordings == rec0 + 1);   // recorded again after the free
        }
        CHECK_OK(graph_destroy(g));
        CHECK_OK(graph_exec_destroy(x));

        // a two-node graph (dispatch + host function) captures and replays
        int flag = 0;
        CHECK_OK(begin_capture(cap));
        CHECK_OK(dispatch(cap, p, pc, sizeof pc, binds, 2, Grid{uint32_t(rows), 1, 1}, Grid{32, 1, 1}));
        CHECK_OK(launch_host_func(cap, host_fn_flag, &flag));
        CHECK_OK(end_capture(cap, &g));
        CHECK_OK(graph_instantiate(&x, g));
        flag = 0;   // the replay must set it again
        CHECK_OK(graph_launch(x, cap));
        CHECK_OK(stream_synchronize(cap));
        CHECK_OK(graph_node_count(g, &nodes));
        CHECK(nodes == 2);
        CHECK(flag == 42);
        CHECK_OK(graph_destroy(g));
        CHECK_OK(graph_exec_destroy(x));

        // CUDA's cross-stream capture: a stream that waits on an event recorded in an open capture JOINS it, so
        // what it enqueues is in the graph (replayed) and is not run at capture time; the capture stream's work
        // after waiting on the joined stream's event comes after it.  The verify window's shared expert runs on
        // such a stream (STRATA_SH_STREAM): until 2026-12-05 it ran once at capture and never in a replay.
        {
            Stream side = nullptr;
            Event efork = nullptr, ejoin = nullptr;
            CHECK_OK(stream_create(&side, kStreamNonBlocking));
            CHECK_OK(event_create(&efork));
            CHECK_OK(event_create(&ejoin));
            void* da = nullptr;
            void* db = nullptr;
            CHECK_OK(malloc_device_raw(&da, 64));
            CHECK_OK(malloc_device_raw(&db, 64));
            CHECK(da && db);
            if (side && efork && ejoin && da && db) {
                CHECK_OK(memset_device(da, 0, 64));
                CHECK_OK(memset_device(db, 0, 64));
                int side_flag = 0;
                CHECK_OK(begin_capture(cap));
                CHECK_OK(event_record(efork, cap));
                CHECK_OK(stream_wait_event(side, efork));   // the side stream joins the capture here
                CHECK_OK(memset_async(da, 0x11, 64, side));
                CHECK_OK(launch_host_func(side, host_fn_flag, &side_flag));
                CHECK_OK(event_record(ejoin, side));
                CHECK_OK(stream_wait_event(cap, ejoin));    // and the capture stream waits for its work
                CHECK_OK(memcpy_async(db, da, 64, kDeviceToDevice, cap));
                CHECK_OK(end_capture(cap, &g));
                CHECK_OK(stream_synchronize(side));
                unsigned char at_capture[64] = {};
                CHECK_OK(memcpy_sync(at_capture, da, 64, kDeviceToHost));
                ++g_checks;
                const bool not_eager = at_capture[0] == 0 && side_flag == 0;
                std::printf("vulkan_runtime_test: the joined stream's work at capture time: %s\n",
                            not_eager ? "recorded, not run" : "*** RUN EAGERLY ***");
                if (!not_eager) ++g_fail;
                CHECK_OK(graph_instantiate(&x, g));
                CHECK_OK(graph_launch(x, cap));
                CHECK_OK(stream_synchronize(cap));
                unsigned char ga[64] = {}, gb[64] = {};
                CHECK_OK(memcpy_sync(ga, da, 64, kDeviceToHost));
                CHECK_OK(memcpy_sync(gb, db, 64, kDeviceToHost));
                bool replayed = side_flag == 42;
                for (int i = 0; i < 64; ++i) replayed = replayed && ga[i] == 0x11 && gb[i] == 0x11;
                ++g_checks;
                std::printf("vulkan_runtime_test: cross-stream capture replay: %s\n",
                            replayed ? "the joined stream's work ran, in order before the join"
                                     : "*** MISSING OR OUT OF ORDER ***");
                if (!replayed) ++g_fail;
                // and the side stream left the capture with it: its next work runs now
                CHECK_OK(memset_async(da, 0x22, 64, side));
                CHECK_OK(stream_synchronize(side));
                CHECK_OK(memcpy_sync(ga, da, 64, kDeviceToHost));
                CHECK(ga[0] == 0x22);
                CHECK_OK(graph_destroy(g));
                CHECK_OK(graph_exec_destroy(x));
            }
            if (da) free_device(da);
            if (db) free_device(db);
            if (efork) CHECK_OK(event_destroy(efork));
            if (ejoin) CHECK_OK(event_destroy(ejoin));
            if (side) CHECK_OK(stream_destroy(side));
        }
        CHECK_OK(stream_destroy(cap));
        free_device(ds); free_device(dout);
    }

    const Stats st = stats();
    std::printf("vulkan_runtime_test: stats dispatches=%llu submits=%llu copies=%llu syncs=%llu replays=%llu\n",
                (unsigned long long) st.dispatches, (unsigned long long) st.submits,
                (unsigned long long) st.copies, (unsigned long long) st.host_syncs,
                (unsigned long long) st.graph_replays);
    CHECK(st.graph_replays >= 2);

    if (g_fail) {
        std::printf("vulkan_runtime_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("vulkan_runtime_test: %d checks passed\n", g_checks);
    return 0;
}
