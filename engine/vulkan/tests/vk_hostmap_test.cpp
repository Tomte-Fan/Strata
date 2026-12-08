// engine/vulkan/tests/vk_hostmap_test.cpp - the measurement behind the verify window's hand-off waits: does a shader
// READ a live write to mapped host memory?
//
//   mode 0  copy  the CPU writes the word, the GPU copies it out: does the GPU see the value at all, and does it
//                 see a SECOND value written with no new upload in between (i.e. is the mapping aliased, not a
//                 snapshot)?
//   mode 1  spin  the dispatch is submitted, the CPU raises the word from another thread while the GPU polls: the
//                 probe reports whether it saw the raise and how many reads it took.  BOUNDED by the push constant,
//                 so a mapping that does not alias reports "not reached" instead of hanging the queue.
//
// MEASURED, and deliberately NOT a ctest case:
//
//   copy  mode 0 PASSES on both cards: the GPU reads 0x11, then 0x22 after a second host write with no re-upload in
//         between - the mapped import is an ALIAS of the host pages, not a snapshot.  That is the half the doorbell
//         already relies on for its stores, confirmed for loads.
//   spin  mode 1 is INCONCLUSIVE: the shader reports the `cap` push field as 0 even though the host passes
//         40000000, so the loop may never have polled at all, and the "raise not seen" line proves nothing.  The
//         candidate causes are the push fields after the first not arriving (a real port bug, which the doorbell
//         would also hit) or this probe's own plumbing; the cheap disambiguation is to encode `cap` into an
//         existing output word.  Until then the hand-off waits stay stubs: a spinning dispatch is implementable
//         ONLY if a poll sees the CPU's write, and that is not established.
//
// SKIPs with 77 where there is no AMD/RADV Vulkan device.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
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

namespace {

struct PcProbe {
    int32_t mode;
    uint32_t want, cap, pad;
};
static_assert(sizeof(PcProbe) == 16, "hostmap_probe.comp's push block");

Pipeline probe_pipe() {
    static Pipeline p = nullptr;
    if (p != nullptr) return p;
    for (int i = 0; i < shader_count(); ++i) {
        if (std::strcmp(shader_info(i).name, "hostmap_probe") != 0) continue;
        std::string err;
        p = pipeline_module(i, err);
        if (!p) {
            std::printf("FAIL probe pipeline: %s\n", err.c_str());
            std::exit(1);
        }
        break;
    }
    return p;
}

void run_probe(PcProbe pc, void* flag, void* out, Stream s) {
    const void* binds[2] = {flag, out};
    const Error e = dispatch(s, probe_pipe(), &pc, sizeof pc, binds, 2, Grid{1, 1, 1}, Grid{1, 1, 1});
    if (e != kSuccess) {
        std::printf("FAIL probe dispatch -> %d\n", int(e));
        ++g_fail;
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_hostmap_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;
    }
    std::printf("vk_hostmap_test: device \"%s\" on %s\n", device_vendor_name(), device_render_node());

    Stream stream = nullptr;
    CHECK_OK(stream_create(&stream));
    uint32_t* h_flag = nullptr;
    uint32_t* h_out = nullptr;
    CHECK_OK(host_alloc(&h_flag, 4, kHostAllocMapped));
    CHECK_OK(host_alloc(&h_out, 32, kHostAllocMapped));
    if (h_flag && h_out) {
        *h_flag = 0x11u;
        *h_out = 0u;
        run_probe(PcProbe{0, 0u, 0u, 0u}, h_flag, h_out, stream);
        CHECK_OK(stream_synchronize(stream));
        ++g_checks;
        std::printf("vk_hostmap_test: copy, first value: GPU read %#x, CPU wrote 0x11 %s\n", *h_out,
                    *h_out == 0x11u ? "ok" : "*** STALE ***");
        if (*h_out != 0x11u) ++g_fail;

        // a second value with NO new upload: a snapshot would report the first
        *h_flag = 0x22u;
        *h_out = 0u;
        run_probe(PcProbe{0, 0u, 0u, 0u}, h_flag, h_out, stream);
        CHECK_OK(stream_synchronize(stream));
        ++g_checks;
        std::printf("vk_hostmap_test: copy, second value: GPU read %#x, CPU wrote 0x22 %s\n", *h_out,
                    *h_out == 0x22u ? "ok" : "*** STALE (the mapping is a snapshot) ***");
        if (*h_out != 0x22u) ++g_fail;

        // the spin: submitted, then raised from another thread while the GPU polls
        *h_flag = 0u;
        for (int i = 0; i < 8; ++i) h_out[i] = 0u;   // every word the probe may write is cleared first
        run_probe(PcProbe{1, 0x33u, 40000000u, 0x5A5A5A5Au}, h_flag, h_out, stream);
        const auto t0 = std::chrono::steady_clock::now();
        std::thread raiser([]() {});
        raiser.join();
        std::thread later([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            *reinterpret_cast<volatile uint32_t*>(h_flag) = 0x33u;
        });
        CHECK_OK(stream_synchronize(stream));
        later.join();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++g_checks;
        // v[2]: 7 = the shader sees a non-zero `cap`, 9 = it sees zero; v[3] = cap, v[4] = want, as the shader
        // reads them; v[0] = the last value it polled, v[1] = the polls it counted
        std::printf("vk_hostmap_test: push reaches the shader: %s (cap %u, want %u) | poll: last 0x%x, %u reads "
                    "after %.1f ms\n",
                    h_out[2] == 7u ? "YES" : h_out[2] == 9u ? "*** NO: cap is 0 in the shader ***" : "???",
                    h_out[3], h_out[4], h_out[0], h_out[1], ms);
        const bool push_ok = h_out[2] == 7u && h_out[3] == 40000000u && h_out[4] == 0x33u;
        const bool raise_seen = h_out[0] == 0x33u;
        ++g_checks;
        std::printf("vk_hostmap_test: spin arm: %s\n",
                    !push_ok ? "INCONCLUSIVE (the push did not arrive)" : raise_seen ? "a poll SAW the CPU's write" : "*** the poll did NOT see it ***");
        if (push_ok && !raise_seen) ++g_fail;
    }
    CHECK_OK(stream_destroy(stream));
    if (h_flag) CHECK_OK(free_host(h_flag));
    if (h_out) CHECK_OK(free_host(h_out));
    std::printf("vk_hostmap_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
