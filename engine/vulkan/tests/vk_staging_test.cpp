// engine/vulkan/tests/vk_staging_test.cpp - the weight-staging seams on a real device.
//
// Every seam here is the engine's own host function (engine/staging.cpp, engine/cvec.cpp) called the way
// verify.cpp and the token graph call it: pinned host src, device dst, device flags and hit lists, and the
// doorbell variants get their REAL async procedure - dispatch, force the submit with one more stream op,
// sleep, poke the pinned flag from the CPU, then synchronize.  A spin that never sees the flag hangs into
// the ctest TIMEOUT instead of passing quietly.  The copies compare byte-for-byte; the control vector's
// fma/add tree compares bit-exactly against an ordered CPU replica (lane partials, then the two butterfly
// stages in the kernel's exact order), and only its sigmoid gate compares with a tolerance, because CUDA's
// __expf and Vulkan's exp2 are the two backends' hardware approximations, not one shared function.
// SKIPs with 77 where there is no AMD/RADV device.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/gpu/runtime.hpp"
#include "strata/gpu/vulkan.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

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

// A device u32/i32 written from the CPU (the verify pass' GPU-written flags are set here directly).
static void* dev_u32(uint32_t v) {
    void* p = nullptr;
    CHECK_OK(malloc_device_raw(&p, 16));
    CHECK_OK(memcpy_sync(p, &v, 4, kHostToDevice));
    return p;
}

// The engine's seams run on the default stream; synchronize it after every launch before reading back.
static void sync_default() { CHECK_OK(stream_synchronize(nullptr)); }

// Force the dispatches queued on the default stream onto the GPU WITHOUT waiting, so a doorbell kernel is
// really spinning while the CPU sleeps: one small async copy on the same stream submits the batch.
static void force_submit(void* scratch_dev, const void* pinned_src) {
    CHECK_OK(memcpy_async(scratch_dev, pinned_src, 16, kHostToDevice, nullptr));
}

static void sleep_ms(int ms) { usleep(long(ms) * 1000); }

// ---- the cvec CPU replica, in the kernel's exact evaluation order -----------------------------------------
// Block (c, t): lane l's partial fma chain over d = l + k*256, then the width-32 xor butterfly (lane 0's
// tree), then subgroup 0's butterfly over the 8 partials with lanes >= 8 as 0.0, then * s.  Reads all of
// the row before writing any of it (the CUDA register staging).
static float butterfly32(const float a[32]) {
    float acc[32], tmp[32];
    std::memcpy(acc, a, sizeof acc);
    for (int o = 16; o > 0; o >>= 1) {
        for (int i = 0; i < 32; ++i) tmp[i] = acc[i] + acc[i ^ o];
        std::memcpy(acc, tmp, sizeof acc);
    }
    return acc[0];
}

static void replica_cvec(std::vector<float>& R, const std::vector<float>& dir, float s, int mode, long long layer,
                         int n, int hc, int T, long long r_ld, const std::vector<float>* bo, long long bo_ld,
                         const std::vector<float>* inj, long long inj_ld, bool write) {
    const bool steer = s != 0.0f;
    std::vector<float> row;
    row.resize(size_t(n));
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < hc; ++c) {
            const long long rb = (long long)(t) * r_ld + (long long)(c) * n;
            float w = 0.0f;
            if (write) {
                const float x = (*inj)[size_t(t) * size_t(inj_ld) + size_t(c)] / float(hc);
                w = 1.0f / (1.0f + std::exp2(-x * 1.4426950408889634f)) * 2.0f;
            }
            for (int d = 0; d < n; ++d) {
                float xv = R[size_t(rb) + size_t(d)];
                if (write) xv = std::fmaf((*bo)[size_t(t) * size_t(bo_ld) + size_t(d)], w, xv);
                row[size_t(d)] = xv;
            }
            float dot = 0.0f;
            if (steer && mode == 0) {
                float lane[32];
                float part[8];
                for (int j = 0; j < 8; ++j) {
                    for (int l = 0; l < 32; ++l) {
                        float p = 0.0f;
                        for (int k = 0; k < 16; ++k) {
                            const int d = j * 32 + l + k * 256;
                            if (d < n) p = std::fmaf(row[size_t(d)], dir[size_t(layer) * size_t(n) + size_t(d)], p);
                        }
                        lane[l] = p;
                    }
                    part[j] = butterfly32(lane);
                }
                float q[32];
                for (int i = 0; i < 32; ++i) q[i] = i < 8 ? part[i] : 0.0f;
                dot = butterfly32(q) * s;
            }
            for (int d = 0; d < n; ++d) {
                float xv = row[size_t(d)];
                if (steer) xv = mode == 0 ? std::fmaf(-dot, dir[size_t(layer) * size_t(n) + size_t(d)], xv)
                                          : xv + dir[size_t(layer) * size_t(n) + size_t(d)];
                R[size_t(rb) + size_t(d)] = xv;
            }
        }
}

int main() {
    int ndev = 0;
    if (device_count(&ndev) != kSuccess || ndev == 0) {
        std::printf("vk_staging_test: SKIP (no AMD/RADV Vulkan device)\n");
        return 77;   // ctest SKIP_RESULT
    }
    std::printf("vk_staging_test: on \"%s\" (%s)\n", device_vendor_name(), device_render_node());

    // ---- copy_i32_from_mapped: odd n, grid-stride past the 64-block cap, n=1 --------------------------------
    for (long long n : {999ll, 5127ll, 1ll}) {
        const size_t nb = size_t(n);
        void* hs = nullptr; void* hd = nullptr;
        CHECK_OK(host_alloc_raw(&hs, nb * 4 + 16, kHostAllocMapped));
        CHECK_OK(malloc_device_raw(&hd, nb * 4 + 16));
        std::vector<int32_t> up;
        up.resize(nb);
        for (long long i = 0; i < n; ++i) up[size_t(i)] = int32_t(i * 31 - 777);
        std::memcpy(hs, up.data(), nb * 4);
        strata::kernels::copy_i32_from_mapped((int32_t*) hd, (const int32_t*) hs, n, nullptr);
        sync_default();
        std::vector<int32_t> back(nb, -1);
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        CHECK(back == up);
        free_device(hd);
        free_host(hs);
    }

    // ---- copy_i32_from_mapped_unless: the GPU-computed skip bit decides the whole launch ----------------------
    {
        const long long n = 600;
        const size_t nb = size_t(n);
        void* hs = nullptr; void* hd = nullptr;
        CHECK_OK(host_alloc_raw(&hs, nb * 4, kHostAllocMapped));
        CHECK_OK(malloc_device_raw(&hd, nb * 4));
        std::vector<int32_t> up;
        up.resize(nb);
        for (long long i = 0; i < n; ++i) up[size_t(i)] = int32_t(i + 5);
        std::memcpy(hs, up.data(), nb * 4);
        std::vector<int32_t> pre(nb, int32_t(0x5A5A5A5A));
        CHECK_OK(memcpy_sync(hd, pre.data(), nb * 4, kHostToDevice));

        void* skip_hit = dev_u32(7);
        strata::kernels::copy_i32_from_mapped_unless((int32_t*) hd, (const int32_t*) hs, n, (const uint32_t*) skip_hit,
                                                     7, nullptr);
        sync_default();
        std::vector<int32_t> back(nb, -1);
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        CHECK(back == pre);   // *skip == value: the launch is skipped

        void* skip_go = dev_u32(6);
        strata::kernels::copy_i32_from_mapped_unless((int32_t*) hd, (const int32_t*) hs, n, (const uint32_t*) skip_go,
                                                     7, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        CHECK(back == up);    // *skip != value: the copy runs
        free_device(skip_hit);
        free_device(skip_go);
        free_device(hd);
        free_host(hs);
    }

    // ---- wait_copy_i32_from_mapped: the doorbell.  Spin really happens between submit and the CPU poke. --------
    {
        const long long n = 4096;
        const size_t nb = size_t(n);
        void* flag = nullptr; void* hs = nullptr; void* hd = nullptr; void* scr = nullptr;
        CHECK_OK(host_alloc_raw(&flag, 64, kHostAllocMapped));
        CHECK_OK(host_alloc_raw(&hs, nb * 4, kHostAllocMapped));
        CHECK_OK(malloc_device_raw(&hd, nb * 4));
        CHECK_OK(malloc_device_raw(&scr, 64));
        *static_cast<uint32_t*>(flag) = 0;
        std::vector<int32_t> up;
        up.resize(nb);
        for (long long i = 0; i < n; ++i) up[size_t(i)] = int32_t(i ^ 0x1234);
        std::memcpy(hs, up.data(), nb * 4);
        strata::kernels::wait_copy_i32_from_mapped((const uint32_t*) flag, 9, (int32_t*) hd, (const int32_t*) hs, n,
                                                   nullptr);
        force_submit(scr, hs);   // the spin is live now; the poke below is what ends it
        sleep_ms(200);
        *static_cast<uint32_t*>(flag) = 9;   // the doorbell rings
        sync_default();
        std::vector<int32_t> back(nb, -1);
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        CHECK(back == up);
        free_device(scr);
        free_device(hd);
        free_host(hs);
        free_host(flag);
    }

    // ---- copy_from_mapped + copy_or_zero_from_mapped: the float4 handoff and its zero flag ---------------------
    {
        const long long n = 1024;
        const size_t nb = size_t(n);
        void* hs = nullptr; void* hd = nullptr;
        CHECK_OK(host_alloc_raw(&hs, nb * 4, kHostAllocMapped));
        CHECK_OK(malloc_device_raw(&hd, nb * 4));
        std::vector<float> up;
        up.resize(nb);
        for (long long i = 0; i < n; ++i) up[size_t(i)] = float(i) * 0.25f;
        std::memcpy(hs, up.data(), nb * 4);

        strata::kernels::copy_from_mapped((float*) hd, (const float*) hs, n, nullptr);
        sync_default();
        std::vector<float> back(nb, -1.0f);
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        CHECK(back == up);

        void* skip_zero = dev_u32(3);
        strata::kernels::copy_or_zero_from_mapped((float*) hd, (const float*) hs, n, (const uint32_t*) skip_zero, 3,
                                                  nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        bool all_zero = true;
        for (long long i = 0; i < n; ++i) all_zero &= back[size_t(i)] == 0.0f;
        CHECK(all_zero);   // *skip == value: the window is zeroed, not copied

        void* skip_keep = dev_u32(2);
        strata::kernels::copy_or_zero_from_mapped((float*) hd, (const float*) hs, n, (const uint32_t*) skip_keep, 3,
                                                  nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), hd, nb * 4, kDeviceToHost));
        CHECK(back == up);   // *skip != value: the copy runs
        free_device(skip_zero);
        free_device(skip_keep);
        free_device(hd);
        free_host(hs);
    }

    // ---- copy_rows_from_mapped: hit rows zeroed, the rest copied; _after adds the per-block doorbell -----------
    {
        const long long rows = 5, width = 128;
        const size_t bytes = size_t(rows) * size_t(width) * 4;
        void* hs = nullptr; void* hd = nullptr;
        CHECK_OK(host_alloc_raw(&hs, bytes, kHostAllocMapped));
        CHECK_OK(malloc_device_raw(&hd, bytes));
        std::vector<float> up;
        up.resize(size_t(rows) * size_t(width));
        for (size_t i = 0; i < up.size(); ++i) up[i] = float(i) * 0.125f;
        std::memcpy(hs, up.data(), bytes);
        const int32_t hits[2] = {1, 3};
        void* hdev = nullptr;
        CHECK_OK(malloc_device_raw(&hdev, 64));
        CHECK_OK(memcpy_sync(hdev, hits, sizeof hits, kHostToDevice));
        void* cnt = dev_u32(2);

        strata::kernels::copy_rows_from_mapped((float*) hd, (const float*) hs, rows, width, (const int32_t*) hdev,
                                               (const int32_t*) cnt, nullptr);
        sync_default();
        std::vector<float> back(up.size(), -1.0f);
        CHECK_OK(memcpy_sync(back.data(), hd, bytes, kDeviceToHost));
        for (long long r = 0; r < rows; ++r) {
            const size_t o = size_t(r) * size_t(width);
            if (r == 1 || r == 3) {
                bool zeroed = true;
                for (long long i = 0; i < width; ++i) zeroed &= back[o + size_t(i)] == 0.0f;
                CHECK(zeroed);                       // hit row: zeroed
            } else {
                bool same = true;
                for (long long i = 0; i < width; ++i) same &= back[o + size_t(i)] == up[o + size_t(i)];
                CHECK(same);                         // clean row: copied
            }
        }

        void* flag = nullptr; void* scr = nullptr;
        CHECK_OK(host_alloc_raw(&flag, 64, kHostAllocMapped));
        CHECK_OK(malloc_device_raw(&scr, 64));
        *static_cast<uint32_t*>(flag) = 0;
        strata::kernels::copy_rows_from_mapped_after((const uint32_t*) flag, 4, (float*) hd, (const float*) hs, rows,
                                                     width, (const int32_t*) hdev, (const int32_t*) cnt, nullptr);
        force_submit(scr, hs);
        sleep_ms(200);
        *static_cast<uint32_t*>(flag) = 4;
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), hd, bytes, kDeviceToHost));
        bool row0 = true;
        for (long long i = 0; i < width; ++i) row0 &= back[size_t(i)] == up[size_t(i)];
        CHECK(row0);
        free_device(scr);
        free_host(flag);
        free_device(cnt);
        free_device(hdev);
        free_device(hd);
        free_host(hs);
    }

    // ---- copy_indexed: device-resident row pick; negative index leaves dst alone ------------------------------
    {
        const long long stride = 1000, n = 999;   // tail row not a multiple of the 256-wide grid: grid-stride
        const size_t src_bytes = size_t(3) * size_t(stride) * 4, dst_bytes = size_t(n) * 4;
        std::vector<float> up(size_t(3) * size_t(stride));
        for (size_t i = 0; i < up.size(); ++i) up[i] = float(i) * 0.0625f;
        void* src = nullptr; void* dst = nullptr; void* idx = nullptr;
        CHECK_OK(malloc_device_raw(&src, src_bytes));
        CHECK_OK(malloc_device_raw(&dst, dst_bytes));
        CHECK_OK(malloc_device_raw(&idx, 16));
        CHECK_OK(memcpy_sync(src, up.data(), src_bytes, kHostToDevice));
        const int32_t chosen = 1;
        CHECK_OK(memcpy_sync(idx, &chosen, 4, kHostToDevice));
        strata::kernels::copy_indexed((float*) dst, (const float*) src, stride, (const int32_t*) idx, n, nullptr);
        sync_default();
        std::vector<float> back(size_t(n), -1.0f);
        CHECK_OK(memcpy_sync(back.data(), dst, dst_bytes, kDeviceToHost));
        bool same = true;
        for (long long i = 0; i < n; ++i) same &= back[size_t(i)] == up[size_t(stride) + size_t(i)];
        CHECK(same);                               // row 1 staged into dst

        const int32_t second = 2;                  // switch the pick without touching dst
        CHECK_OK(memcpy_sync(idx, &second, 4, kHostToDevice));
        strata::kernels::copy_indexed((float*) dst, (const float*) src, stride, (const int32_t*) idx, n, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), dst, dst_bytes, kDeviceToHost));
        same = true;
        for (long long i = 0; i < n; ++i) same &= back[size_t(i)] == up[2 * size_t(stride) + size_t(i)];
        CHECK(same);                               // row 2 staged into dst

        const int32_t none = -1;                   // CUDA's early return: the launch happens, copies nothing
        CHECK_OK(memcpy_sync(idx, &none, 4, kHostToDevice));
        strata::kernels::copy_indexed((float*) dst, (const float*) src, stride, (const int32_t*) idx, n, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), dst, dst_bytes, kDeviceToHost));
        same = true;
        for (long long i = 0; i < n; ++i) same &= back[size_t(i)] == up[2 * size_t(stride) + size_t(i)];
        CHECK(same);                               // negative index: dst untouched
        free_device(idx);
        free_device(dst);
        free_device(src);
    }

    // ---- fetch_blobs: gather through tables of raw addresses --------------------------------------------------
    {
        void* probe = nullptr;
        uint64_t pa = 0;
        CHECK_OK(malloc_device_raw(&probe, 16));
        if (!device_address(probe, &pa) || pa == 0) {
            std::printf("vk_staging_test: device offers no bufferDeviceAddress - fetch_blobs part skipped\n");
        } else {
            const long long blob = 64, nblob = 3, cap = 4;   // slot 3 is a stale token nothing may deref
            std::vector<uint64_t> tok, tok2;
            tok.push_back(0); tok.resize(size_t(nblob));
            tok2.push_back(0); tok2.resize(size_t(nblob));
            std::vector<std::vector<uint8_t>> content;
            content.resize(size_t(nblob));
            for (long long k = 0; k < nblob; ++k) {
                void* b = nullptr;
                CHECK_OK(malloc_device_raw(&b, blob));
                content[size_t(k)].resize(size_t(blob));
                for (long long i = 0; i < blob; ++i) content[size_t(k)][size_t(i)] = uint8_t(k * 100 + i);
                CHECK_OK(memcpy_sync(b, content[size_t(k)].data(), size_t(blob), kHostToDevice));
                tok[size_t(k)] = uint64_t(uintptr_t(b));
                void* e = nullptr;
                CHECK_OK(malloc_device_raw(&e, blob));
                tok2[size_t(k)] = k == 0 ? uint64_t(uintptr_t(e)) : 0ull;   // blob 0 also lands in its extra buffer
            }
            void* src_tab = nullptr, *dst_tab = nullptr;
            CHECK_OK(malloc_device_raw(&src_tab, cap * 8));
            CHECK_OK(malloc_device_raw(&dst_tab, cap * 8));
            std::vector<uint64_t> tab = tok, tab2 = tok2;
            tab.push_back(0xdeadbeefdeadbeefull);   // stale slot: outside *n, must be ignored
            tab2.push_back(0);
            CHECK_OK(memcpy_sync(src_tab, tab.data(), cap * 8, kHostToDevice));
            CHECK_OK(memcpy_sync(dst_tab, tab2.data(), cap * 8, kHostToDevice));
            void* cnt = dev_u32(uint32_t(nblob));
            void* dst = nullptr;
            CHECK_OK(malloc_device_raw(&dst, blob * nblob));
            CHECK_OK(memset_device(dst, 0, blob * nblob));   // defined content for the row the dst2 override leaves alone
            strata::kernels::fetch_blobs((const unsigned long long*) src_tab, (const int32_t*) cnt, (uint8_t*) dst,
                                         blob, int(cap), nullptr, (const unsigned long long*) dst_tab);
            sync_default();
            std::vector<uint8_t> back(size_t(blob) * size_t(nblob), 0xEE);
            CHECK_OK(memcpy_sync(back.data(), dst, back.size(), kDeviceToHost));
            bool ok12 = true;
            for (long long k = 1; k < nblob; ++k)   // blob 0 went to its dst2 target
                for (long long i = 0; i < blob; ++i)
                    ok12 &= back[size_t(k) * size_t(blob) + size_t(i)] == content[size_t(k)][size_t(i)];
            CHECK(ok12);                                          // fallback rows: dst + k * blob_bytes
            void* extra = reinterpret_cast<void*>(uintptr_t(tok2[0]));
            std::vector<uint8_t> eblob(size_t(blob), 0xEE);
            CHECK_OK(memcpy_sync(eblob.data(), extra, size_t(blob), kDeviceToHost));
            CHECK(eblob == content[0]);                           // blob 0: the dst2 target, not dst row 0
            bool row0_still = true;
            for (long long i = 0; i < blob; ++i) row0_still &= back[size_t(i)] == 0;
            CHECK(row0_still);                                    // dst row 0 untouched (dst2 override)
            free_device(dst);
            free_device(cnt);
            free_device(dst_tab);
            free_device(src_tab);
            for (auto t : tok2) if (t) free_device(reinterpret_cast<void*>(uintptr_t(t)));
            for (auto t : tok) free_device(reinterpret_cast<void*>(uintptr_t(t)));
        }
        free_device(probe);
    }

    // ---- cvec: upload / flag switch / project / add / pending write -------------------------------------------
    {
        using namespace strata::kernels;
        const int n_embd = 257, hc = 2, T = 2, nlayers = 3;   // 257: exercises the d < n mask and the k staging
        const long long r_ld = long(hc) * n_embd, bo_ld = n_embd, inj_ld = 2;
        std::vector<float> dir, s, inj, bo;
        dir.resize(size_t(nlayers) * size_t(n_embd));
        s.resize(size_t(nlayers));
        inj.resize(size_t(T) * 2);
        for (size_t i = 0; i < dir.size(); ++i) dir[i] = std::sin(float(i) * 0.017f) * 0.5f;
        s[0] = 0.5f; s[1] = 0.0f; s[2] = 1.0f;
        for (size_t i = 0; i < inj.size(); ++i) inj[i] = 0.9f + 0.7f * float(i);
        bo.resize(size_t(T) * size_t(bo_ld));
        for (size_t i = 0; i < bo.size(); ++i) bo[i] = 0.25f * std::sin(float(i) * 0.05f + 1.0f);

        std::string err;
        CHECK(cvec_upload(dir, s, 0, 0, nlayers - 1, n_embd, hc, err));
        CHECK(cvec().loaded());
        CHECK(cvec_enabled());                       // the flag starts on after an upload (cvec.cu's behavior)
        CHECK(cvec().covers(0) && !cvec().covers(1) && cvec().covers(2));
        const float* tdir = nullptr; const float* ts = nullptr; const int* ton = nullptr;
        CHECK(cvec_tables(&tdir, &ts, &ton));
        CHECK(tdir && ts && ton);

        void* Rd = nullptr; void* bod = nullptr; void* injd = nullptr;
        CHECK_OK(malloc_device_raw(&Rd, size_t(T) * size_t(r_ld) * 4));
        CHECK_OK(malloc_device_raw(&bod, bo.size() * 4));
        CHECK_OK(malloc_device_raw(&injd, inj.size() * 4));
        CHECK_OK(memcpy_sync(bod, bo.data(), bo.size() * 4, kHostToDevice));
        CHECK_OK(memcpy_sync(injd, inj.data(), inj.size() * 4, kHostToDevice));

        std::vector<float> hR, back;
        hR.resize(size_t(T) * size_t(r_ld));
        back.resize(size_t(T) * size_t(r_ld));
        for (size_t i = 0; i < hR.size(); ++i) hR[i] = std::cos(float(i) * 0.011f);

        // project (mode 0, layer 0, steered): bit-exact against the ordered replica
        CHECK_OK(memcpy_sync(Rd, hR.data(), hR.size() * 4, kHostToDevice));
        replica_cvec(hR, dir, s[0], 0, 0, n_embd, hc, T, r_ld, nullptr, 0, nullptr, 0, false);
        cvec_apply((float*) Rd, 0, T, r_ld, nullptr, 0, nullptr, 0, false, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), Rd, back.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(back.data(), hR.data(), hR.size() * 4) == 0);

        // unsteered layer, no write: the stack is untouched
        std::vector<float> before = back;
        cvec_apply((float*) Rd, 1, T, r_ld, nullptr, 0, nullptr, 0, false, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), Rd, back.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(back.data(), before.data(), back.size() * 4) == 0);

        // the per-request switch off: even the steered layer stops touching the stack
        cvec_set_enabled(false);
        CHECK(!cvec_enabled());
        cvec_apply((float*) Rd, 0, T, r_ld, nullptr, 0, nullptr, 0, false, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), Rd, back.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(back.data(), before.data(), back.size() * 4) == 0);
        cvec_set_enabled(true);
        CHECK(cvec_enabled());

        // pending FFN write without steering (layer 1, s == 0): R += bo * 2 sigmoid(inj / hc), tolerance
        CHECK_OK(memcpy_sync(Rd, hR.data(), hR.size() * 4, kHostToDevice));
        std::vector<float> want(hR);
        replica_cvec(want, dir, 0.0f, 0, 1, n_embd, hc, T, r_ld, &bo, bo_ld, &inj, inj_ld, true);
        cvec_apply((float*) Rd, 1, T, r_ld, (const float*) bod, bo_ld, (const float*) injd, inj_ld, true, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), Rd, back.size() * 4, kDeviceToHost));
        bool close = true;
        for (size_t i = 0; i < want.size(); ++i)
            close &= std::fabs(back[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i]));
        CHECK(close);

        // mode 1 (add), layer 2: bit-exact again (pure adds, no gate involved)
        CHECK(cvec_upload(dir, s, 1, 0, nlayers - 1, n_embd, hc, err));
        CHECK_OK(memcpy_sync(Rd, hR.data(), hR.size() * 4, kHostToDevice));
        std::vector<float> want2(hR);
        replica_cvec(want2, dir, s[2], 1, 2, n_embd, hc, T, r_ld, nullptr, 0, nullptr, 0, false);
        cvec_apply((float*) Rd, 2, T, r_ld, nullptr, 0, nullptr, 0, false, nullptr);
        sync_default();
        CHECK_OK(memcpy_sync(back.data(), Rd, back.size() * 4, kDeviceToHost));
        CHECK(std::memcmp(back.data(), want2.data(), want2.size() * 4) == 0);

        free_device(injd);
        free_device(bod);
        free_device(Rd);
    }

    std::printf("vk_staging_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
