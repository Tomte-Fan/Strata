// src/engine/switches.cpp - the engine's runtime switches: the eighteen set/get pairs that turn one kernel family
// on or off (native_gdn.cu:96, native_moe.cu:161, native_qsa.cu:131, native_qsa_indexer.cu:269, native_rope.cu:179,
// native_router.cu:218, ple.cu:202-205, shared_expert.cu:164).  Each is a store and a load of one flag - no device
// is touched - so each is compiled rather than stubbed, and each answers exactly what the CUDA file answers, with
// the same default (all off) and the same relaxed atomics for the pairs two threads can set and read.
//
// The flag selects WHICH kernel runs; it does not stand in for one.  Leaving them faithful is what keeps the
// backend honest: `--native` turns these on, the program then asks for the native kernel by name, and a kernel
// that is not ported aborts by name at that call site instead of the load stopping at a switch that would have
// answered the same thing on every machine.  A flag whose kernels are all ported (none yet) would simply work.
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <atomic>

namespace strata::kernels {
namespace {

std::atomic<bool> g_gdn{false};            // native_gdn.cu:37
std::atomic<bool> g_moe_combine{false};    // native_moe.cu:37
std::atomic<bool> g_qsa{false};            // native_qsa.cu:37
std::atomic<bool> g_qsa_indexer{false};    // native_qsa_indexer.cu:36
std::atomic<bool> g_rope{false};           // native_rope.cu:37
std::atomic<bool> g_router{false};         // native_router.cu:33
bool g_ple_bf16 = false;                   // ple.cu:38
bool g_ple_postops = false;                // ple.cu:39
bool g_shexp_bf16 = false;                 // shared_expert.cu:47

}  // namespace

void native_gdn_set_enabled(bool enabled) { g_gdn.store(enabled, std::memory_order_relaxed); }
bool native_gdn_enabled() { return g_gdn.load(std::memory_order_relaxed); }

void native_moe_combine_set_enabled(bool enabled) { g_moe_combine.store(enabled, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return g_moe_combine.load(std::memory_order_relaxed); }

void native_qsa_set_enabled(bool enabled) { g_qsa.store(enabled, std::memory_order_relaxed); }
bool native_qsa_enabled() { return g_qsa.load(std::memory_order_relaxed); }

void native_qsa_indexer_set_enabled(bool enabled) { g_qsa_indexer.store(enabled, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return g_qsa_indexer.load(std::memory_order_relaxed); }

void native_rope_set_enabled(bool enabled) { g_rope.store(enabled, std::memory_order_relaxed); }
bool native_rope_enabled() { return g_rope.load(std::memory_order_relaxed); }

void native_router_set_enabled(bool enabled) { g_router.store(enabled, std::memory_order_relaxed); }
bool native_router_enabled() { return g_router.load(std::memory_order_relaxed); }

void ple_set_native_bf16(bool enabled) { g_ple_bf16 = enabled; }
bool ple_native_bf16_enabled() { return g_ple_bf16; }
void ple_set_native_postops(bool enabled) { g_ple_postops = enabled; }
bool ple_native_postops_enabled() { return g_ple_postops; }

void shared_expert_set_native_bf16(bool enabled) { g_shexp_bf16 = enabled; }
bool shared_expert_native_bf16_enabled() { return g_shexp_bf16; }

}  // namespace strata::kernels
