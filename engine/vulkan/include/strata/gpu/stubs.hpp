// vulkan/include/strata/gpu/stubs.hpp - the registry behind the named-abort stubs.
//
// Until the engine's kernel seams are ported, every engine symbol the Vulkan link still misses gets a
// generated stub function that aborts with its own name (src/engine/missing.cpp defines them from
// stubs_*.inc, tools/gen_stubs.py regenerates from GNU ld's demand list).  This header exposes the
// registry so tests/vulkan_stub_cpu_test.cpp can pin it: every entry has a name, no duplicates, a lookup
// finds it, and invoking an entry really does abort with the demangled name printed (the test checks the
// abort in a forked child, so the runner survives).
//
// The rule that makes a stub safe to ship: a stub is never a silent wrong answer.  A ported path must
// DEFINE the real function (the stale stub is then caught by tools/ld_crosscheck.py as a duplicate or an
// extra); an unported path refuses loudly at the exact function that is missing.
#pragma once

namespace strata::gpu::stubs {

/// Number of stubbed symbols in the linked binary.  0 right after a fresh checkout before the first
/// link-driven regeneration; nonzero and stable afterwards.
int count();

/// The mangled name ld demanded (the link symbol), and the human name printed at the abort.  Valid for
/// 0 <= i < count().
const char* mangled(int i);
const char* demangled(int i);

/// Index of the stub registered under this mangled name, or -1.
int find(const char* mangled_name);

/// What a stub body calls: prints the named-abort message to stderr and abort().  The test drives this
/// directly in a child process to prove "named" and "abort" both hold.
void hit(const char* demangled_name);   // aborts, unless STRATA_STUB_SOFT=1 (porting: name it and return)

}  // namespace strata::gpu::stubs
