// engine/vulkan/src/engine/missing.cpp - the named-abort stub layer.
//
// The Vulkan build links the UNCHANGED engine host sources; the kernel seams they call are ported in
// later steps.  Until then every still-missing engine symbol is a stub that aborts with its own demangled
// name, so a not-yet-ported path is a loud, exact refusal - never a silent wrong answer, never a lazy
// approximation.  The demand list is GNU ld's own:
//
//   ninja -C build-vulkan strata 2> link.log                 # the failing link IS the demand list
//   python3 tools/gen_stubs.py --link-log link.log --src-dir .   # rewrites stubs_generated.inc + names
//   ninja -C build-vulkan strata                             # now links; unported calls abort by name
//
// CMake concatenates src/engine/stubs_*.inc and names_*.inc into generated/strata_missing_stubs.inc and
// generated/strata_stub_names.inc, so a release tree with no Python still builds from the committed
// snapshots.  A stub's symbol is the mangled text itself: the mangled form of an Itanium-mangled name is
// a legal extern "C" identifier, so the definition below lands in the object file under exactly the name
// ld asked for, with no asm-label trickery.
//
// STRATA_ENGINE_STUBS=OFF turns the whole file into a no-op: no registry rows, no stub bodies.  The link
// then fails on the first unported seam, which is what someone PORTING a seam wants to see (the CMake
// option's opt-out; the default is ON).
#include "strata/gpu/stubs.hpp"

#include <cstdio>
#include <string>
#include <set>
#include <mutex>
#include <cstdlib>
#include <cstring>

namespace strata::gpu::stubs {
namespace {

struct Row { const char* mangled; const char* demangled; };

#ifdef STRATA_ENGINE_STUBS
#define STRATA_STUB_NAME(m, d) {m, d},
const Row kRows[] = {
#include "strata_stub_names.inc"
};
#undef STRATA_STUB_NAME
constexpr int kRowCount = static_cast<int>(sizeof kRows / sizeof kRows[0]);
#else
constexpr int kRowCount = 0;
#endif

}  // namespace

int count() { return kRowCount; }

const char* mangled(int i) {
#ifdef STRATA_ENGINE_STUBS
    return (i >= 0 && i < kRowCount) ? kRows[i].mangled : "";
#else
    (void) i;
    return "";
#endif
}

const char* demangled(int i) {
#ifdef STRATA_ENGINE_STUBS
    return (i >= 0 && i < kRowCount) ? kRows[i].demangled : "";
#else
    (void) i;
    return "";
#endif
}

int find(const char* mangled_name) {
#ifdef STRATA_ENGINE_STUBS
    if (!mangled_name) return -1;
    for (int i = 0; i < kRowCount; ++i)
        if (std::strcmp(kRows[i].mangled, mangled_name) == 0) return i;
#else
    (void) mangled_name;
#endif
    return -1;
}

// STRATA_STUB_SOFT=1 (porting only, never for answers): a stub says its name once and returns instead of aborting, so
// one run lists every unported call a path reaches.  The results after the first one are garbage.
void hit(const char* name) {
    static const bool soft = std::getenv("STRATA_STUB_SOFT") != nullptr;
    if (soft) {
        static std::mutex mu;
        static std::set<std::string> said;
        std::lock_guard<std::mutex> lk(mu);
        if (said.insert(name).second) std::fprintf(stderr, "strata: STUB (soft) %s\n", name);
        return;
    }
    std::fprintf(stderr,
                 "strata: FATAL: engine function '%s' is not ported to the Vulkan backend.\n"
                 "strata: the Vulkan build ships this call site as a named abort; the\n"
                 "strata: set is in engine/vulkan/src/engine/stubs_*.inc.  Refusing instead of guessing.\n",
                 name);
    std::fflush(stderr);
    std::abort();
}

}  // namespace strata::gpu::stubs

#ifdef STRATA_ENGINE_STUBS
extern "C" {
#define STRATA_STUB(m, d) void m() { strata::gpu::stubs::hit(d); }
#include "strata_missing_stubs.inc"
#undef STRATA_STUB
}
#endif
