// engine/vulkan/tests/vulkan_stub_cpu_test.cpp - pins the named-abort stub registry (runs with no GPU).
//
// No Vulkan, no driver.  What is proven here:
//   * the registry is well formed: a demangled name for every entry, no duplicate mangled names, find()
//     round-trips mangled -> index -> both names, out-of-range and unknown inputs get the safe answers;
//   * a stub really ABORTS with its own NAME in the message: the test forks, calls the hit path in the
//     child, and the parent checks waitpid for SIGABRT and greps the captured stderr for the name.
// A silently-wrong stub is the failure mode the stub layer exists to prevent; "it aborts" and "it says which" are
// the two halves of the promise, so both are checked mechanically, not by reading code.
#include <sys/wait.h>
#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

#include "strata/gpu/stubs.hpp"

using namespace strata::gpu;

static int g_fail = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                   \
        }                                                               \
    } while (0)

// Run `fn` in a forked child and report how it died.  The child's stderr goes to a pipe we read back.
static bool aborted_with(const char* needle, void (*fn)()) {
    int fds[2];
    if (pipe(fds) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], STDERR_FILENO);
        close(fds[1]);
        fn();
        _exit(0);   // returning from a stub body would be the bug; make it detectable
    }
    close(fds[1]);
    std::string out;
    char buf[512];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) out.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) return false;
    return needle && *needle && out.find(needle) != std::string::npos;
}

static void hit_first_row() { stubs::hit(stubs::demangled(0)); }
static void hit_made_up() { stubs::hit("made_up::fn(int)"); }

int main() {
    const int n = stubs::count();
    CHECK(n >= 0);   // 0 is legal right after a fresh checkout, before the first link-driven regeneration

    std::set<std::string> seen_mangled, seen_demangled;
    for (int i = 0; i < n; ++i) {
        const char* m = stubs::mangled(i);
        const char* d = stubs::demangled(i);
        CHECK(m && *m);
        CHECK(d && *d);
        // A stub symbol must be a legal extern "C" identifier (that is how missing.cpp defines it).
        if (m && *m) {
            CHECK(std::isalpha(m[0]) || m[0] == '_');
            for (const char* c = m; *c; ++c)
                CHECK(std::isalnum(static_cast<unsigned char>(*c)) || *c == '_');
            CHECK(seen_mangled.insert(m).second);   // no duplicate link symbols
        }
        // Engine stubs are C++ mangled names (the stub layer's rule); a non-mangled row would mean gen_stubs let
        // a libc symbol through, which is exactly the human-decision case it reports instead of stubbing.
        if (m && *m) CHECK(std::strncmp(m, "_Z", 2) == 0);
        if (d && *d) CHECK(seen_demangled.insert(d).second);
        CHECK(stubs::find(m) == i);
    }
    CHECK(stubs::find("") == -1);
    CHECK(stubs::find("_ZN6strata9no_such_9nothingEv") == -1);
    CHECK(stubs::find(nullptr) == -1);
    CHECK(stubs::mangled(-1) && stubs::mangled(-1)[0] == '\0');
    CHECK(stubs::demangled(n) && stubs::demangled(n)[0] == '\0');

    // The abort itself, in a child (the runner must survive to report).
    CHECK(aborted_with(n > 0 ? stubs::demangled(0) : nullptr, hit_first_row) || n == 0);
    CHECK(aborted_with("made_up::fn(int)", hit_made_up));

    if (g_fail) {
        std::printf("vulkan_stub_cpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("vulkan_stub_cpu_test: %d stubs registered, abort path verified\n", n);
    return 0;
}
