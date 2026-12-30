// cmake/geo_probe.cpp - run once at configure time on a non-default geometry: prints the compiled shape's numbers the
// shaders fix at compile time (shaders/CMakeLists.txt passes them to glslc as -DGEO_*), so a shader and the host code
// read one header.  Not built into the engine.
#include "strata/core/geometry.hpp"
#include <cstdio>

int main() {
    const auto& g = strata::core::kCompiledGeometry;
    std::printf("-DGEO_N=%lld;-DGEO_HC=%lld;-DGEO_LR=%lld;-DGEO_FF=%lld;-DGEO_KU=%lld;-DGEO_HPK=%lld;-DGEO_NH=%lld", (long long) g.n_embd,
                (long long) g.hc, (long long) g.hc_lr, (long long) g.n_ff, (long long) g.n_expert_used,
                (long long) (g.n_head_kv > 0 ? g.n_head / g.n_head_kv : 0), (long long) g.n_head);
    return 0;
}
