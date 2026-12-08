// vk-bench-dispatch - the cost of one small dependent dispatch: N kv_ring_table launches (a 1-block grid writing a
// handful of ints) back to back on one stream, timed with GPU events, directly and replayed from a captured graph
// (how the engine runs its verify windows).  The kernel's own work is negligible, so the time per launch is the
// runtime's per-command cost: the barriers between commands, the descriptor and pipeline binds, the CP's launch.
// The HIP twin is hip_bench_dispatch.cpp (an empty kernel in a hipGraph).  Not a test.
//   vk-bench-dispatch [n = 1000] [reps = 20]
#include <cstdio>
#include <cstdlib>
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/kv_stream.hpp"
using namespace strata::gpu;

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 1000, reps = argc > 2 ? std::atoi(argv[2]) : 20;
    Stream s = nullptr;
    if (stream_create(&s) != kSuccess) { std::printf("no stream\n"); return 1; }
    void* buf = nullptr;
    malloc_device_raw(&buf, 4096);
    Event e0 = nullptr, e1 = nullptr;
    event_create(&e0);
    event_create(&e1);
    auto launch_n = [&] { for (int i = 0; i < n; ++i) strata::kernels::kv_ring_table((int32_t*) buf, 16, 8, s); };
    launch_n();
    stream_synchronize(s);
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        event_record(e0, s);
        launch_n();
        event_record(e1, s);
        stream_synchronize(s);
        float ms = 0;
        event_elapsed_ms(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    std::printf("direct: %d dispatches, best %.3f ms -> %.2f us a dispatch\n", n, best, 1000.0 * best / n);
    Graph g = nullptr;
    GraphExec x = nullptr;
    begin_capture(s);
    launch_n();
    end_capture(s, &g);
    graph_instantiate(&x, g);
    graph_launch(x, s);
    stream_synchronize(s);
    best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        event_record(e0, s);
        graph_launch(x, s);
        event_record(e1, s);
        stream_synchronize(s);
        float ms = 0;
        event_elapsed_ms(&ms, e0, e1);
        if (ms < best) best = ms;
    }
    std::printf("graph:  %d dispatches, best %.3f ms -> %.2f us a dispatch\n", n, best, 1000.0 * best / n);
    return 0;
}
