// Diagnostic build only. The main thread serves its own GPU on every rank.
#pragma once
#include "tensor.h"
#include "worker-trace.h"
#include <array>
#include <cmath>

namespace samples {
struct Span {
    cudaEvent_t begin, layers_done, logits_done;
};
inline std::array<Span, 96> spans{};
inline size_t used = 0, eligible = 0;

inline void setup() {
    for (auto& span : spans) {
        cuda_ops::check(cudaEventCreate(&span.begin), "create sample start");
        cuda_ops::check(cudaEventCreate(&span.layers_done), "create sample layer end");
        cuda_ops::check(cudaEventCreate(&span.logits_done), "create sample head end");
    }
}
inline Span* begin(bool match) {
    if (!match || eligible++ % 4 != 0) return nullptr;
    if (used == spans.size()) throw std::runtime_error("GPU trace buffer full");
    trace::mark("sample", used);
    auto& s = spans[used++];
    cuda_ops::check(cudaEventRecord(s.begin), "start replay sample");
    return &s;
}
// main.cpp synchronizes devices after online.run and before model destruction.
inline void finish() {
    for (size_t i = 0; i < spans.size(); ++i) {
        auto& s = spans[i];
        if (i < used) {
            float graph_ms, head_ms;
            cuda_ops::check(cudaEventElapsedTime(&graph_ms, s.begin, s.layers_done), "read graph interval");
            cuda_ops::check(cudaEventElapsedTime(&head_ms, s.layers_done, s.logits_done), "read head interval");
            trace::mark("device_us", i, std::lround(1000 * graph_ms), std::lround(1000 * head_ms));
        }
        cudaEventDestroy(s.begin);
        cudaEventDestroy(s.layers_done);
        cudaEventDestroy(s.logits_done);
    }
}
}
