// Diagnostic build only. Each dispatcher or MPI worker owns one buffer.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>

namespace trace {
using Tick = long long;
inline Tick now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Event { Tick time; int batch; const char* name; long a, b, c; };
inline std::vector<std::vector<Event>> buffers;
inline thread_local int worker = 0, batch = 0;
inline int rank, size;
inline void setup() {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    buffers.resize(size);
    for (int i = 0; i < size; ++i)
        if (rank == 0 || rank == i) buffers[i].reserve(8192);
}
inline void at(Tick time, const char* name, long a = 0, long b = 0, long c = 0) {
    buffers[worker].push_back({time, batch, name, a, b, c});
}
inline void mark(const char* name, long a = 0, long b = 0, long c = 0) {
    at(now(), name, a, b, c);
}
// The model is destroyed after online.run. Bracket a peer-clock sample with
// root-clock timestamps. The analyzer uses the narrowest of these intervals.
inline void finish() {
    constexpr int tag = 71;
    for (int peer = 1; peer < size; ++peer) {
        for (int trial = 0; trial < 16; ++trial) {
            Tick stamp;
            if (rank == 0) {
                const auto begin = now();
                MPI_Send(nullptr, 0, MPI_BYTE, peer, tag, MPI_COMM_WORLD);
                MPI_Recv(&stamp, 1, MPI_LONG_LONG_INT, peer, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                at(begin, "clock", peer, stamp, now());
            } else if (rank == peer) {
                MPI_Recv(nullptr, 0, MPI_BYTE, 0, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                stamp = now();
                MPI_Send(&stamp, 1, MPI_LONG_LONG_INT, 0, tag, MPI_COMM_WORLD);
            }
        }
    }
    const char* prefix = std::getenv("MC_TRACE_PREFIX");
    if (!prefix) throw std::runtime_error("MC_TRACE_PREFIX is required for a diagnostic run");
    const auto path = std::string(prefix) + "-" + std::to_string(rank) + ".tsv";
    auto* out = std::fopen(path.c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + path);
    for (int i = 0; i < size; ++i)
        for (const auto& e : buffers[i])
            std::fprintf(out, "%lld\t%d\t%d\t%s\t%ld\t%ld\t%ld\n",
                         e.time, i, e.batch, e.name, e.a, e.b, e.c);
    if (std::fclose(out)) throw std::runtime_error("cannot finish " + path);
}
}
