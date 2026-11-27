// Offline labels for finished traces. The serving executable never links this file.
#include "online_env.cpp"

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    Config c{};
    c.count = 1024;
    const auto w = generate_workload(std::stoull(argv[1]), c, c.count);
    for (const auto& p : w.plans)
        std::printf("%zu %.9f %d %d\n", p.id, p.arrival, p.burst, p.priority);
}
