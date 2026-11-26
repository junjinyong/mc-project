"""Add rank-zero public-API timestamps to an isolated evaluator snapshot."""
from pathlib import Path
import sys

p = Path(sys.argv[1]) / "src/model.cu"
s = p.read_text()
rep = [
    ('#include "model.h"', '#include <chrono>\n#include <cstdio>\n#include "model.h"'),
    ('enum MessageTag', '''using Clock = std::chrono::steady_clock;
struct ArrivalSpan {
    int priority = 0;
    Clock::time_point seen, assigned, submitted;
};
std::map<std::size_t, ArrivalSpan> observed;
std::mutex observation_mutex;
void observe_arrivals(const std::vector<std::size_t>& ids, const std::vector<int>& priorities) {
    const auto now = Clock::now();
    std::lock_guard<std::mutex> lock(observation_mutex);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        auto& item = observed[ids[i]];
        item.priority = priorities[i];
        item.seen = now;
    }
}
void observe_assignment(std::size_t id) {
    const auto now = Clock::now();
    std::lock_guard<std::mutex> lock(observation_mutex);
    observed.at(id).assigned = now;
}
void observe_submit(std::size_t id) {
    const auto now = Clock::now();
    std::lock_guard<std::mutex> lock(observation_mutex);
    observed.at(id).submitted = now;
}
void report_service() {
    double ready = 0, service = 0;
    long weight = 0;
    for (const auto& entry : observed) {
        const auto& item = entry.second;
        if (item.assigned < item.seen || item.submitted < item.assigned)
            throw std::runtime_error("incomplete observed request");
        ready += item.priority * std::chrono::duration<double,std::milli>(item.assigned-item.seen).count();
        service += item.priority * std::chrono::duration<double,std::milli>(item.submitted-item.assigned).count();
        weight += item.priority;
    }
    if (weight) std::fprintf(stderr, "SERVICE requests=%zu weight=%ld ready_ms=%.6f service_ms=%.6f\\n",
                             observed.size(),weight,ready/weight,service/weight);
}
enum MessageTag'''),
    ('    online_submit_output({id},','    observe_submit(id);\n    online_submit_output({id},'),
    ('            for (std::size_t i = 0; i < arrivals.size(); ++i)', '            observe_arrivals(arriving_ids, priorities);\n            for (std::size_t i = 0; i < arrivals.size(); ++i)'),
    ('            ids.push_back(bucket.front().id);','            observe_assignment(bucket.front().id);\n            ids.push_back(bucket.front().id);'),
    ('    ReadyQueue queue;','    observed.clear();\n    ReadyQueue queue;'),
    ('    for (auto& dispatcher : dispatchers) dispatcher.get();','    for (auto& dispatcher : dispatchers) dispatcher.get();\n    report_service();')]
for a,b in rep:
    if s.count(a) != 1:
        raise RuntimeError(f"source marker {a!r} occurred {s.count(a)} times")
    s = s.replace(a,b)
p.write_text(s)
