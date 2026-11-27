"""Instrument a disposable df9c6ae source tree for a single measured invocation."""
from pathlib import Path
import sys


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"unexpected source marker: {before}")
    return text.replace(before, after)


root = Path(sys.argv[1]).resolve()
reference = Path(__file__).resolve().parents[1]
if root == reference.parents[1] or not (root / "src/model.cu").is_file():
    raise ValueError("pass a separate source snapshot")

# Distinct per-worker buffers for dispatchers and refill helpers. Only one
# refill helper is active on a given worker at once. Keep logical worker IDs
# in the serialization format for the existing cross-node clock reader.
header = (reference / "worker-trace.h").read_text()
header = replace(header, "buffers.resize(size)", "buffers.resize(2 * size)")
header = header.replace("i < size; ++i", "i < 2 * size; ++i")
header = replace(header, "e.time, i, e.batch", "e.time, i % size, e.batch")
(root / "include/worker-trace.h").write_text(header)
model_h = root / "include/model.h"
model_h.write_text(replace(model_h.read_text(), "    explicit PhiTinyMoEModel(",
                           "    ~PhiTinyMoEModel();\n    explicit PhiTinyMoEModel("))

p = root / "src/model.cu"
s = p.read_text()
edits = [
    ('#include "model.h"', '#include "model.h"\n#include "worker-trace.h"'),
    ("    bind_local_gpu();", "    trace::setup();\n    bind_local_gpu();"),
    ("struct PhiTinyMoEModel::Request {",
     "PhiTinyMoEModel::~PhiTinyMoEModel() { trace::finish(); }\n\nstruct PhiTinyMoEModel::Request {"),
    ("    online_submit_output({id}", '    trace::mark("submit", id);\n    online_submit_output({id}'),
    ("            for (std::size_t i = 0; i < arrivals.size(); ++i)",
     '''            const auto seen = trace::now();
            for (std::size_t i = 0; i < arrivals.size(); ++i)
                trace::at(seen, "seen", arriving_ids[i], priorities[i], arrivals[i].size());
            for (std::size_t i = 0; i < arrivals.size(); ++i)'''),
    ("        return !ids.empty();", '''        if (!ids.empty()) {
            if (!nonblocking) ++trace::batch;
            const auto assigned = trace::now();
            for (std::size_t i = 0; i < ids.size(); ++i)
                trace::at(assigned, nonblocking ? "late" : "initial", ids[i], i);
        }
        return !ids.empty();'''),
    ("    while (queue.take(limit, inputs, ids))", "    trace::worker = worker;\n    while (queue.take(limit, inputs, ids))"),
    ("if (may_refill) extra = std::async(std::launch::async, [&] {",
     '''if (may_refill) extra = std::async(std::launch::async, [&, ordinal=trace::batch] {
                trace::worker = trace::size + worker;
                trace::batch = ordinal;'''),
    ("        if (inputs.empty()) return;", "        if (inputs.empty()) return;\n        trace::worker = trace::rank;\n        ++trace::batch;"),
    ("        if (incoming.empty()) return;\n        auto& wave",
     '        if (incoming.empty()) return;\n        trace::mark(initial ? "initial_wave" : "late_wave", incoming.size());\n        auto& wave'),
    ("            forward_batch(group, sampled, transfer);", '''            unsigned long slots = 0;
            std::size_t fresh = 0;
            for (const auto* req : group) {
                if (req->slot >= sizeof(slots) * 8) throw std::runtime_error("trace slot overflow");
                slots |= 1UL << req->slot;
                fresh += req->generated.empty();
            }
            trace::mark("forward", slots, fresh, group.size());
            forward_batch(group, sampled, transfer);
            trace::mark("end", slots);'''),
    ("        if (graph_storage && longest <= 64) {",
     '        trace::mark("layers", tokens.size(), graph_storage && longest <= 64);\n        if (graph_storage && longest <= 64) {'),
    ("        sampled.download(next.data());",
     '        trace::mark("id_read");\n        sampled.download(next.data());\n        trace::mark("id_ready");'),
    ("                    complete(req.slot,", '                    trace::mark("complete", req.slot, req.generated.size());\n                    complete(req.slot,'),
]
for before, after in edits:
    s = replace(s, before, after)
if sys.argv[2:] == ["--gpu"]:
    (root / "include/gpu-samples.h").write_bytes((Path(__file__).parent / "gpu-samples.h").read_bytes())
    gpu_edits = [
        ('#include "worker-trace.h"', '#include "worker-trace.h"\n#include "gpu-samples.h"'),
        ("    bind_local_gpu();", "    bind_local_gpu();\n    samples::setup();"),
        ("{ trace::finish(); }", "{ samples::finish(); trace::finish(); }"),
        ("    bool prepare(std::size_t rows", "    bool captured16() const { return plans_[16] != nullptr; }\n    bool prepare(std::size_t rows"),
        ('        trace::mark("layers",', '        samples::Span* sample = nullptr;\n        trace::mark("layers",'),
        ("            graph->run(layers_, tokens.size());",
         """            sample = samples::begin(tokens.size() == 16 && graph->captured16() &&
                std::all_of(group.begin(), group.end(), [](const auto* r) { return !r->generated.empty(); }));
            graph->run(layers_, tokens.size());
            if (sample) cuda_ops::check(cudaEventRecord(sample->layers_done), "end sampled layers");"""),
        ('        trace::mark("id_read");',
         '        if (sample) cuda_ops::check(cudaEventRecord(sample->logits_done), "end sampled logits");\n        trace::mark("id_read");'),
    ]
    for before, after in gpu_edits:
        s = replace(s, before, after)
elif sys.argv[2:]:
    raise ValueError("expected optional --gpu")
p.write_text(s)
