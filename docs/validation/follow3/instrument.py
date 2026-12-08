"""Capture actual forward membership and the original causal context after FIFO restore."""
from pathlib import Path
import sys

p = Path(sys.argv[1]).resolve() / "src/model.cu"
assert p != Path("src/model.cu").resolve()
source = p.read_text()
source = source.replace('#include "model.h"', '#include "model.h"\n#include <fstream>\n#include <unistd.h>')
needle = "    next.resize(group.size());"
assert source.count(needle) == 1
p.write_text(source.replace(needle, '''    struct Trace {
        std::vector<int> values;
        ~Trace() {
            const char* dir = std::getenv("F3_TRACE");
            if (!dir) return;
            const auto file = std::string(dir) + "/" + std::getenv("OMPI_COMM_WORLD_RANK") + ".bin";
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(int));
        }
    };
    static thread_local Trace trace;
    trace.values.push_back(group.size());
    for (const auto* r : group) {
        trace.values.push_back(r->input.size());
        if (!r->generated.empty()) {
            trace.values.push_back(0);
            continue;
        }
        const auto& prompt = r->original_prompt.empty() ? r->input : r->original_prompt;
        trace.values.push_back(prompt.size());
        trace.values.insert(trace.values.end(), prompt.begin(), prompt.end());
    }
''' + needle))
