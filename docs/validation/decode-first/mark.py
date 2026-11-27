"""Capture three steady width-16 decode forwards in a disposable build."""
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
if root == Path(__file__).resolve().parents[3]:
    raise SystemExit("use a diagnostic snapshot")
p = root / "src/model.cu"
s = p.read_text()
changes = [
    ('#include "model.h"', '#include <cuda_profiler_api.h>\n#include <nvtx3/nvToolsExt.h>\n#include "model.h"'),
    ('    bool prepare(std::size_t rows,', '    bool captured16() const { return plans_[16] != nullptr; }\n    bool prepare(std::size_t rows,'),
    ('            forward_batch(group, sampled, transfer);', '''            static thread_local int observed = 0;
            const bool selected = observed < 4 && group.size()==16 && DecodeGraphs::current &&
                DecodeGraphs::current->captured16() &&
                std::all_of(group.begin(),group.end(),[](const auto* r){return !r->generated.empty();});
            if (selected && observed == 0) cudaProfilerStart();
            if (selected && observed > 0) nvtxRangePushA("steady16");
            forward_batch(group, sampled, transfer);
            if (selected) {
                if (observed > 0) nvtxRangePop();
                if (++observed == 4) cudaProfilerStop();
            }''')]
for a,b in changes:
    assert s.count(a)==1, a
    s=s.replace(a,b)
p.write_text(s)
