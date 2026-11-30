"""Mark pure prefill forwards on one worker of a disposable trace build."""
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
validation = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, str(validation / "seed42-phases/prepare.py"), str(root)], check=True)
source = root / "src/model.cu"
code = source.read_text()

def edit(old, new):
    global code
    assert code.count(old) == 1
    code = code.replace(old, new)

edit('#include "worker-trace.h"', '#include "worker-trace.h"\n#include <cuda_profiler_api.h>\n#include <nvtx3/nvToolsExt.h>')
edit('layers_.emplace_back(loader, i);', 'layers_.emplace_back(loader, i);\n    if (trace::rank == 1) cudaProfilerStart();')
edit('~PhiTinyMoEModel() { trace::finish(); }',
     '~PhiTinyMoEModel() { if (trace::rank == 1) cudaProfilerStop(); trace::finish(); }')
edit('            forward_batch(group, sampled, transfer);', '''            const bool mark = trace::rank == 1 && fresh == group.size();
            if (mark) {
                const auto label = std::string("prefill/") + std::to_string(trace::batch);
                nvtxRangePushA(label.c_str());
            }
            forward_batch(group, sampled, transfer);
            if (mark) nvtxRangePop();''')
source.write_text(code)
