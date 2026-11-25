"""Annotate the first full prefill and decode batch in a profiling source copy."""
from pathlib import Path
import re
import sys

source = Path(sys.argv[1])
code = source.read_text()
marker = "    const auto prefill_limit = batch_limit("
if code.count(marker) != 1:
    raise ValueError("expected one decode_batch prefill limit")
code = code.replace(marker, '''    static bool seen = false;
    const bool capture = !seen && inputs.size() == batch_limit("MC_BATCH_SIZE", 16);
    if (capture) { seen = true; cudaProfilerStart(); }
    struct Capture {
        bool active;
        ~Capture() { if (active) cudaProfilerStop(); }
    } capture_scope{capture};
''' + marker)
call = re.compile(r"^            Tensor logits = forward_batch\(group(?:, sampled)?\);$", re.MULTILINE)
if len(call.findall(code)) != 1:
    raise ValueError("expected one batched forward call")
code = call.sub(lambda match: '''            if (capture) {
                measured_phase = step ? 2 : 1;
                std::size_t rows = 0;
                for (const auto* req : group) rows += req->input.size();
                std::fprintf(stderr, "captured step=%zu rows=%zu requests=%zu\\n", step, rows, group.size());
                nvtxRangePushA(step ? "decode" : "prefill");
            }
''' + match.group() + '''
            if (capture) { nvtxRangePop(); measured_phase = 0; }''', code)
source.write_text('''#include <cstdio>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
int measured_phase = 0;
''' + code)
