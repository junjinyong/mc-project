"""Annotate a chosen full batch in a profiling source copy (default: first)."""
import argparse
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("--full-batch", type=int, default=1)
args = parser.parse_args()
if args.full_batch < 1:
    parser.error("--full-batch must be positive")
source = args.source
code = source.read_text()
marker = "    const auto prefill_limit = batch_limit("
if code.count(marker) != 1:
    raise ValueError("expected one decode_batch prefill limit")
code = code.replace(marker, '''    static unsigned full_batches = 0;
    const bool capture = inputs.size() == batch_limit("MC_BATCH_SIZE", 16) && ++full_batches == ORDINAL;
    if (capture) cudaProfilerStart();
    struct Capture {
        bool active;
        ~Capture() { if (active) cudaProfilerStop(); }
    } capture_scope{capture};
'''.replace('ORDINAL', str(args.full_batch)) + marker)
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
