#!/usr/bin/env bash
# Count host comparisons and time CPU maintenance separately from device KV copies.
set -euo pipefail
: "${SLURM_JOB_ID:?requires compute allocation}"
r="$PWD/obj/validation/round-three"
d="$r/replacement-$SLURM_JOB_ID"
mkdir -p "$d"
git archive 91c8c66 Makefile include src run.sh | tar -x -C "$d"
python3 - "$d/src/model.cu" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
source = p.read_text()
def edit(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)
edit('#include "model.h"', '#include "model.h"\n#include <chrono>\n#include <cstdio>')
edit('    bool lru;', '''    bool lru;
    using Clock = std::chrono::steady_clock;
    long long lookup_ns = 0, touch_ns = 0, lookups = 0, touches = 0;
    ~PrefixHistory() {
        if (lookups) std::fprintf(stderr, "prefix_cpu lru=%d lookups=%lld lookup_ns=%lld touches=%lld touch_ns=%lld\\n",
                                  int(lru),lookups,lookup_ns,touches,touch_ns);
    }''')
edit('        for (auto it = entries.begin();', '        const auto lookup_begin = Clock::now();\n        for (auto it = entries.begin();')
edit('        if (source == entries.end()) return;', '''        ++lookups;
        lookup_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-lookup_begin).count();
        if (source == entries.end()) return;''')
marker = '        if (lru) entries.splice(entries.end(), entries, source);'
edit(marker, '        const auto touch_begin = Clock::now();\n' + marker + '''
        ++touches;
        touch_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-touch_begin).count();''')
p.write_text(source)
PY
srun -N1 -n1 -c6 make -j6 -C "$d" > "$d/build.log" 2>&1
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16
for policy in fifo lru; do
    export MC_PREFIX_CACHE=$policy
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 \
        -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE "$d/main" -v -n 1024 --seed 42 -o /dev/null > "$d/$policy.log" 2>&1
    rg 'prefix_cpu|Mismatched requests' "$d/$policy.log"
done
