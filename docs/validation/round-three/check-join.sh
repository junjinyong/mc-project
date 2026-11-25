#!/usr/bin/env bash
# Two local MPI ranks exercise refill credits, separate receiver tags and early completions.
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocation}"
p=$1
d="$p/join-fixture"
mkdir -p "$d"
cp "$p/src/model.cu" "$d/"
python3 - "$d/model.cu" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]); s=p.read_text()
def edit(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
edit('#include "model.h"', '#include "model.h"\nint join_test_sample(int,int,std::size_t);\nvoid join_test_count(int);')
pos=s.index('\n};',s.index('struct PhiTinyMoEModel::Request {'))
s=s[:pos]+'\n    int test_marker=0;'+s[pos:]
edit('const int next = sampled[r];','if (req.generated.empty()) req.test_marker=req.input.back();\n                const int next=join_test_sample(sampled[r],req.test_marker,req.generated.size());')
edit('if (nonblocking) {','if (nonblocking && std::getenv("MC_TEST_DISABLE_JOIN")) return false;\n        if (nonblocking) {')
edit('        return !ids.empty();','        if (nonblocking) join_test_count(ids.size());\n        return !ids.empty();')
p.write_text(s)
PY
srun -N1 -n1 -c6 /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d" -I"$p/include" \
    $(mpicc --showme:compile) docs/validation/round-three/join-check.cu \
    "$p"/obj/{tensor,layer,model_loader}.o -lmpi -lmpi_cxx -o "$d/check"
for n in 1 2; do
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np "$n" "$d/check"
done
