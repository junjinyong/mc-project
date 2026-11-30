#!/usr/bin/env bash
set -euo pipefail
cand="$PWD/obj/validation/round-four/goal-mpihalf"
out="$PWD/obj/validation/goal-queue/mpi-$SLURM_JOB_ID"
mkdir -p "$out"
make -C "$cand" -j6 > "$out/build.log" 2>&1
sha256sum "$cand/main"
mpi_options=(--bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 2)
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
for arm in base candidate; do
    mkdir -p "$out/$arm"
    if [[ "$arm" == base ]]; then
        git show b38deb8:src/model.cu > "$out/$arm/model.cu"
        git show b38deb8:include/model.h > "$out/$arm/model.h"
    else
        cp "$cand/src/model.cu" "$cand/include/model.h" "$out/$arm/"
    fi
    python3 - "$out/$arm/model.cu" <<'PY'
from pathlib import Path
import sys
f=Path(sys.argv[1])
s=f.read_text()
def instrument(old,new):
    global s
    assert s.count(old)==1, old
    s=s.replace(old,new)
instrument('#include "model.h"', '#include "model.h"\nint fixture_sample(int, int, std::size_t);')
pos=s.index('\n};', s.index('struct PhiTinyMoEModel::Request {'))
s=s[:pos]+'\n    int marker = 0;'+s[pos:]
instrument('                const int next = sampled[r];',
           '                if (req.generated.empty()) req.marker = req.input.back();\n'
           '                const int next = fixture_sample(sampled[r], req.marker, req.generated.size());')
instrument('    while (queue.take(limit, inputs, ids)) {',
           '    if (worker == 0) return;\n    while (queue.take(limit, inputs, ids)) {')
f.write_text(s)
PY
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$out/$arm" -I"$cand/include" \
        $(mpicc --showme:compile) docs/validation/goal-queue/mpi-fixture.cu \
        "$cand"/obj/{tensor,layer,model_loader}.o -lmpi -lmpi_cxx -o "$out/$arm/check"
    mpirun "${mpi_options[@]}" "$out/$arm/check" "$out/$arm.bin"
done
cmp "$out/base.bin" "$out/candidate.bin"
sha256sum "$out/base.bin" "$out/candidate.bin"
rm -- "$out/base.bin" "$out/candidate.bin"
export MC_BATCH_SIZE=4 MC_PREFILL_BATCH=4 MC_PREFIX_CACHE=fifo
mpirun "${mpi_options[@]}" "$cand/main" -n 96 -v --seed 42 -o /dev/null > "$out/online.log" 2>&1
rg '^Weighted E2E latency|^Mismatched requests' "$out/online.log"
rg -q '^Mismatched requests: 0/96' "$out/online.log"
