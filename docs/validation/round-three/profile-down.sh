#!/usr/bin/env bash
# Profile the same full batch on a single worker for both implementations.
set -euo pipefail
: "${SLURM_JOB_ID:?requires a compute allocation}"
root="$PWD/obj/validation/round-three"
out="$root/profiles/$SLURM_JOB_ID"
mkdir -p "$out"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 TMPDIR="$out"
nsys=/usr/local/cuda/bin/nsys
for name in counters counters-fused; do
    srun -N1 -n1 -c6 make -j6 -C "$root/$name" > "$out/$name-build.log" 2>&1
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 \
        -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x TMPDIR "$nsys" profile --trace=cuda,nvtx \
        --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o "$out/$name" "$root/$name/main" -v -n 128 --seed 73 -o /dev/null \
        > "$out/$name.log" 2>&1
    srun -N1 -n1 "$nsys" export --type sqlite -o "$out/$name.sqlite" "$out/$name.nsys-rep" >> "$out/$name.log" 2>&1
    rg 'captured step=0|Mismatched requests' "$out/$name.log"
done
python3 docs/validation/round-three/down-phases.py "$out"
