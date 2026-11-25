#!/bin/bash
# One GPU allocation. The source copy must have profile-forward.py --full-batch 2 applied.
set -euo pipefail
: "${SLURM_JOB_ID:?requires Slurm}"
build=${1:?supply the annotated build directory}
phase=${2:?use prefill or decode}
[[ $phase == prefill || $phase == decode ]]
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
dir="$PWD/obj/validation/discovery/$SLURM_JOB_ID-$phase"
mkdir -p "$dir"
export TMPDIR="$dir"
srun -N1 -n1 -c4 make -C "$build" -j4 > "$dir/build.log" 2>&1
for op in q o; do
    skip=0
    if [[ $op == o ]]; then skip=3; fi
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 \
        -x TMPDIR -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE -x MC_PREFILL_BATCH \
        /usr/local/cuda/bin/ncu --profile-from-start off --graph-profiling node --nvtx --nvtx-include "$phase/" \
        --kernel-name-base demangled --kernel-name 'regex:tensor_core_projection.*Projection.0>' \
        --launch-skip "$skip" --launch-count 1 --clock-control none --cache-control none \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
        -o "$dir/$op" "$build/main" -v -n 128 --seed 73 -o /dev/null > "$dir/$op.log" 2>&1
    srun -N1 -n1 /usr/local/cuda/bin/ncu --import "$dir/$op.ncu-rep" --page raw --print-units base --csv > "$dir/$op.csv"
    rg 'captured step=0|Mismatched requests' "$dir/$op.log"
done
