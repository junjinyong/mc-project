#!/bin/bash
# Run inside a Slurm allocation. All output paths refer to the repo root.
set -euo pipefail
: "${SLURM_JOB_ID:?requires a compute allocation}"
mode=${1:?use counter or survey}
seed=${2:?supply an evaluator seed}
work="$PWD/obj/validation/expert-traffic"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mpi=(mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0
     -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE -x MC_PREFILL_BATCH)
case "$mode" in
    counter)
        export MC_ROUTE_BATCH=${3:?supply the full batch ordinal} MC_ROUTE_STEP=${4:?supply the decode step}
        dir="$work/$SLURM_JOB_ID/$seed-$MC_ROUTE_BATCH-$MC_ROUTE_STEP"
        mkdir -p "$dir"
        export MC_ROUTE_TRACE="$dir" TMPDIR="$dir"
        ncu=/usr/local/cuda/bin/ncu
        metrics=dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
        "${mpi[@]}" -np 1 -x MC_ROUTE_TRACE -x MC_ROUTE_BATCH -x MC_ROUTE_STEP -x TMPDIR \
            "$ncu" --profile-from-start off --graph-profiling node --kernel-name-base demangled \
            --kernel-name 'regex:tensor_core_projection.*Projection.1>' --launch-count 32 \
            --cache-control none --clock-control none --metrics "$metrics" -o "$dir/gate-up" \
            "$work/build/main" -v -n 128 --seed "$seed" -o /dev/null > "$dir/evaluator.log" 2>&1
        srun -N1 -n1 "$ncu" --import "$dir/gate-up.ncu-rep" --page raw --print-units base --csv > "$dir/counters.csv"
        ;;
    survey)
        baseline=${3:?supply the uninstrumented executable}
        dir="$work/$SLURM_JOB_ID/$seed-survey"
        mkdir -p "$dir"
        export MC_ROUTE_TRACE="$dir"
        unset MC_ROUTE_BATCH MC_ROUTE_STEP
        mpi+=(--np 8 --map-by ppr:4:node)
        "${mpi[@]}" "$baseline" -v -n 1024 --seed "$seed" -o /dev/null > "$dir/control.log" 2>&1
        "${mpi[@]}" -x MC_ROUTE_TRACE "$work/build/main" -v -n 1024 --seed "$seed" -o /dev/null > "$dir/evaluator.log" 2>&1
        rg '^Weighted E2E latency|^Mismatched requests' "$dir/control.log"
        ;;
    *) exit 2 ;;
esac
rg '^Weighted E2E latency|^Mismatched requests' "$dir/evaluator.log"
echo "$dir"
