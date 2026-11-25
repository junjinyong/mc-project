#!/bin/bash
# Run the original and traced executables on the same eight-GPU allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?run inside a two-node allocation}"
baseline=${1:?supply the uninstrumented executable}
diagnostic=${2:?supply the instrumented executable}
shift 2
export MC_BATCH_SIZE=${MC_BATCH_SIZE:-16}
export MC_PREFILL_BATCH=${MC_PREFILL_BATCH:-$MC_BATCH_SIZE}
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
for seed in "$@"; do
    dir="$PWD/obj/validation/worker-profile/$SLURM_JOB_ID/$MC_BATCH_SIZE-$MC_PREFILL_BATCH/$seed"
    mkdir -p "$dir"
    echo "$MC_BATCH_SIZE $MC_PREFILL_BATCH" > "$dir/caps.txt"
    export MC_TRACE_PREFIX="$dir/rank"
    order=(control trace)
    if (( seed % 2 == 0 )); then order=(trace control); fi
    for mode in "${order[@]}"; do
        exe="$baseline"
        if [[ $mode == trace ]]; then exe="$diagnostic"; fi
        mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
            --mca oob_tcp_if_exclude lo,docker0 --np 8 --map-by ppr:4:node \
            -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE \
            -x MC_PREFILL_BATCH -x MC_TRACE_PREFIX "$exe" -v -n 1024 --seed "$seed" -o /dev/null \
            > "$dir/$mode.log" 2>&1
        echo "$seed $mode"
        rg '^Weighted E2E latency|^Mismatched requests' "$dir/$mode.log"
    done
done
