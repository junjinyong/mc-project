#!/usr/bin/env bash
set -euo pipefail
seed=${1:-1352393831}
repeat=${2:-3}
root=$PWD
d=$root/obj/validation/dec7/host
v=$root/docs/validation/dec7-host
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mpi=(mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0
     --np 8 --map-by ppr:4:node -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE
     -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE)
for (( i=1; i<=repeat; ++i )); do
    export MC_HOST_HISTORY="$d/$SLURM_JOB_ID-$i"
    mkdir "$MC_HOST_HISTORY"
    echo "$SLURM_JOB_ID $SLURM_JOB_NODELIST release host-only $seed $i" > "$MC_HOST_HISTORY/metadata"
    sha256sum "$d/build/main" >> "$MC_HOST_HISTORY/metadata"
    "${mpi[@]}" -x MC_HOST_HISTORY "$d/build/main" -v -n 1024 --seed "$seed" -o /dev/null > "$MC_HOST_HISTORY/eval.log" 2>&1
    rg '^Weighted E2E latency|^Grading E2E latency|^Mismatched requests|Validation mismatch' "$MC_HOST_HISTORY/eval.log"
    python3 -B "$v/check.py" "$MC_HOST_HISTORY" | tee "$MC_HOST_HISTORY/summary.txt"
    if [[ -f "$MC_HOST_HISTORY/affected.txt" ]]; then
        echo "Wrong result captured at $MC_HOST_HISTORY"
        break
    fi
done
