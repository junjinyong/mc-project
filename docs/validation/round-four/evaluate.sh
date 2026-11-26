#!/usr/bin/env bash
# Run sequential snapshot comparisons on one exclusive allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?use a Slurm allocation}"
root="$PWD/obj/validation/round-four"
out="$root/runs/$SLURM_JOB_ID"
mkdir -p "$out"
gpus=${ROUND_FOUR_GPUS:-4}
count=${ROUND_FOUR_REQUESTS:-1024}
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
index=0
for spec in "$@"; do
    seed=${spec%/*}
    label=${spec#*/}
    exe="$root/$label/main"
    stem="$out/$((++index))-$seed-$label"
    log="$stem.log"
    sha256sum "$exe" > "$log"
    echo "job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST label=$label seed=$seed ranks=$((SLURM_NNODES * gpus)) requests=$count caps=16/16 fifo warmup=off" >> "$log"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
        --np "$((SLURM_NNODES*gpus))" --map-by "ppr:$gpus:node" \
        -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE \
        "$exe" -v -n "$count" --seed "$seed" -o /dev/null >> "$log" 2>&1
    rg '^Weighted E2E latency|^Mismatched requests' "$log"
done
