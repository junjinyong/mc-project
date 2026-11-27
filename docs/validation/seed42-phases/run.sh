#!/usr/bin/env bash
# Sequential same-node seed-42 observations. Invoke under a two-node Slurm allocation.
set -euo pipefail
root="$PWD/obj/validation/seed42-phases"
out="$root/runs/${SLURM_JOB_ID:?use Slurm}"
mkdir -p "$out"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
index=0
for mode in "$@"; do
    case "$mode" in
        off) exe="$PWD/obj/validation/round-four/release/main" ;;
        on) exe="$root/trace/main" ;;
        gpu) exe="$root/gpu/main" ;;
        old) exe="$PWD/obj/validation/round-four/base/main" ;;
        *) exit 2 ;;
    esac
    dir="$out/$((++index))-$mode"
    mkdir "$dir"
    export MC_TRACE_PREFIX="$dir/rank"
    sha256sum "$exe" > "$dir/hash"
    echo "$SLURM_JOB_NODELIST" > "$dir/nodes"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
        --mca oob_tcp_if_exclude lo,docker0 --np 8 --map-by ppr:4:node \
        -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE \
        -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x MC_TRACE_PREFIX \
        "$exe" -n 1024 -v --seed 42 -o /dev/null > "$dir/eval.log" 2>&1
    rg '^Weighted E2E latency|^Mismatched requests' "$dir/eval.log"
done
