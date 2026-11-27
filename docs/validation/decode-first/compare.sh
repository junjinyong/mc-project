#!/usr/bin/env bash
# Each allocation runs an ordered list of seed/executable pairs.
set -euo pipefail
root="$PWD/obj/validation"
out="${MC_COMPARE_ROOT:-$root/decode-first/runs}/${SLURM_JOB_ID:?use Slurm}"
mkdir -p "$out"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
index=0
for spec in "$@"; do
    seed=${spec%/*}
    label=${spec#*/}
    case "$label" in
        base) exe="$root/round-four/release/main" ;;
        gpu-base) exe="$root/seed42-phases/gpu/main" ;;
        gpu-expert) exe="$root/expert-layout/gpu-packed/main" ;;
        grouped|gpu-grouped) exe="$root/decode-first/$label/main" ;;
        *) exe="${MC_COMPARE_BIN_ROOT:?set the snapshot directory for custom labels}/$label/main" ;;
    esac
    dir="$out/$((++index))-$seed-$label"
    mkdir "$dir"
    sha256sum "$exe" > "$dir/hash"
    echo "$SLURM_JOB_NODELIST" > "$dir/nodes"
    export MC_TRACE_PREFIX="$dir/rank"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
        --mca oob_tcp_if_exclude lo,docker0 --np 8 --map-by ppr:4:node \
        -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE \
        -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x MC_TRACE_PREFIX \
        "$exe" -n 1024 -v --seed "$seed" -o /dev/null > "$dir/eval.log" 2>&1
    rg '^Weighted E2E latency|^Mismatched requests' "$dir/eval.log"
done
