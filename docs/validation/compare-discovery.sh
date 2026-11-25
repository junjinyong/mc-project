#!/bin/bash
# One exclusive eight-GPU allocation, seed then up to four executable paths.
set -euo pipefail
: "${SLURM_JOB_ID:?requires a two-node allocation}"
seed=${1:?supply the seed}
shift
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
dir="obj/validation/discovery/$SLURM_JOB_ID-$seed"
mkdir -p "$dir"
index=0
for exe in "$@"; do
    ((++index))
    log="$dir/$index-$(basename "$(dirname "$exe")").log"
    sha256sum "$exe" > "$log"
    extra=()
    if [[ ${MC_TRACE_SERIES:-0} == 1 ]]; then
        mkdir -p "${log%.log}"
        export MC_TRACE_PREFIX="$PWD/${log%.log}/rank"
        extra=(-x MC_TRACE_PREFIX)
    fi
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
        --np 8 --map-by ppr:4:node -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
        -x MC_BATCH_SIZE -x MC_PREFILL_BATCH "${extra[@]}" "$exe" -v -n 1024 --seed "$seed" -o /dev/null >> "$log" 2>&1
    echo "$log"
    rg '^Weighted E2E latency|^Mismatched requests' "$log"
done
