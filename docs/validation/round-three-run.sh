#!/usr/bin/env bash
# Compare installed snapshots in one two-node allocation. Arguments are seed/label.
set -euo pipefail
: "${SLURM_JOB_ID:?run inside an allocation}"
root="$PWD/obj/validation/round-three"
out="$root/runs/$SLURM_JOB_ID"
mkdir -p "$out"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
index=0
for spec in "$@"; do
    seed=${spec%/*}
    label=${spec#*/}
    exe="$root/$label/main"
    export MC_PREFIX_CACHE=off
    case "$label" in
        off|fifo|lru) exe="$root/prefix/main"; MC_PREFIX_CACHE=$label ;;
        clock-*) exe="$root/clock/main"; MC_PREFIX_CACHE=${label#clock-} ;;
        trace-prefix-off|trace-prefix-fifo) exe="$root/trace-prefix/main"; MC_PREFIX_CACHE=${label##*-} ;;
        trace-final) MC_PREFIX_CACHE=fifo ;;
        fifo-*) MC_PREFIX_CACHE=fifo ;;
        base)
            release="$PWD/obj/benchmarks/builds/release-4adcac6/main"
            if [[ -x $release ]]; then exe=$release; fi
            ;;
    esac
    log="$out/$((++index))-$seed-$label.log"
    sha256sum "$exe" > "$log"
    optional=()
    if [[ $label == trace-* ]]; then
        export MC_TRACE_PREFIX="${log%.log}/rank"
        mkdir -p "${log%.log}"
        optional+=(-x MC_TRACE_PREFIX)
    fi
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
        --np 8 --map-by ppr:4:node -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
        -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE "${optional[@]}" "$exe" \
        -v -n 1024 --seed "$seed" -o /dev/null >> "$log" 2>&1
    echo "$log"
    rg '^Weighted E2E latency|^Mismatched requests' "$log"
done
