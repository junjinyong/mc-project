#!/usr/bin/env bash
set -euo pipefail
dir="$PWD/obj/validation/follow3"
export F3_SNAPSHOT=${F3_SNAPSHOT:-trace}
trace="$dir/$F3_SNAPSHOT/main"
if [[ ${1:-} == rank ]]; then
    if [[ $OMPI_COMM_WORLD_RANK == 1 && $2 == 42 ]]; then
        export TMPDIR="$F3_TRACE"
        exec /usr/local/cuda/bin/nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop -o "$F3_TRACE/graph" "$trace" -v -n 1024 --seed "$2" -o /dev/null
    fi
    exec "$trace" -v -n 1024 --seed "$2" -o /dev/null
fi
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
for seed in "$@"; do
    export F3_TRACE="$dir/${SLURM_JOB_ID:?}-$seed"
    mkdir -p "$F3_TRACE"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
        --np 8 --map-by ppr:4:node -x F3_TRACE -x F3_SNAPSHOT -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE \
        -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE bash docs/validation/follow3/profile.sh rank "$seed" > "$F3_TRACE/eval.log" 2>&1
    rg '^Weighted E2E latency|^Mismatched requests' "$F3_TRACE/eval.log"
    if [[ -s "$F3_TRACE/graph.nsys-rep" ]]; then
        /usr/local/cuda/bin/nsys export --type sqlite -o "$F3_TRACE/graph.sqlite" "$F3_TRACE/graph.nsys-rep" > "$F3_TRACE/export.log" 2>&1
        python3 docs/validation/follow3/graph.py "$F3_TRACE/graph.sqlite" > "$F3_TRACE/graph.tsv"
    fi
done
