#!/bin/bash
# Capture one rank's annotated batch alongside seven uninstrumented MPI peers.
set -euo pipefail
: "${SLURM_JOB_ID:?run inside a two-node allocation}"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
export MC_SYSTEMS_DIR="$PWD/obj/validation/worker-profile/$SLURM_JOB_ID/systems"
baseline=${1:?supply the uninstrumented executable}
source_dir=${2:?supply the annotated Systems build directory}
mkdir -p "$MC_SYSTEMS_DIR"
srun -N1 -n1 -c4 make -C "$source_dir" -j4
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
    --np 8 --map-by ppr:4:node -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_SYSTEMS_DIR bash -c '
    if [[ $OMPI_COMM_WORLD_RANK == 4 ]]; then
        export TMPDIR="$MC_SYSTEMS_DIR"
        exec /usr/local/cuda/bin/nsys profile --cuda-graph-trace=node --trace=cuda,nvtx \
            --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop \
            -o "$MC_SYSTEMS_DIR/replay" "$2/main" -v -n 1024 --seed 73 -o /dev/null
    fi
    exec "$1" -v -n 1024 --seed 73 -o /dev/null
    ' _ "$baseline" "$source_dir" > "$MC_SYSTEMS_DIR/evaluator.log" 2>&1
rg '^captured|^Mismatched requests|^Weighted E2E latency' "$MC_SYSTEMS_DIR/evaluator.log"
srun -N1 -n1 /usr/local/cuda/bin/nsys export --type sqlite -o "$MC_SYSTEMS_DIR/replay.sqlite" "$MC_SYSTEMS_DIR/replay.nsys-rep"
