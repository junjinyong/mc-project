#!/bin/bash
set -euo pipefail
root="$PWD/obj/validation/decode-first"
profile="$root/profile-${1:?baseline or candidate label}"
score=${2:?unprofiled executable}
out="$root/profiles/$SLURM_JOB_ID"
mkdir -p "$out"
srun -N1 -n1 -c6 make -C "$profile" -j6 > "$out/build.log" 2>&1
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 --np 8 --map-by ppr:4:node \
    -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    bash -c 'if [[ $OMPI_COMM_WORLD_RANK == 4 ]]; then
        export TMPDIR="$3"
        exec /usr/local/cuda/bin/nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o "$3/graph" "$2/main" -v -n 1024 --seed 42 -o /dev/null
    fi
    exec "$1" -v -n 1024 --seed 42 -o /dev/null' _ "$score" "$profile" "$out" > "$out/eval.log" 2>&1
rg '^Weighted E2E latency|^Mismatched requests' "$out/eval.log"
srun -N1 -n1 /usr/local/cuda/bin/nsys export --type sqlite -o "$out/graph.sqlite" "$out/graph.nsys-rep"
