#!/usr/bin/env bash
# Collect only rank 1. The seven other workers use the unmodified release binary.
set -euo pipefail
root="$PWD/obj/validation/deploy16"
if [[ "${1:-}" == rank ]]; then
    if [[ "$OMPI_COMM_WORLD_RANK" != 1 ]]; then
        exec "$PWD/obj/validation/round-four/deployed16/main" -v -n 1024 --seed 42 -o /dev/null
    fi
    nvidia-smi --query-gpu=uuid,name --format=csv,noheader > "$PAD_DIR/visible-gpus"
    /usr/local/cuda/bin/nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$PAD_DIR/graph" "$root/profile-src/main" \
        -v -n 1024 --seed 42 -o /dev/null
    python3 -B docs/validation/deploy16/masks.py "$PAD_DIR" > "$PAD_DIR/replay-masks.tsv"
    "$root/packed-stream" "$PAD_DIR/replay-masks.tsv" > "$PAD_DIR/packed-stream.tsv" 2> "$PAD_DIR/replay-device"
    exit
fi
export PAD_DIR="$root/$SLURM_JOB_ID-online" MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mkdir "$PAD_DIR"
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler=-fopenmp -I"$root/profile-src/include" \
    docs/validation/deploy16/packed-stream.cu "$root/profile-src"/obj/{tensor,model_loader}.o -o "$root/packed-stream"
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
  --np 8 --map-by ppr:4:node -x PAD_DIR -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
  -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE bash docs/validation/deploy16/online-profile.sh rank > "$PAD_DIR/evaluator.log" 2>&1
rg '^Weighted E2E latency|^Mismatched requests' "$PAD_DIR/evaluator.log"
[[ -s "$PAD_DIR/graph.nsys-rep" ]]
/usr/local/cuda/bin/nsys export --type sqlite -o "$PAD_DIR/graph.sqlite" "$PAD_DIR/graph.nsys-rep" > "$PAD_DIR/export.log"
python3 docs/validation/width24-decision/graph.py "16=$PAD_DIR/graph.sqlite" > "$PAD_DIR/graph.tsv"
