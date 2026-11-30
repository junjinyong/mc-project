#!/usr/bin/env bash
set -euo pipefail
r="$PWD/obj/validation/burst-prefill"
if [[ "${1:-}" == worker ]]; then
    args=("$PROFILE_EXE" -n 1024 -v --seed "$PROFILE_SEED" -o /dev/null)
    if [[ "$OMPI_COMM_WORLD_RANK" != 1 ]]; then exec "${args[@]}"; fi
    exec /usr/local/cuda/bin/nsys profile --trace=cuda,nvtx --cuda-graph-trace=graph --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$PROFILE_DIR/prefills" "${args[@]}"
fi
label=${1:?profile build}
export PROFILE_SEED=${2:-42} PROFILE_DIR="$r/$SLURM_JOB_ID"
export PROFILE_EXE="$r/$label/main" MC_TRACE_PREFIX="$PROFILE_DIR/rank"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mkdir -p "$PROFILE_DIR"
make -C "$r/$label" -j6 > "$PROFILE_DIR/build.log" 2>&1
sha256sum "$PROFILE_EXE" > "$PROFILE_DIR/hash"
echo "$SLURM_JOB_NODELIST" > "$PROFILE_DIR/nodes"
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
    --np 8 --map-by ppr:4:node -x PROFILE_DIR -x PROFILE_SEED -x PROFILE_EXE -x MC_TRACE_PREFIX \
    -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    bash docs/validation/burst-prefill/profile.sh worker > "$PROFILE_DIR/eval.log" 2>&1
rg '^Weighted E2E latency|^Mismatched requests' "$PROFILE_DIR/eval.log"
/usr/local/cuda/bin/nsys export --type sqlite -o "$PROFILE_DIR/prefills.sqlite" "$PROFILE_DIR/prefills.nsys-rep" > "$PROFILE_DIR/export.log" 2>&1
