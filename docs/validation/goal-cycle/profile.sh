#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == rank ]]; then
    if [[ $OMPI_COMM_WORLD_RANK != 1 ]]; then exec "$BINARY/main" -n 1024 -v --seed 42 -o /dev/null; fi
    exec /usr/local/cuda/bin/nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o "$PROFILE/graph" "$MARKED/main" -n 1024 -v --seed 42 -o /dev/null
fi
tag=${1:?scored build}
export PROFILE="$PWD/obj/validation/goal-cycle/profile-$SLURM_JOB_ID"
export BINARY="$PWD/obj/validation/round-four/$tag" MARKED="$PROFILE/marked"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mkdir -p "$MARKED"
cp -r "$BINARY/src" "$BINARY/include" "$BINARY/Makefile" "$MARKED/"
python3 docs/validation/decode-first/mark.py "$MARKED"
# Reuse verified unchanged objects; dependency rebuilding is managed by make.
mkdir "$MARKED/obj"
cp -p "$BINARY/obj/"*.o "$MARKED/obj/"
touch "$MARKED/src/model.cu"
make -C "$MARKED" -j8 > "$PROFILE/build.log" 2>&1
sha256sum "$BINARY/main" "$MARKED/main" > "$PROFILE/hashes"
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
    --np 8 --map-by ppr:4:node -x PROFILE -x BINARY -x MARKED -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE \
    -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE bash docs/validation/goal-cycle/profile.sh rank > "$PROFILE/eval.log" 2>&1
rg '^Weighted E2E latency|^Mismatched requests' "$PROFILE/eval.log"
/usr/local/cuda/bin/nsys export --type sqlite -o "$PROFILE/capture.sqlite" "$PROFILE/graph.nsys-rep" > "$PROFILE/export.log" 2>&1
python3 docs/validation/goal-cycle/graph.py "$PROFILE/capture.sqlite" > "$PROFILE/graph.tsv"
cat "$PROFILE/graph.tsv"
