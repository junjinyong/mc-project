#!/usr/bin/env bash
set -euo pipefail
r="$PWD/obj/validation/expert-padding"
out="$r/survey-$SLURM_JOB_ID"
mkdir -p "$out"
make -C "$r/survey" -j6 > "$out/build.log" 2>&1
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
for spec in "$@"; do
    seed=${spec%/*}
    mode=${spec#*/}
    export PAD_DIR="$out/$seed-$mode"
    mkdir "$PAD_DIR"
    exe="$r/survey/main"
    if [[ $mode == control ]]; then exe="$PWD/obj/validation/round-four/expert-packed/main"; fi
    sha256sum "$exe" > "$PAD_DIR/hash"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
        --np 8 --map-by ppr:4:node -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x PAD_DIR \
        -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE "$exe" -n 1024 -v --seed "$seed" -o /dev/null > "$PAD_DIR/eval.log" 2>&1
    rg '^Weighted E2E latency|^Mismatched requests' "$PAD_DIR/eval.log"
done
