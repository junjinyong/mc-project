#!/usr/bin/env bash
set -euo pipefail
r="$PWD/obj/validation/dec7/trace"
action=${1:?specify online or replay}
arm=${2:?specify arm}
arg=${3:?specify seed or plan directory}
suffix=${4:-1}
export MC_DIAG_DIR="$r/$SLURM_JOB_ID-$action-$arm-$suffix"
mkdir "$MC_DIAG_DIR"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mpi=(mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0
     --np 8 --map-by ppr:4:node -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE
     -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x MC_DIAG_DIR)
echo "$SLURM_JOB_ID $SLURM_JOB_NODELIST $action $arm $arg" > "$MC_DIAG_DIR/metadata"
if [[ $action == online ]]; then
    sha256sum "$r/$arm/main" >> "$MC_DIAG_DIR/metadata"
    export MC_DIAG_RAW=1
    "${mpi[@]}" -x MC_DIAG_RAW "$r/$arm/main" -v -n 1024 --seed "$arg" -o /dev/null > "$MC_DIAG_DIR/eval.log" 2>&1
    rg '^Weighted E2E latency|^Grading E2E latency|^Mismatched requests|Validation mismatch' "$MC_DIAG_DIR/eval.log"
elif [[ $action == replay ]]; then
    sha256sum "$r/$arm/replay" >> "$MC_DIAG_DIR/metadata"
    "${mpi[@]}" "$r/$arm/replay" "$arg" >"$MC_DIAG_DIR/replay.log" 2>&1
else exit 2; fi
