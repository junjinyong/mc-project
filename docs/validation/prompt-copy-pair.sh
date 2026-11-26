#!/usr/bin/env bash
# Run from the baseline checkout inside a Slurm allocation. Each argument is seed/mode.
set -euo pipefail
: "${SLURM_JOB_ID:?run inside a Slurm allocation}"
: "${PROMPT_COPY_BINARY:=$PWD/obj/validation/prompt-copy-experiment/main}"
: "${PROMPT_COPY_CONTROL:=$PWD/main}"
gpus=${PROMPT_COPY_GPUS:-4}
count=${PROMPT_COPY_REQUESTS:-1024}
out="$PWD/obj/validation/prompt-copy-runs/$SLURM_JOB_ID"
mkdir -p "$out"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
unset MC_PROMPT_COPY_TRACE
trace=()
if [[ ${PROMPT_COPY_TRACE:-0} == 1 ]]; then
    export MC_PROMPT_COPY_TRACE=1
    trace=(-x MC_PROMPT_COPY_TRACE)
fi
position=0
for spec in "$@"; do
    seed=${spec%/*}
    mode=${spec#*/}
    case "$mode" in
        greedy) exe=$PROMPT_COPY_CONTROL; export MC_PROMPT_COPY=0 ;;
        copy) exe=$PROMPT_COPY_BINARY; export MC_PROMPT_COPY=2 ;;
        off) exe=$PROMPT_COPY_BINARY; export MC_PROMPT_COPY=0 ;;
        *) echo "Unknown mode $mode" >&2; exit 2 ;;
    esac
    stem="$out/$((++position))-$seed-$mode"
    result=/dev/null
    if [[ ${PROMPT_COPY_KEEP_SMALL:-0} == 1 && $count -le 32 ]]; then result="$stem.bin"; fi
    sha256sum "$exe" > "$stem.log"
    echo "Job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST GPUs per node $gpus seed $seed requests $count FIFO caps 16/16 mode $mode" | tee -a "$stem.log"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 \
        --np "$((SLURM_NNODES*gpus))" --map-by "ppr:$gpus:node" \
        -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE -x MC_BATCH_SIZE -x MC_PREFILL_BATCH \
        -x MC_PREFIX_CACHE -x MC_PROMPT_COPY "${trace[@]}" "$exe" -v -n "$count" --seed "$seed" -o "$result" >> "$stem.log" 2>&1
    rg '^Weighted E2E latency|^Mismatched requests|^Validation:' "$stem.log"
done
