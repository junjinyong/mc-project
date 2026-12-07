#!/usr/bin/env bash
set -eu -o pipefail
: "${SLURM_JOB_ID:?run on a compute node}"
arm=$1
snapshot=$2
out="${3:-$PWD/obj/validation/async-a-profile-$SLURM_JOB_ID}"
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp"
nv=/usr/local/cuda/bin
"$nv/nvcc" -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$snapshot/include" docs/validation/discovery-qo.cu "$snapshot"/obj/{tensor,model_loader}.o -o "$out/$arm-fixture"
metrics=gpu__time_duration.sum,launch__registers_per_thread,launch__shared_mem_per_block_allocated,smsp__warps_eligible.avg.per_cycle_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,dram__bytes_read.sum
echo "$SLURM_JOB_ID $SLURM_JOB_NODELIST"
"$nv/ncu" --kernel-name-base function --kernel-name 'regex:.*prefill_qo_projection.*' --launch-skip 2 --launch-count 1 --clock-control base --cache-control none --metrics "$metrics" -o "$out/$arm" "$out/$arm-fixture" 241
"$nv/ncu" --import "$out/$arm.ncu-rep" --page raw --print-units base --csv > "$out/$arm.csv"
