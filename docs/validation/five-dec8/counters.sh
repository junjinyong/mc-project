#!/usr/bin/env bash
set -euo pipefail
root=obj/validation/five-dec8
fixed="$root/fixed-${1:?fixed fixture job ID}"
out="$root/counters-${SLURM_JOB_ID:?compute allocation required}"
mkdir -p "$out"
export TMPDIR="$PWD/$out"
ncu=/usr/local/cuda/bin/ncu
metrics=gpu__time_duration.sum,dram__bytes_read.sum,lts__t_sectors_op_read.sum,smsp__inst_executed.sum
for arm in base cache activate; do
    filter=native_expert
    count=2
    if [[ "$arm" != cache ]]; then filter='native_expert|activate_experts'; count=3; fi
    "$ncu" --profile-from-start off --kernel-name-base demangled --kernel-name "regex:$filter" \
      --launch-count "$count" --clock-control none --cache-control none --metrics "$metrics" \
      -o "$out/$arm" "$fixed/e-$arm" 16 /dev/null > "$out/$arm.log" 2>&1
    "$ncu" --import "$out/$arm.ncu-rep" --page raw --print-units base --csv > "$out/$arm.csv"
done
