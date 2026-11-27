#!/usr/bin/env bash
set -euo pipefail
label=${1:?label}
exe=${2:?fixed-route harness}
out="$PWD/obj/validation/expert-padding/counters-$SLURM_JOB_ID"
mkdir -p "$out"
export TMPDIR="$out" MC_TEST_LAYER=15
ncu=/usr/local/cuda/bin/ncu
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum
for rows in 1 4 16; do
    stem="$out/$label-$rows"
    "$exe" "$rows" "$stem.bin" > "$stem.time"
    "$ncu" --profile-from-start off --kernel-name-base demangled --kernel-name 'regex:(pack_expert_inputs|native_expert|activate_experts|combine_down)' \
        --launch-count 5 --clock-control none --cache-control none --metrics "$metrics" \
        -o "$stem" "$exe" "$rows" /dev/null > "$stem.ncu.log" 2>&1
    "$ncu" --import "$stem.ncu-rep" --page raw --print-units base --csv > "$stem.csv"
done
