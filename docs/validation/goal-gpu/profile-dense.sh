#!/usr/bin/env bash
set -euo pipefail
out="$PWD/obj/validation/goal-gpu/$SLURM_JOB_ID"
mkdir -p "$out"
export TMPDIR="$out"
export TEST_ROWS=16
ncu=/usr/local/cuda/bin/ncu
exe=${1:?fixed projection test executable}
sha256sum "$exe"
for tag in qkv o head; do
    if [[ "$tag" == qkv ]]; then pattern='regex:decode_qkv_product|finish_decode_qkv'; else pattern='regex:packed_decode_projection|finish_projection'; fi
    "$ncu" --profile-from-start off --kernel-name-base function --kernel-name "$pattern" \
        --launch-count 2 --clock-control none --cache-control none \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,smsp__warps_eligible.avg.per_cycle_active,dram__throughput.avg.pct_of_peak_sustained_elapsed \
        -o "$out/$tag" "$exe" "$tag" /dev/null > "$out/$tag.log" 2>&1
    "$ncu" --import "$out/$tag.ncu-rep" --page raw --print-units base --csv > "$out/$tag.csv"
done
