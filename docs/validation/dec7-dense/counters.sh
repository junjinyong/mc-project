#!/usr/bin/env bash
set -euo pipefail
r="$PWD/obj/validation/dec7/dense"
fixed_job=${1:-139241}
out="$r/ncu-$SLURM_JOB_ID"
mkdir "$out"
export TMPDIR="$out"
ncu=/usr/local/cuda/bin/ncu
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,smsp__warps_eligible.avg.per_cycle_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active
for spec in ctr:decode_qkv_product new:fused_decode_qkv ctr:packed_decode_projection new:fused_decode_output; do
  arm=${spec%:*}
  kernel=${spec#*:}
  "$ncu" --kernel-name-base function --kernel-name "$kernel" --launch-skip 320 --launch-count 1 \
    --clock-control none --cache-control none --metrics "$metrics" \
    -o "$out/$kernel" "$r/$fixed_job/$arm" /dev/null > "$out/$kernel.log" 2>&1
  "$ncu" --import "$out/$kernel.ncu-rep" --page raw --print-units base --csv > "$out/$kernel.csv"
done
