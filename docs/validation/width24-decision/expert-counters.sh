#!/usr/bin/env bash
# Run on one allocated GPU with the fixed-route benchmark.
set -euo pipefail
exe=${1:?fixed-route benchmark}
out="$PWD/obj/validation/width24-decision/counters-$SLURM_JOB_ID"
mkdir -p "$out"
export MC_TEST_LAYER=15 TMPDIR="$out"
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sectors_op_read.sum,smsp__warps_eligible.avg.per_cycle_active,smsp__inst_executed.sum
for width in 16 24; do
    /usr/local/cuda/bin/ncu --profile-from-start off --kernel-name-base demangled --kernel-name regex:native_expert --launch-count 2 --clock-control none --cache-control none --metrics "$metrics" -o "$out/$width" "$exe" "$width" /dev/null > "$out/$width.log" 2>&1
    /usr/local/cuda/bin/ncu --import "$out/$width.ncu-rep" --page raw --print-units base --csv > "$out/$width.csv"
done
