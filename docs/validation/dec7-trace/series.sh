#!/usr/bin/env bash
set -euo pipefail
v=docs/validation/dec7-trace
r="$PWD/obj/validation/dec7/trace"
focus=()
if [[ -n ${MC_DIAG_PUBLIC_ROW:-} ]]; then focus=(--public-row "$MC_DIAG_PUBLIC_ROW"); fi
for op in "$@"; do
    case $op in
        online:*)
            read -r kind arm seed index <<< "${op//:/ }"
            bash "$v/run.sh" online "$arm" "$seed" "$index"
            capture="$r/$SLURM_JOB_ID-online-$arm-$index"
            python3 -B "$v/analyze.py" "$capture" "${focus[@]}" | tee "$capture/summary.txt"
            ;;
        replay:*)
            read -r kind arm dir index <<< "${op//:/ }"
            capture="$r/$dir"
            python3 -B "$v/analyze.py" "$capture" "${focus[@]}" | tee "$capture/summary.txt"
            bash "$v/run.sh" replay "$arm" "$capture" "$index"
            replay="$r/$SLURM_JOB_ID-replay-$arm-$index"
            python3 -B "$v/analyze.py" "$capture" --replay "$replay" | tee "$replay/comparison.txt"
            ;;
    esac
done
