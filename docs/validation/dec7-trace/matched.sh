#!/usr/bin/env bash
# Capture twice and replay the first schedule through the release in the same allocation.
set -euo pipefail
r="$PWD/obj/validation/dec7/trace"
v=docs/validation/dec7-trace
reference=${1:?supply a retained lazy-release online capture name}
seed=${2:?supply the seed for both online captures}
focus=()
if [[ -n ${MC_DIAG_PUBLIC_ROW:-} ]]; then focus=(--public-row "$MC_DIAG_PUBLIC_ROW"); fi
bash "$v/series.sh" "online:graph:$seed:1" "replay:base:$SLURM_JOB_ID-online-graph-1:1" "online:graph:$seed:2"
python3 -B "$v/history.py" "$r/$reference" "$r/$SLURM_JOB_ID-online-graph-1" "$r/$SLURM_JOB_ID-online-graph-2" \
    "${focus[@]}" --differences "$r/differences-$SLURM_JOB_ID.tsv" > "$r/history-$SLURM_JOB_ID.txt"
cat "$r/history-$SLURM_JOB_ID.txt"
