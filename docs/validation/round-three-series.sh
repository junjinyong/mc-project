#!/usr/bin/env bash
# Pass one quoted list of seed/variant pairs per allocation. Jobs are sequential.
set -euo pipefail
# Capture the runner once so edits on the login node cannot affect an active series.
runner=$(<docs/validation/round-three-run.sh)
for group in "$@"; do
    while (( $(squeue -p mc -t PD -h | wc -l) >= 3 )); do sleep 60; done
    squeue -p mc
    squeue --me -p mc
    read -ra samples <<< "$group"
    salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 00:02:00 \
        bash -c "$runner" round-three-run "${samples[@]}"
done
