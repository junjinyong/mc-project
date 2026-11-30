#!/usr/bin/env bash
set -euo pipefail
out="$PWD/obj/validation/goal-cycle/norm-$SLURM_JOB_ID"
mkdir -p "$out"
for label in goal-dense12 goal-densenorm; do
    d="$PWD/obj/validation/round-four/$label"
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d/include" \
        docs/validation/goal-cycle/norm-check.cu "$d/obj/tensor.o" -o "$out/$label"
done
for label in goal-dense12 goal-densenorm goal-densenorm goal-dense12; do
    "$out/$label" | sed "s/^/$label\t/"
done
