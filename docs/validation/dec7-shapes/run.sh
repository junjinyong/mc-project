#!/usr/bin/env bash
set -euo pipefail
row=${1:?supply a public input index}
d=obj/validation/dec7/shapes
mkdir -p "$d"
for arm in goal-densenorm goal-dn-graphs; do
    a=obj/validation/round-four/$arm
    stem=$d/${SLURM_JOB_ID:?}-$arm
    if [[ $arm == goal-dn-graphs ]]; then
        id=$(awk -F '\t' '$1=="difference"{print $2; exit}' "$d/$SLURM_JOB_ID-goal-densenorm.log")
        [[ -n $id ]] || break
        args=("$row" "$id")
    else
        args=("$row")
    fi
    mpicxx -std=c++17 -O2 -fopenmp -pthread -I"$a/include" docs/validation/dec7-shapes/sweep.cpp \
        "$a"/obj/{model,tensor,layer,model_loader}.o -L/usr/local/cuda/lib64 -lcudart -o "$stem"
    sha256sum "$a/main" "$stem"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 "$stem" "${args[@]}" > "$stem.log"
    tail -2 "$stem.log"
done
