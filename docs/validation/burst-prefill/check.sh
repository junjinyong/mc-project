#!/usr/bin/env bash
set -euo pipefail
root="$PWD/obj/validation/burst-prefill"
cand="$PWD/obj/validation/round-four/burst-qo"
out="$root/fixed-$SLURM_JOB_ID"
mkdir "$out"
for path in "$root/base-host" "$root/qo-host" "$cand"; do
    make -C "$path" -j8 > "$out/build-${path##*/}.log" 2>&1
done
for label in base candidate; do
    path="$root/base-host"
    if [[ "$label" == candidate ]]; then path="$cand"; fi
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$path/include" \
        docs/validation/discovery-qo.cu "$path"/obj/{tensor,model_loader}.o -o "$out/$label"
done
for label in base candidate candidate base; do
    "$out/$label" | sed "s/^/$label /"
done
