#!/usr/bin/env bash
# Compare every output bit across the shape boundary and check against the starter fixtures.
set -euo pipefail
root="$PWD/obj/validation/burst-prefill"
cand="$PWD/obj/validation/round-four/burst-qo"
out="$root/verify-$SLURM_JOB_ID"
mkdir "$out"
nvcc=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
"$nvcc" "${flags[@]}" -DGPU_CHECK -I"$cand/include" docs/validation/check-kernels.cpp \
    "$cand"/obj/{layer,tensor,model_loader}.o -o "$out/check"
for op in linear attention packed_decoder; do "$out/check" compare "$op"; done
# Keep only fingerprints. Include both sides of the threshold and odd token tiles.
for arm in base candidate; do
    d="$root/base-host"
    if [[ "$arm" == candidate ]]; then d="$cand"; fi
    "$nvcc" "${flags[@]}" -I"$d/include" docs/validation/discovery-qo.cu "$d"/obj/{tensor,model_loader}.o -o "$out/$arm"
    "$out/$arm" 127 128 129 227 251 281 287 > "$out/$arm.log"
    rg '^hash ' "$out/$arm.log" > "$out/$arm.hash"
done
test "$(wc -l < "$out/base.hash")" -eq 14
cmp "$out/base.hash" "$out/candidate.hash"
cat "$out/candidate.hash"
