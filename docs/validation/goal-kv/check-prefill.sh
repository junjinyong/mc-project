#!/usr/bin/env bash
set -euo pipefail
root="$PWD/obj/validation"
out="$root/goal-kv/fixed-$SLURM_JOB_ID"
base="$root/burst-prefill/base-host"
cand="$root/round-four/goal-prefill64"
mkdir "$out"
make -C "$cand" -j6 >"$out/build.log" 2>&1
sha256sum "$cand/main"
nvcc=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
for arm in base cand; do
    path="$base"
    if [[ "$arm" == cand ]]; then path="$cand"; fi
    "$nvcc" "${flags[@]}" -I"$path/include" docs/validation/discovery-qo.cu "$path"/obj/{tensor,model_loader}.o -o "$out/$arm"
    "$out/$arm" 127 128 129 227 251 281 287 > "$out/$arm-hash.log"
    rg '^hash ' "$out/$arm-hash.log" > "$out/$arm.sha"
done
cmp "$out/base.sha" "$out/cand.sha"
cat "$out/cand.sha"
for arm in base cand cand base; do "$out/$arm" | sed "s/^/$arm /"; done
"$nvcc" "${flags[@]}" -DGPU_CHECK -I"$cand/include" docs/validation/check-kernels.cpp \
    "$cand"/obj/{layer,tensor,model_loader}.o -o "$out/check"
for op in linear attention packed_decoder; do "$out/check" compare "$op"; done
