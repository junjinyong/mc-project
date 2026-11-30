#!/usr/bin/env bash
set -euo pipefail
root="$PWD/obj/validation"
cand="$root/round-four/goal-expert11"
base="$root/burst-prefill/base-host"
out="$root/goal-gpu/$SLURM_JOB_ID"
mkdir -p "$out"
make -C "$cand" -j6 > "$out/build.log" 2>&1
sha256sum "$cand/main"
nv=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
"$nv" "${flags[@]}" -DGPU_CHECK -I"$cand/include" docs/validation/check-kernels.cpp \
    "$cand"/obj/{tensor,model_loader,layer}.o -o "$out/check"
for op in moe cached_decoder packed_decoder; do "$out/check" compare "$op"; done
for arm in base cand; do
    d="$cand"; if [[ "$arm" == base ]]; then d="$base"; fi
    "$nv" "${flags[@]}" -DEXPERT_ALL_PACKED -DEXPERT_REGISTER_PACKING -I"$d/include" \
        docs/validation/expert-layout/shape.cu "$d"/obj/{tensor,model_loader}.o -o "$out/$arm"
done
for MC_TEST_LAYER in 0 15; do
    export MC_TEST_LAYER
    for m in 2 16; do
        for arm in base cand cand base; do
            printf '%s layer=%s ' "$arm" "$MC_TEST_LAYER"
            "$out/$arm" "$m" "$out/$arm.bin"
        done
        cmp "$out/base.bin" "$out/cand.bin"
        sha256sum "$out/cand.bin"
    done
done
"$nv" "${flags[@]}" -I"$cand/include" -I"$cand/src" docs/validation/expert-layout/check-weights.cu \
    "$cand/obj/model_loader.o" -o "$out/weights"
"$out/weights"
