#!/usr/bin/env bash
set -euo pipefail
v="$PWD/docs/validation/goal-gpu"
root="$PWD/obj/validation"
cand="$root/round-four/goal-dense12"
base="$root/burst-prefill/base-host"
out="$root/goal-gpu/$SLURM_JOB_ID"
mkdir -p "$out"
make -C "$cand" -j6 > "$out/build.log" 2>&1
sha256sum "$cand/main"
nv=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
"$nv" "${flags[@]}" -DGPU_CHECK -I"$cand/include" docs/validation/check-kernels.cpp \
    "$cand"/obj/{tensor,model_loader,layer}.o -o "$out/check"
for op in linear attention cached_decoder packed_decoder; do "$out/check" compare "$op"; done
"$nv" "${flags[@]}" -I"$cand/include" -I"$cand/src" "$v/check-dense.cu" \
    "$cand/obj/model_loader.o" -o "$out/weights"
"$out/weights"
sed -e 's/constexpr int rows = 24, hidden/const int rows = std::stoi(std::getenv("TEST_ROWS")); constexpr int hidden/' \
    -e 's/%s 24 rows %.3f/%s rows %.3f/' \
    docs/validation/width24-decision/projection.cu > "$out/fixed.cu"
for arm in base cand; do
    path="$cand"; if [[ "$arm" == base ]]; then path="$base"; fi
    "$nv" "${flags[@]}" -I"$path/include" "$out/fixed.cu" "$path"/obj/{tensor,model_loader,layer}.o -o "$out/$arm"
done
for TEST_ROWS in 1 16; do
    export TEST_ROWS
    for op in qkv o head; do
        for arm in base cand; do
            echo "$arm rows=$TEST_ROWS"
            "$out/$arm" "$op" "$out/$arm.bin"
        done
        cmp "$out/base.bin" "$out/cand.bin"
        sha256sum "$out/cand.bin"
    done
done
