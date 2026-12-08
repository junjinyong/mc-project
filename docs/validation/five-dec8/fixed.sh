#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?use an allocated compute GPU}"
root="$PWD/obj/validation/five-dec8"
out="$root/fixed-$SLURM_JOB_ID"
mkdir -p "$out"
nv=/usr/local/cuda/bin/nvcc
for arm in base cache activate router narrow value; do
    dir="$root/$arm"
    if [[ "$arm" == base ]]; then dir="$PWD/obj/validation/follow3/pack"; fi
    flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp "-I$dir/include" "-I$dir/src")
    objects=("$dir/obj/tensor.o" "$dir/obj/model_loader.o")
    if [[ "$arm" == base || "$arm" == cache || "$arm" == activate ]]; then
        "$nv" "${flags[@]}" -DEXPERT_ALL_PACKED -DEXPERT_REGISTER_PACKING docs/validation/expert-layout/shape.cu "${objects[@]}" -o "$out/e-$arm"
    fi
    if [[ "$arm" == base || "$arm" == router ]]; then
        opt=(); if [[ "$arm" == router ]]; then opt=(-DSPLIT_ROUTER); fi
        "$nv" "${flags[@]}" "${opt[@]}" docs/validation/five-dec8/router.cu "${objects[@]}" -o "$out/r-$arm"
    fi
    if [[ "$arm" == base || "$arm" == narrow ]]; then
        "$nv" "${flags[@]}" docs/validation/dec7-dense/fixed.cu "${objects[@]}" "$dir/obj/layer.o" -o "$out/n-$arm"
    fi
    if [[ "$arm" == base || "$arm" == value ]]; then
        "$nv" "${flags[@]}" docs/validation/layout-next/attention/fixed.cu "${objects[@]}" -o "$out/v-$arm"
    fi
done
for rows in 1 4 16; do
    for arm in base activate cache cache activate base; do
        echo -n "$arm " >> "$out/experts.tsv"
        "$out/e-$arm" "$rows" "$out/$arm.bin" >> "$out/experts.tsv"
        if [[ "$arm" != base ]]; then cmp "$out/base.bin" "$out/$arm.bin"; fi
    done
done
for task in r n v; do
    case "$task" in r) arm=router;; n) arm=narrow;; v) arm=value;; esac
    for variant in base "$arm" "$arm" base; do
        args=(); if [[ "$task" == n ]]; then args=("$out/$variant.bin"); fi
        "$out/$task-$variant" "${args[@]}" > "$out/tmp.tsv"
        awk -v v="$variant" '{print v "\t" $0}' "$out/tmp.tsv" >> "$out/$task.tsv"
        if [[ "$task" == n ]]; then
            if [[ "$variant" != base ]]; then cmp "$out/base.bin" "$out/$variant.bin"; fi
        else
            cut -f1,2,4 "$out/tmp.tsv" > "$out/$task-$variant.hash"
            if [[ "$variant" != base ]]; then cmp "$out/$task-base.hash" "$out/$task-$variant.hash"; fi
        fi
    done
done
echo 'All fixed outputs match'
