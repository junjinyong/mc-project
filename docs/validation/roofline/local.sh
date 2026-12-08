#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?use a compute node}"
root=$PWD/obj/validation/roofline
out=$root/$SLURM_JOB_ID-fixed
mkdir -p "$out"
export RF_CLOCK=base
case "$1" in
    expert) names=(gate down); task=(expert expert);;
    metadata|rowpack) names=("$1"); task=(expert);;
    dense) names=(qkv output); task=(qkv output);;
    swizzle) names=(swizzle); task=(output);;
    prefill) names=(prefill); task=(prefill);;
    *) echo "Expected expert, dense, prefill, metadata, rowpack or swizzle" >&2; exit 2;;
esac
for i in "${!names[@]}"; do
    arm=${names[i]}
    op=${task[i]}
    if [[ ! -s $root/$SLURM_JOB_ID-base/$op.csv ]]; then
        bash docs/validation/roofline/profile.sh base "$op"
    fi
    bash docs/validation/roofline/profile.sh "$arm" "$op"
    for side in base "$arm" "$arm" base; do
        dir=$root/$SLURM_JOB_ID-$side
        exe=$dir/$op
        case "$op" in
          expert)
            "$exe" 16 "$out/$side.bin" >> "$out/$arm-$side.tsv"
            if [[ $side != base ]]; then cmp "$out/base.bin" "$out/$side.bin"; fi;;
          qkv|output)
            "$exe" "$out/$side.bin" >> "$out/$arm-$side.tsv"
            if [[ $side != base ]]; then cmp "$out/base.bin" "$out/$side.bin"; fi;;
          prefill)
            src=$root/$side
            if [[ $side == base ]]; then src=${RF_BASE_SNAPSHOT:-$PWD/obj/validation/five-dec8/three}; fi
            if [[ ! -x $dir/fixed ]]; then
                /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp "-I$src/include" docs/validation/async-activation/fixed.cu "$src"/obj/{tensor,layer,model_loader}.o -o "$dir/fixed"
            fi
            "$dir/fixed" > "$out/$side.last"
            cut -f1,2,3,5,6 "$out/$side.last" > "$out/$side.hash"
            if [[ $side != base ]]; then cmp "$out/base.hash" "$out/$side.hash"; fi
            cat "$out/$side.last" >> "$out/$arm-$side.tsv";;
        esac
    done
    echo "$arm events and fixed outputs checked"
done
# The two fixture buffers can be reproduced from the recorded sources.
rm -f "$out/base.bin"
for arm in "${names[@]}"; do rm -f "$out/$arm.bin"; done
