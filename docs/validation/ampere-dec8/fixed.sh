#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?run in an allocation}"
export RF_BASE_SNAPSHOT="$PWD/obj/validation/roofline/rowpack" RF_CLOCK=base
root="$PWD/obj/validation/roofline"
out="$PWD/obj/validation/ampere-dec8/$SLURM_JOB_ID-fixed"
mkdir -p "$out"
name=$1
candidate=a86-$name
op=expert
if [[ $name == stages ]]; then op=prefill; fi
for side in base "$candidate"; do
    bash docs/validation/roofline/profile.sh "$side" "$op"
    if [[ $op == prefill ]]; then
        src=$root/$side
        if [[ $side == base ]]; then src=$RF_BASE_SNAPSHOT; fi
        /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp "-I$src/include" \
            docs/validation/async-activation/fixed.cu "$src"/obj/{tensor,layer,model_loader}.o -o "$root/$SLURM_JOB_ID-$side/fixed"
    fi
done
for side in base "$candidate" "$candidate" base; do
    dir="$root/$SLURM_JOB_ID-$side"
    if [[ $op == prefill ]]; then
        "$dir/fixed" > "$out/$side.last"
        cut -f1,2,3,5,6 "$out/$side.last" > "$out/$side.hash"
        if [[ $side != base ]]; then cmp "$out/base.hash" "$out/$side.hash"; fi
        cat "$out/$side.last" >> "$out/$side.tsv"
    else
        for shape in 1/12 4/12 16/12 16/2 24/12; do
            rows=${shape%/*}
            unset MC_TEST_TWO_EXPERTS
            if [[ ${shape#*/} == 2 ]]; then export MC_TEST_TWO_EXPERTS=1; fi
            tag=${shape/\//-}
            "$dir/expert" "$rows" "$out/$side-$tag.bin" >> "$out/$side.tsv"
            if [[ $side != base ]]; then cmp "$out/base-$tag.bin" "$out/$side-$tag.bin"; fi
        done
    fi
done
if [[ $op == expert ]]; then
    for f in "$out"/*.bin; do rm -f "$f"; done
fi
echo "$candidate fixed comparisons passed"
