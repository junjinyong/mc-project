#!/usr/bin/env bash
set -euo pipefail
root="$PWD/obj/validation/deploy16"
d="$PWD/obj/validation/round-four/d16-down2"
out="$root/fixed-$SLURM_JOB_ID"
mkdir "$out"
make -C "$d" -j6 > "$out/build.log" 2>&1
bash docs/validation/width24-decision/build-fixture.sh "$d" expert
bash docs/validation/width24-decision/build-fixture.sh "$root/profile-src" expert
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -DGPU_CHECK -I"$d/include" \
  docs/validation/check-kernels.cpp "$d"/obj/{layer,tensor,model_loader}.o -o "$out/check"
for op in moe cached_decoder packed_decoder; do "$out/check" compare "$op"; done
export MC_TEST_LAYER=15
for kind in normal concentrated; do
    unset MC_TEST_TWO_EXPERTS
    if [[ "$kind" == concentrated ]]; then export MC_TEST_TWO_EXPERTS=1; fi
    for label in base cand cand base cand base base cand; do
        exe="$root/profile-src/fixed-expert"
        if [[ "$label" == cand ]]; then exe="$d/fixed-expert"; fi
        printf '%s %s ' "$kind" "$label"
        "$exe" 16 "$out/$label.bin"
    done
    cmp "$out/base.bin" "$out/cand.bin"
    sha256sum "$out/cand.bin"
done
