#!/usr/bin/env bash
# Build one isolated candidate and compare the applicable operator fixtures.
set -euo pipefail
label=${1:?snapshot label}
shift
d="$PWD/obj/validation/round-four/$label"
out="$PWD/obj/validation/goal-cycle/build-$SLURM_JOB_ID"
mkdir "$out"
make -C "$d" -j8 > "$out/build.log" 2>&1
sha256sum "$d/main"
if (( $# )); then
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -DGPU_CHECK -I"$d/include" \
        docs/validation/check-kernels.cpp "$d"/obj/{layer,tensor,model_loader}.o -o "$out/check"
    for op in "$@"; do "$out/check" compare "$op"; done
fi
