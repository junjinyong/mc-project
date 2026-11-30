#!/usr/bin/env bash
set -euo pipefail
label=${1:?snapshot label}
d="$PWD/obj/validation/round-four/$label"
out="$PWD/obj/validation/goal-kv/$SLURM_JOB_ID"
mkdir -p "$out"
make -C "$d" -j6 > "$out/build.log" 2>&1
sha256sum "$d/main"
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -DGPU_CHECK -I"$d/include" docs/validation/check-kernels.cpp \
    "$d"/obj/{layer,tensor,model_loader}.o -o "$out/check"
for op in cached_decoder cached_window packed_decoder; do "$out/check" compare "$op"; done
if [[ "$label" == goal-logitpool ]]; then
    sed -e '/^int main(/i #include "output-check.h"' \
        -e '/MPI_Init(\&argc,\&argv);/a\    check_recycled_logits();' \
        docs/validation/round-three/prefix-check.cu > "$out/fixture.cu"
    cp docs/validation/goal-kv/output-check.h "$out/"
    sed "s|docs/validation/round-three/prefix-check.cu|$out/fixture.cu|" \
        docs/validation/round-three/check-prefix.sh > "$out/prefix.sh"
    bash "$out/prefix.sh" "$d"
else
    bash docs/validation/round-three/check-prefix.sh "$d"
fi
