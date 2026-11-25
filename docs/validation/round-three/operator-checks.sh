#!/usr/bin/env bash
# Invoke from an allocated compute node, passing a scratch snapshot and affected fixture groups.
set -euo pipefail
: "${SLURM_JOB_ID:?use a compute node}"
d=$1
shift
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
    -DGPU_CHECK -I"$d/include" docs/validation/check-kernels.cpp "$d"/obj/{layer,tensor,model_loader}.o -o "$d/component-check"
for op in "$@"; do "$d/component-check" compare "$op"; done
