#!/usr/bin/env bash
set -euo pipefail
d=${1:?snapshot}
kind=${2:?expert or projection}
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d/include")
objects=("$d/obj/tensor.o" "$d/obj/model_loader.o")
if [[ "$kind" == expert ]]; then
    src=docs/validation/expert-layout/shape.cu
    flags+=(-DEXPERT_REGISTER_PACKING -DEXPERT_ALL_PACKED)
else
    src=docs/validation/width24-decision/projection.cu
    objects+=("$d/obj/layer.o")
fi
/usr/local/cuda/bin/nvcc "${flags[@]}" "$src" "${objects[@]}" -o "$d/fixed-$kind"
