#!/usr/bin/env bash
# Run on one allocated compute node from the repository root.
set -euo pipefail
if (( $# == 0 )); then
    set -- matmul bias add silu mul norm rope window attention linear mlp route gather combine argmax moe decoder cached_decoder cached_window packed_decoder
fi
base=6b7cda2
work=obj/validation
mkdir -p "$work/cpu/include"
for header in tensor config layer model_loader model online_env; do
    git show "${base}:include/$header.h" > "$work/cpu/include/$header.h"
done
# Expose only the starter's existing router method to the isolated CPU test driver.
sed -i '/^    void route(/i public:' "$work/cpu/include/layer.h"
nvcc=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-march=native -Xcompiler=-fopenmp)
for unit in tensor layer model_loader; do
    if [[ ! -f "$work/cpu/$unit.o" ]]; then
        git show "${base}:src/$unit.cu" > "$work/cpu/$unit.cu"
        "$nvcc" "${flags[@]}" -I"$work/cpu/include" -c "$work/cpu/$unit.cu" -o "$work/cpu/$unit.o"
    fi
done
make -j4
"$nvcc" "${flags[@]}" -I"$work/cpu/include" docs/validation/check-kernels.cpp "$work"/cpu/*.o -o "$work/cpu-check"
"$nvcc" "${flags[@]}" -DGPU_CHECK -Iinclude docs/validation/check-kernels.cpp obj/{layer,tensor,model_loader}.o -o "$work/gpu-check"
for op in "$@"; do
    "$work/cpu-check" record "$op"
    "$work/gpu-check" compare "$op"
    case "$op" in
        rope|attention|decoder)
            CUDA_VISIBLE_DEVICES="" "$work/gpu-check" compare-cpu "$op"
            ;;
    esac
done
