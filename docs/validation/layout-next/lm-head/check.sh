#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?run on a Slurm compute node}"
src=$(realpath "${1:?pass the patched snapshot directory}")
here=$(dirname "$(realpath "$0")")
out="${2:-$PWD/obj/validation/lm-head-check-$SLURM_JOB_ID}"
mkdir -p "$out"
nv=/usr/local/cuda/bin
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$src/include")
make -C "$src" -j6
"$nv/nvcc" "${flags[@]}" -DLAYOUT_CANDIDATE "$here/fixed.cu" "$src"/obj/{tensor,layer,model_loader}.o -o "$out/check"
"$nv/nvcc" "${flags[@]}" "$here/edges.cu" "$src"/obj/{tensor,model_loader}.o -o "$out/edges"
"$out/check" | tee "$out/fixed.tsv"
"$out/edges"
bash docs/validation/round-three/operator-checks.sh "$src" linear
if [[ ${LOGIT_PROFILE:-0} == 1 ]]; then
    export TMPDIR="$out"
    for arm in direct fused; do
        "$nv/nsys" profile -t cuda -c cudaProfilerApi --capture-range-end=stop --sample=none --cpuctxsw=none \
            --force-overwrite=true -o "$out/$arm" "$out/check" "$arm"
        "$nv/nsys" stats --report cuda_gpu_kern_sum --format csv "$out/$arm.nsys-rep" > "$out/$arm.csv"
    done
fi
