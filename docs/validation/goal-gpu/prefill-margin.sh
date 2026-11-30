#!/usr/bin/env bash
set -euo pipefail
root="$PWD"
out="$root/obj/validation/goal-gpu/margin-${SLURM_JOB_ID:?}"
mkdir "$out"
if [[ ${BUILD_ROOT:-0} == 1 ]]; then
    make -j6 > obj/validation/goal-cycle/default-dn-build.log 2>&1
    sha256sum main | tee -a obj/validation/goal-cycle/default-dn-build.log
fi
r="$root/obj/validation/round-four"
for arm in goal-dense12 goal-densenorm goal-dn-graphs b38; do
    d="$r/$arm"
    if [[ $arm == b38 ]]; then
        d="$r/goal-norm4"
        objects=("$d/obj/"{layer,model_loader,model}.o "$r/goal-mpihalf/obj/tensor.o")
        for path in src/model.cu src/layer.cu src/model_loader.cu; do
            cmp "$d/$path" "$root/obj/validation/goal-kv/base-src/$path"
        done
        cmp "$r/goal-mpihalf/src/tensor.cu" "$root/obj/validation/goal-kv/base-src/src/tensor.cu"
        cmp "$r/goal-mpihalf/include/tensor.h" "$root/obj/validation/goal-kv/base-src/include/tensor.h"
        cmp "$r/goal-mpihalf/include/config.h" "$root/obj/validation/goal-kv/base-src/include/config.h"
        diff -qr "$d/include" "$root/obj/validation/goal-kv/base-src/include"
    else
        objects=("$d/obj/"{model,tensor,layer,model_loader}.o)
    fi
    mpicxx -std=c++17 -O2 -fopenmp -pthread -I"$d/include" \
        docs/validation/goal-gpu/prefill-margin.cpp "${objects[@]}" \
        -L/usr/local/cuda/lib64 -lcudart -o "$out/$arm"
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 \
        "$out/$arm" "${1:?supply a public input row}" > "$out/$arm.log"
    echo "$arm completed"
done
