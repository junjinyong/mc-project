#!/usr/bin/env bash
set -euo pipefail
dir=obj/validation/follow3
out="$dir/fixed-${SLURM_JOB_ID:?}"
mkdir -p "$out"
make -C "$dir/pack" -j6
for arm in base pack; do
    d=obj/validation/layout-next/combo
    if [[ $arm == pack ]]; then d="$dir/pack"; fi
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
        -DEXPERT_ALL_PACKED -DEXPERT_REGISTER_PACKING -I"$d/include" docs/validation/expert-layout/shape.cu \
        "$d"/obj/{tensor,model_loader}.o -o "$out/$arm"
done
for layer in 0 15; do
    export MC_TEST_LAYER="$layer"
    for concentration in broad concentrated; do
        unset MC_TEST_TWO_EXPERTS
        if [[ $concentration == concentrated ]]; then export MC_TEST_TWO_EXPERTS=1; fi
        for rows in 1 2 4 16 24; do
            for arm in base pack pack base; do
                echo -n "$layer $concentration $arm "
                "$out/$arm" "$rows" "$out/$arm.bin"
            done
            cmp "$out/base.bin" "$out/pack.bin"
        done
    done
done
bash docs/validation/round-three/operator-checks.sh "$dir/pack" moe cached_decoder packed_decoder
