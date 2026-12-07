#!/usr/bin/env bash
set -euo pipefail
v="$PWD/docs/validation/dec7-dense"
r="$PWD/obj/validation/dec7/dense"
out="$r/$SLURM_JOB_ID"
mkdir "$out"
base="$PWD/obj/validation/round-four/goal-densenorm"
cand="$r/${1:-fused}"
make -j6 -C "$cand" >"$out/build.log" 2>&1
sha256sum "$base/main" "$cand/main"
nv=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
for kind in ctr new; do
    d="$cand"
    if [[ "$kind" == ctr ]]; then d="$base"; fi
    "$nv" "${flags[@]}" -I"$d/include" "$v/fixed.cu" "$d"/obj/{layer,tensor,model_loader}.o -o "$out/$kind"
done
for kind in ctr new new ctr; do
    "$out/$kind" "$out/$kind.bin" | sed "s/^/$kind\t/"
done
cmp "$out/ctr.bin" "$out/new.bin"
sha256sum "$out/new.bin"
rm "$out/ctr.bin" "$out/new.bin"
"$nv" "${flags[@]}" -DGPU_CHECK -I"$cand/include" docs/validation/check-kernels.cpp \
    "$cand"/obj/{layer,tensor,model_loader}.o -o "$out/check"
for op in linear attention cached_decoder packed_decoder; do "$out/check" compare "$op"; done
