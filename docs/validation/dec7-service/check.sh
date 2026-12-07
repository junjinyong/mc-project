#!/usr/bin/env bash
set -euo pipefail
root=$PWD
dir=$root/obj/validation/dec7/service
cand=$dir/candidate
base=${BASE_SOURCE:-$root/obj/validation/round-four/goal-densenorm}
out=$dir/check-${SLURM_JOB_ID:?run on compute}
mkdir -p "$out"
make -C "$base" -j6 > "$out/base-build.log" 2>&1
make -C "$cand" -j6 > "$out/build.log" 2>&1
sha256sum "$cand/main"
nv=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
"$nv" "${flags[@]}" -DGPU_CHECK -I"$cand/include" docs/validation/check-kernels.cpp \
    "$cand"/obj/{layer,tensor,model_loader}.o -o "$out/check"
for op in moe packed_decoder cached_decoder; do "$out/check" compare "$op"; done
python3 - "$out/shape.cu" <<'PY'
from pathlib import Path
import sys
s=Path("docs/validation/expert-layout/shape.cu").read_text()
old='if (rows!=1 && rows!=2 && rows!=4 && rows!=16 && rows!=24) return 2;'
assert s.count(old)==1
s=s.replace(old,'if (rows<1 || rows>300) return 2;')
p='    ModelLoader loader('
s=s.replace(p,'''    int paired=0;
    for (int i=0;i+1<tile_count;i+=2) paired += jobs[i].expert==jobs[i+1].expert;
    std::printf("tiles %d, pairable %d, ",tile_count,paired);
'''+p)
Path(sys.argv[1]).write_text(s)
PY
for arm in base cand; do
    d=$base
    if [[ $arm == cand ]]; then d=$cand; fi
    "$nv" "${flags[@]}" -DEXPERT_ALL_PACKED -DEXPERT_REGISTER_PACKING -I"$d/include" \
       "$out/shape.cu" "$d"/obj/{tensor,model_loader}.o -o "$out/$arm"
done
export MC_TEST_LAYER=15
for m in 127 128 227 241 273 287; do
    for arm in base cand cand base; do
        printf 'arm=%s ' "$arm"
        "$out/$arm" "$m" "$out/$arm.bin"
    done
    cmp "$out/base.bin" "$out/cand.bin"
    sha256sum "$out/cand.bin"
done
rm "$out/base.bin" "$out/cand.bin"
