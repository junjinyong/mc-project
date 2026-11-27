#!/usr/bin/env bash
# One compute GPU, using a prebuilt source snapshot.
set -euo pipefail
label=${1:?build label}
src=${2:?snapshot}
out="$PWD/obj/validation/expert-layout/$SLURM_JOB_ID"
mkdir -p "$out"
export TMPDIR="$out"
nv=/usr/local/cuda/bin
flags=()
if rg -q "class PackedExpertMatrix" "$src/include/tensor.h"; then flags+=(-DEXPERT_REGISTER_PACKING); fi
if rg -Fq "ExpertWeightView gate[16], up[16], down[16]" "$src/include/tensor.h"; then flags+=(-DEXPERT_ALL_PACKED); fi
"$nv/nvcc" "${flags[@]}" -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$src/include" \
    docs/validation/expert-layout/shape.cu "$src"/obj/{tensor,model_loader}.o -o "$out/shape-$label"
for m in 2 16; do
    "$out/shape-$label" "$m" "$out/$label-$m.bin"
done
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,smsp__warps_eligible.avg.per_cycle_active
"$nv/ncu" --profile-from-start off --kernel-name-base demangled --kernel-name 'regex:(tensor_core_projection.*Projection.[12]>|expert_product|native_expert)' \
    --launch-count 2 --clock-control none --cache-control none --metrics "$metrics" \
    -o "$out/$label" "$out/shape-$label" 16 /dev/null
"$nv/ncu" --import "$out/$label.ncu-rep" --page raw --print-units base --csv > "$out/$label.csv"
