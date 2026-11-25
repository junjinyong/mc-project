#!/usr/bin/env bash
# Run on one compute GPU. Use deterministic routing and real weights, never evaluator IDs.
set -euo pipefail
: "${SLURM_JOB_ID:?requires Slurm}"
r=obj/validation/round-three
out="$r/fixed-experts/$SLURM_JOB_ID"
mkdir -p "$out"
export TMPDIR="$PWD/$out"
for v in counters compact small; do
    d="$r/$v"
    flags=()
    if [[ $v == compact ]]; then flags=(-DCOMPACT_TEST); fi
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d/include" "${flags[@]}" \
        docs/validation/round-three/expert-shape.cu "$d"/obj/{tensor,model_loader}.o -o "$out/$v"
    sizes=(2 16)
    if [[ $v == compact ]]; then sizes=(16); fi
    if [[ $v == small ]]; then sizes=(2); fi
    for m in "${sizes[@]}"; do
        name="$out/$v-$m"
        "$out/$v" "$m" "$name.bin" > "$name.log"
        filter='regex:tensor_core_projection.*Projection.1>'
        if [[ $v == compact ]]; then filter='regex:tensor_core_projection.*Projection.1,.*1>'; fi
        if [[ $v == small ]]; then filter='regex:small_gate_up'; fi
        /usr/local/cuda/bin/ncu --profile-from-start off --kernel-name-base demangled --kernel-name "$filter" \
            --launch-count 1 --clock-control none --cache-control none \
            --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__inst_executed.sum,smsp__inst_executed_pipe_lsu.sum \
            -o "$name" "$out/$v" "$m" /dev/null >> "$name.log" 2>&1
        /usr/local/cuda/bin/ncu --import "$name.ncu-rep" --page raw --print-units base --csv > "$name.csv"
    done
done
cmp "$out/counters-16.bin" "$out/compact-16.bin"
python3 - "$out" <<'PY'
import array,sys
from pathlib import Path
root=Path(sys.argv[1])
def data(v): return array.array("f",(root/v).read_bytes())
x=data("counters-2.bin")
y=data("small-2.bin")
assert len(x)==len(y)
err=max(abs(a-b)/(1+abs(a)) for a,b in zip(x,y))
print("identical full-batch compact output; small-row max normalized error",err)
assert err<0.001
PY
