#!/usr/bin/env bash
# From the repository root, run inside a one-GPU allocation with two source snapshots.
set -euo pipefail
: "${SLURM_JOB_ID:?run on a Slurm compute node}"
release=$(realpath "${1:?pass the release snapshot directory}")
candidate=$(realpath "${2:?pass the candidate snapshot directory}")
out="${3:-obj/validation/async-activation-fixed-$SLURM_JOB_ID}"
mkdir -p "$(dirname "$out")"
mkdir "$out"

# Only tensor.cu differs between the snapshots. Use the same fixture and common objects.
nvcc=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
make -B -C "$release" -j4 obj/tensor.o obj/layer.o obj/model_loader.o
make -B -C "$candidate" -j2 obj/tensor.o
"$nvcc" "${flags[@]}" -I"$release/include" -c docs/validation/async-activation/fixed.cu -o "$out/fixed.o"
for arm in base candidate; do
    src=$release
    if [[ $arm == candidate ]]; then src=$candidate; fi
    "$nvcc" "${flags[@]}" "$out/fixed.o" "$src/obj/tensor.o" \
        "$release"/obj/{layer,model_loader}.o -o "$out/$arm"
done
hostname
sha256sum "$out"/{base,candidate} "$release/src/tensor.cu" "$candidate/src/tensor.cu"

arms=(base candidate candidate base)
for i in "${!arms[@]}"; do
    file="$out/$((i+1))-${arms[i]}"
    "$out/${arms[i]}" > "$file.tsv"
    awk -F '\t' '{print $1,$2,$3,$5,$6}' "$file.tsv" > "$file.hash"
    test "$(wc -l < "$file.hash")" -eq 54
    cmp "$out/1-base.hash" "$file.hash"
done

python3 - "$out" <<'PY' | tee "$out/fixed.tsv"
import sys
from pathlib import Path
from statistics import mean

def read(path):
    rows = [line.split() for line in path.read_text().splitlines()]
    return {(op, int(layer), int(width)): float(us) for op, layer, width, us, _, _ in rows}

runs = [read(path) for path in sorted(Path(sys.argv[1]).glob("[1-4]-*.tsv"))]
print("operation\trows\tbase_us\tcp_async_us\tchange_us\torder1_change_us\torder2_change_us")
widths = sorted({row[2] for row in runs[0]})
groups = [(width, {width}) for width in widths]
groups.extend([("burst6", {227,241,251,273,281,287}), ("trace4", {227,251,281,287})])
for op in ("qkv", "o"):
    for label, include in groups:
        keys = [key for key in runs[0] if key[0] == op and key[2] in include]
        a1, b1, b2, a2 = [mean(run[key] for key in keys) for run in runs]
        a, b = (a1+a2)/2, (b1+b2)/2
        print(f"{op}\t{label}\t{a:.3f}\t{b:.3f}\t{b-a:.3f}\t{b1-a1:.3f}\t{b2-a2:.3f}")
PY
