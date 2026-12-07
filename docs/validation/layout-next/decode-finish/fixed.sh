#!/usr/bin/env bash
# Run from the project root on a Slurm node with one GPU.
set -euo pipefail
: "${SLURM_JOB_ID:?request a compute node}"
here=$(dirname "$(realpath "$0")")
base=$(realpath "${1:?pass the release source snapshot}")
candidate=$(realpath "${2:?pass the patched source snapshot}")
out="${3:-$PWD/obj/validation/decode-finish-$SLURM_JOB_ID}"
mkdir -p "$(dirname "$out")"
mkdir "$out"
nvcc=/usr/local/cuda/bin/nvcc
flags=(-std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp)
for arm in base candidate; do
    src=$base
    if [[ $arm == candidate ]]; then src=$candidate; fi
    make -C "$src" -j6
    "$nvcc" "${flags[@]}" -I"$src/include" "$here/fixed.cu" "$src"/obj/{layer,tensor,model_loader}.o -o "$out/$arm"
    sha256sum "$src/main" "$out/$arm"
done
arms=(base candidate candidate base)
for i in "${!arms[@]}"; do
    file="$out/$((1+i))-${arms[i]}"
    "$out/${arms[i]}" > "$file.tsv"
    cut -f1,2,4,5,6 "$file.tsv" > "$file.hash"
    test "$(wc -l < "$file.hash")" -eq 18
    cmp "$out/1-base.hash" "$file.hash"
done
python3 - "$out" <<'PY' | tee "$out/fixed.tsv"
from pathlib import Path
from statistics import mean
import sys

directory = Path(sys.argv[1])
timings = []
for file in sorted(directory.glob("[1-4]-*.tsv")):
    rows = [line.split() for line in file.read_text().splitlines()]
    timings.append({(int(layer), int(width)): float(us) for layer, width, us, *_ in rows})
assert len(timings) == 4
print("rows\tbase_us\tfused_us\tchange_us\tfirst_change_us\treverse_change_us")
for width in sorted({key[1] for key in timings[0]}):
    a, b, c, d = [mean(time for key, time in run.items() if key[1] == width) for run in timings]
    print(f"{width}\t{(a+d)/2:.3f}\t{(b+c)/2:.3f}\t{(b+c-a-d)/2:.3f}\t{b-a:.3f}\t{c-d:.3f}")
PY
bash docs/validation/round-three/operator-checks.sh "$candidate" linear attention packed_decoder cached_decoder
