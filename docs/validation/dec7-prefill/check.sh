#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?run on an allocated GPU}"
d=${1:-obj/validation/dec7/prefill}
make -C "$d" -j6
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d/include" \
    docs/validation/dec7-prefill/fixed.cu "$d"/obj/{layer,tensor,model_loader}.o -o "$d/fixed"
"$d/fixed" | tee "$d/fixed.tsv"
bash docs/validation/round-three/operator-checks.sh "$d" linear attention packed_decoder cached_decoder
sha256sum "$d/main"
