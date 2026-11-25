#!/usr/bin/env bash
# Run on a compute GPU. Each label identifies an isolated implementation build.
set -euo pipefail
: "${SLURM_JOB_ID:?requires a compute node}"
r=obj/validation/round-three
src="$r/qo-micro.cu"
python3 - "$src" <<'PY'
from pathlib import Path
import sys
s=Path("docs/validation/discovery-qo.cu").read_text().replace('#include "tensor.h"','#include <nvtx3/nvToolsExt.h>\n#include "tensor.h"')
s=s.replace("            cudaEventRecord(start);","            const auto label=std::string(name)+\"-\"+std::to_string(m);\n            nvtxRangePushA(label.c_str());\n            cudaEventRecord(start);")
s=s.replace("            float ms;","            nvtxRangePop();\n            float ms;")
Path(sys.argv[1]).write_text(s)
PY
for label in "$@"; do
    d="$r/$label"
    /usr/local/cuda/bin/nvcc -std=c++17 -arch=sm_86 -O3 -I"$d/include" -Xcompiler=-fopenmp "$src" \
        "$d"/obj/{tensor,model_loader}.o -o "$d/micro"
    "$d/micro" > "$d/micro.log"
    /usr/local/cuda/bin/nsys profile --force-overwrite=true -t cuda,nvtx --sample=none --cpuctxsw=none \
        -o "$d/micro" "$d/micro" > "$d/systems.log" 2>&1
    /usr/local/cuda/bin/nsys export --force-overwrite=true --type sqlite -o "$d/micro.sqlite" "$d/micro.nsys-rep" >> "$d/systems.log" 2>&1
done
