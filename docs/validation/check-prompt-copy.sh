#!/usr/bin/env bash
# Run from the experiment checkout within one GPU allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?requires a compute allocation}"
d="$PWD/obj/prompt-copy-fixture"
mkdir -p "$d"
sed 's/^private:/public:/' include/model.h > "$d/model.h"
python3 - "$d/model.cu" <<'PY'
from pathlib import Path
import sys
src = Path("src/model.cu").read_text()
hooks = {
    "next = sampled[row + used];": "next = fixture_token(req.slot, req.generated.size());",
    "row += positions;": "for (const auto& cache : req.caches) if (cache.size() != req.caches.front().size()) throw std::logic_error(\"unequal KV lengths\");\n                fixture_step(req.slot, req.generated.size(), req.caches.front().size(), positions, used);\n                row += positions;",
    "for (auto& request : wave) active.push_back(&request);": "for (const auto& request : wave) fixture_restored(request.caches.front().size());\n        for (auto& request : wave) active.push_back(&request);",
}
for line, replacement in hooks.items():
    assert src.count(line) == 1, line
    src = src.replace(line, replacement)
decl = """#include <cstddef>
int fixture_token(std::size_t, std::size_t);
void fixture_step(std::size_t, std::size_t, std::size_t, std::size_t, std::size_t);
void fixture_restored(std::size_t);
"""
Path(sys.argv[1]).write_text(decl + src)
PY
srun -N1 -n1 -c4 /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
    -I"$d" -Iinclude $(mpicc --showme:compile) docs/validation/prompt-copy-fixture.cu \
    obj/{tensor,layer,model_loader}.o -lmpi -lmpi_cxx -o "$d/check"
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 "$d/check"
