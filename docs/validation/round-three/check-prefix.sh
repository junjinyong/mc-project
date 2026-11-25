#!/usr/bin/env bash
# Use a diagnostic copy for the private storage and controlled early-EOS fixture.
set -euo pipefail
: "${SLURM_JOB_ID:?requires compute node}"
p=${1:-obj/validation/round-three/prefix}
d="$p/fixture"
mkdir -p "$d"
cp "$p/include/model.h" "$p/src/model.cu" "$d/"
sed -i 's/^private:/public:/' "$d/model.h"
sed -i '1i #include <cstddef>\nint prefix_test_token(int,std::size_t,std::size_t);\nvoid prefix_test_observe(std::size_t);' "$d/model.cu"
sed -i 's/const int next = sampled\[r\];/const int next = prefix_test_token(sampled[r],req.slot,step);/; /history.prepare(requests, prefill_limit, steps);/a\    for (const auto\& req : requests) prefix_test_observe(req.caches.empty() ? 0 : req.caches[0].size());' "$d/model.cu"
srun -N1 -n1 -c6 /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d" -I"$p/include" \
    $(mpicc --showme:compile) docs/validation/round-three/prefix-check.cu \
    "$p"/obj/{tensor,layer,model_loader}.o -lmpi -lmpi_cxx -o "$d/check"
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 "$d/check"
