#!/bin/bash
set -euo pipefail
out="$PWD/obj/validation/kv-handoff"
mkdir -p "$out"
srun -N1 -n1 mpicxx -std=c++17 -O2 -Iinclude -I/usr/local/cuda/include docs/validation/kv-handoff.cpp -L/usr/local/cuda/lib64 -lcudart -o "$out/bench"
export UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n
mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self --mca oob_tcp_if_exclude lo,docker0 --np 8 --map-by ppr:4:node -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE "$out/bench"
