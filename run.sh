#!/bin/bash
set -e

: "${NODES:=2}"
: "${PARTITION:=mc}"
: "${GPUS_PER_NODE:=4}"
: "${RANKS_PER_NODE:=$GPUS_PER_NODE}"
: "${MC_BATCH_SIZE:=16}"
: "${MC_PREFILL_BATCH:=$MC_BATCH_SIZE}"
: "${MC_PREFIX_CACHE:=fifo}"
: "${MC_PROMPT_COPY:=0}"
export MC_BATCH_SIZE MC_PREFILL_BATCH MC_PREFIX_CACHE MC_PROMPT_COPY

# Host-buffer MPI uses native InfiniBand; TCP data fallback is disabled.
: "${UCX_TLS:=rc,sm,self}"
: "${UCX_NET_DEVICES:=mlx5_0:1}"
: "${UCX_MEMTYPE_CACHE:=n}"
export UCX_TLS UCX_NET_DEVICES UCX_MEMTYPE_CACHE

salloc --partition="$PARTITION" --nodes="$NODES" --ntasks-per-node="$RANKS_PER_NODE" \
  --exclusive --gres="gpu:$GPUS_PER_NODE" \
  mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
    --mca oob_tcp_if_exclude lo,docker0 \
    -x UCX_TLS -x UCX_NET_DEVICES -x UCX_MEMTYPE_CACHE \
    -x MC_BATCH_SIZE -x MC_PREFILL_BATCH -x MC_PREFIX_CACHE -x MC_PROMPT_COPY \
    --np "$((NODES * RANKS_PER_NODE))" --map-by "ppr:${RANKS_PER_NODE}:node" \
    ./main "$@"
