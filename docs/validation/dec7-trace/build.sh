#!/usr/bin/env bash
set -euo pipefail
r="$PWD/obj/validation/dec7/trace"
v="$PWD/docs/validation/dec7-trace"
for arm in graph base; do
    path="$r/$arm"
    log="$r/build-$SLURM_JOB_ID-$arm.log"
    make -C "$path" -j6 >"$log" 2>&1 || { tail -40 "$log"; exit 1; }
    mpicxx -std=c++17 -O3 -fopenmp -I"$path/include" -I/usr/local/cuda/include \
        "$v/replay.cpp" "$path"/obj/{layer,model,tensor,model_loader,online_env}.o \
        -L/usr/local/cuda/lib64 -lcudart -lpthread -o "$path/replay" >>"$log" 2>&1 || { tail -40 "$log"; exit 1; }
    sha256sum "$path/main" "$path/replay"
done
