#!/usr/bin/env bash
# Profile actual greedy decode on one allocated GPU. All reports belong to one invocation.
set -euo pipefail
root="$PWD/obj/validation/deploy16"
source="$root/profile-src"
mode=${1:?systems, down-systems or compute}
if [[ "$mode" == down-systems ]]; then source="$root/down-profile"; fi
export PAD_DIR="$root/$SLURM_JOB_ID-$mode" MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
mkdir "$PAD_DIR"
export TMPDIR="$PAD_DIR"
cuda=/usr/local/cuda/bin
nvidia-smi --query-gpu=uuid,name,clocks.max.memory --format=csv,noheader > "$PAD_DIR/gpu"
if [[ "$mode" == systems || "$mode" == down-systems ]]; then
    make -C "$source" -j6 > "$PAD_DIR/build.log" 2>&1
    "$cuda/nvcc" -O3 -arch=sm_86 docs/validation/deploy16/read-bandwidth.cu -o "$root/read-bandwidth"
    "$root/read-bandwidth" | tee "$PAD_DIR/bandwidth"
    cmd=("$cuda/nsys" profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none
         --capture-range=cudaProfilerApi --capture-range-end=stop -o "$PAD_DIR/graph")
elif [[ "$mode" == compute ]]; then
    cmd=("$cuda/ncu" --profile-from-start off --graph-profiling node --nvtx --nvtx-include 'steady16/'
         --kernel-name-base demangled --kernel-name regex:native_expert --launch-count 64 --clock-control none --cache-control none
         --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
         -o "$PAD_DIR/projections")
else
    exit 2
fi
mpirun --bind-to none -np 1 "${cmd[@]}" "$source/main" -n 192 -v --seed 42 -o /dev/null > "$PAD_DIR/evaluator.log" 2>&1
rg '^Weighted E2E latency|^Mismatched requests' "$PAD_DIR/evaluator.log"
if [[ "$mode" == systems || "$mode" == down-systems ]]; then
    "$cuda/nsys" export --type sqlite -o "$PAD_DIR/graph.sqlite" "$PAD_DIR/graph.nsys-rep" > "$PAD_DIR/export.log"
    python3 docs/validation/width24-decision/graph.py "16=$PAD_DIR/graph.sqlite" > "$PAD_DIR/graph.tsv"
else
    "$cuda/ncu" --import "$PAD_DIR/projections.ncu-rep" --page raw --print-units base --csv > "$PAD_DIR/counters.csv"
fi
