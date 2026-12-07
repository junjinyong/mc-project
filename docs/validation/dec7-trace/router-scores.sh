#!/usr/bin/env bash
set -euo pipefail
v="$PWD/docs/validation/dec7-trace"
r="$PWD/obj/validation/dec7/trace"
work="$r/raw-$SLURM_JOB_ID"
mkdir -p "$work/build"
cp -pr "$r/base"/{Makefile,include,src,obj} "$work/build/"
python3 - "$work/build/src/layer.cu" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text()
old='__device__ unsigned diag_cursor;'
assert s.count(old)==1
s=s.replace(old,old+'\n__device__ float raw_router_scores[1u<<18][mc26::NUM_EXPERTS];')
old='if(index<diag_capacity)'; assert s.count(old)==1
s=s.replace(old,'''if(index<(1u<<18)) for(unsigned i=0;i<mc26::NUM_EXPERTS;++i)
            raw_router_scores[index][i]=scores[i];
        if(index<diag_capacity)''')
old='    std::vector<unsigned> routes(n);';assert s.count(old)==1
s=s.replace(old,'''    if(n>(1u<<18))throw std::runtime_error("raw router capacity");
    std::vector<float> raw(std::size_t(n)*mc26::NUM_EXPERTS);
    cuda_ops::check(cudaMemcpyFromSymbol(raw.data(),raw_router_scores,raw.size()*sizeof(float)),"copy raw router scores");
    std::ofstream scores(path+".raw",std::ios::binary);
    scores.write(reinterpret_cast<const char*>(raw.data()),raw.size()*sizeof(float));
    if(!scores)throw std::runtime_error("write raw scores");
'''+old)
p.write_text(s)
PY
args=("$work" "$r/$1" "$r/$2" "$3" "$4" "$5")
python3 -B "$v/router-scores.py" prepare "${args[@]}"
make -C "$work/build" -j6 > "$work/make.log" 2>&1
mpicxx -std=c++17 -O3 -fopenmp -I"$work/build/include" -I/usr/local/cuda/include "$v/replay.cpp" \
    "$work/build"/obj/{layer,model,tensor,model_loader,online_env}.o -L/usr/local/cuda/lib64 -lcudart -o "$work/replay"
sha256sum "$work/replay"
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PREFIX_CACHE=fifo
for arm in 0 1; do
    export MC_DIAG_DIR="$work/arm$arm"
    mpirun --bind-to none -np 1 "$work/replay" "$MC_DIAG_DIR" > "$MC_DIAG_DIR/run.log" 2>&1
done
python3 -B "$v/router-scores.py" extract "${args[@]}" | tee "$work/comparison.txt"
