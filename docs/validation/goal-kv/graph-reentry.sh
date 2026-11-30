#!/usr/bin/env bash
set -euo pipefail
root="$PWD/obj/validation"
out="$root/goal-kv/reentry-${SLURM_JOB_ID:?use a compute allocation}"
mkdir "$out"
for arm in densenorm graph; do
    d="$root/round-four/goal-dn-graphs"
    objects="$d/obj"
    flags=()
    if [[ "$arm" == densenorm ]]; then
        d="$root/round-four/goal-densenorm"
        objects="$d/obj"
    else
        flags=(-DCHECK_RECORDED)
    fi
    localdir="$out/$arm"
    mkdir "$localdir"
    cp "$d/include/model.h" "$d/src/model.cu" "$localdir/"
    sed -i 's/^private:/public:/' "$localdir/model.h"
    python3 - "$localdir/model.cu" "$arm" <<'PY'
from pathlib import Path
import sys
path=Path(sys.argv[1])
s=path.read_text()
def replace(before,after):
    global s
    assert s.count(before)==1,before
    s=s.replace(before,after)
replace('#include "model.h"','#include "model.h"\nstatic std::size_t fixture_launches=0, fixture_graphs=0, fixture_nodes=0;\nvoid fixture_first_wave(std::size_t,bool);')
replace('cuda_ops::check(cudaGraphLaunch(', '++fixture_launches;\n        cuda_ops::check(cudaGraphLaunch(')
replace('const int next = sampled[r];','const int next = (req.slot==0 && req.generated.size()==1) ? mc26::EOS_TOKEN_ID : sampled[r];')
replace('        for (auto& request : wave) active.push_back(&request);','''        for (std::size_t i=0;i<wave.size();++i)
            fixture_first_wave(wave[i].caches.front().size(), i+1==wave.size());
        for (auto& request : wave) active.push_back(&request);''')
if sys.argv[2]=='graph':
    replace('    float* hidden() const', '''    void poison(int byte) {
        auto& s=*storage_;
        cuda_ops::check(cudaMemset(s.hidden.get(),byte,max_rows*mc26::HIDDEN_SIZE*sizeof(float)),"poison hidden");
        cuda_ops::check(cudaMemset(s.metadata.get(),byte,max_rows*mc26::NUM_LAYERS*sizeof(CacheRow)),"poison metadata");
        cuda_ops::check(cudaMemset(s.scratch.get(),byte,scratch_bytes),"poison scratch");
        cuda_ops::check(cudaDeviceSynchronize(),"poison done");
    }

    float* hidden() const''')
    replace('            const auto status=cudaGraphInstantiate', '''            std::size_t count=0;
            cuda_ops::check(cudaGraphGetNodes(graph,nullptr,&count),"count graph nodes");
            std::vector<cudaGraphNode_t> nodes(count);
            cuda_ops::check(cudaGraphGetNodes(graph,nodes.data(),&count),"enumerate graph nodes");
            for (auto node:nodes) {
                cudaGraphNodeType type;
                cuda_ops::check(cudaGraphNodeGetType(node,&type),"graph node type");
                if (type!=cudaGraphNodeTypeKernel) throw std::runtime_error("unexpected non-kernel graph node");
            }
            ++fixture_graphs;
            fixture_nodes+=count;
            const auto status=cudaGraphInstantiate''')
path.write_text(s)
PY
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -Xcompiler=-pthread \
      "${flags[@]}" -I"$localdir" -I"$d/include" $(mpicc --showme:compile) \
      docs/validation/goal-kv/graph-reentry.cu "$objects"/{tensor,layer,model_loader}.o \
      -lmpi -lmpi_cxx -o "$localdir/test" >"$localdir/build.log" 2>&1
    mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 "$localdir/test" "$localdir/logits.bin" \
        >"$localdir/outputs" 2>"$localdir/run.log"
    cat "$localdir/run.log"
done
python3 docs/validation/goal-kv/compare-reentry.py "$out"
