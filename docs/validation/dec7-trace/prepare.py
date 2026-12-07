"""Instrument a disposable release or prepared-graph snapshot for online capture or offline replay."""
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1]).resolve()
here = Path(__file__).resolve().parent
assert root.is_relative_to(here.parents[2] / "obj/validation/dec7")
def sub(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old,new)
header=root/"include/model.h"
s=header.read_text()
s=sub(s,"    explicit PhiTinyMoEModel(", "    void replay(const std::string& plan) const;\n    ~PhiTinyMoEModel();\n    explicit PhiTinyMoEModel(")
header.write_text(s)
shutil.copy(here/"trace.h",root/"include/")
p=root/"src/model.cu"
s=p.read_text()
s=sub(s,'#include <utility>','#include <utility>\n#include <fstream>\n#include "trace.h"')
s=sub(s,'    bind_local_gpu();','    bind_local_gpu();\n    diag::setup();')
s=sub(s,'struct PhiTinyMoEModel::Request {','PhiTinyMoEModel::~PhiTinyMoEModel() { diag::flush(); }\n\nstruct PhiTinyMoEModel::Request {')
s=sub(s,'    std::vector<std::vector<int>> generated;','    diag::output(id,logits,tokens,true);\n    std::vector<std::vector<int>> generated;')
s=sub(s,'        if (source == entries.end()) return;', '''        if (source == entries.end()) return;
        diag::event('P',request.slot,longest,0,diag::prompt_key(source->prompt));''')
s=sub(s,'            ids.push_back(bucket.front().id);','''            diag::input_rows.emplace_back(bucket.front().id,bucket.front().tokens);
            ids.push_back(bucket.front().id);''')
s=sub(s,'    while (queue.take(limit, inputs, ids)) {','''    int ordinal=-1;
    while (queue.take(limit, inputs, ids)) {
        ++ordinal;
        const auto initial_count=ids.size();
        diag::mapping(worker,ordinal,0,ids);''')
s=sub(s,'                    ids.insert(ids.end(), late_ids.begin(), late_ids.end());','''                {
                    diag::mapping(worker,ordinal,initial_count,late_ids);
                    ids.insert(ids.end(), late_ids.begin(), late_ids.end());
                }''')
s=sub(s,'                send_prompts(worker, incoming, refill_tag);','''                diag::mapping(worker,ordinal,initial_count,late_ids);
                send_prompts(worker, incoming, refill_tag);''')
s=sub(s,'    std::size_t next_slot = 0;', '    ++diag::batch;\n    std::size_t next_slot = 0;')
s=sub(s,'            packed_rows += input.size();','''            diag::event('A',next_slot,initial,input.size(),diag::prompt_key(input));
            packed_rows += input.size();''')
s=sub(s,'            forward_batch(group, sampled, transfer);','''            ++diag::forward;
            for(auto* req:group) diag::event('F',req->slot,diag::forward,req->input.size(),req->generated.size());
            forward_batch(group, sampled, transfer);''')
s=sub(s,'                    complete(req.slot,','''                    diag::output(req.slot,req.logits,req.generated,false);
                    diag::event('T',req.slot,req.generated.front(),req.generated.size());
                    complete(req.slot,''')
# Replay drives each worker with its captured initial/refill lists. It runs the same
# production decode_batch, prefix history and transfer routines without the scheduler.
s += r'''
void PhiTinyMoEModel::replay(const std::string& path) const {
    const auto limit = batch_limit("MC_BATCH_SIZE",1);
    DecodeGraphs local(limit);
    auto* previous=DecodeGraphs::current;
    DecodeGraphs::current=GRAPHS;
    PrefixHistory history;
    LogitTransfer transfer;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("missing replay plan "+path);
    auto read_wave=[&](int n){
        std::vector<std::vector<int>> wave(n);
        for (auto& row:wave) { unsigned count; in>>count; row.resize(count); for (int& t:row)in>>t; }
        if (!in) throw std::runtime_error("invalid replay wave");
        return wave;
    };
    int n,m;
    while(in>>n>>m){
        auto a=read_wave(n), b=read_wave(m);
        Refill refill;
        if (can_refill(a.size(),limit,8)) refill=[&](std::size_t slots){
            if(b.size()>slots)throw std::runtime_error("invalid recorded refill");
            return std::move(b);
        };
        decode_batch(std::move(a),8,history,transfer,[](std::size_t,Tensor&&,std::vector<int>&&){},refill);
    }
    DecodeGraphs::current=previous;
}
'''.replace("GRAPHS","graphs_.get()" if "graphs_.get()" in s else "&local")
p.write_text(s)
p=root/"src/layer.cu"
s=p.read_text()
s=sub(s,'__global__ void project_and_route(','''constexpr unsigned diag_capacity=1u<<21;
__device__ unsigned diag_cursor;
__device__ unsigned diag_routes[diag_capacity];
__global__ void project_and_route(''')
s=sub(s,'    if (!lane && !expert) select_two(scores, selected + 2*blockIdx.x);','''    if (!lane && !expert) {
        int* pair=selected+2*blockIdx.x;
        select_two(scores,pair);
        const unsigned index=atomicAdd(&diag_cursor,1u);
        if(index<diag_capacity)
            diag_routes[index]=(blockIdx.x<<8)|(pair[0]<<4)|pair[1];
    }''')
s += r'''
namespace diag {
void routes_to_file(const std::string& path) {
    unsigned n;
    cuda_ops::check(cudaMemcpyFromSymbol(&n,diag_cursor,sizeof(n)),"read route count");
    if (n>diag_capacity) throw std::runtime_error("diagnostic routing trace capacity");
    std::vector<unsigned> routes(n);
    if(n) cuda_ops::check(cudaMemcpyFromSymbol(routes.data(),diag_routes,n*sizeof(unsigned)),"read routes");
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(routes.data()),n*sizeof(unsigned));
    if(!out)throw std::runtime_error("cannot write routes");
}
}
'''
p.write_text('#include <fstream>\n'+s)
