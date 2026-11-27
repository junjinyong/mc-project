"""Instrument a disposable snapshot. Dump actual router counts after timing."""
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
assert root != Path(__file__).resolve().parents[3]
def edit(name, old, new):
    p=root/name
    s=p.read_text()
    assert s.count(old)==1,old
    p.write_text(s.replace(old,new))

edit('src/layer.cu','constexpr int routed_rows = 16;', '''constexpr int routed_rows = 16;
__device__ unsigned observed[32];
__device__ unsigned short counts_by_forward[8192][32][16];''')
edit('src/layer.cu','int* tile_count, int* packed_rows) {','int* tile_count, int* packed_rows, unsigned layer) {')
edit('src/layer.cu','        *tile_count = next;', '''        *tile_count = next;
        const unsigned forward=observed[layer]++;
        if (forward<8192)
            for (int j=0;j<16;++j) counts_by_forward[forward][layer][j]=counts[j];''')
edit('src/layer.cu','    int device;\n    void project(', '    unsigned layer;\n    int device;\n    void project(')
edit('src/layer.cu','jobs.get(), count.get(), packed_rows.get());','jobs.get(), count.get(), packed_rows.get(),layer);')
edit('src/layer.cu','        PackedExperts view;', '        device->layer=layer_idx;\n        PackedExperts view;')
edit('src/layer.cu','void PhiMoE::forward(const Tensor&', '''void read_padding_survey(unsigned short* out, size_t n) {
    unsigned calls[32];
    cuda_ops::check(cudaMemcpyFromSymbol(calls,observed,sizeof(calls)),"survey counts");
    for (const auto c : calls)
        if (c!=n || n>8192) throw std::runtime_error("survey forward mismatch");
    cuda_ops::check(cudaMemcpyFromSymbol(out,counts_by_forward,n*32*16*sizeof(*out)),"survey rows");
}

void PhiMoE::forward(const Tensor&''')
edit('include/model.h','    explicit PhiTinyMoEModel(', '    ~PhiTinyMoEModel();\n    explicit PhiTinyMoEModel(')
edit('src/model.cu','#include "model.h"', '''#include "model.h"
#include <fstream>
#include <cstdint>
void read_padding_survey(unsigned short*, size_t);
static std::vector<std::array<uint16_t,3>> survey_headers;

PhiTinyMoEModel::~PhiTinyMoEModel() {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    std::vector<uint16_t> data(survey_headers.size()*32*16);
    read_padding_survey(data.data(),survey_headers.size());
    std::ofstream out(std::string(std::getenv("PAD_DIR"))+"/rank-"+std::to_string(rank)+".bin",std::ios::binary);
    for (size_t i=0;i<survey_headers.size();++i) {
        out.write(reinterpret_cast<char*>(survey_headers[i].data()),6);
        out.write(reinterpret_cast<char*>(data.data()+i*32*16),32*16*2);
    }
    out.close();
    if (!out) throw std::runtime_error("write expert survey");
}'''.replace('#include <fstream>','#include <mpi.h>\n#include <array>\n#include <fstream>'))
edit('src/model.cu','        const bool single_row = tokens.size() == group.size();','''        const auto fresh = std::count_if(group.begin(),group.end(),[](auto* r){return r->generated.empty();});
        survey_headers.push_back({uint16_t(group.size()),uint16_t(tokens.size()),uint16_t(fresh)});
        const bool single_row = tokens.size() == group.size();''')
