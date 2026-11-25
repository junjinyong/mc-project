// Hold expert identities, slot order, inputs and real layer-zero weights fixed across variants.
#include "tensor.h"
#include "model_loader.h"
#include "config.h"
#include <cuda_profiler_api.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc!=3) return 2;
    const int rows=std::stoi(argv[1]);
    if (rows!=1 && rows!=2 && rows!=4 && rows!=16) return 2;
    constexpr int width=mc26::HIDDEN_SIZE, experts=mc26::NUM_EXPERTS;
    const int capacity=std::min(2*rows,experts+2*rows/16);
    const int active=std::min(2*rows,12);
    std::vector<ExpertTile> jobs(capacity);
    for (int slot=0;slot<2*rows;++slot) {
        auto& j=jobs[slot%active];
        j.expert=slot%active;
        j.slot[j.count++]=slot;
    }
    ModelLoader loader("/mc/project-data/model.bin");
    std::vector<PackedMatrix> matrices;
    PackedExperts host{};
    for(int e=0;e<active;++e) {
        const std::string prefix="model.layers.0.block_sparse_moe.experts."+std::to_string(e);
        auto pack=[&](const char* tail,bool compress) {
            const auto w=loader.load_weight(prefix+tail);
#ifdef COMPACT_TEST
            matrices.emplace_back(TensorInput(w),compress);
#else
            (void)compress;
            matrices.emplace_back(TensorInput(w));
#endif
            return matrices.back().view();
        };
        host.gate[e]=pack(".w1.weight",true);
        host.up[e]=pack(".w3.weight",true);
        host.down[e]=pack(".w2.weight",false);
    }
    cuda_ops::DeviceBuffer<PackedExperts> table(1);
    cuda_ops::DeviceBuffer<ExpertTile> tiles(capacity);
    cuda_ops::DeviceBuffer<int> count(1);
    cuda_ops::DeviceBuffer<float> input(rows*width), slots(2*rows*width);
    table.upload(&host); tiles.upload(jobs.data()); count.upload(&active);
    std::vector<float> values(rows*width);
    for (std::size_t i=0;i<values.size();++i) values[i]=float(int(i*13%239)-119)/123.f;
    input.upload(values.data());
    auto run=[&] {
#ifdef COMPACT_TEST
        tensor_ops::project_experts(tiles.get(),count.get(),capacity,table.get(),input.get(),slots.get(),rows);
#else
        tensor_ops::project_experts(tiles.get(),count.get(),capacity,table.get(),input.get(),slots.get());
#endif
    };
    for(int i=0;i<3;++i) run();
    cuda_ops::check(cudaDeviceSynchronize(),"warm-up");
    cudaProfilerStart();
    cudaEvent_t begin,end;
    cudaEventCreate(&begin); cudaEventCreate(&end);
    cudaEventRecord(begin);
    for(int i=0;i<20;++i) run();
    cudaEventRecord(end); cudaEventSynchronize(end);
    float ms=0; cudaEventElapsedTime(&ms,begin,end);
    cudaProfilerStop();
    std::vector<float> result(2*rows*width);
    slots.download(result.data());
    std::ofstream out(argv[2],std::ios::binary);
    out.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(float));
    std::printf("rows %d experts %d grouped projections %.3f us\n",rows,active,ms*50);
}
