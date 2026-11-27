// Hold expert identities, slot order, inputs and real weights from one layer fixed across variants.
#include "tensor.h"
#include "model_loader.h"
#include "config.h"
#include <cuda_profiler_api.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc!=3) return 2;
    const int rows=std::stoi(argv[1]);
    if (rows!=1 && rows!=2 && rows!=4 && rows!=16 && rows!=24) return 2;
    constexpr int width=mc26::HIDDEN_SIZE, experts=mc26::NUM_EXPERTS;
    const int capacity=std::min(2*rows,experts+2*rows/16);
    const int active=std::min(2*rows,std::getenv("MC_TEST_TWO_EXPERTS") ? 2 : 12);
    std::vector<ExpertTile> jobs(capacity);
    int tile_count = 0;
    for (int e=0;e<active;++e) {
        for (int slot=e;slot<2*rows;slot+=active) {
            if (slot==e || jobs[tile_count-1].count==16) jobs[tile_count++].expert=e;
            auto& tile=jobs[tile_count-1];
            tile.slot[tile.count++]=slot;
        }
    }
    ModelLoader loader("/mc/project-data/model.bin");
    std::vector<PackedMatrix> standard;
#ifdef EXPERT_REGISTER_PACKING
    std::vector<PackedExpertMatrix> native;
#endif
    const char* layer_env = std::getenv("MC_TEST_LAYER");
    const std::string layer = layer_env ? layer_env : "0";
    PackedExperts host{};
    for(int e=0;e<active;++e) {
        const std::string prefix="model.layers."+layer+".block_sparse_moe.experts."+std::to_string(e);
        auto pack=[&](auto& matrices, const char* tail) {
            const auto w=loader.load_weight(prefix+tail);
            matrices.emplace_back(TensorInput(w));
            return matrices.back().view();
        };
#ifdef EXPERT_REGISTER_PACKING
        auto& gate = native;
#else
        auto& gate = standard;
#endif
#ifdef EXPERT_ALL_PACKED
        auto& down = native;
#else
        auto& down = standard;
#endif
        host.gate[e]=pack(gate,".w1.weight");
        host.up[e]=pack(gate,".w3.weight");
        host.down[e]=pack(down,".w2.weight");
    }
    cuda_ops::DeviceBuffer<PackedExperts> table(1);
    cuda_ops::DeviceBuffer<ExpertTile> tiles(capacity);
    cuda_ops::DeviceBuffer<int> count(1);
    cuda_ops::DeviceBuffer<float> input(rows*width), slots(rows*width);
    table.upload(&host); tiles.upload(jobs.data()); count.upload(&tile_count);
    std::vector<float> values(rows*width);
    for (std::size_t i=0;i<values.size();++i) values[i]=float(int(i*13%239)-119)/123.f;
    input.upload(values.data());
    std::vector<int> packed(2*rows);
    for (int tile=0; tile<tile_count; ++tile)
        for (int r=0; r<jobs[tile].count; ++r) packed[jobs[tile].slot[r]]=16*tile+r;
    cuda_ops::DeviceBuffer<int> reverse(2*rows);
    reverse.upload(packed.data());
    cuda_ops::DeviceBuffer<unsigned char> arena(32u<<20);
    cuda_ops::ScratchFrame frame(arena.get(), 32u<<20, nullptr);
    auto run=[&] {
        tensor_ops::project_experts(tiles.get(),count.get(),capacity,table.get(),input.get(),slots.get(),
                                    reverse.get(),rows,false);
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
    std::vector<float> result(rows*width);
    slots.download(result.data());
    std::ofstream out(argv[2],std::ios::binary);
    out.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(float));
    std::printf("rows %d experts %d grouped projections %.3f us\n",rows,active,ms*50);
}
