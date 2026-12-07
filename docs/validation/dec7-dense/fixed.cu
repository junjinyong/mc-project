#include "layer.h"
#include <fstream>
#include <random>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    ModelLoader loader("/mc/project-data/model.bin");
    auto load = [&](const char* name) {
        const std::string prefix = "model.layers.15.self_attn." + std::string(name);
        return Linear(loader,prefix+".weight",prefix+".bias");
    };
    const auto q=load("q_proj"), k=load("k_proj"), v=load("v_proj"), o=load("o_proj");
    constexpr int hidden=mc26::HIDDEN_SIZE;
    constexpr int query=mc26::HEAD_DIM*mc26::NUM_ATTENTION_HEADS, kv=mc26::HEAD_DIM*mc26::NUM_KV_HEADS;
    std::ofstream file(argv[1],std::ios::binary);
    cuda_ops::DeviceBuffer<unsigned char> arena(32u<<20);
    cudaEvent_t begin,end;
    cudaEventCreate(&begin); cudaEventCreate(&end);
    for (int rows : {1,4,8,16}) {
        for (bool grouped : {true,false}) {
            std::mt19937 engine(17);
            std::uniform_real_distribution<float> distribution(-1,1);
            std::vector<float> input(rows*(grouped?hidden:query)), output(rows*(grouped?query+2*kv:hidden));
            for (auto& x : input) x=distribution(engine);
            cuda_ops::DeviceBuffer<float> x(input.size()), y(output.size());
            x.upload(input.data());
            cuda_ops::ScratchFrame frame(arena.get(),32u<<20,nullptr);
            auto project = [&] {
                if (grouped)
                    tensor_ops::project_decode_qkv(x.get(),rows,q.target(y.get()),k.target(y.get()+rows*query),
                                                   v.target(y.get()+rows*(query+kv)));
                else o.forward_device(x.get(),y.get(),rows);
            };
            for (int i=0;i<8;++i) project();
            cudaEventRecord(begin);
            for (int i=0;i<96;++i) project();
            cudaEventRecord(end); cudaEventSynchronize(end);
            float ms; cudaEventElapsedTime(&ms,begin,end);
            printf("%d\t%s\t%.3f\n",rows,grouped?"qkv":"o",ms*1000/96);
            y.download(output.data());
            file.write(reinterpret_cast<const char*>(output.data()),output.size()*sizeof(float));
        }
    }
    cudaEventDestroy(begin); cudaEventDestroy(end);
    return !file;
}
