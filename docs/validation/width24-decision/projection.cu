#include "layer.h"
#include <cuda_profiler_api.h>
#include <fstream>
#include <random>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const bool grouped = std::string(argv[1]) == "qkv";
    const bool head = std::string(argv[1]) == "head";
    ModelLoader loader("/mc/project-data/model.bin");
    auto load = [&](const char* label) {
        std::string prefix = "model.layers.15.self_attn." + std::string(label);
        return Linear(loader,prefix+".weight",prefix+".bias");
    };
    auto q = load("q_proj"), k = load("k_proj"), v = load("v_proj"), o = head ? Linear(loader,"lm_head.weight","lm_head.bias") : load("o_proj");
    constexpr int rows = 24, hidden = mc26::HIDDEN_SIZE;
    constexpr int query = mc26::HEAD_DIM * mc26::NUM_ATTENTION_HEADS;
    constexpr int kv = mc26::HEAD_DIM * mc26::NUM_KV_HEADS;
    std::mt19937 engine(17);
    std::uniform_real_distribution<float> uniform(-1,1);
    std::vector<float> input(rows*(grouped || head ? hidden : query));
    std::vector<float> output(rows*(grouped ? query+2*kv : head ? int(mc26::VOCAB_SIZE) : hidden));
    for (float& x : input) x = uniform(engine);
    cuda_ops::DeviceBuffer<float> x(input.size()), y(output.size());
    x.upload(input.data());
    auto project = [&] {
        if (grouped)
            tensor_ops::project_decode_qkv(x.get(),rows,q.target(y.get()),k.target(y.get()+rows*query),
                                           v.target(y.get()+rows*(query+kv)));
        else o.forward_device(x.get(),y.get(),rows);
    };
    cuda_ops::DeviceBuffer<unsigned char> arena(64u<<20);
    cuda_ops::ScratchFrame frame(arena.get(),64u<<20,nullptr);
    for (int i=0; i<4; ++i) project();
    cuda_ops::check(cudaDeviceSynchronize(),"warm up");
    cudaProfilerStart();
    cudaEvent_t start,end;
    cudaEventCreate(&start); cudaEventCreate(&end);
    cudaEventRecord(start);
    for (int i=0; i<32; ++i) project();
    cudaEventRecord(end); cudaEventSynchronize(end);
    cudaProfilerStop();
    float ms;
    cudaEventElapsedTime(&ms,start,end);
    printf("%s 24 rows %.3f us\n",argv[1],1000*ms/32);
    y.download(output.data());
    std::ofstream file(argv[2],std::ios::binary);
    file.write(reinterpret_cast<const char*>(output.data()),output.size()*sizeof(float));
    return !file;
}
