#include "layer.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>

int main() {
    ModelLoader loader("/mc/project-data/model.bin");
    constexpr int hidden = mc26::HIDDEN_SIZE;
    constexpr int query = mc26::HEAD_DIM * mc26::NUM_ATTENTION_HEADS;
    constexpr int kv = mc26::HEAD_DIM * mc26::NUM_KV_HEADS;
    constexpr int repeats = 16;
    for (int layer : {0,15,31}) {
        auto projection = [&](const char* name) {
            const std::string prefix = "model.layers." + std::to_string(layer) + ".self_attn." + name;
            return Linear(loader,prefix + ".weight",prefix + ".bias");
        };
        auto q = projection("q_proj"), k = projection("k_proj"), v = projection("v_proj");
        for (int rows : {17,31,127,128,129,227,241,251,273,281,287}) {
            std::mt19937 generator(layer*1000+rows);
            std::uniform_real_distribution<float> sample(-2.0f,2.0f);
            std::vector<float> input(rows*hidden), expected(rows*(query+2*kv)), actual(expected.size());
            for (float& value : input) value = sample(generator);
            cuda_ops::DeviceBuffer<float> x(input.size()), y(expected.size());
            x.upload(input.data());
            cuda_ops::DeviceBuffer<unsigned char> arena(64u<<20);
            cuda_ops::ScratchFrame frame(arena.get(),64u<<20,nullptr);
            float before = 0, after = 0;
            for (int arm = 0; arm < 2; ++arm) {
                auto run = [&] {
                    float* key = y.get()+rows*query;
                    float* value = key+rows*kv;
                    if (arm) tensor_ops::project_prefill_qkv(x.get(),rows,q.prefill_target(y.get()),
                                                              k.prefill_target(key),v.prefill_target(value));
                    else {
                        q.forward_device(x.get(),y.get(),rows);
                        k.forward_device(x.get(),key,rows);
                        v.forward_device(x.get(),value,rows);
                    }
                };
                for (int j=0; j<4; ++j) run();
                cudaEvent_t start, end;
                cudaEventCreate(&start); cudaEventCreate(&end); cudaEventRecord(start);
                for (int j=0; j<repeats; ++j) run();
                cudaEventRecord(end); cuda_ops::check(cudaEventSynchronize(end),"measure Q/K/V");
                cudaEventElapsedTime(arm ? &after : &before,start,end);
                cudaEventDestroy(start); cudaEventDestroy(end);
                y.download((arm ? actual : expected).data());
            }
            size_t different = 0;
            for (size_t j=0;j<expected.size();++j) if (std::memcmp(&expected[j],&actual[j],sizeof(float))) ++different;
            printf("%d\t%d\t%.3f\t%.3f\t%zu\n",layer,rows,before*1000/repeats,after*1000/repeats,different);
            if (different) return 1;
        }
    }
}
