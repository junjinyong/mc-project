#include "layer.h"
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

template<class Run>
void measure(const char* operation, int layer, int rows,
             cuda_ops::DeviceBuffer<float>& output, std::size_t count, Run run) {
    // Include the release's input packing, projections and final reduction.
    for (int i = 0; i < 12; ++i) run();
    cudaEvent_t start, stop;
    cuda_ops::check(cudaEventCreate(&start), "create start event");
    cuda_ops::check(cudaEventCreate(&stop), "create stop event");
    const int repeats = 32;
    cuda_ops::check(cudaEventRecord(start), "start timing");
    for (int i = 0; i < repeats; ++i) run();
    cuda_ops::check(cudaEventRecord(stop), "stop timing");
    cuda_ops::check(cudaEventSynchronize(stop), "complete projection");
    float ms;
    cuda_ops::check(cudaEventElapsedTime(&ms, start, stop), "read timing");
    cuda_ops::check(cudaEventDestroy(stop), "release stop event");
    cuda_ops::check(cudaEventDestroy(start), "release start event");
    std::vector<float> values(count);
    output.download(values.data());
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < count*sizeof(float); ++i)
        hash = (hash ^ bytes[i])*1099511628211ull;
    std::printf("%s\t%d\t%d\t%.3f\t%zu\t%016llx\n", operation, layer, rows,
                ms*1000/repeats, count, static_cast<unsigned long long>(hash));
}

int main() {
    ModelLoader loader("/mc/project-data/model.bin");
    constexpr int hidden = mc26::HIDDEN_SIZE;
    constexpr int query = mc26::HEAD_DIM * mc26::NUM_ATTENTION_HEADS;
    constexpr int kv = mc26::HEAD_DIM * mc26::NUM_KV_HEADS;
    cuda_ops::DeviceBuffer<unsigned char> arena(96u<<20);
    for (int layer : {0, 15, 31}) {
        auto projection = [&](const char* name) {
            std::string path = "model.layers." + std::to_string(layer) + ".self_attn." + name;
            return Linear(loader, path+".weight", path+".bias");
        };
        auto q = projection("q_proj"), k = projection("k_proj"), v = projection("v_proj");
        auto o = projection("o_proj");
        for (int rows : {127,128,129,227,241,251,273,281,287}) {
            std::mt19937 generator(layer*1000+rows);
            std::uniform_real_distribution<float> sample(-2,2);
            std::vector<float> inputs(rows*hidden), contexts(rows*query);
            for (float& element : inputs) element = sample(generator);
            for (float& element : contexts) element = sample(generator);
            cuda_ops::DeviceBuffer<float> input(inputs.size()), context(contexts.size());
            cuda_ops::DeviceBuffer<float> qkv_output(rows*(query+2*kv)), o_output(rows*hidden);
            input.upload(inputs.data());
            context.upload(contexts.data());
            cuda_ops::ScratchFrame frame(arena.get(),96u<<20,nullptr);
            measure("qkv",layer,rows,qkv_output,rows*(query+2*kv),[&] {
                float* key = qkv_output.get()+rows*query;
                tensor_ops::project_prefill_qkv(input.get(),rows,q.prefill_target(qkv_output.get()),
                                                k.prefill_target(key),v.prefill_target(key+rows*kv));
            });
            measure("o",layer,rows,o_output,rows*hidden,[&] {
                o.forward_device(context.get(),o_output.get(),rows);
            });
        }
    }
}
