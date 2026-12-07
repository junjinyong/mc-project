#include "layer.h"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    const bool profile = argc > 1;
    ModelLoader loader("/mc/project-data/model.bin");
    Linear head(loader,"lm_head.weight","lm_head.bias");
    constexpr int width = mc26::HIDDEN_SIZE, vocab = mc26::VOCAB_SIZE;
    cuda_ops::DeviceBuffer<unsigned char> arena(64u<<20);
    cuda_ops::ScratchFrame frame(arena.get(),64u<<20,nullptr);
    cudaEvent_t start,stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    for (const int rows : {1,4,8,16,19}) {
        if (profile && rows != 16) continue;
        std::vector<float> in(rows*width), reference(rows*vocab), out(rows*vocab);
        std::vector<int> oracle(rows), ids(rows);
        std::mt19937 gen(730+rows);
        std::uniform_real_distribution<float> sample(-1,1);
        for (float& f : in) f=sample(gen);
        cuda_ops::DeviceBuffer<float> x(in.size()), y(out.size());
        cuda_ops::DeviceBuffer<int> device_ids(rows);
        x.upload(in.data());
        for (int round=0; round<(profile ? 1 : 4); ++round) {
            const bool test = profile ? std::string(argv[1]) == "fused" : round == 1 || round == 2;
            auto run = [&] {
#ifdef LAYOUT_CANDIDATE
                if (test && tensor_ops::project_greedy_head(x.get(),rows,head.target(y.get()),device_ids.get())) return;
#endif
                head.forward_device(x.get(),y.get(),rows);
                tensor_ops::argmax_device(y.get(),vocab,device_ids.get(),rows);
            };
            for (int i=0;i<8;++i) run();
            cudaDeviceSynchronize();
            if (profile) cudaProfilerStart();
            cudaEventRecord(start);
            for (int i=0;i<(profile ? 4 : 64); ++i) run();
            cudaEventRecord(stop);
            cuda_ops::check(cudaEventSynchronize(stop),"head fixed");
            if (profile) cudaProfilerStop();
            float ms;
            cudaEventElapsedTime(&ms,start,stop);
            y.download(out.data()); device_ids.download(ids.data());
            if (round==0) { reference=out; oracle=ids; }
            for (int i=0;i<rows;++i) {
                auto first=out.begin()+i*vocab;
                if (std::max_element(first,first+vocab)-first!=ids[i] || ids[i]!=oracle[i]) return 4;
            }
            if (std::memcmp(out.data(),reference.data(),out.size()*sizeof(float))) return 5;
            std::uint64_t hash=14695981039346656037ull;
            const auto* bytes = reinterpret_cast<const unsigned char*>(out.data());
            for (std::size_t i=0; i<out.size()*sizeof(float); ++i) hash=(hash^bytes[i])*1099511628211ull;
            std::printf("%d %d %s %.3f %zu %016llx\n",rows,round,test?"candidate":"control",ms*1000/(profile?4:64),out.size(),(unsigned long long)hash);
        }
    }
}
