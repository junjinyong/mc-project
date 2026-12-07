#include "layer.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

std::uint64_t fingerprint(cuda_ops::DeviceBuffer<float>& buf, size_t n) {
    std::vector<float> host(n);
    buf.download(host.data());
    auto bytes = reinterpret_cast<const unsigned char*>(host.data());
    std::uint64_t h=14695981039346656037ull;
    for (size_t j=0;j<n*sizeof(float);j++) h=(h^bytes[j])*1099511628211ull;
    return h;
}

int main(int argc,char** argv) {
    ModelLoader loader("/mc/project-data/model.bin");
    cudaStream_t stream;
    cuda_ops::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    constexpr size_t hidden=mc26::HIDDEN_SIZE, kv=mc26::NUM_KV_HEADS*mc26::HEAD_DIM;
    constexpr size_t arena_size=64u<<20;
    cuda_ops::DeviceBuffer<unsigned char> arena(arena_size);
    for (int layer : {0,15,31}) {
        PhiAttention attention(loader,layer);
        for (int rows : {1,4,8,15,16,17}) {
            if (argc>1 && (layer!=15 || rows!=16)) continue;
            const int slots = 33;
            std::mt19937 gen(421+rows);
            std::uniform_real_distribution<float> uniform(-1,1);
            std::vector<float> input(rows*hidden), initial(rows*slots*kv);
            for (float& x : input) x=uniform(gen);
            for (float& x : initial) x=uniform(gen);
            cuda_ops::DeviceBuffer<float> x(input.size()), y(input.size()), k(initial.size()), v(initial.size());
            cuda_ops::DeviceBuffer<CacheRow> meta(rows);
            std::vector<CacheRow> positions(rows);
            unsigned longest = 0;
            for (int r=0;r<rows;r++) {
                const unsigned pos = (r*13+rows)%slots;
                positions[r]={k.get()+r*slots*kv,v.get()+r*slots*kv,pos};
                longest=std::max(longest,pos+1);
            }
            meta.upload(positions.data()); x.upload(input.data()); k.upload(initial.data()); v.upload(initial.data());
            auto run=[&] {
                cuda_ops::ScratchFrame frame(arena.get(),arena_size,stream);
                attention.forward_device(x.get(),y.get(),rows,meta.get(),longest);
            };
            run();
            cuda_ops::check(cudaStreamSynchronize(stream),"warm attention");
            cudaGraph_t graph; cudaGraphExec_t exec;
            cuda_ops::check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin");
            run();
            cuda_ops::check(cudaStreamEndCapture(stream,&graph),"end");
            cuda_ops::check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"instantiate");
            cudaEvent_t start,stop; cudaEventCreate(&start); cudaEventCreate(&stop);
            int repetitions=argc>1?2:96;
            for (int j=0;j<10;j++) cuda_ops::check(cudaGraphLaunch(exec,stream),"warm graph");
            cudaEventRecord(start,stream);
            for (int j=0;j<repetitions;j++) cuda_ops::check(cudaGraphLaunch(exec,stream),"graph");
            cudaEventRecord(stop,stream); cuda_ops::check(cudaEventSynchronize(stop),"event");
            float ms; cudaEventElapsedTime(&ms,start,stop);
            printf("%d\t%d\t%.3f\t%016llx\t%016llx\t%016llx\n",layer,rows,1000*ms/repetitions,
                (unsigned long long)fingerprint(y,input.size()),(unsigned long long)fingerprint(k,initial.size()),
                (unsigned long long)fingerprint(v,initial.size()));
            cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaEventDestroy(start); cudaEventDestroy(stop);
        }
    }
    cudaStreamDestroy(stream);
}
