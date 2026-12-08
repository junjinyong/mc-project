// Compare ordered expert tiles and reverse maps, including exact ties.
#include "layer.cu"
#include <cstdio>
#include <random>

int main() {
    constexpr int width = mc26::HIDDEN_SIZE, experts = mc26::NUM_EXPERTS;
    std::mt19937 generator(1743);
    std::uniform_real_distribution<float> sample(-1,1);
    std::vector<float> x(16*width), w(experts*width);
    for (auto& v : x) v = sample(generator);
    for (auto& v : w) v = sample(generator);
    cuda_ops::DeviceBuffer<float> input(x.size()), weights(w.size()), scores(16*experts);
    cuda_ops::DeviceBuffer<int> choices(32), count(1), reverse(32);
    cuda_ops::DeviceBuffer<ExpertTile> jobs(32);
    input.upload(x.data());
    cudaEvent_t start, end;
    cudaEventCreate(&start); cudaEventCreate(&end);
    for (int ties = 0; ties < 2; ++ties) {
        if (ties) std::fill(w.begin(),w.end(),0.0f);
        weights.upload(w.data());
        for (int rows : {1,4,8,16}) {
            auto run = [&] {
#ifdef SPLIT_ROUTER
                project_router_scores<<<dim3(4,rows),dim3(32,4)>>>(input.get(),weights.get(),scores.get());
                make_routed_tiles<true><<<1,dim3(32,experts)>>>(nullptr,2*rows,jobs.get(),count.get(),reverse.get(),scores.get());
#else
                project_and_route<<<rows,dim3(32,experts)>>>(input.get(),weights.get(),choices.get());
                make_routed_tiles<<<1,dim3(32,experts)>>>(choices.get(),2*rows,jobs.get(),count.get(),reverse.get());
#endif
            };
            for (int i=0;i<12;++i) run();
            cudaEventRecord(start);
            for (int i=0;i<128;++i) run();
            cudaEventRecord(end); cuda_ops::check(cudaEventSynchronize(end),"router fixture");
            float ms; cudaEventElapsedTime(&ms,start,end);
            int n=0; count.download(&n);
            if (n<1 || n>2*rows) return 1;
            std::vector<ExpertTile> tiles(32);
            std::vector<int> inverse(32);
            jobs.download(tiles.data()); reverse.download(inverse.data());
            std::vector<int> ids(2*rows,-1);
            for(int j=0;j<n;++j) {
                const auto& t=tiles[j];
                if (t.count<1 || t.count>16) return 1;
                for(int r=0;r<t.count;++r) {
                    const int slot=t.slot[r];
                    if(slot<0 || slot>=2*rows || ids[slot]!=-1 || inverse[slot]!=16*j+r) return 1;
                    ids[slot]=t.expert;
                }
            }
            unsigned long long hash=14695981039346656037ull;
            for(int slot=0;slot<2*rows;++slot) {
                if(ids[slot]<0 || (ties && ids[slot]!=slot%2)) return 1;
                hash=(hash^unsigned(ids[slot]))*1099511628211ull;
                hash=(hash^unsigned(inverse[slot]))*1099511628211ull;
            }
            printf("%d\t%d\t%.4f\t%016llx\n",rows,ties,ms*1000/128,hash);
        }
    }
    cudaEventDestroy(start); cudaEventDestroy(end);
}
