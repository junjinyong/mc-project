// Read-only microbenchmark for the observed experts, separate from model inference.
#include "config.h"
#include "model_loader.h"
#include "tensor.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using cuda_ops::check;
constexpr int layers = mc26::NUM_LAYERS;
constexpr int experts = mc26::NUM_EXPERTS;
constexpr int tiles = mc26::HIDDEN_SIZE * mc26::EXPERT_INTERMEDIATE_SIZE / 256;
constexpr int threads = 256, warps = threads / 32, blocks_per_matrix = 64;

__global__ void stream_views(const ExpertWeightView* views, unsigned* sums) {
    const ExpertWeightView view = views[blockIdx.y];
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.x * warps + threadIdx.x / 32;
    unsigned sum = 0;
    for (int t = first; t < tiles; t += gridDim.x * warps) {
        const auto* words = static_cast<const uint4*>(view.data) + t*32;
        const unsigned header = view.base[t];
        if (lane < 24 || header == 65535) {
            const uint4 v = words[lane];
            sum ^= (v.x + v.y) ^ (v.z + v.w) ^ header;
        }
    }
    for (int s = 16; s; s /= 2) sum ^= __shfl_xor_sync(0xffffffff, sum, s);
    if (!lane) sums[(blockIdx.y * gridDim.x + blockIdx.x)*warps + threadIdx.x/32] = sum;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    int device_count;
    check(cudaGetDeviceCount(&device_count),"visible devices");
    const char* local_rank = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    const int device = local_rank ? std::atoi(local_rank) % device_count : 0;
    check(cudaSetDevice(device),"select worker GPU");
    char bus[32];
    check(cudaDeviceGetPCIBusId(bus,sizeof(bus),device),"PCI bus ID");
    cudaDeviceProp gpu;
    check(cudaGetDeviceProperties(&gpu,device),"device properties");
    std::fprintf(stderr,"stream device %d PCI %s peak %.3f GB/s L2 %d bytes\n",device,bus,
                 2. * gpu.memoryClockRate * gpu.memoryBusWidth / 8e6,gpu.l2CacheSize);
    ModelLoader loader("/mc/project-data/model.bin");
    std::vector<PackedExpertMatrix> matrices;
    std::array<std::array<std::array<ExpertWeightView,3>,experts>,layers> table{};
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            const auto prefix = "model.layers."+std::to_string(l)+".block_sparse_moe.experts."+std::to_string(e)+".";
            for (int k = 0; k < 3; ++k) {
                const char* name[] = {"w1.weight","w3.weight","w2.weight"};
                auto w = loader.load_weight(prefix + name[k]);
                matrices.emplace_back(TensorInput(w));
                table[l][e][k] = matrices.back().view();
            }
        }
    }
    cuda_ops::DeviceBuffer<unsigned> sums(2*experts*blocks_per_matrix*warps);
    std::ifstream input(argv[1]);
    std::string header;
    std::getline(input,header);
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start),"start");
    check(cudaEventCreate(&stop),"stop");
    int captured = 0;
    while (input >> std::ws && !input.eof()) {
        int frame = -1;
        std::vector<ExpertWeightView> list;
        std::array<std::array<int,layers+1>,2> offset{};
        std::array<unsigned,layers> masks{};
        for (int i = 0; i < layers; ++i) {
            int index, layer;
            if (!(input >> index >> layer >> masks[i]) || layer!=i || !masks[i] ||
                (i && index!=frame)) return 3;
            frame=index;
        }
        for (int phase = 0; phase < 2; ++phase) {
            for (int l = 0; l < layers; ++l) {
                offset[phase][l]=list.size();
                for (int e = 0; e < experts; ++e) if (masks[l] & (1u<<e)) {
                    if (!phase) list.push_back(table[l][e][0]);
                    list.push_back(table[l][e][phase ? 2 : 1]);
                }
            }
            offset[phase][layers]=list.size();
        }
        cuda_ops::DeviceBuffer<ExpertWeightView> views(list.size());
        views.upload(list.data());
        for (int phase = 0; phase < 2; ++phase) {
            std::vector<float> samples;
            for (int trial=0;trial<9;++trial) {
                check(cudaEventRecord(start),"begin stream");
                for (int l=0;l<layers;++l) {
                    int n=offset[phase][l+1]-offset[phase][l];
                    stream_views<<<dim3(blocks_per_matrix,n),threads>>>(views.get()+offset[phase][l],sums.get());
                }
                check(cudaEventRecord(stop),"end stream");
                check(cudaEventSynchronize(stop),"stream");
                float ms;
                check(cudaEventElapsedTime(&ms,start,stop),"elapsed");
                if (trial) samples.push_back(ms);
            }
            std::sort(samples.begin(),samples.end());
            std::printf("%d\t%s\t%.6f\t%.6f\t%.6f\n",frame,phase?"down":"gate_up",
                        (samples[3]+samples[4])*.5f,samples.front(),samples.back());
        }
        ++captured;
    }
    check(cudaEventDestroy(start),"destroy start");
    check(cudaEventDestroy(stop),"destroy stop");
    return captured==3 ? 0 : 4;
}
