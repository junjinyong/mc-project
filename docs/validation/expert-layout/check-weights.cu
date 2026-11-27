// The candidate loader and its actual register decoder share this translation unit.
#include "tensor.cu"
#include "model_loader.h"
#include <cstdio>
#include <string>
#include <vector>

__global__ void verify_weights(ExpertWeightView view, const float* original, int k,
                               unsigned* bad) {
    const int tile = blockIdx.x;
    const int lane = threadIdx.x;
    const uint4 decoded = expert_fragment(view, tile, lane);
    const unsigned pairs[] = {decoded.x, decoded.y, decoded.z, decoded.w};
    const int r = tile/(k/16)*16 + lane/4;
    const int c = tile%(k/16)*16 + 2*(lane%4);
    int errors = 0;
    for (int p=0; p<4; ++p) {
        for (int j=0; j<2; ++j) {
            const int index = (r+8*(p/2))*k + c+8*(p%2)+j;
            const auto want = __half_as_ushort(__float2half_rn(original[index] / view.inverse_scale));
            errors += want != ((pairs[p] >> (16*j)) & 65535u);
        }
    }
    if (errors) atomicAdd(bad,errors);
}

int main() {
    ModelLoader loader("/mc/project-data/model.bin");
    cuda_ops::DeviceBuffer<unsigned> bad(1);
    unsigned total_errors = 0;
    for (const char* projection : {"w1","w3","w2"}) {
        size_t total = 0, compact = 0;
        const unsigned zero = 0;
        bad.upload(&zero);
        for (size_t layer=0; layer<mc26::NUM_LAYERS; ++layer) {
            for (size_t e=0; e<mc26::NUM_EXPERTS; ++e) {
                const auto name = "model.layers."+std::to_string(layer)+".block_sparse_moe.experts."+
                                  std::to_string(e)+"."+projection+".weight";
                const auto weight = loader.load_weight(name);
                const TensorInput input(weight);
                PackedExpertMatrix packed(input);
                const auto view = packed.view();
                const auto tiles = weight.size()/256;
                verify_weights<<<tiles,32>>>(view,input.device_data,weight.size(1),bad.get());
                cuda_ops::check(cudaGetLastError(),"verify expert fragments");
                std::vector<unsigned short> bases(tiles);
                cuda_ops::check(cudaMemcpy(bases.data(),view.base,tiles*sizeof(bases[0]),
                                           cudaMemcpyDeviceToHost),"read tile bases");
                compact += tiles - std::count(bases.begin(),bases.end(),65535);
                total += tiles;
            }
        }
        unsigned errors;
        bad.download(&errors);
        total_errors += errors;
        std::printf("%s tiles=%zu compact=%zu weights=%zu mismatches=%u\n",
                    projection,total,compact,total*256,errors);
        std::fflush(stdout);
    }
    return total_errors!=0;
}
