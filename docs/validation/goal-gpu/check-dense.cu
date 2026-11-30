// Reuse the independent bitwise check of the production register decoder.
#define main verify_experts
#include "../expert-layout/check-weights.cu"
#undef main

int main() {
    ModelLoader loader("/mc/project-data/model.bin");
    cuda_ops::DeviceBuffer<unsigned> bad(1);
    const unsigned zero = 0;
    bad.upload(&zero);
    for (const std::string tag : {"q_proj", "k_proj", "v_proj", "o_proj", "lm_head"}) {
        size_t total = 0, compact = 0;
        const int layers = tag == "lm_head" ? 1 : mc26::NUM_LAYERS;
        for (int l = 0; l < layers; ++l) {
            const auto name = tag == "lm_head" ? "lm_head.weight" :
                "model.layers." + std::to_string(l) + ".self_attn." + tag + ".weight";
            auto original = loader.load_weight(name);
            TensorInput input(original);
            PackedMatrix packed(input);
            const auto view = packed.view();
            const auto tiles = original.size()/256;
            verify_weights<<<tiles,32>>>(view,input.device_data,original.size(1),bad.get());
            cuda_ops::check(cudaGetLastError(), "verify narrow-row dense weights");
            std::vector<unsigned short> bases(tiles);
            cuda_ops::check(cudaMemcpy(bases.data(),view.base,tiles*sizeof(bases[0]),
                                       cudaMemcpyDeviceToHost),"read compact tile headers");
            compact += tiles - std::count(bases.begin(),bases.end(),65535);
            total += tiles;
        }
        std::printf("%s tiles %zu compact %zu weights %zu\n",tag.c_str(),total,compact,total*256);
    }
    unsigned errors;
    bad.download(&errors);
    std::printf("bit mismatches %u\n",errors);
    return errors != 0;
}
