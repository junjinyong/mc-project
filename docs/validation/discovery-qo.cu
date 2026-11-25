#include "tensor.h"
#include "model_loader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    ModelLoader loader("/mc/project-data/model.bin");
    for (const char* name : {"q_proj", "o_proj"}) {
        auto weight = loader.load_weight(std::string("model.layers.0.self_attn.") + name + ".weight");
        TensorInput weights(weight);
        PackedMatrix packed(weights);
        const int k = weight.size(1), n = weight.size(0);
        for (int m : {241, 273}) {
            std::vector<float> input(m*k), result(m*n);
            for (int i = 0; i < m*k; ++i) input[i] = float((i*13 % 241) - 120) / 123.0f;
            cuda_ops::DeviceBuffer<float> x(input.size()), y(result.size());
            x.upload(input.data());
            for (int i = 0; i < 3; ++i) packed.project(x.get(), nullptr, y.get(), m);

            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);
            cudaEventRecord(start);
            constexpr int iterations = 20;
            for (int i = 0; i < iterations; ++i) packed.project(x.get(), nullptr, y.get(), m);
            cudaEventRecord(stop);
            cudaEventSynchronize(stop);
            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            cudaEventDestroy(stop);
            cudaEventDestroy(start);

            y.download(result.data());
            double error = 0;
            for (int row : {0, m/2, m-1}) {
                for (int col = 0; col < n; col += 113) {
                    double sum = 0;
                    for (int i = 0; i < k; ++i)
                        sum += double(input[row*k+i]) * weights.host[col*k+i];
                    error = std::max(error, std::abs(sum-result[row*n+col]) / (1.0+std::abs(sum)));
                }
            }
            std::printf("%s %d %.3f us error %.7g\n", name, m, ms*1000/iterations, error);
            if (error > 0.0001) return 1;
        }
    }
}
