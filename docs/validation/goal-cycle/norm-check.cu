#include "tensor.h"
#include "config.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int width = mc26::HIDDEN_SIZE;
    Tensor weight({width}), bias({width});
    for (int j = 0; j < width; ++j) {
        weight[j] = 0.75f + 0.01f*(j%31);
        bias[j] = (j%19-9)*0.02f;
    }
    ModelWeight scale(weight), shift(bias);
    for (int rows : {1, 4, 16, 256}) {
        std::vector<float> original(rows*width), update(original.size()), result(original.size());
        for (size_t j = 0; j < original.size(); ++j) {
            original[j] = float(int(j*373%997)-498)/257;
            update[j] = float(int(j*491%577)-288)/613;
        }
        cuda_ops::DeviceBuffer<float> x(original.size()), u(original.size()), y(original.size());
        for (bool residual : {false, true}) {
            x.upload(original.data());
            u.upload(update.data());
            auto invoke = [&] {
                if (residual) tensor_ops::residual_norm_device(x.get(), u.get(), scale, shift, y.get(), rows);
                else tensor_ops::norm_device(x.get(), scale, shift, y.get(), rows);
            };
            invoke();
            y.download(result.data());
            double error = 0;
            for (int r=0; r<rows; ++r) {
                auto at = [&](int j) {
                    size_t i = r*width+j;
                    return double(original[i] + (residual ? update[i] : 0.0f));
                };
                double sum = 0, var = 0;
                for (int j=0; j<width; ++j) sum += at(j);
                double mean = sum/width;
                for (int j=0; j<width; ++j) var += (at(j)-mean)*(at(j)-mean);
                double inv = 1.0/std::sqrt(var/width + mc26::NORM_EPS);
                for (int j=0; j<width; ++j) {
                    double ref = (at(j)-mean)*inv*weight[j] + bias[j];
                    if (!std::isfinite(result[r*width+j])) return 2;
                    error = std::max(error,std::abs(ref-result[r*width+j]));
                }
            }
            if (error>2e-5) return 1;
            cudaEvent_t start,end;
            cudaEventCreate(&start); cudaEventCreate(&end);
            cudaEventRecord(start);
            for (int i=0; i<256; ++i) invoke();
            cudaEventRecord(end); cudaEventSynchronize(end);
            float ms = 0;
            cudaEventElapsedTime(&ms,start,end);
            cudaEventDestroy(start); cudaEventDestroy(end);
            std::printf("%d\t%d\t%.4f\t%.3g\n",rows,int(residual),ms*1000/256,error);
        }
    }
}
