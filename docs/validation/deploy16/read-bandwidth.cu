// Measure a large sequential, read-dominated stream on the profiling GPU.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void init(uint4* data, int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += blockDim.x * gridDim.x)
        data[i] = make_uint4(i, ~i, i * 2654435761u, i ^ (i >> 7));
}

__global__ void stream(const uint4* input, unsigned* out, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    unsigned sum[4] = {};
    for (int i = tid; i < n; i += 4 * stride) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (i + j * stride < n) {
                uint4 v = input[i + j * stride];
                sum[j] += (v.x + v.y) ^ (v.z + v.w);
            }
        }
    }
    out[tid] = (sum[0] + sum[1]) ^ (sum[2] + sum[3]);
}

int main() {
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    constexpr int n = 16 * 1024 * 1024;
    constexpr int threads = 256;
    const int blocks = gpu.multiProcessorCount * 12;
    uint4* data;
    unsigned* output;
    check(cudaMalloc(&data, size_t(n) * sizeof(uint4)));
    check(cudaMalloc(&output, blocks * threads * sizeof(unsigned)));
    init<<<blocks, threads>>>(data, n);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::vector<double> rates;
    for (int trial = 0; trial < 8; ++trial) {
        check(cudaEventRecord(start));
        for (int j = 0; j < 20; ++j) stream<<<blocks, threads>>>(data, output, n);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        if (trial) rates.push_back(20. * n * sizeof(uint4) / (ms * 1e6));
    }
    std::sort(rates.begin(), rates.end());
    std::printf("GPU %s peak_GBs %.3f stream_median_GBs %.3f stream_range_GBs %.3f %.3f L2_bytes %d\n",
                gpu.name, 2. * gpu.memoryClockRate * gpu.memoryBusWidth / 8e6,
                rates[rates.size()/2], rates.front(), rates.back(), gpu.l2CacheSize);
    check(cudaFree(output));
    check(cudaFree(data));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}
