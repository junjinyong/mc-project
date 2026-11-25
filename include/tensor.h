#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdexcept>

namespace cuda_ops {
inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

bool available();
bool reuse_device_allocations();

template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (!count_) return;
        pooled_ = reuse_device_allocations();
        if (pooled_) check(cudaMallocAsync(&ptr_, count_ * sizeof(T), nullptr), "cudaMallocAsync");
        else check(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (!ptr_) return;
        if (pooled_) cudaFreeAsync(ptr_, nullptr);
        else cudaFree(ptr_);
    }
    T* get() const { return ptr_; }
    void upload(const T* host) const {
        if (count_) check(cudaMemcpy(ptr_, host, count_ * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    void download(T* host) const {
        if (count_) check(cudaMemcpy(host, ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
    }
private:
    T* ptr_ = nullptr;
    std::size_t count_;
    bool pooled_ = false;
};
}
#endif

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(std::vector<std::size_t> shape);

    std::size_t ndim() const { return shape_.size(); }
    std::size_t size() const { return data_.size(); }
    std::size_t size(std::size_t dim) const;
    const std::vector<std::size_t>& shape() const { return shape_; }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    float& operator[](std::size_t i) { return data_[i]; }
    const float& operator[](std::size_t i) const { return data_[i]; }

    float& at(std::size_t i);
    float& at(std::size_t i, std::size_t j);
    float& at(std::size_t i, std::size_t j, std::size_t k);
    float& at(std::size_t i, std::size_t j, std::size_t k, std::size_t l);
    const float& at(std::size_t i) const;
    const float& at(std::size_t i, std::size_t j) const;
    const float& at(std::size_t i, std::size_t j, std::size_t k) const;
    const float& at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const;

    void reshape(std::vector<std::size_t> shape);
    void fill(float value);
    void zero() { fill(0.0f); }

private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
    std::size_t offset(std::initializer_list<std::size_t> indices) const;
};

// An operator can read either an ordinary host tensor or an immutable model parameter.
struct TensorInput {
    TensorInput(const Tensor& tensor, const float* device = nullptr)
        : host(tensor), device_data(device) {}
    const Tensor& host;
    const float* device_data;
};

class ModelWeight {
public:
    ModelWeight() = default;
    explicit ModelWeight(Tensor values);
    void release_device_copy() { storage_.reset(); }
    operator TensorInput() const;
    std::size_t size() const { return host_.size(); }
    std::size_t size(std::size_t dim) const { return host_.size(dim); }

private:
    struct Storage;
    Tensor host_;
    std::shared_ptr<const Storage> storage_;
};

// Slots identify one of a token's two expert choices. A warp computes one
// 16-row tile, including zero padding for experts with fewer assigned tokens.
struct ExpertTile {
    int expert, count, slot[16];
};
struct PackedWeightView {
    const void* data;
    float inverse_scale;
};
struct PackedExperts {
    PackedWeightView gate[16], up[16], down[16];
};
// Tile-major FP16 storage and FP32 accumulation for model projections.
class PackedMatrix {
public:
    PackedMatrix() = default;
    explicit PackedMatrix(TensorInput matrix);
    PackedWeightView view() const;
    bool project(const float* x, const float* bias, float* y, std::size_t rows) const;
private:
    struct Storage;
    std::shared_ptr<const Storage> storage_;
};

namespace tensor_ops {
void project_experts(const ExpertTile* jobs, const int* count, int capacity,
                     const PackedExperts* weights, const float* input, float* slots);
void project_device(const float* input, TensorInput weight, const float* bias, float* output, std::size_t rows);
void norm_device(const float* input, TensorInput weight, TensorInput bias, float* output, std::size_t rows);
void add_device(float* residual, const float* update, std::size_t count);
void gather_device(const float* source, std::size_t source_rows, std::size_t width,
                   const std::vector<std::size_t>& ids, float* output);
Tensor gather_rows(TensorInput table, const std::vector<std::size_t>& ids);
int argmax(const Tensor& logits);
void argmax_device(const float* logits, int width, int* output, std::size_t rows);
void matmul_transposed(const Tensor& a, TensorInput b, Tensor& c);
Tensor expert_mlp_cuda(const Tensor& x, TensorInput gate, TensorInput up, TensorInput down);
void add_inplace(Tensor& a, const Tensor& b);
void add_bias_inplace(Tensor& a, TensorInput bias);
void mul(const Tensor& a, const Tensor& b, Tensor& c);
void silu(const Tensor& x, Tensor& y);
void layer_norm(const Tensor& x, TensorInput weight, TensorInput bias,
                float eps, Tensor& y);
void apply_rope(Tensor& q, Tensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim,
                float theta, std::size_t position_offset = 0);
}
