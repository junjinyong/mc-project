#include <mma.h>
#include <cuda_fp16.h>
#include "tensor.h"
#include "config.h"
#include <algorithm>
#include <math_constants.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

thread_local cuda_ops::ScratchFrame* cuda_ops::ScratchFrame::current = nullptr;

cuda_ops::ScratchFrame::ScratchFrame(unsigned char* base, std::size_t bytes, cudaStream_t stream)
    : stream(stream), previous_(current), base_(base), capacity_(bytes) { current = this; }
cuda_ops::ScratchFrame::~ScratchFrame() { current = previous_; }

void* cuda_ops::ScratchFrame::acquire(std::size_t bytes) {
    const auto aligned = (bytes + 255) & ~std::size_t(255);
    if (!base_ || aligned > capacity_ - top_) return nullptr;
    auto* next = base_ + top_;
    top_ += aligned;
    return next;
}

void cuda_ops::ScratchFrame::release(void* ptr, std::size_t bytes) {
    const auto aligned = (bytes + 255) & ~std::size_t(255);
    if (static_cast<unsigned char*>(ptr) + aligned == base_ + top_) top_ -= aligned;
}

bool cuda_ops::available() {
    static const bool present = [] {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
            cudaGetLastError();
            return false;
        }
        check(status, "cudaGetDeviceCount");
        return count > 0;
    }();
    return present;
}

bool cuda_ops::reuse_device_allocations() {
    // Buffers and kernels use the default stream. Retain freed blocks across the
    // synchronous host reads between layers so the next layer can reuse them.
    static thread_local int last_device = -1;
    static thread_local bool supported = false;
    int device;
    check(cudaGetDevice(&device), "get allocation device");
    if (device != last_device) {
        int pools;
        check(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device), "memory pool support");
        if (pools) {
            cudaMemPool_t pool;
            check(cudaDeviceGetDefaultMemPool(&pool, device), "get default pool");
            auto threshold = std::numeric_limits<unsigned long long>::max();
            check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold), "retain freed blocks");
        }
        supported = pools != 0;
        last_device = device;
    }
    return supported;
}

struct ModelWeight::Storage {
    explicit Storage(const Tensor& values) : buffer(values.size()) {
        cuda_ops::check(cudaGetDevice(&device), "cudaGetDevice for weight");
        buffer.upload(values.data());
    }
    cuda_ops::DeviceBuffer<float> buffer;
    int device = 0;
};

ModelWeight::ModelWeight(Tensor values) : host_(std::move(values)) {
    if (host_.size() && cuda_ops::available()) storage_ = std::make_shared<Storage>(host_);
}

ModelWeight::operator TensorInput() const {
    if (storage_) {
        int current_device;
        cuda_ops::check(cudaGetDevice(&current_device), "cudaGetDevice for weight");
        if (storage_->device == current_device) return {host_, storage_->buffer.get()};
    }
    return host_;
}

Tensor::Tensor(std::vector<std::size_t> shape) : shape_(std::move(shape)) {
    std::size_t n = 1;
    for (std::size_t d : shape_) n *= d;
    data_.assign(n, 0.0f);
}

std::size_t Tensor::size(std::size_t dim) const {
    if (dim >= shape_.size()) throw std::out_of_range("Tensor dimension");
    return shape_[dim];
}

std::size_t Tensor::offset(std::initializer_list<std::size_t> indices) const {
    if (indices.size() != shape_.size()) throw std::invalid_argument("Tensor rank mismatch");
    std::size_t out = 0, stride = 1;
    auto it = indices.end();
    for (std::size_t d = shape_.size(); d-- > 0;) {
        --it;
        if (*it >= shape_[d]) throw std::out_of_range("Tensor index");
        out += *it * stride;
        stride *= shape_[d];
    }
    return out;
}

float& Tensor::at(std::size_t i) { return data_[offset({i})]; }
float& Tensor::at(std::size_t i, std::size_t j) { return data_[offset({i, j})]; }
float& Tensor::at(std::size_t i, std::size_t j, std::size_t k) { return data_[offset({i, j, k})]; }
float& Tensor::at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) { return data_[offset({i, j, k, l})]; }
const float& Tensor::at(std::size_t i) const { return data_[offset({i})]; }
const float& Tensor::at(std::size_t i, std::size_t j) const { return data_[offset({i, j})]; }
const float& Tensor::at(std::size_t i, std::size_t j, std::size_t k) const { return data_[offset({i, j, k})]; }
const float& Tensor::at(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const { return data_[offset({i, j, k, l})]; }

void Tensor::reshape(std::vector<std::size_t> shape) {
    std::size_t n = 1;
    for (std::size_t d : shape) n *= d;
    if (n != data_.size()) throw std::invalid_argument("reshape changes tensor size");
    shape_ = std::move(shape);
}

void Tensor::fill(float value) { std::fill(data_.begin(), data_.end(), value); }

namespace tensor_ops {

namespace {
// Ordinary inputs are staged for this call. Parameters on this device are borrowed.
class DeviceInput {
public:
    explicit DeviceInput(TensorInput input)
        : staging_(input.device_data ? 0 : input.host.size()),
          data_(input.device_data ? input.device_data : staging_.get()) {
        if (!input.device_data) staging_.upload(input.host.data());
    }
    const float* get() const { return data_; }
private:
    cuda_ops::DeviceBuffer<float> staging_;
    const float* data_;
};

constexpr unsigned tile = 16;

constexpr unsigned threads = 256;
enum class Pointwise { add, bias, mul, silu };

template<Pointwise op>
__global__ void pointwise_kernel(const float* a, const float* b, float* out,
                                 std::size_t count, std::size_t width) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if constexpr (op == Pointwise::add) out[i] = a[i] + b[i];
    if constexpr (op == Pointwise::bias) out[i] = a[i] + b[i % width];
    if constexpr (op == Pointwise::mul) out[i] = a[i] * b[i];
    if constexpr (op == Pointwise::silu)
        out[i] = a[i] / (1.0f + static_cast<float>(exp(-static_cast<double>(a[i]))));
}

template<Pointwise op>
void pointwise(const Tensor& a, TensorInput b, Tensor& out) {
    if (!a.size()) return;
    cuda_ops::DeviceBuffer<float> da(a.size()), dc(out.size());
    DeviceInput db(b);
    da.upload(a.data());
    pointwise_kernel<op><<<(a.size() + threads - 1) / threads, threads>>>(
        da.get(), db.get(), dc.get(), a.size(), b.host.size());
    cuda_ops::check(cudaGetLastError(), "pointwise_kernel");
    dc.download(out.data());
}

__device__ float block_sum(float value, float* partial) {
    const unsigned lane = threadIdx.x % warpSize;
    const unsigned warp = threadIdx.x / warpSize;
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    if (!lane) partial[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < blockDim.x / warpSize ? partial[lane] : 0.0f;
        for (int offset = 16; offset; offset /= 2)
            value += __shfl_down_sync(0xffffffffu, value, offset);
        if (!lane) partial[0] = value;
    }
    __syncthreads();
    return partial[0];
}

__global__ void layer_norm_kernel(const float* x, const float* weight, const float* bias,
                                  std::size_t h, float eps, float* y) {
    __shared__ float sums[32], squares[32];
    const float* row = x + blockIdx.x * h;
    float sum = 0.0f;
    for (std::size_t j = threadIdx.x; j < h; j += blockDim.x) sum += row[j];
    const float mean = block_sum(sum, sums) / static_cast<float>(h);
    float variance = 0.0f;
    for (std::size_t j = threadIdx.x; j < h; j += blockDim.x) {
        const float delta = row[j] - mean;
        variance += delta * delta;
    }
    const float inv = 1.0f / sqrtf(block_sum(variance, squares) / static_cast<float>(h) + eps);
    for (std::size_t j = threadIdx.x; j < h; j += blockDim.x)
        y[blockIdx.x*h + j] = (row[j] - mean) * inv * weight[j] + bias[j];
}

// One lane loads four adjacent channels; the block reduces the complete row.
template<bool add_residual>
__global__ void hidden_norm(const float* input, const float* update, float* residual,
                            const float* weight, const float* bias, float* output) {
    constexpr int width = mc26::HIDDEN_SIZE;
    const int col = threadIdx.x;
    const int pos = blockIdx.x*(width/4) + col;
    __shared__ float sums[32], squares[32];
    float4 v = reinterpret_cast<const float4*>(input)[pos];
    if constexpr (add_residual) {
        const float4 u = reinterpret_cast<const float4*>(update)[pos];
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
        reinterpret_cast<float4*>(residual)[pos] = v;
    }
    const float mean = block_sum((v.x+v.y)+(v.z+v.w),sums)/float(width);
    v.x -= mean; v.y -= mean; v.z -= mean; v.w -= mean;
    const float variance = block_sum((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w),squares)/float(width);
    const float inv = 1.0f/sqrtf(variance + mc26::NORM_EPS);
    const float4 scale = reinterpret_cast<const float4*>(weight)[col];
    const float4 shift = reinterpret_cast<const float4*>(bias)[col];
    reinterpret_cast<float4*>(output)[pos] = make_float4(v.x*inv*scale.x+shift.x, v.y*inv*scale.y+shift.y,
                                                         v.z*inv*scale.z+shift.z, v.w*inv*scale.w+shift.w);
}

__global__ void rope_kernel(float* q, float* k, std::size_t pairs, std::size_t q_heads,
                            std::size_t kv_heads, std::size_t head_dim, float theta,
                            std::size_t q_stride, std::size_t k_stride, std::size_t position_offset) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const std::size_t half = head_dim / 2, j = i % half, heads = q_heads + kv_heads;
    const std::size_t head = (i / half) % heads, pos = (i / half) / heads;
    float* pair = head < q_heads ? q + pos * q_stride + head * head_dim + j
                                 : k + pos * k_stride + (head - q_heads) * head_dim + j;
    const float angle = static_cast<float>(position_offset + pos) * powf(theta, -2.0f * float(j) / float(head_dim));
    const float c = cosf(angle), s = sinf(angle), x0 = pair[0], x1 = pair[half];
    pair[0] = x0 * c - x1 * s;
    pair[half] = x1 * c + x0 * s;
}


__global__ void matmul_transposed_kernel(const float* a, const float* b, float* c,
                                         std::size_t m, std::size_t n, std::size_t k) {
    __shared__ float left[tile][tile];
    __shared__ float right[tile][tile + 1];
    const unsigned x = threadIdx.x, y = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * tile + y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * tile + x;
    const std::size_t weight_row = static_cast<std::size_t>(blockIdx.x) * tile + y;
    float sum = 0.0f;
    for (std::size_t base = 0; base < k; base += tile) {
        const std::size_t p = base + x;
        left[y][x] = row < m && p < k ? a[row * k + p] : 0.0f;
        right[y][x] = weight_row < n && p < k ? b[weight_row * k + p] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < tile; ++j) sum += left[y][j] * right[x][j];
        __syncthreads();
    }
    if (row < m && col < n) c[row * n + col] = sum;
}

__global__ void matvec_kernel(const float* x, const float* weights, float* out,
                              std::size_t n, std::size_t k) {
    const std::size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const float* w = weights + row * k;
    float sum = 0.0f;
    if (k % 4 == 0) {
        const auto* xv = reinterpret_cast<const float4*>(x);
        const auto* wv = reinterpret_cast<const float4*>(w);
        #pragma unroll 8
        for (std::size_t i = 0; i < k / 4; ++i) {
            const float4 v = xv[i], a = wv[i];
            sum += v.x * a.x;
            sum += v.y * a.y;
            sum += v.z * a.z;
            sum += v.w * a.w;
        }
    } else {
        for (std::size_t i = 0; i < k; ++i) sum += x[i] * w[i];
    }
    out[row] = sum;
}

// For a single token the gate and up branches read the same input. Small blocks
// spread the narrow expert projection across SMs while keeping each dot in order.
__global__ void expert_gate_up_kernel(const float4* input, const float4* gate,
                                      const float4* up, float* out, int inner, int vectors) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= inner) return;
    gate += row * vectors;
    up += row * vectors;
    float g = 0, u = 0;
    #pragma unroll 4
    for (int i = 0; i < vectors; ++i) {
        const float4 x = input[i], a = gate[i], b = up[i];
        g += x.x * a.x; u += x.x * b.x;
        g += x.y * a.y; u += x.y * b.y;
        g += x.z * a.z; u += x.z * b.z;
        g += x.w * a.w; u += x.w * b.w;
    }
    out[row] = (g / (1.0f + static_cast<float>(exp(-static_cast<double>(g))))) * u;
}

// One warp consumes contiguous weights for one output, reusing them across routed rows.
template<int rows>
__global__ void small_expert_gate_up(const float4* input, const float4* gate,
                                     const float4* up, float* out, int inner, int vectors) {
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= inner) return;
    float g[rows]{}, u[rows]{};
    for (int i = threadIdx.x; i < vectors; i += warpSize) {
        const float4 a = gate[col * vectors + i], b = up[col * vectors + i];
        #pragma unroll
        for (int r = 0; r < rows; ++r) {
            const float4 x = input[r * vectors + i];
            g[r] += x.x * a.x; u[r] += x.x * b.x;
            g[r] += x.y * a.y; u[r] += x.y * b.y;
            g[r] += x.z * a.z; u[r] += x.z * b.z;
            g[r] += x.w * a.w; u[r] += x.w * b.w;
        }
    }
    #pragma unroll
    for (int r = 0; r < rows; ++r) {
        for (int d = 16; d; d /= 2) {
            g[r] += __shfl_down_sync(0xffffffffu, g[r], d);
            u[r] += __shfl_down_sync(0xffffffffu, u[r], d);
        }
        if (threadIdx.x == 0)
            out[r * inner + col] = (g[r] / (1.0f + static_cast<float>(exp(-double(g[r]))))) * u[r];
    }
}

void launch_matmul(const float* a, const float* b, float* c, std::size_t m,
                   std::size_t n, std::size_t k) {
    if (m == 1) {
        constexpr unsigned outputs = 32;
        matvec_kernel<<<(n + outputs - 1) / outputs, outputs,0,cuda_ops::forward_stream()>>>(a, b, c, n, k);
        cuda_ops::check(cudaGetLastError(), "matvec_kernel");
        return;
    }
    const dim3 grid((n + tile - 1) / tile, (m + tile - 1) / tile);
    matmul_transposed_kernel<<<grid, dim3(tile, tile),0,cuda_ops::forward_stream()>>>(a, b, c, m, n, k);
    cuda_ops::check(cudaGetLastError(), "matmul_transposed_kernel");
}
}

namespace {
__global__ void gather_kernel(const float* table, const std::size_t* ids, float* out,
                              std::size_t count, std::size_t width) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = table[ids[i / width] * width + i % width];
}

__global__ void argmax_kernel(const float* logits, int n, int* output) {
    logits += std::size_t(blockIdx.x) * n;
    output += blockIdx.x;
    __shared__ float best_values[threads];
    __shared__ int best_ids[threads];
    const unsigned lane = threadIdx.x;
    float best = -CUDART_INF_F;
    int id = n;
    for (unsigned i = lane; i < static_cast<unsigned>(n); i += blockDim.x) {
        if (logits[i] > best || (logits[i] == best && i < static_cast<unsigned>(id))) {
            best = logits[i];
            id = static_cast<int>(i);
        }
    }
    best_values[lane] = best;
    best_ids[lane] = id;
    __syncthreads();
    for (unsigned stride = blockDim.x/2; stride; stride /= 2) {
        if (lane < stride) {
            const auto peer = lane + stride;
            if (best_values[peer] > best_values[lane] ||
                (best_values[peer] == best_values[lane] && best_ids[peer] < best_ids[lane])) {
                best_ids[lane] = best_ids[peer];
                best_values[lane] = best_values[peer];
            }
        }
        __syncthreads();
    }
    if (!lane) *output = isnan(logits[0]) ? 0 : best_ids[0];
}
}

// Device-resident forward operations. All producers and consumers use the default stream.
void project_device(const float* input, TensorInput weight, const float* bias,
                    float* output, std::size_t rows) {
    const auto n = weight.host.size(0), k = weight.host.size(1);
    launch_matmul(input, weight.device_data, output, rows, n, k);
    if (bias) {
        const auto count = rows * n;
        pointwise_kernel<Pointwise::bias><<<(count + threads - 1)/threads,threads,0,cuda_ops::forward_stream()>>>(
            output, bias, output, count, n);
    }
}
void norm_device(const float* input, TensorInput weight, TensorInput bias,
                 float* output, std::size_t rows) {
    if (weight.host.size() == mc26::HIDDEN_SIZE)
        hidden_norm<false><<<rows,mc26::HIDDEN_SIZE/4,0,cuda_ops::forward_stream()>>>(input,nullptr,nullptr,weight.device_data,bias.device_data,output);
    else
        layer_norm_kernel<<<rows,threads,0,cuda_ops::forward_stream()>>>(input,weight.device_data,bias.device_data,
                                            weight.host.size(),mc26::NORM_EPS,output);
}
void residual_norm_device(float* hidden, const float* update, TensorInput weight, TensorInput bias,
                          float* normalized, std::size_t rows) {
    hidden_norm<true><<<rows,mc26::HIDDEN_SIZE/4,0,cuda_ops::forward_stream()>>>(hidden,update,hidden,weight.device_data,bias.device_data,normalized);
}
void add_device(float* residual, const float* update, std::size_t count) {
    pointwise_kernel<Pointwise::add><<<(count+threads-1)/threads,threads,0,cuda_ops::forward_stream()>>>(
        residual, update, residual, count, count);
}
void gather_device(const float* source, std::size_t source_rows, std::size_t width,
                   const std::vector<std::size_t>& ids, float* output) {
    if (std::any_of(ids.begin(), ids.end(), [&](auto i){return i >= source_rows;}))
        throw std::invalid_argument("device gather row index");
    cuda_ops::DeviceBuffer<std::size_t> indices(ids.size());
    indices.upload(ids.data());
    const auto count = ids.size() * width;
    gather_kernel<<<(count+threads-1)/threads,threads>>>(source, indices.get(), output, count, width);
}

Tensor gather_rows(TensorInput source, const std::vector<std::size_t>& ids) {
    const Tensor& table = source.host;
    if (table.ndim() != 2 || std::any_of(ids.begin(), ids.end(),
            [&](auto row) { return row >= table.size(0); }))
        throw std::invalid_argument("gather row index");
    const auto width = table.size(1);
    Tensor out({ids.size(), width});
    if (!out.size()) return out;
    if (cuda_ops::available()) {
        DeviceInput values(source);
        cuda_ops::DeviceBuffer<float> result(out.size());
        cuda_ops::DeviceBuffer<std::size_t> indices(ids.size());
        indices.upload(ids.data());
        gather_kernel<<<(out.size()+threads-1)/threads,threads>>>(values.get(), indices.get(),
            result.get(), out.size(), width);
        cuda_ops::check(cudaGetLastError(), "gather_kernel");
        result.download(out.data());
    } else {
        for (std::size_t i = 0; i < ids.size(); ++i)
            std::copy_n(table.data() + ids[i]*width, width, out.data() + i*width);
    }
    return out;
}

void argmax_device(const float* logits, int width, int* output, std::size_t rows) {
    argmax_kernel<<<rows,threads>>>(logits, width, output);
    cuda_ops::check(cudaGetLastError(), "batched argmax");
}

int argmax(const Tensor& logits) {
    if (!logits.size() || logits.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("argmax length");
    if (cuda_ops::available()) {
        cuda_ops::DeviceBuffer<float> input(logits.size());
        cuda_ops::DeviceBuffer<int> out(1);
        input.upload(logits.data());
        argmax_kernel<<<1,threads>>>(input.get(), static_cast<int>(logits.size()), out.get());
        cuda_ops::check(cudaGetLastError(), "argmax_kernel");
        int token;
        out.download(&token);
        return token;
    }
    return static_cast<int>(std::max_element(logits.data(), logits.data() + logits.size()) - logits.data());
}

static inline float accurate_exp(float x) {
    return static_cast<float>(std::exp(static_cast<double>(x)));
}

void matmul_transposed(const Tensor& a, TensorInput weights, Tensor& c) {
    const Tensor& b = weights.host;
    const std::size_t m = a.size(0), k = a.size(1), n = b.size(0);
    if (a.ndim() != 2 || b.ndim() != 2 || c.ndim() != 2 ||
        b.size(1) != k || c.size(0) != m || c.size(1) != n)
        throw std::invalid_argument("matmul_transposed shape");
    if (!m || !n) return;
    if (cuda_ops::available() && m <= 65535UL * tile) {
        if (&c == &a || &c == &b) c.zero();  // Match the starter's in-place behavior.
        DeviceInput db(weights);
        cuda_ops::DeviceBuffer<float> da(a.size()), dc(c.size());
        da.upload(a.data());
        launch_matmul(da.get(), db.get(), dc.get(), m, n, k);
        dc.download(c.data());
        return;
    }
    c.zero();
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(m); ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (std::size_t p = 0; p < k; ++p) sum += a.at(i, p) * b.at(j, p);
            c.at(i, j) = sum;
        }
    }
}

Tensor expert_mlp_cuda(const Tensor& x, TensorInput gate, TensorInput up, TensorInput down) {
    const std::size_t hidden = x.size(x.ndim() - 1), inner = gate.host.size(0);
    if (gate.host.ndim() != 2 || gate.host.size(1) != hidden ||
        up.host.shape() != gate.host.shape() || down.host.ndim() != 2 ||
        down.host.size(0) != hidden || down.host.size(1) != inner)
        throw std::invalid_argument("expert MLP shape");
    Tensor result(x.shape());
    if (!x.size()) return result;
    const std::size_t rows = x.size() / hidden, count = rows * inner;
    DeviceInput wg(gate), wu(up), wd(down);
    const bool single_token = rows == 1 && hidden == mc26::HIDDEN_SIZE &&
                              inner == mc26::EXPERT_INTERMEDIATE_SIZE;
    const bool small = rows >= 2 && rows <= 4 && hidden % 4 == 0;
    cuda_ops::DeviceBuffer<float> input(x.size()), gated(count), expanded(single_token || small ? 0 : count);
    input.upload(x.data());
    if (single_token) {
        constexpr int outputs = 4;
        expert_gate_up_kernel<<<(inner + outputs - 1) / outputs, outputs>>>(
            reinterpret_cast<const float4*>(input.get()), reinterpret_cast<const float4*>(wg.get()),
            reinterpret_cast<const float4*>(wu.get()), gated.get(), inner, hidden / 4);
        cuda_ops::check(cudaGetLastError(), "expert gate and up projections");
    } else if (small) {
        const auto* x4 = reinterpret_cast<const float4*>(input.get());
        const auto* g4 = reinterpret_cast<const float4*>(wg.get());
        const auto* u4 = reinterpret_cast<const float4*>(wu.get());
        const dim3 block(32, 4);
        const int grid = (inner + block.y - 1) / block.y;
        if (rows == 2) small_expert_gate_up<2><<<grid, block>>>(x4, g4, u4, gated.get(), inner, hidden/4);
        if (rows == 3) small_expert_gate_up<3><<<grid, block>>>(x4, g4, u4, gated.get(), inner, hidden/4);
        if (rows == 4) small_expert_gate_up<4><<<grid, block>>>(x4, g4, u4, gated.get(), inner, hidden/4);
        cuda_ops::check(cudaGetLastError(), "small expert gate and up projections");
    } else {
        launch_matmul(input.get(), wg.get(), gated.get(), rows, inner, hidden);
        pointwise_kernel<Pointwise::silu><<<(count + threads - 1) / threads, threads>>>(
            gated.get(), nullptr, gated.get(), count, 0);
        cuda_ops::check(cudaGetLastError(), "expert SiLU");
        launch_matmul(input.get(), wu.get(), expanded.get(), rows, inner, hidden);
        pointwise_kernel<Pointwise::mul><<<(count + threads - 1) / threads, threads>>>(
            gated.get(), expanded.get(), gated.get(), count, count);
        cuda_ops::check(cudaGetLastError(), "expert gate multiplication");
    }
    launch_matmul(gated.get(), wd.get(), input.get(), rows, hidden, inner);
    input.download(result.data());
    return result;
}

void add_inplace(Tensor& a, const Tensor& b) {
    if (a.size() != b.size()) throw std::invalid_argument("add shape");
    if (cuda_ops::available()) return pointwise<Pointwise::add>(a, b, a);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(a.size()); ++i) a[i] += b[i];
}

void add_bias_inplace(Tensor& a, TensorInput parameter) {
    const Tensor& bias = parameter.host;
    if (bias.ndim() != 1 || a.size(a.ndim() - 1) != bias.size(0)) throw std::invalid_argument("bias shape");
    const std::size_t h = bias.size(0);
    if (cuda_ops::available()) return pointwise<Pointwise::bias>(a, parameter, a);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(a.size()); ++i) a[i] += bias[i % h];
}

void mul(const Tensor& a, const Tensor& b, Tensor& c) {
    if (a.size() != b.size() || c.size() != a.size()) throw std::invalid_argument("mul shape");
    if (cuda_ops::available()) return pointwise<Pointwise::mul>(a, b, c);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(a.size()); ++i) c[i] = a[i] * b[i];
}

void silu(const Tensor& x, Tensor& y) {
    if (x.size() != y.size()) throw std::invalid_argument("silu shape");
    if (cuda_ops::available()) return pointwise<Pointwise::silu>(x, Tensor{}, y);
#pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(x.size()); ++i) y[i] = x[i] / (1.0f + accurate_exp(-x[i]));
}

void layer_norm(const Tensor& x, TensorInput scale, TensorInput shift, float eps, Tensor& y) {
    const Tensor& weight = scale.host;
    const Tensor& bias = shift.host;
    const std::size_t h = x.size(x.ndim() - 1);
    if (weight.size() != h || bias.size() != h || y.size() != x.size()) throw std::invalid_argument("layer norm shape");
    if (!x.size()) return;
    const std::size_t rows = x.size() / h;
    if (cuda_ops::available()) {
        DeviceInput dw(scale), db(shift);
        cuda_ops::DeviceBuffer<float> dx(x.size()), dy(y.size());
        dx.upload(x.data());
        layer_norm_kernel<<<rows, threads,0,cuda_ops::forward_stream()>>>(dx.get(), dw.get(), db.get(), h, eps, dy.get());
        cuda_ops::check(cudaGetLastError(), "layer_norm_kernel");
        dy.download(y.data());
        return;
    }
#pragma omp parallel for
    for (long long r = 0; r < static_cast<long long>(rows); ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * h;
        float mean = 0.0f;
        for (std::size_t j = 0; j < h; ++j) mean += x[base + j];
        mean /= static_cast<float>(h);
        float var = 0.0f;
        for (std::size_t j = 0; j < h; ++j) { const float d = x[base + j] - mean; var += d * d; }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(h) + eps);
        for (std::size_t j = 0; j < h; ++j) y[base + j] = (x[base + j] - mean) * inv * weight[j] + bias[j];
    }
}

void apply_rope(Tensor& q, Tensor& k, std::size_t seq_len,
                std::size_t q_heads, std::size_t kv_heads, std::size_t head_dim, float theta,
                std::size_t position_offset) {
    const std::size_t half = head_dim / 2;
    if (!seq_len || !half) return;
    if (cuda_ops::available() && &q != &k) {
        if (q.ndim() != 2 || k.ndim() != 2 || q.size(0) < seq_len || k.size(0) < seq_len ||
            q.size(1) < q_heads * head_dim || k.size(1) < kv_heads * head_dim)
            throw std::invalid_argument("rope shape");
        const std::size_t pairs = seq_len * (q_heads + kv_heads) * half;
        if (!pairs) return;
        cuda_ops::DeviceBuffer<float> dq(q.size()), dk(k.size());
        dq.upload(q.data());
        dk.upload(k.data());
        rope_kernel<<<(pairs + threads - 1) / threads, threads>>>(dq.get(), dk.get(), pairs,
            q_heads, kv_heads, head_dim, theta, q.size(1), k.size(1), position_offset);
        cuda_ops::check(cudaGetLastError(), "rope_kernel");
        dq.download(q.data());
        dk.download(k.data());
        return;
    }
    const auto rotate_heads = [&](Tensor& states, std::size_t row, std::size_t heads) {
        for (std::size_t head = 0; head < heads; ++head) {
            for (std::size_t j = 0; j < half; ++j) {
                const float frequency = std::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(head_dim));
                const float angle = static_cast<float>(position_offset + row) * frequency;
                const float cosine = std::cos(angle), sine = std::sin(angle);
                const auto col = head * head_dim + j;
                const float first = states.at(row, col), second = states.at(row, col + half);
                states.at(row, col) = first * cosine - second * sine;
                states.at(row, col + half) = second * cosine + first * sine;
            }
        }
    };
    for (std::size_t row = 0; row < seq_len; ++row) {
        rotate_heads(q, row, q_heads);
        rotate_heads(k, row, kv_heads);
    }
}
}


namespace {
namespace wmma = nvcuda::wmma;

// Pack the eight FP16 elements consumed by one mma.sync lane into a uint4.
// A and B use different orders for the four pairs in a 16-by-16 tile.
template<bool activation>
__device__ int mma_lane_offset(int row, int col) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    const int row_half = (row % 16) / 8, col_half = (col % 16) / 8;
    const int pair = activation ? 2*col_half + row_half : 2*row_half + col_half;
    return lane*8 + pair*2 + col%2;
}

template<bool lane_packed>
__global__ void pack_matrix_tiles(const float* weight, __half* packed, int n, int k, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n*k) return;
    const int row = i / k, col = i % k;
    const int tile = (row/16) * (k/16) + col/16;
    const int offset = lane_packed ? mma_lane_offset<false>(row,col) : (row%16)*16 + col%16;
    packed[tile*256 + offset] = __float2half_rn(weight[i] * scale);
}

template<bool lane_packed>
__global__ void pack_activation_tiles(const float* input, __half* packed, int m, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / k, col = i % k;
    if (row >= ((m+15)/16)*16) return;
    const float x = row < m ? input[i] : 0.0f;
    const __half hi = __float2half_rn(x);
    const int tile = (row/16) * (k/16) + col/16;
    const int in_tile = lane_packed ? mma_lane_offset<true>(row,col) : (row%16)*16 + col%16;
    const int offset = tile*512 + in_tile;
    packed[offset] = hi;
    packed[offset+256] = __float2half_rn(x - __half2float(hi));
}

// One warp materializes one 16x16 activation tile in native MMA lane order.
// Adjacent four-lane groups read eight contiguous floats; all lanes store uint4.
__global__ void pack_prefill_lanes(const float* input, uint4* packed, int rows, int width) {
    const int lane = threadIdx.x % 32;
    const int tile_col = blockIdx.x*4 + threadIdx.x/32;
    const int tile_row = blockIdx.y;
    const int row_start = tile_row*16 + lane/4;
    const int col_start = tile_col*16 + (lane%4)*2;
    unsigned hi_words[4], lo_words[4];
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int row = row_start + (pair%2)*8;
        const int col = col_start + (pair/2)*8;
        const float2 x = row < rows ? *reinterpret_cast<const float2*>(input + row*width + col) : make_float2(0,0);
        const __half2 hi = __float22half2_rn(x);
        const float2 rounded = __half22float2(hi);
        const __half2_raw high = hi;
        const __half2_raw low = __floats2half2_rn(x.x-rounded.x, x.y-rounded.y);
        hi_words[pair] = unsigned(high.x) | (unsigned(high.y) << 16);
        lo_words[pair] = unsigned(low.x) | (unsigned(low.y) << 16);
    }
    const int offset = (tile_row*(width/16) + tile_col)*64 + lane;
    packed[offset]    = make_uint4(hi_words[0],hi_words[1],hi_words[2],hi_words[3]);
    packed[offset+32] = make_uint4(lo_words[0],lo_words[1],lo_words[2],lo_words[3]);
}

void pack_prefill(const float* input, __half* packed, int rows, int width, cudaStream_t stream) {
    pack_prefill_lanes<<<dim3(width/64,(rows+15)/16),128,0,stream>>>(
        input,reinterpret_cast<uint4*>(packed),rows,width);
}

__device__ void mma_16x8(float* accum, const uint4& a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Four warps fetch two row tiles and their high/residual halves once per CTA.
struct PrefillActivationStage {
    uint4 rows[2][4][64];
};

__device__ __forceinline__ void stage_prefill_activations(PrefillActivationStage& stage,
        const uint4* input, int first_m, int mt, int kt, int start, int end) {
    const int row = threadIdx.x / 64;
    const int fragment = threadIdx.x % 64;
    const int tile = min(first_m + row, mt - 1);
    const uint4* src = input + (tile * kt + start) * 64 + fragment;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (start + j < end) {
            const unsigned dst = __cvta_generic_to_shared(&stage.rows[row][j][fragment]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                         "r"(dst), "l"(src + j * 64) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Each warp reuses its activations across two adjacent output tiles. For large
// prefills, also reuse each weight fragment across two adjacent token tiles.
template<int row_tiles, bool pair_kv = false>
__global__ void prefill_qo_projection(const uint4* input, const uint4* weight, float* partial,
                                     int mt, int nt, int kt, const uint4* value_weight = nullptr) {
    const int first_m = blockIdx.y * row_tiles;
    int block_n = blockIdx.x;
    if (pair_kv && block_n >= nt/8) {
        block_n -= nt/8;
        weight = value_weight;
        partial += gridDim.z * mt * nt * 256;
    }
    const int tile_n = block_n*8 + (threadIdx.x/32)*2;
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.z * kt / gridDim.z, end = (blockIdx.z+1) * kt / gridDim.z;
    __shared__ PrefillActivationStage stages[2];
    if constexpr (row_tiles == 2)
        stage_prefill_activations(stages[0], input, first_m, mt, kt, first, end);
    float total[row_tiles][2][8]{};
    for (int chunk = first; chunk < end; chunk += 8) {
        float high[row_tiles][2][8]{}, low[row_tiles][2][8]{};
        for (int k = chunk; k < min(chunk+8,end); ++k) {
            const int stage = ((k-first)/4) % 2, slot = (k-first) % 4;
            if constexpr (row_tiles == 2) {
                if (slot == 0) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                    if (k + 4 < end)
                        stage_prefill_activations(stages[stage ^ 1], input, first_m, mt, kt, k+4, end);
                }
            }
            uint4 weights[2];
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                weights[n] = weight[((tile_n+n)*kt + k)*32 + lane];
            #pragma unroll
            for (int m = 0; m < row_tiles; ++m) {
                // Duplicate the last read for an unpaired tile. Only valid tiles are stored.
                const int tile_m = min(first_m+m, mt-1);
                const uint4* fragments = input + (tile_m*kt + k)*64 + lane;
                if constexpr (row_tiles == 2)
                    fragments = &stages[stage].rows[m][slot][lane];
                const uint4 a = fragments[0], residual = fragments[32];
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint4 b = weights[n];
                    mma_16x8(high[m][n], a, b.x, b.y);
                    mma_16x8(high[m][n]+4, a, b.z, b.w);
                    mma_16x8(low[m][n], residual, b.x, b.y);
                    mma_16x8(low[m][n]+4, residual, b.z, b.w);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < row_tiles; ++m) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) total[m][n][i] += high[m][n][i] + low[m][n][i];
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < row_tiles; ++m) {
        const int tile_m = first_m + m;
        if (tile_m >= mt) return;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            float* tile = partial + ((blockIdx.z*mt + tile_m)*nt + tile_n+n)*256;
            float* out = tile + (lane/4)*16 + (lane%4)*2;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float* values = total[m][n] + half*4;
                *reinterpret_cast<float2*>(out+half*8) = make_float2(values[0],values[1]);
                *reinterpret_cast<float2*>(out+half*8+128) = make_float2(values[2],values[3]);
            }
        }
    }
}

__device__ __forceinline__ void project_tile(const __half* input, const __half* weight,
                                             float* partial, int first, int end) {
    using Acc = wmma::fragment<wmma::accumulator,16,16,16,float>;
    Acc total;
    wmma::fill_fragment(total, 0.0f);
    for (int chunk = first; chunk < end; chunk += 8) {
        Acc high, low;
        wmma::fill_fragment(high,0.0f);
        wmma::fill_fragment(low,0.0f);
        for (int p = chunk; p < min(end,chunk+8); ++p) {
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a, residual;
            wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> b;
            const __half* x = input + p*512;
            wmma::load_matrix_sync(a, x, 16);
            wmma::load_matrix_sync(residual, x+256, 16);
            wmma::load_matrix_sync(b, weight + p*256, 16);
            wmma::mma_sync(high,a,b,high);
            wmma::mma_sync(low,residual,b,low);
        }
        #pragma unroll
        for (int i=0; i<total.num_elements; ++i) total.x[i] += high.x[i] + low.x[i];
    }
    wmma::store_matrix_sync(partial,
                            total,16,wmma::mem_row_major);
}

// Convert each native MMA tile in place. A warp owns all 256 weights.
__global__ void encode_expert_tiles(unsigned* words, unsigned short* bases) {
    const int tile = blockIdx.x*blockDim.x/32 + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    unsigned* data = words + tile*128;
    const uint4 raw = reinterpret_cast<uint4*>(data)[lane];
    unsigned part[4] = {raw.x, raw.y, raw.z, raw.w};
    unsigned smallest = 0x7fff, largest = 0, low = 0;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const unsigned a = part[i]&0x7fff, b = (part[i]>>16)&0x7fff;
        smallest = min(smallest, min(a,b));
        largest = max(largest, max(a,b));
        low |= a|b;
    }
    #pragma unroll
    for (int offset=16; offset; offset/=2) {
        smallest = min(smallest, __shfl_xor_sync(0xffffffff,smallest,offset));
        largest = max(largest, __shfl_xor_sync(0xffffffff,largest,offset));
    }
    const bool compact = __all_sync(0xffffffff,(low&7)==0) && largest-smallest<=0x3ff8;
    if (lane==0) bases[tile] = compact ? smallest : 0xffff;
    if (compact) {
        const unsigned base = smallest*0x10001u;
        #pragma unroll
        for (int i=0; i<4; ++i)
            part[i] = (part[i]&0x80008000u) | (((part[i]&0x7fff7fffu)-base)<<1);
        const unsigned mask = 0x000f000fu;
        part[0] |= (part[3]>>4)&mask;
        part[1] |= (part[3]>>8)&mask;
        part[2] |= (part[3]>>12)&mask;
    }
    __syncwarp();
    reinterpret_cast<uint2*>(data)[lane] = make_uint2(part[0],part[1]);
    data[64+lane] = part[2];
    if (!compact) data[96+lane] = part[3];
}

__device__ __forceinline__ unsigned expand_expert_pair(unsigned code, unsigned base) {
    return ((code&0x80008000u) | ((code>>1)&0x3ff83ff8u)) + base;
}

template<bool stream_weights = false>
__device__ __forceinline__ uint4 expert_fragment(const ExpertWeightView& view, int tile, int lane) {
    const unsigned* data = static_cast<const unsigned*>(view.data) + tile*128;
    const uint2* pair = reinterpret_cast<const uint2*>(data) + lane;
    const uint2 xy = stream_weights ? __ldcg(pair) : *pair;
    const unsigned z = stream_weights ? __ldcg(data + 64 + lane) : data[64 + lane];
    const unsigned base = view.base[tile];
    if (base==0xffff) {
        const unsigned w = stream_weights ? __ldcg(data + 96 + lane) : data[96 + lane];
        return make_uint4(xy.x,xy.y,z,w);
    }
    constexpr unsigned mask = 0x000f000fu;
    const unsigned w = ((xy.x&mask)<<4) | ((xy.y&mask)<<8) | ((z&mask)<<12);
    const unsigned pair_base = base*0x10001u;
    return make_uint4(expand_expert_pair(xy.x,pair_base),expand_expert_pair(xy.y,pair_base),
                      expand_expert_pair(z,pair_base),expand_expert_pair(w,pair_base));
}

// In the native A fragment, x/z belong to this lane's low row and y/w
// belong to the row eight places above it. All lanes still execute MMA.
__device__ __forceinline__ uint4 read_live_fragment(const uint4* x, int low_row, int live) {
    if (low_row+8 < live) return *x;
    if (low_row < live) return make_uint4(x->x,0,x->z,0);
    return make_uint4(0,0,0,0);
}

template<bool gate_up, bool masked>
__global__ void native_expert(const uint4* input, float* partial, int nt, int kt, int capacity,
                              const ExpertTile* jobs, const int* count, const PackedExperts* weights) {
    const int m = blockIdx.y;
    if (m >= *count) return;
    const int n = blockIdx.x*4 + threadIdx.x/32, lane=threadIdx.x%32;
    const int e = jobs[m].expert;
    const ExpertWeightView view = gate_up ? (n<nt/2 ? weights->gate[e] : weights->up[e]) : weights->down[e];
    const int live = masked ? jobs[m].count : 16;
    const int weight_offset = (gate_up ? n%(nt/2) : n)*kt;
    const int first = blockIdx.z*kt/gridDim.z, end = (blockIdx.z+1)*kt/gridDim.z;
    float total[8]{};
    for (int chunk=first; chunk<end; chunk+=8) {
        float high[8]{}, low[8]{};
        for (int k=chunk; k<min(chunk+8,end); ++k) {
            const uint4 b = expert_fragment<masked>(view,weight_offset+k,lane);
            const uint4* x = input+(m*kt+k)*64+lane;
            uint4 a, residual;
            if constexpr (gate_up && masked) {
                // Each live row supplies its high and residual pairs in one transaction.
                const uint4 zero{};
                const uint4 lower = lane/4 < live ? x[0] : zero;
                const uint4 upper = lane/4+8 < live ? x[32] : zero;
                a = make_uint4(lower.x, upper.x, lower.y, upper.y);
                residual = make_uint4(lower.z, upper.z, lower.w, upper.w);
            } else {
                a = masked ? read_live_fragment(x,lane/4,live) : x[0];
                residual = masked ? read_live_fragment(x+32,lane/4,live) : x[32];
            }
            mma_16x8(high,a,b.x,b.y);
            mma_16x8(high+4,a,b.z,b.w);
            mma_16x8(low,residual,b.x,b.y);
            mma_16x8(low+4,residual,b.z,b.w);
        }
        #pragma unroll
        for (int i=0; i<8; ++i) total[i] += high[i]+low[i];
    }
    float* out = partial+((blockIdx.z*capacity+m)*nt+n)*256+(lane/4)*16+(lane%4)*2;
    #pragma unroll
    for (int half=0; half<2; ++half) {
        const float* v=total+half*4;
        if (!masked || lane/4 < live)
            *reinterpret_cast<float2*>(out+half*8) = make_float2(v[0],v[1]);
        if (!masked || lane/4+8 < live)
            *reinterpret_cast<float2*>(out+half*8+128) = make_float2(v[2],v[3]);
    }
}

// One 16-row activation tile and one 16-column output tile per warp. Keep
// the 8-fragment accumulation groups used by the WMMA projection.
__device__ void packed_decode_tile(const uint4* input, PackedWeightView weight,
                                   int tile, int kt, int first, int end, float* partial) {
    const int lane = threadIdx.x % 32;
    float total[8]{};
    for (int chunk = first; chunk < end; chunk += 8) {
        float high[8]{}, low[8]{};
        for (int k = chunk; k < min(chunk+8,end); ++k) {
            const uint4 b = expert_fragment(weight,tile*kt+k,lane);
            const uint4 a = input[k*64+lane], residual = input[k*64+lane+32];
            mma_16x8(high,a,b.x,b.y);
            mma_16x8(high+4,a,b.z,b.w);
            mma_16x8(low,residual,b.x,b.y);
            mma_16x8(low+4,residual,b.z,b.w);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) total[i] += high[i]+low[i];
    }
    float* out = partial+(lane/4)*16+(lane%4)*2;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const float* v = total + half*4;
        *reinterpret_cast<float2*>(out+half*8) = make_float2(v[0],v[1]);
        *reinterpret_cast<float2*>(out+half*8+128) = make_float2(v[2],v[3]);
    }
}

__global__ void packed_decode_projection(const uint4* input, PackedWeightView weight, float* partial,
                                         int nt, int kt) {
    const int n = blockIdx.x*4 + threadIdx.x/32;
    if (n >= nt) return;
    packed_decode_tile(input,weight,n,kt,blockIdx.z*kt/gridDim.z,(blockIdx.z+1)*kt/gridDim.z,
                       partial + (blockIdx.z*nt+n)*256);
}

enum class Projection { dense, expert_gate_up, expert_down };

template<Projection mode>
__global__ void tensor_core_projection(const __half* input, const __half* weight, float* partial,
                                       int nt, int kt, int mt, const ExpertTile* jobs,
                                       const int* count, const PackedExperts* experts) {
    const int tile_n = blockIdx.x * 4 + threadIdx.x/32;
    if (tile_n >= nt) return;
    const int tile_m = blockIdx.y;
    int weight_tile = tile_n;
    if constexpr (mode != Projection::dense) {
        if (tile_m >= *count) return;
        const int e = jobs[tile_m].expert;
        if constexpr (mode == Projection::expert_gate_up) {
            weight = static_cast<const __half*>(tile_n < nt/2 ? experts->gate[e].data : experts->up[e].data);
            weight_tile = tile_n % (nt/2);
        } else {
            weight = static_cast<const __half*>(experts->down[e].data);
        }
    }
    const int first = blockIdx.z * kt / gridDim.z, end = (blockIdx.z + 1) * kt / gridDim.z;
    project_tile(input + tile_m*kt*512, weight + weight_tile*kt*256,
                 partial + ((blockIdx.z*mt+tile_m)*nt+tile_n)*256, first, end);
}

__device__ __forceinline__ void finish_element(const float* partial, const float* bias, float* output,
                                               int i, int n, int mt, int splits, float inverse_scale) {
    const int row = i/n, col = i%n;
    const int tile_offset = ((row/16)*(n/16)+col/16)*256+(row%16)*16+col%16;
    float sum = 0.0f;
    for (int s=0; s<splits; ++s) sum += partial[s*mt*16*n+tile_offset];
    output[i] = sum * inverse_scale + (bias ? bias[col] : 0.0f);
}

__global__ void finish_projection(const float* partial, const float* bias, float* output,
                                  int m, int n, int mt, int splits, float inverse_scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m*n) finish_element(partial, bias, output, i, n, mt, splits, inverse_scale);
}

struct LogitWinner { float score; int id; };

__device__ __forceinline__ LogitWinner better_logit(LogitWinner a, LogitWinner b) {
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}

__device__ __forceinline__ LogitWinner warp_max_logit(LogitWinner best) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) {
        LogitWinner peer{__shfl_down_sync(0xffffffff, best.score, delta),
                         __shfl_down_sync(0xffffffff, best.id, delta)};
        best = better_logit(best, peer);
    }
    return best;
}

constexpr int vocab = mc26::VOCAB_SIZE;
constexpr int vocab_group = 128;
constexpr int vocab_groups = (vocab + vocab_group - 1) / vocab_group;

// Each warp writes 128 logits and remembers their first maximal index.
__global__ void finish_head_groups(const float* partial, ProjectionOutput head, LogitWinner* winners) {
    const int group = blockIdx.x*8 + threadIdx.x/32, row = blockIdx.y, lane = threadIdx.x%32;
    if (group >= vocab_groups) return;
    LogitWinner best{-CUDART_INF_F, vocab};
    #pragma unroll
    for (int item=0; item<vocab_group/32; ++item) {
        const int col = group*vocab_group + item*32 + lane;
        if (col >= vocab) continue;
        const int offset = (col/16)*256 + row*16 + col%16;
        float sum = 0.0f;
        sum += partial[offset];
        sum += partial[16*vocab + offset];
        const float value = sum*head.weight.inverse_scale + (head.bias ? head.bias[col] : 0.0f);
        head.output[row*vocab + col] = value;
        best = better_logit(best, {value,col});
    }
    best = warp_max_logit(best);
    if (lane == 0) winners[row*vocab_groups + group] = best;
}

__global__ void finish_head_argmax(const LogitWinner* groups, const float* logits, int* tokens) {
    static_assert(vocab_groups <= 256);
    __shared__ LogitWinner warps[8];
    const int row = blockIdx.x, lane = threadIdx.x%32, warp = threadIdx.x/32;
    const LogitWinner empty{-CUDART_INF_F, vocab};
    LogitWinner best = threadIdx.x < vocab_groups ? groups[row*vocab_groups + threadIdx.x] : empty;
    best = warp_max_logit(best);
    if (lane == 0) warps[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = warp_max_logit(lane < 8 ? warps[lane] : empty);
        if (lane == 0) tokens[row] = isnan(logits[row*vocab]) ? 0 : best.id;
    }
}

constexpr int q_width = mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM;
constexpr int kv_width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
constexpr int qkv_kt = mc26::HIDDEN_SIZE / 16;
static_assert(q_width % 64 == 0 && kv_width % 64 == 0);

// Use the same K ranges as the three independent one-row-tile projections.
constexpr int decode_splits(int width) {
    const int blocks = width / 64;
    return std::min(qkv_kt / 8, (512 + blocks - 1) / blocks);
}
constexpr int q_splits = decode_splits(q_width), kv_splits = decode_splits(kv_width);
constexpr int q_blocks = q_width/64 * q_splits;
constexpr int kv_blocks = kv_width/64 * kv_splits;
constexpr int q_partials = 16*q_width*q_splits;
constexpr int kv_partials = 16*kv_width*kv_splits;

__global__ void decode_qkv_product(const __half* input, float* partial, ProjectionOutput q,
                                   ProjectionOutput k, ProjectionOutput v) {
    const int block = blockIdx.x;
    const bool query = block < q_blocks;
    const int width = query ? q_width : kv_width;
    const int splits = query ? q_splits : kv_splits;
    const bool value = block >= q_blocks + kv_blocks;
    const int local = query ? block : block - q_blocks - (value ? kv_blocks : 0);
    const int split = local / (width/64);
    const int tile = 4*(local % (width/64)) + threadIdx.x/32;
    const auto weight = query ? q.weight : value ? v.weight : k.weight;
    if (!query) partial += q_partials + (value ? kv_partials : 0);
    packed_decode_tile(reinterpret_cast<const uint4*>(input),weight,tile,qkv_kt,
                       split*qkv_kt/splits,(split+1)*qkv_kt/splits,partial+split*16*width+tile*256);
}

// Each warp computes one original K split. Reducing in the original order
// inside the CTA avoids one global partial tensor and its finish kernel.
__global__ void fused_decode_output(const uint4* input, int rows, ProjectionOutput target) {
    constexpr int width = mc26::HIDDEN_SIZE;
    constexpr int splits = (512 + width/64 - 1)/(width/64);
    constexpr int kt = q_width/16;
    static_assert(splits == 8 && kt%8 == 0);
    __shared__ float partial[splits][256];
    const int split = threadIdx.x/32, tile = blockIdx.x;
    packed_decode_tile(input,target.weight,tile,kt,split*kt/splits,(split+1)*kt/splits,partial[split]);
    __syncthreads();
    const int row = threadIdx.x/16, col = tile*16 + threadIdx.x%16;
    if (row >= rows) return;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < splits; ++s) sum += partial[s][threadIdx.x];
    target.output[row*width+col] = sum*target.weight.inverse_scale + (target.bias ? target.bias[col] : 0.0f);
}

// Pair columns from the two RoPE half-heads within each warp. Each lane
// reduces one output, then exchanges its partner before writing Q or cached K.
template<int width, int splits>
__device__ __forceinline__ float reduce_decode_column(const float* partial, ProjectionOutput target,
                                                       int row, int col) {
    const int offset = (col/16)*256 + row*16 + col%16;
    float sum = 0.0f;
    #pragma unroll
    for (int s=0; s<splits; ++s) sum += partial[s*16*width+offset];
    return sum*target.weight.inverse_scale + (target.bias ? target.bias[col] : 0.0f);
}

__global__ void finish_cached_qkv(const float* partial, int rows, ProjectionOutput q,
                                  ProjectionOutput k, ProjectionOutput v, const CacheRow* cache) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const int query_end = rows*q_width, key_end = query_end + rows*kv_width;
    if (i >= key_end + rows*kv_width) return;
    if (i >= key_end) {
        const int row = (i-key_end)/kv_width, col = (i-key_end)%kv_width;
        const CacheRow meta = cache[row];
        meta.values[meta.position*kv_width+col] = reduce_decode_column<kv_width,kv_splits>(
            partial+q_partials+kv_partials,v,row,col);
        return;
    }
    constexpr int dim=mc26::HEAD_DIM, half=dim/2;
    static_assert(half%16==0);
    const bool query = i < query_end;
    const int row = query ? i/q_width : (i-query_end)/kv_width;
    const int index = query ? i%q_width : (i-query_end)%kv_width;
    const int j = (index%dim)/32*16 + index%16;
    const bool upper = (index & 16) != 0;
    const int col = (index/dim)*dim+j+(upper ? half : 0);
    const float side = query ? reduce_decode_column<q_width,q_splits>(partial,q,row,col)
                             : reduce_decode_column<kv_width,kv_splits>(partial+q_partials,k,row,col);
    const float partner = __shfl_xor_sync(0xffffffffu,side,16);
    const CacheRow meta = cache[row];
    const float theta = float(meta.position)*powf(mc26::ROPE_THETA,-2.0f*float(j)/float(dim));
    const float c=cosf(theta), s=sinf(theta);
    // Match the store-rounded operands and the multiply-add contraction of rotate_and_append.
    const float value = upper ? __fmaf_rn(partner, s, __fmul_rn(side, c))
                              : __fmaf_rn(side, c, -__fmul_rn(partner, s));
    if (query) q.output[row*q_width+col]=value;
    else meta.keys[meta.position*kv_width+col]=value;
}

__global__ void finish_decode_qkv(const float* partial, int rows, ProjectionOutput q,
                                  ProjectionOutput k, ProjectionOutput v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int query_end = rows*q_width, key_end = query_end + rows*kv_width;
    if (i >= key_end + rows*kv_width) return;
    if (i < query_end) {
        finish_element(partial, q.bias, q.output, i, q_width, 1, q_splits, q.weight.inverse_scale);
    } else {
        const bool value = i >= key_end;
        const auto target = value ? v : k;
        finish_element(partial + q_partials + (value ? kv_partials : 0), target.bias, target.output,
                       i - (value ? key_end : query_end), kv_width, 1, kv_splits, target.weight.inverse_scale);
    }
}
}

struct PackedMatrix::Storage {
    Storage(std::size_t count, bool prefill_qo) : weight(count), lane_packed(prefill_qo ? count : 0), compact(count), base(count/256) {}
    cuda_ops::DeviceBuffer<__half> weight;
    cuda_ops::DeviceBuffer<__half> lane_packed, compact;
    cuda_ops::DeviceBuffer<unsigned short> base;
    int n = 0, k = 0;
    float inverse_scale = 1.0f;
};

namespace {
float weight_scale(TensorInput matrix) {
    float maximum = 0;
    for (std::size_t i=0; i<matrix.host.size(); ++i) maximum = std::max(maximum, std::abs(matrix.host[i]));
    int exponent = 0;
    std::frexp(maximum, &exponent);
    return std::ldexp(1.0f, std::clamp(14-exponent,-80,80));
}
}

struct PackedExpertMatrix::Storage {
    explicit Storage(size_t count) : weight(count), base(count/256) {}
    cuda_ops::DeviceBuffer<__half> weight;
    cuda_ops::DeviceBuffer<unsigned short> base;
    float inverse_scale;
};

PackedExpertMatrix::PackedExpertMatrix(TensorInput matrix) {
    const int n = matrix.host.size(0), k = matrix.host.size(1);
    const size_t count = matrix.host.size();
    if (!matrix.device_data || !count || n%16 || k%16)
        throw std::invalid_argument("unsupported expert shape");
    const float scale = weight_scale(matrix);
    auto storage = std::make_shared<Storage>(count);
    storage->inverse_scale = 1.f/scale;
    pack_matrix_tiles<true><<<count/256,256>>>(matrix.device_data,storage->weight.get(),n,k,scale);
    encode_expert_tiles<<<count/256,32>>>(reinterpret_cast<unsigned*>(storage->weight.get()),storage->base.get());
    cuda_ops::check(cudaGetLastError(),"pack exact expert weights");
    storage_=std::move(storage);
}

ExpertWeightView PackedExpertMatrix::view() const {
    return {storage_->weight.get(),storage_->base.get(),storage_->inverse_scale};
}

PackedMatrix::PackedMatrix(TensorInput matrix) {
    if (!matrix.device_data || matrix.host.ndim() != 2) return;
    const int n = matrix.host.size(0), k = matrix.host.size(1);
    if (n % 16 || k % 16 || !n || !k) return;
    const float scale = weight_scale(matrix);
    constexpr int hidden = mc26::HIDDEN_SIZE, query = mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM;
    const bool prefill_qo = ((n == query && k == hidden) || (n == hidden && k == query)) && n%128 == 0;
    const bool prefill_kv = n == kv_width && k == hidden;
    auto storage = std::make_shared<Storage>(matrix.host.size(), prefill_qo || prefill_kv);
    storage->n = n; storage->k = k; storage->inverse_scale = 1.0f / scale;
    const auto blocks = (matrix.host.size()+255)/256;
    pack_matrix_tiles<false><<<blocks,256>>>(matrix.device_data, storage->weight.get(), n, k, scale);
    pack_matrix_tiles<true><<<blocks,256>>>(matrix.device_data,storage->compact.get(),n,k,scale);
    encode_expert_tiles<<<blocks,32>>>(reinterpret_cast<unsigned*>(storage->compact.get()),storage->base.get());
    if (prefill_qo || prefill_kv)
        pack_matrix_tiles<true><<<blocks,256>>>(matrix.device_data, storage->lane_packed.get(), n, k, scale);
    cuda_ops::check(cudaGetLastError(), "pack tensor core weights");
    storage_ = std::move(storage);
}

bool PackedMatrix::project(const float* x, const float* bias, float* y, std::size_t rows) const {
    if (!storage_ || !rows) return false;
    const int n = storage_->n, k = storage_->k, mt = (rows+15)/16, nt = n/16, kt = k/16;
    const int blocks = mt*((nt+3)/4);
    const bool prefill_qo = storage_->lane_packed.get() && n != kv_width && rows > 16;
    int splits = std::min(std::max(1, kt/8), (512+blocks-1)/blocks);
    if (prefill_qo) {
        const int output_blocks = mt * (nt/8);
        // Keep independent K ranges aligned to eight-tile accumulation groups.
        splits = 1;
        while (output_blocks*splits < 1024 && splits < kt/8) splits *= 2;
    }
    cuda_ops::DeviceBuffer<__half> input(std::size_t(mt)*kt*512);
    const bool fused_output = rows <= 16 && n == mc26::HIDDEN_SIZE && k == q_width;
    cuda_ops::DeviceBuffer<float> partial(fused_output ? 0 : std::size_t(splits)*mt*nt*256);
    const auto stream = cuda_ops::forward_stream();
    const int input_blocks = (mt*16*k+255)/256;
    if (rows <= 16) {
        if (k%64 == 0) pack_prefill(x,input.get(),rows,k,stream);
        else pack_activation_tiles<true><<<input_blocks,256,0,stream>>>(x,input.get(),rows,k);
        if (fused_output) {
            fused_decode_output<<<nt,256,0,stream>>>(reinterpret_cast<const uint4*>(input.get()),rows,
                                                     ProjectionOutput{view(),bias,y});
            cuda_ops::check(cudaGetLastError(), "local output reduction");
            return true;
        }
        packed_decode_projection<<<dim3((nt+3)/4,1,splits),128,0,stream>>>(
            reinterpret_cast<const uint4*>(input.get()),view(),partial.get(),nt,kt);
    } else if (prefill_qo) {
        pack_prefill(x,input.get(),rows,k,stream);
        const auto* packed_input = reinterpret_cast<const uint4*>(input.get());
        const auto* packed_weight = reinterpret_cast<const uint4*>(storage_->lane_packed.get());
        if (rows >= 128) {
            prefill_qo_projection<2><<<dim3(nt/8,(mt+1)/2,splits),128,0,stream>>>(
                packed_input,packed_weight,partial.get(),mt,nt,kt);
        } else {
            prefill_qo_projection<1><<<dim3(nt/8,mt,splits),128,0,stream>>>(
                packed_input,packed_weight,partial.get(),mt,nt,kt);
        }
    } else {
        pack_activation_tiles<false><<<input_blocks,256,0,stream>>>(x,input.get(),rows,k);
        tensor_core_projection<Projection::dense><<<dim3((nt+3)/4,mt,splits),128,0,stream>>>(
            input.get(),storage_->weight.get(),partial.get(),nt,kt,mt,nullptr,nullptr,nullptr);
    }
    finish_projection<<<(rows*n+255)/256,256,0,cuda_ops::forward_stream()>>>(partial.get(),bias,y,rows,n,mt,splits,storage_->inverse_scale);
    cuda_ops::check(cudaGetLastError(), "tensor core projection");
    return true;
}

// Keep the native vocabulary product and its split-K accumulation order.
bool tensor_ops::project_greedy_head(const float* x, std::size_t rows, ProjectionOutput head, int* tokens) {
    if (rows == 0 || rows > 16 || !head.weight.data) return false;
    constexpr int nt = vocab/16, kt = mc26::HIDDEN_SIZE/16, splits = 2;
    constexpr int blocks = (nt+3)/4;
    static_assert(vocab%16 == 0 && (512+blocks-1)/blocks == splits);
    cuda_ops::DeviceBuffer<__half> input(kt*512);
    cuda_ops::DeviceBuffer<float> partial(splits*nt*256);
    cuda_ops::DeviceBuffer<LogitWinner> groups(rows*vocab_groups);
    const auto stream = cuda_ops::forward_stream();
    pack_prefill(x,input.get(),rows,mc26::HIDDEN_SIZE,stream);
    packed_decode_projection<<<dim3(blocks,1,splits),128,0,stream>>>(
        reinterpret_cast<const uint4*>(input.get()),head.weight,partial.get(),nt,kt);
    finish_head_groups<<<dim3((vocab_groups+7)/8,rows),256,0,stream>>>(partial.get(),head,groups.get());
    finish_head_argmax<<<rows,256,0,stream>>>(groups.get(),head.output,tokens);
    cuda_ops::check(cudaGetLastError(), "vocabulary projection and greedy IDs");
    return true;
}

// All three products consume the same padded 16-row activation tile.
void tensor_ops::project_decode_qkv(const float* x, int rows, ProjectionOutput q, ProjectionOutput k,
                                    ProjectionOutput v, const CacheRow* cache) {
    const auto stream = cuda_ops::forward_stream();
    cuda_ops::DeviceBuffer<__half> input(qkv_kt*512);
    cuda_ops::DeviceBuffer<float> partial(q_partials + 2*kv_partials);
    pack_prefill(x,input.get(),rows,mc26::HIDDEN_SIZE,stream);
    decode_qkv_product<<<q_blocks+2*kv_blocks,128,0,stream>>>(input.get(),partial.get(),q,k,v);
    const int elements = rows*(q_width + 2*kv_width);
    if (cache)
        finish_cached_qkv<<<(elements+127)/128,128,0,stream>>>(partial.get(),rows,q,k,v,cache);
    else
        finish_decode_qkv<<<(elements+255)/256,256,0,stream>>>(partial.get(),rows,q,k,v);
    cuda_ops::check(cudaGetLastError(), "grouped decode Q/K/V");
}

namespace {
template<int row_tiles>
void prefill_products(const uint4* input, float* partial, int mt, int qs, int ks,
                      ProjectionOutput q, ProjectionOutput k, ProjectionOutput v, cudaStream_t stream) {
    const int row_groups = (mt + row_tiles - 1) / row_tiles;
    prefill_qo_projection<row_tiles><<<dim3(q_width/128,row_groups,qs),128,0,stream>>>(
        input, static_cast<const uint4*>(q.weight.data), partial, mt, q_width/16, qkv_kt);
    prefill_qo_projection<row_tiles,true><<<dim3(2*kv_width/128,row_groups,ks),128,0,stream>>>(
        input, static_cast<const uint4*>(k.weight.data), partial + qs*mt*16*q_width, mt,
        kv_width/16, qkv_kt, static_cast<const uint4*>(v.weight.data));
}

__global__ void finish_prefill_qkv(const float* partial, int rows, int mt, int qs, int ks,
                                   ProjectionOutput q, ProjectionOutput k, ProjectionOutput v) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < rows*q_width) {
        finish_element(partial, q.bias, q.output, i, q_width, mt, qs, q.weight.inverse_scale);
        return;
    }
    i -= rows*q_width;
    if (i >= 2*rows*kv_width) return;
    partial += qs*mt*16*q_width;
    if (i >= rows*kv_width) {
        i -= rows*kv_width;
        partial += ks*mt*16*kv_width;
        k = v;
    }
    finish_element(partial, k.bias, k.output, i, kv_width, mt, ks, k.weight.inverse_scale);
}
}

void tensor_ops::project_prefill_qkv(const float* x, int rows, ProjectionOutput q, ProjectionOutput k,
                                     ProjectionOutput v) {
    const int mt = (rows+15)/16;
    const int kv_blocks_per_split = mt*(kv_width/64);
    const int ks = std::min(qkv_kt/8, (512+kv_blocks_per_split-1)/kv_blocks_per_split);
    int qs = 1;
    while (mt*(q_width/128)*qs < 1024 && qs < qkv_kt/8) qs *= 2;
    const auto stream = cuda_ops::forward_stream();
    cuda_ops::DeviceBuffer<__half> input(std::size_t(mt)*qkv_kt*512);
    cuda_ops::DeviceBuffer<float> partial(std::size_t(mt)*16*(qs*q_width+2*ks*kv_width));
    pack_prefill(x,input.get(),rows,mc26::HIDDEN_SIZE,stream);
    const auto* packed = reinterpret_cast<const uint4*>(input.get());
    if (rows >= 128) prefill_products<2>(packed, partial.get(), mt, qs, ks, q, k, v, stream);
    else prefill_products<1>(packed, partial.get(), mt, qs, ks, q, k, v, stream);
    const int count = rows*(q_width+2*kv_width);
    finish_prefill_qkv<<<(count+255)/256,256,0,stream>>>(partial.get(),rows,mt,qs,ks,q,k,v);
    cuda_ops::check(cudaGetLastError(), "grouped prefill Q/K/V");
}

PackedWeightView PackedMatrix::prefill_view() const {
    return {storage_->lane_packed.get(), nullptr, storage_->inverse_scale};
}

PackedWeightView PackedMatrix::view() const {
    return {storage_->compact.get(), storage_->base.get(), storage_->inverse_scale};
}

namespace {
// Reorder real token rows into expert tiles and preserve a second FP16
// component for the residual of each FP32 activation.
template<bool masked>
__global__ void pack_expert_inputs(const ExpertTile* tiles, const int* count,
                                   const float* x, __half* packed) {
    constexpr int k = mc26::HIDDEN_SIZE;
    const int tile = blockIdx.y, row = blockIdx.x / (k / 256);
    if (tile >= *count) return;
    const int col = blockIdx.x % (k / 256) * 256 + threadIdx.x;
    if (masked && row>=tiles[tile].count) return;
    const float value = row < tiles[tile].count ? x[(tiles[tile].slot[row] / 2) * k + col] : 0.0f;
    const int offset = (tile * (k/16) + col/16)*512 + mma_lane_offset<true>(row,col);
    const __half hi = __float2half_rn(value);
    packed[offset] = hi;
    packed[offset+256] = __float2half_rn(value - __half2float(hi));
}

// Convert one activation once, then scatter its two copies into the routed tiles.
__global__ void pack_routed_tokens(const float* input, const int* packed_rows, __half* packed) {
    constexpr int hidden = mc26::HIDDEN_SIZE;
    const int token = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    const float value = input[token * hidden + col];
    const __half hi = __float2half_rn(value);
    const __half lo = __float2half_rn(value - __half2float(hi));
    #pragma unroll
    for (int choice = 0; choice < 2; ++choice) {
        const int dst = packed_rows[2 * token + choice];
        const int lane = (dst % 8)*4 + (col % 8)/2;
        const int row_half = (dst % 16)/8, col_half = (col % 16)/8;
        const int fragment = (dst/16)*(hidden/16) + col/16;
        const int offset = fragment*512 + (row_half*32+lane)*8 + col_half*2 + col%2;
        packed[offset] = hi;
        packed[offset+4] = lo;
    }
}

template<bool masked>
__global__ void activate_experts(const ExpertTile* jobs, const int* count, const PackedExperts* weights,
                                 const float* partial, __half* middle, int capacity, int splits,
                                 const int* packed_rows) {
    constexpr int n = mc26::EXPERT_INTERMEDIATE_SIZE, stride = 2*n;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int tile, row, col;
    if constexpr (masked) {
        if (i >= n) return;
        const int slot = packed_rows[blockIdx.y];
        tile = slot/16;
        row = slot%16;
        col = i;
    } else {
        tile = blockIdx.y;
        if (tile >= *count) return;
        row = i/n;
        col = i%n;
    }
    const int expert = jobs[tile].expert;
    const int off = tile*16*stride + (col/16)*256 + row*16 + col%16;
    float sum = 0.0f, up = 0.0f;
    for (int s=0; s<splits; ++s) {
        const float* part = partial + s*capacity*16*stride + off;
        sum += part[0];
        up += part[16*n];
    }
    sum *= weights->gate[expert].inverse_scale;
    up *= weights->up[expert].inverse_scale;
    const float value = (sum / (1.0f + static_cast<float>(exp(-double(sum))))) * up;
    const int index = (tile*(n/16)+col/16)*512 + mma_lane_offset<true>(row,col);
    const __half hi = __float2half_rn(value);
    middle[index] = hi;
    middle[index+256] = __float2half_rn(value - __half2float(hi));
}

// Routing records where each choice landed. Finish both expert rows directly at the token.
__global__ void combine_down(const ExpertTile* jobs, const PackedExperts* weights, const int* packed_rows,
                             const float* partial, float* output, int elements, bool residual) {
    constexpr int width = mc26::HIDDEN_SIZE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const int token = i/width, col = i%width;
    float value[2];
    #pragma unroll
    for (int choice = 0; choice < 2; ++choice) {
        const int packed = packed_rows[2*token + choice];
        const int tile = packed/16, row = packed%16;
        const int offset = tile*16*width + (col/16)*256 + row*16 + col%16;
        value[choice] = partial[offset] * weights->down[jobs[tile].expert].inverse_scale;
    }
    const float sum = 0.5f*value[0] + 0.5f*value[1];
    output[i] = residual ? output[i] + sum : sum;
}
}

template<bool masked>
static void run_experts(const ExpertTile* jobs, const int* count, int capacity,
                                 const PackedExperts* weights, const float* input, float* output,
                                 const int* packed_rows, int rows, bool residual) {
    constexpr int hidden = mc26::HIDDEN_SIZE, inner = mc26::EXPERT_INTERMEDIATE_SIZE;
    constexpr int gate_tiles = 2*inner/16, down_tiles = hidden/16;
    const int splits = std::min(16, (512 + capacity*(gate_tiles/4)-1)/(capacity*(gate_tiles/4)));
    cuda_ops::DeviceBuffer<__half> packed(std::size_t(capacity)*16*hidden*2),
                                   middle(std::size_t(capacity)*16*inner*2);
    cuda_ops::DeviceBuffer<float> partial(std::size_t(capacity)*16*std::max(splits*2*inner,hidden));
    if constexpr (masked) {
        pack_routed_tokens<<<dim3(hidden/256,rows),256,0,cuda_ops::forward_stream()>>>(
            input,packed_rows,packed.get());
    } else {
        pack_expert_inputs<false><<<dim3(16*hidden/256,capacity),256,0,cuda_ops::forward_stream()>>>(
            jobs,count,input,packed.get());
    }
    native_expert<true,masked><<<dim3(gate_tiles/4,capacity,splits),128,0,cuda_ops::forward_stream()>>>(
        reinterpret_cast<const uint4*>(packed.get()),partial.get(),gate_tiles,hidden/16,capacity,jobs,count,weights);
    const dim3 activation_grid = masked ? dim3((inner+255)/256,2*rows) : dim3(16*inner/256,capacity);
    activate_experts<masked><<<activation_grid,256,0,cuda_ops::forward_stream()>>>(
        jobs,count,weights,partial.get(),middle.get(),capacity,splits,packed_rows);
    native_expert<false,masked><<<dim3(down_tiles/4,capacity),128,0,cuda_ops::forward_stream()>>>(
        reinterpret_cast<const uint4*>(middle.get()),partial.get(),down_tiles,inner/16,capacity,jobs,count,weights);
    combine_down<<<(rows*hidden+255)/256,256,0,cuda_ops::forward_stream()>>>(
        jobs,weights,packed_rows,partial.get(),output,rows*hidden,residual);
    cuda_ops::check(cudaGetLastError(), "tensor core expert projections");
}

void tensor_ops::project_experts(const ExpertTile* jobs, const int* count, int capacity,
                                 const PackedExperts* weights, const float* input, float* output,
                                 const int* packed_rows, int rows, bool residual) {
    if (rows<=16) run_experts<true>(jobs,count,capacity,weights,input,output,packed_rows,rows,residual);
    else run_experts<false>(jobs,count,capacity,weights,input,output,packed_rows,rows,residual);
}
