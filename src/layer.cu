#include <math_constants.h>
#include "layer.h"
#include <algorithm>
#include <array>
#include <numeric>
#include <cmath>
#include <stdexcept>

namespace {
constexpr std::size_t query_width = mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM;
constexpr std::size_t kv_width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;

void check_attention_shape(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out) {
    if (q.ndim() != 2 || q.size(1) != query_width ||
        k.ndim() != 2 || k.size(0) != q.size(0) || k.size(1) != kv_width ||
        v.shape() != k.shape() || out.shape() != q.shape())
        throw std::invalid_argument("attention shape");
}

void cpu_attention_head(const float* query, const float* keys, const float* values,
                        std::size_t count, float* scores, float* output) {
    constexpr auto dim = mc26::HEAD_DIM;
    const float scale = std::sqrt(static_cast<float>(dim));
    for (std::size_t i = 0; i < count; ++i) {
        const float* key = keys + i * kv_width;
        scores[i] = std::inner_product(query, query + dim, key, 0.0f) / scale;
    }

    const float maximum = *std::max_element(scores, scores + count);
    float denominator = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        scores[i] = static_cast<float>(std::exp(static_cast<double>(scores[i] - maximum)));
        denominator += scores[i];
    }

    std::fill_n(output, dim, 0.0f);
    for (std::size_t i = 0; i < count; ++i) {
        const float weight = scores[i] / denominator;
        const float* value = values + i * kv_width;
        for (std::size_t d = 0; d < dim; ++d) output[d] += weight * value[d];
    }
}

__global__ void init_rotary_table(float2* table) {
    constexpr int dim = mc26::HEAD_DIM;
    const int j = threadIdx.x;
    const float theta = float(blockIdx.x) * powf(mc26::ROPE_THETA, -2.0f * float(j) / float(dim));
    table[blockIdx.x * (dim/2) + j] = make_float2(cosf(theta), sinf(theta));
}

__global__ void rotate_and_append(float* q, const float* k, const float* v, const CacheRow* rows,
                                  const float2* table) {
    constexpr int dim = mc26::HEAD_DIM, half = dim/2;
    const int j = threadIdx.x, head = blockIdx.y;
    const CacheRow meta = rows[blockIdx.x];
    const float2 cs = table[meta.position * half + j];
    const float c = cs.x, s = cs.y;
    if (head < int(mc26::NUM_ATTENTION_HEADS)) {
        float* pair = q + blockIdx.x * query_width + head * dim + j;
        const float a = pair[0], b = pair[half];
        pair[0] = a*c-b*s; pair[half] = a*s+b*c;
    } else {
        const int col = (head - int(mc26::NUM_ATTENTION_HEADS)) * dim + j;
        const int from = blockIdx.x * kv_width + col, to = meta.position * kv_width + col;
        const float a = k[from], b = k[from+half];
        meta.keys[to] = a*c-b*s; meta.keys[to+half] = a*s+b*c;
        meta.values[to] = v[from]; meta.values[to+half] = v[from+half];
    }
}

__global__ void attention_kernel(const float* q, const float* k, const float* v,
                                 float* out, unsigned position_offset, const CacheRow* metadata = nullptr) {
    extern __shared__ float scores[];
    constexpr unsigned dim = mc26::HEAD_DIM, q_heads = mc26::NUM_ATTENTION_HEADS;
    constexpr unsigned kv_heads = mc26::NUM_KV_HEADS;
    const unsigned row = blockIdx.x;
    unsigned pos = position_offset + row;
    if (metadata) { pos = metadata[row].position; k = metadata[row].keys; v = metadata[row].values; }
    const unsigned qh = blockIdx.y, kh = qh / (q_heads / kv_heads);
    const unsigned count = min(pos + 1, static_cast<unsigned>(mc26::SLIDING_WINDOW));
    const unsigned first = pos + 1 - count;
    const float* query = q + (row * q_heads + qh) * dim;
    for (unsigned j = threadIdx.x; j < count; j += blockDim.x) {
        const float* key = k + ((first + j) * kv_heads + kh) * dim;
        float dot = 0.0f;
        for (unsigned d = 0; d < dim; ++d) dot += query[d] * key[d];
        scores[j] = dot / sqrtf(static_cast<float>(dim));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = scores[0];
        for (unsigned j = 1; j < count; ++j) maximum = fmaxf(maximum, scores[j]);
        float denom = 0.0f;
        for (unsigned j = 0; j < count; ++j) {
            scores[j] = static_cast<float>(exp(static_cast<double>(scores[j] - maximum)));
            denom += scores[j];
        }
        for (unsigned j = 0; j < count; ++j) scores[j] /= denom;
    }
    __syncthreads();
    for (unsigned d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned j = 0; j < count; ++j)
            sum += scores[j] * v[((first + j) * kv_heads + kh) * dim + d];
        out[(row * q_heads + qh) * dim + d] = sum;
    }
}

// One block serves the four query heads that share K/V. Transpose the keys
// through padded shared memory so each lane can accumulate a key in order.
template<int window>
__global__ void short_attention(const float* q, const float* k, const float* v, float* out,
                                unsigned offset, const CacheRow* metadata) {
    constexpr int dim = mc26::HEAD_DIM, group = mc26::NUM_ATTENTION_HEADS / mc26::NUM_KV_HEADS;
    static_assert(dim == 128 && group == 4, "four warps load 128 channels per head");
    const int row = blockIdx.x, kh = blockIdx.y, head = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int qh = group*kh + head;
    int count = offset + row + 1;
    if (metadata) {
        const auto cache = metadata[row];
        k = cache.keys;
        v = cache.values;
        count = cache.position + 1;
    }
    __shared__ float keys[window][dim+1], queries[group][dim], weights[group][window];
    const float* query = q + (row*mc26::NUM_ATTENTION_HEADS + qh)*dim;
    for (int d = lane; d < dim; d += 32) queries[head][d] = query[d];
    for (int pos = head; pos < count; pos += group) {
        const float4 key = reinterpret_cast<const float4*>(k + pos*kv_width + kh*dim)[lane];
        keys[pos][4*lane] = key.x;
        keys[pos][4*lane+1] = key.y;
        keys[pos][4*lane+2] = key.z;
        keys[pos][4*lane+3] = key.w;
    }
    __syncthreads();
    float score[window/32];
    float maximum = -CUDART_INF_F;
    #pragma unroll
    for (int chunk=0; chunk<window/32; ++chunk) {
        const int pos = chunk*32+lane;
        float dot = 0.0f;
        if (pos < count) {
            #pragma unroll 8
            for (int d = 0; d < dim; ++d) dot += queries[head][d]*keys[pos][d];
        }
        score[chunk] = dot/sqrtf(float(dim));
        if (pos < count) maximum = fmaxf(maximum,score[chunk]);
    }
    for (int shift=16;shift;shift/=2) maximum = fmaxf(maximum,__shfl_xor_sync(0xffffffffu,maximum,shift));
    #pragma unroll
    for (int chunk=0;chunk<window/32;++chunk) {
        const int pos = chunk*32+lane;
        if (pos < count) weights[head][pos] = static_cast<float>(exp(double(score[chunk]-maximum)));
    }
    __syncwarp();
    float sum = 0.0f;
    if (!lane) for (int pos=0;pos<count;++pos) sum += weights[head][pos];
    const float denominator = __shfl_sync(0xffffffffu,sum,0);
    for (int pos=lane;pos<count;pos+=32) weights[head][pos] /= denominator;
    __syncwarp();
    float4 context{};
    for (int pos=0;pos<count;++pos) {
        const float4 value = reinterpret_cast<const float4*>(v + pos*kv_width + kh*dim)[lane];
        const float w = weights[head][pos];
        context.x += w*value.x; context.y += w*value.y;
        context.z += w*value.z; context.w += w*value.w;
    }
    reinterpret_cast<float4*>(out + (row*mc26::NUM_ATTENTION_HEADS+qh)*dim)[lane] = context;
}

void attend_device(const float* q, const float* keys, const float* values, float* out,
                   unsigned offset, const CacheRow* metadata, std::size_t rows, std::size_t longest) {
    const dim3 grid(rows,mc26::NUM_KV_HEADS);
    if (longest <= 32)
        short_attention<32><<<grid,128,0,cuda_ops::forward_stream()>>>(q,keys,values,out,offset,metadata);
    else if (longest <= 64)
        short_attention<64><<<grid,128,0,cuda_ops::forward_stream()>>>(q,keys,values,out,offset,metadata);
    else
        attention_kernel<<<dim3(rows,mc26::NUM_ATTENTION_HEADS),128,
                           std::min(longest,mc26::SLIDING_WINDOW)*sizeof(float)>>>(q,keys,values,out,offset,metadata);
}

void gpu_attention(const Tensor& q, const float* keys, const float* values,
                   std::size_t position_offset, Tensor& out) {
    cuda_ops::DeviceBuffer<float> dq(q.size()), result(out.size());
    dq.upload(q.data());
    attend_device(dq.get(),keys,values,result.get(),position_offset,nullptr,q.size(0),position_offset+q.size(0));
    cuda_ops::check(cudaGetLastError(), "attention_kernel");
    result.download(out.data());
}
}

struct KVCache::Storage {
    explicit Storage(std::size_t capacity)
        : kv(2 * capacity * kv_width) {}
    cuda_ops::DeviceBuffer<float> kv;
};

KVCache::KVCache(std::size_t capacity) : capacity_(capacity) {
    if (!capacity || capacity > mc26::MAX_POSITION_EMBEDDINGS)
        throw std::invalid_argument("KV cache capacity");
    storage_ = std::make_unique<Storage>(capacity);
}
KVCache::~KVCache() = default;
KVCache::KVCache(KVCache&&) noexcept = default;

CacheRow KVCache::append_device(std::size_t rows) {
    if (rows > capacity_ - length_) throw std::invalid_argument("KV cache capacity exceeded");
    CacheRow first{storage_->kv.get(), storage_->kv.get() + capacity_ * kv_width, unsigned(length_)};
    length_ += rows;
    return first;
}

void KVCache::attend(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    check_attention_shape(q, k, v, out);
    const auto rows = q.size(0);
    if (rows > capacity_ - length_) throw std::invalid_argument("KV cache capacity exceeded");
    if (!rows) return;
    float* keys = storage_->kv.get();
    float* values = keys + capacity_ * kv_width;
    cuda_ops::check(cudaMemcpy(keys + length_ * kv_width, k.data(), k.size() * sizeof(float),
                               cudaMemcpyHostToDevice), "append cached keys");
    cuda_ops::check(cudaMemcpy(values + length_ * kv_width, v.data(), v.size() * sizeof(float),
                               cudaMemcpyHostToDevice), "append cached values");
    gpu_attention(q, keys, values, length_, out);
    length_ += rows;
}

Linear::Linear(const ModelLoader& loader, const std::string& weight, const std::string& bias)
    : weight_(loader.load_weight(weight)), packed_(TensorInput(weight_)) {
    if (!bias.empty() && loader.has(bias)) bias_ = loader.load_weight(bias);
}

void Linear::forward_device(const float* x, float* y, std::size_t rows) const {
    const float* bias = TensorInput(bias_).device_data;
    if (!packed_.project(x, bias, y, rows)) tensor_ops::project_device(x, weight_, bias, y, rows);
}

void Linear::forward(const Tensor& x, Tensor& y) const {
    const std::size_t rows = x.size() / x.size(x.ndim() - 1);
    y = Tensor({rows, weight_.size(0)});
    Tensor flat = x;
    flat.reshape({rows, x.size(x.ndim() - 1)});
    tensor_ops::matmul_transposed(flat, weight_, y);
    if (bias_.size()) tensor_ops::add_bias_inplace(y, bias_);
}

PhiMLP::PhiMLP(const ModelLoader& loader, const std::string& prefix)
    : w1_(loader.load_weight(prefix + ".w1.weight")),
      w2_(loader.load_weight(prefix + ".w2.weight")),
      w3_(loader.load_weight(prefix + ".w3.weight")) {}

void PhiMLP::forward(const Tensor& x, Tensor& y) const {
    const std::size_t rows = x.size() / x.size(x.ndim() - 1), hidden = x.size(x.ndim() - 1);
    if (cuda_ops::available() && rows <= mc26::MAX_POSITION_EMBEDDINGS) {
        y = tensor_ops::expert_mlp_cuda(x, w1_, w3_, w2_);
        return;
    }
    Tensor flat = x;
    flat.reshape({rows, hidden});
    Tensor gate({rows, w1_.size(0)}), up({rows, w3_.size(0)}), activated({rows, w1_.size(0)});
    tensor_ops::matmul_transposed(flat, w1_, gate);
    tensor_ops::silu(gate, activated);
    tensor_ops::matmul_transposed(flat, w3_, up);
    tensor_ops::mul(activated, up, activated);
    Tensor out({rows, w2_.size(0)});
    tensor_ops::matmul_transposed(activated, w2_, out);
    out.reshape(x.shape());
    y = std::move(out);
}

namespace {
__host__ __device__ void select_two(const float* logits, int* selected) {
    float scores[mc26::NUM_EXPERTS];
    for (unsigned e = 0; e < mc26::NUM_EXPERTS; ++e) {
        const float magnitude = floorf(fabsf(logits[e]) / mc26::ROUTER_SCORE_QUANTUM + 0.5f)
                                * mc26::ROUTER_SCORE_QUANTUM;
        scores[e] = logits[e] < 0.0f ? -magnitude : magnitude;
    }
    for (unsigned pick = 0; pick < 2; ++pick) {
        int best = -1;
        for (int e = 0; e < static_cast<int>(mc26::NUM_EXPERTS); ++e) {
            if (pick && e == selected[0]) continue;
            if (best < 0 || scores[e] > scores[best] + mc26::ROUTER_TIE_EPS) best = e;
        }
        selected[pick] = best;
    }
}

__global__ void route_kernel(const float* logits, int* experts, std::size_t rows) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) select_two(logits + row * mc26::NUM_EXPERTS, experts + row * 2);
}

// One warp per expert dot product. Each block selects the two experts for a
// token using the same quantization and tie handling as the CPU router.
__global__ void project_and_route(const float* x, const float* weight, int* selected) {
    constexpr int width = mc26::HIDDEN_SIZE;
    const int lane = threadIdx.x, expert = threadIdx.y;
    const float4* input = reinterpret_cast<const float4*>(x + blockIdx.x*width);
    const float4* coeff = reinterpret_cast<const float4*>(weight + expert*width);
    float sum = 0.0f;
    for (int j = lane; j < width/4; j += warpSize) {
        const float4 a = input[j], b = coeff[j];
        sum += a.x*b.x;
        sum += a.y*b.y;
        sum += a.z*b.z;
        sum += a.w*b.w;
    }
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    __shared__ float scores[mc26::NUM_EXPERTS];
    if (!lane) scores[expert] = sum;
    __syncthreads();
    if (!lane && !expert) select_two(scores, selected + 2*blockIdx.x);
}

__global__ void combine_kernel(const float* packed, const std::size_t* slots, float* out,
                               std::size_t count, std::size_t width) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const std::size_t row = i / width, col = i % width;
    out[i] = 0.5f * packed[slots[2*row] * width + col] +
             0.5f * packed[slots[2*row+1] * width + col];
}
}

std::vector<int> layer_ops::route_experts(const Tensor& logits) {
    if (logits.ndim() != 2 || logits.size(1) != mc26::NUM_EXPERTS)
        throw std::invalid_argument("router shape");
    const auto rows = logits.size(0);
    std::vector<int> experts(rows * 2);
    if (!rows) return experts;
    if (cuda_ops::available()) {
        cuda_ops::DeviceBuffer<float> scores(logits.size());
        cuda_ops::DeviceBuffer<int> selected(experts.size());
        scores.upload(logits.data());
        route_kernel<<<(rows+127)/128,128>>>(scores.get(), selected.get(), rows);
        cuda_ops::check(cudaGetLastError(), "route_kernel");
        selected.download(experts.data());
    } else {
        for (std::size_t r = 0; r < rows; ++r)
            select_two(logits.data() + r * mc26::NUM_EXPERTS, experts.data() + r*2);
    }
    return experts;
}

Tensor layer_ops::combine_experts(const Tensor& packed, const std::vector<std::size_t>& slots) {
    if (packed.ndim() != 2 || slots.size() % 2 ||
        std::any_of(slots.begin(), slots.end(), [&](auto s) { return s >= packed.size(0); }))
        throw std::invalid_argument("expert slots");
    const auto width = packed.size(1);
    Tensor out({slots.size()/2, width});
    if (!out.size()) return out;
    if (cuda_ops::available()) {
        cuda_ops::DeviceBuffer<float> input(packed.size()), result(out.size());
        cuda_ops::DeviceBuffer<std::size_t> indices(slots.size());
        input.upload(packed.data());
        indices.upload(slots.data());
        combine_kernel<<<(out.size()+255)/256,256>>>(input.get(), indices.get(), result.get(), out.size(), width);
        cuda_ops::check(cudaGetLastError(), "combine_kernel");
        result.download(out.data());
    } else {
        for (std::size_t r = 0; r < out.size(0); ++r)
            for (std::size_t h = 0; h < width; ++h)
                out.at(r,h) = 0.5f * packed.at(slots[r*2],h) + 0.5f * packed.at(slots[r*2+1],h);
    }
    return out;
}

namespace {
constexpr int routed_rows = 16;

__global__ void make_routed_tiles(const int* selected, int choices, ExpertTile* tiles, int* tile_count, int* packed_rows) {
    __shared__ int counts[mc26::NUM_EXPERTS], starts[mc26::NUM_EXPERTS];
    const int e = threadIdx.y, lane = threadIdx.x;
    int count = 0;
    for (int base = 0; base < choices; base += 32) {
        const int i = base + lane;
        count += __popc(__ballot_sync(0xffffffffu, i < choices && selected[i] == e));
    }
    if (!lane) counts[e] = count;
    __syncthreads();
    if (e == 0 && lane == 0) {
        int next = 0;
        for (int j = 0; j < int(mc26::NUM_EXPERTS); ++j) {
            starts[j] = next;
            next += (counts[j] + routed_rows-1)/routed_rows;
        }
        *tile_count = next;
    }
    __syncthreads();
    int prior = 0;
    for (int base = 0; base < choices; base += 32) {
        const int i = base + lane;
        const bool hit = i < choices && selected[i] == e;
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (hit) {
            const int index = prior + __popc(mask & ((1u << lane) - 1));
            auto& tile = tiles[starts[e] + index / routed_rows];
            if (index % routed_rows == 0) {
                tile.expert = e;
                tile.count = min(routed_rows, count-index);
            }
            tile.slot[index % routed_rows] = i;
            packed_rows[i] = starts[e]*routed_rows + index;
        }
        prior += __popc(mask);
    }
}

}

struct PhiMoE::DeviceWeights {
    std::array<PackedMatrix, 3 * mc26::NUM_EXPERTS> packed;
    cuda_ops::DeviceBuffer<PackedExperts> table{1};
    int device;
    void project(const float* input, const float* router, float* output, std::size_t rows, bool residual) const {
        const int choices = 2 * rows;
        const int capacity = std::min(choices, int(mc26::NUM_EXPERTS) + choices / routed_rows);
        cuda_ops::DeviceBuffer<int> selected(choices), count(1), packed_rows(choices);
        cuda_ops::DeviceBuffer<ExpertTile> jobs(capacity);

        const auto stream = cuda_ops::forward_stream();
        const dim3 workers(32, mc26::NUM_EXPERTS);
        project_and_route<<<rows,workers,0,stream>>>(input, router, selected.get());
        make_routed_tiles<<<1,workers,0,stream>>>(selected.get(), choices, jobs.get(), count.get(), packed_rows.get());
        tensor_ops::project_experts(jobs.get(), count.get(), capacity, table.get(), input, output,
                                    packed_rows.get(), rows, residual);
        cuda_ops::check(cudaGetLastError(), "grouped experts");
    }
};

PhiMoE::PhiMoE(const ModelLoader& loader, std::size_t layer_idx) {
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".block_sparse_moe";
    gate_ = loader.load_weight(base + ".gate.weight");
    experts_.reserve(mc26::NUM_EXPERTS);
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e)
        experts_.emplace_back(loader, base + ".experts." + std::to_string(e));
    if (cuda_ops::available()) {
        auto device = std::make_shared<DeviceWeights>();
        cuda_ops::check(cudaGetDevice(&device->device), "expert table device");
        PackedExperts view;
        for (std::size_t e = 0; e < experts_.size(); ++e) {
            auto& expert = experts_[e];
            auto pack = [&](ModelWeight& weight, int index) {
                auto& dest = device->packed[3 * e + index];
                dest = PackedMatrix(TensorInput(weight));
                weight.release_device_copy();
                return dest.view();
            };
            view.gate[e] = pack(expert.w1_, 0);
            view.up[e] = pack(expert.w3_, 1);
            view.down[e] = pack(expert.w2_, 2);
        }
        device->table.upload(&view);
        device_weights_ = std::move(device);
    }
}

void PhiMoE::forward_device(const float* x, float* y, std::size_t rows, bool residual) const {
    device_weights_->project(x, TensorInput(gate_).device_data, y, rows, residual);
}

void PhiMoE::forward(const Tensor& x, Tensor& y) const {
    const std::size_t rows = x.size(0), width = x.size(1);
    if (device_weights_ && rows && rows <= mc26::MAX_POSITION_EMBEDDINGS && width == mc26::HIDDEN_SIZE) {
        int device;
        cuda_ops::check(cudaGetDevice(&device), "current expert device");
        if (device == device_weights_->device) {
            cuda_ops::DeviceBuffer<float> input(x.size()), output(x.size());
            input.upload(x.data());
            forward_device(input.get(), output.get(), rows);
            y = Tensor(x.shape());
            output.download(y.data());
            return;
        }
    }
    Tensor logits({rows, mc26::NUM_EXPERTS});
    tensor_ops::matmul_transposed(x, gate_, logits);
    const auto selected = layer_ops::route_experts(logits);

    // Each expert owns a contiguous range [offsets[e], offsets[e + 1]).
    std::array<std::size_t, mc26::NUM_EXPERTS + 1> offsets{};
    for (int expert : selected) ++offsets[expert + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

    auto next_row = offsets;
    std::vector<std::size_t> token_at_row(selected.size()), row_for_choice(selected.size());
    for (std::size_t choice = 0; choice < selected.size(); ++choice) {
        const auto row = next_row[selected[choice]]++;
        token_at_row[row] = choice / mc26::TOP_K;
        row_for_choice[choice] = row;
    }

    const Tensor packed = tensor_ops::gather_rows(x, token_at_row);
    Tensor outputs(packed.shape());
    for (std::size_t e = 0; e < experts_.size(); ++e) {
        const auto count = offsets[e + 1] - offsets[e];
        if (!count) continue;
        const auto start = offsets[e] * width;
        Tensor input({count, width}), output;
        std::copy_n(packed.data() + start, input.size(), input.data());
        experts_[e].forward(input, output);
        std::copy_n(output.data(), output.size(), outputs.data() + start);
    }
    y = layer_ops::combine_experts(outputs, row_for_choice);
}

struct RotaryTable {
    cuda_ops::DeviceBuffer<float2> values{mc26::MAX_POSITION_EMBEDDINGS * (mc26::HEAD_DIM / 2)};
    RotaryTable() {
        init_rotary_table<<<mc26::MAX_POSITION_EMBEDDINGS, mc26::HEAD_DIM / 2>>>(values.get());
        cuda_ops::check(cudaGetLastError(), "initialize rotary table");
        cuda_ops::check(cudaStreamSynchronize(nullptr), "finish rotary table");
    }
};

std::shared_ptr<const RotaryTable> layer_ops::make_rotary_table() {
    return cuda_ops::available() ? std::make_shared<RotaryTable>() : nullptr;
}

PhiAttention::PhiAttention(const ModelLoader& loader, std::size_t layer_idx,
                           std::shared_ptr<const RotaryTable> rotary_table)
    : rotary_table_(rotary_table ? std::move(rotary_table) : layer_ops::make_rotary_table()) {
    const auto prefix = "model.layers." + std::to_string(layer_idx) + ".self_attn.";
    const auto projection = [&](const char* name) {
        const auto base = prefix + name;
        return Linear(loader, base + ".weight", base + ".bias");
    };
    q_proj_ = projection("q_proj");
    k_proj_ = projection("k_proj");
    v_proj_ = projection("v_proj");
    o_proj_ = projection("o_proj");
}

std::size_t layer_ops::append_cache_rows(const std::vector<AttentionSpan>& spans, CacheRow* output,
                                         std::size_t rows) {
    std::size_t offset = 0, longest = 0;
    for (auto span : spans) {
        if (!span.cache || !span.rows || span.rows > rows - offset)
            throw std::invalid_argument("packed attention span");
        auto row = span.cache->append_device(span.rows);
        for (std::size_t j = 0; j < span.rows; ++j, ++row.position) output[offset++] = row;
        longest = std::max(longest, std::size_t(row.position));
    }
    if (offset != rows) throw std::invalid_argument("incomplete packed attention");
    return longest;
}

void PhiAttention::forward_device(const float* input, float* output, std::size_t rows,
                                  const CacheRow* metadata, std::size_t longest) const {
    cuda_ops::DeviceBuffer<float> q(rows * query_width), k(rows * kv_width), v(rows * kv_width);
    cuda_ops::DeviceBuffer<float> context(rows * query_width);
    q_proj_.forward_device(input, q.get(), rows);
    k_proj_.forward_device(input, k.get(), rows);
    v_proj_.forward_device(input, v.get(), rows);
    rotate_and_append<<<dim3(rows, mc26::NUM_ATTENTION_HEADS + mc26::NUM_KV_HEADS), mc26::HEAD_DIM / 2,0,cuda_ops::forward_stream()>>>(
        q.get(), k.get(), v.get(), metadata, rotary_table_->values.get());
    attend_device(q.get(),nullptr,nullptr,context.get(),0,metadata,rows,longest);
    o_proj_.forward_device(context.get(), output, rows);
}

void PhiAttention::forward(const Tensor& x, Tensor& y, KVCache* cache) const {
    forward(x, y, std::vector<AttentionSpan>{{x.size(0), cache}});
}

namespace {
Tensor copy_rows(const Tensor& source, std::size_t first, std::size_t count) {
    Tensor result({count, source.size(1)});
    std::copy_n(source.data() + first * source.size(1), result.size(), result.data());
    return result;
}

void attend_sequence(Tensor& q, Tensor& k, const Tensor& v, KVCache* cache, Tensor& out) {
    tensor_ops::apply_rope(q, k, q.size(0), mc26::NUM_ATTENTION_HEADS, mc26::NUM_KV_HEADS,
                           mc26::HEAD_DIM, mc26::ROPE_THETA, cache ? cache->size() : 0);
    if (cache) cache->attend(q, k, v, out);
    else layer_ops::attention_context(q, k, v, out);
}
}

void PhiAttention::forward(const Tensor& x, Tensor& y, const std::vector<AttentionSpan>& spans) const {
    const std::size_t s = x.size(0);
    Tensor q, k, v;
    q_proj_.forward(x, q);
    k_proj_.forward(x, k);
    v_proj_.forward(x, v);
    Tensor out({s, mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM});
    if (spans.size() == 1 && spans.front().rows == s) {
        attend_sequence(q, k, v, spans.front().cache, out);
    } else {
        std::size_t first = 0;
        for (const auto& span : spans) {
            if (!span.rows || span.rows > s - first) throw std::invalid_argument("attention span");
            Tensor qs = copy_rows(q, first, span.rows), ks = copy_rows(k, first, span.rows);
            Tensor vs = copy_rows(v, first, span.rows), context(qs.shape());
            attend_sequence(qs, ks, vs, span.cache, context);
            std::copy_n(context.data(), context.size(), out.data() + first * out.size(1));
            first += span.rows;
        }
        if (first != s) throw std::invalid_argument("incomplete attention spans");
    }
    o_proj_.forward(out, y);
}

void layer_ops::attention_context(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    check_attention_shape(q, k, v, out);
    const auto s = q.size(0);
    if (!s) return;
    if (cuda_ops::available()) {
        cuda_ops::DeviceBuffer<float> dk(k.size()), dv(v.size());
        dk.upload(k.data());
        dv.upload(v.data());
        gpu_attention(q, dk.get(), dv.get(), 0, out);
        return;
    }
    constexpr auto queries_per_kv_head = mc26::NUM_ATTENTION_HEADS / mc26::NUM_KV_HEADS;
    std::vector<float> scores(std::min(s, mc26::SLIDING_WINDOW));
    for (std::size_t pos = 0; pos < s; ++pos) {
        const auto count = std::min(pos + 1, mc26::SLIDING_WINDOW);
        const auto first = pos + 1 - count;
        for (std::size_t head = 0; head < mc26::NUM_ATTENTION_HEADS; ++head) {
            const auto query_col = head * mc26::HEAD_DIM;
            const auto kv_col = (head / queries_per_kv_head) * mc26::HEAD_DIM;
            cpu_attention_head(&q.at(pos, query_col), &k.at(first, kv_col), &v.at(first, kv_col),
                               count, scores.data(), &out.at(pos, query_col));
        }
    }
}

PhiDecoderLayer::PhiDecoderLayer(const ModelLoader& loader, std::size_t layer_idx,
                                 std::shared_ptr<const RotaryTable> rotary_table)
    : input_norm_weight_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".input_layernorm.weight")),
      input_norm_bias_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".input_layernorm.bias")),
      post_norm_weight_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.weight")),
      post_norm_bias_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.bias")),
      attention_(loader, layer_idx, std::move(rotary_table)), moe_(loader, layer_idx) {}

void PhiDecoderLayer::forward(const Tensor& x, Tensor& y, KVCache* cache) const {
    forward(x, y, std::vector<AttentionSpan>{{x.size(0), cache}});
}

void PhiDecoderLayer::forward_device(float* hidden, std::size_t rows, const CacheRow* metadata, std::size_t longest) const {
    const auto count = rows * mc26::HIDDEN_SIZE;
    cuda_ops::DeviceBuffer<float> norm(count), update(count);
    tensor_ops::norm_device(hidden, input_norm_weight_, input_norm_bias_, norm.get(), rows);
    attention_.forward_device(norm.get(), update.get(), rows, metadata, longest);
    tensor_ops::residual_norm_device(hidden,update.get(),post_norm_weight_,post_norm_bias_,norm.get(),rows);
    moe_.forward_device(norm.get(),hidden,rows,true);
}

void PhiDecoderLayer::forward(const Tensor& x, Tensor& y, const std::vector<AttentionSpan>& spans) const {
    if (cuda_ops::available() && x.size(0) && x.size(0) <= mc26::MAX_POSITION_EMBEDDINGS &&
        std::all_of(spans.begin(), spans.end(), [](const auto& span){ return span.cache != nullptr; })) {
        cuda_ops::DeviceBuffer<float> hidden(x.size());
        hidden.upload(x.data());
        std::vector<CacheRow> positions(x.size(0));
        const auto longest = layer_ops::append_cache_rows(spans, positions.data(), positions.size());
        cuda_ops::DeviceBuffer<CacheRow> metadata(positions.size());
        metadata.upload(positions.data());
        forward_device(hidden.get(), x.size(0), metadata.get(), longest);
        y = Tensor(x.shape());
        hidden.download(y.data());
        return;
    }
    Tensor normed(x.shape()), attn;
    tensor_ops::layer_norm(x, input_norm_weight_, input_norm_bias_, mc26::NORM_EPS, normed);
    attention_.forward(normed, attn, spans);
    tensor_ops::add_inplace(attn, x);
    Tensor post(attn.shape()), ff;
    tensor_ops::layer_norm(attn, post_norm_weight_, post_norm_bias_, mc26::NORM_EPS, post);
    moe_.forward(post, ff);
    tensor_ops::add_inplace(ff, attn);
    y = std::move(ff);
}
