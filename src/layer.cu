#include "layer.h"
#include <algorithm>
#include <array>
#include <numeric>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
__global__ void attention_kernel(const float* q, const float* k, const float* v,
                                 float* out, unsigned position_offset) {
    extern __shared__ float scores[];
    constexpr unsigned dim = mc26::HEAD_DIM, q_heads = mc26::NUM_ATTENTION_HEADS;
    constexpr unsigned kv_heads = mc26::NUM_KV_HEADS;
    const unsigned row = blockIdx.x, pos = position_offset + row;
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

void gpu_attention(const Tensor& q, const float* keys, const float* values,
                   std::size_t position_offset, Tensor& out) {
    cuda_ops::DeviceBuffer<float> dq(q.size()), result(out.size());
    dq.upload(q.data());
    const auto shared = std::min(position_offset + q.size(0), mc26::SLIDING_WINDOW) * sizeof(float);
    attention_kernel<<<dim3(q.size(0), mc26::NUM_ATTENTION_HEADS), 128, shared>>>(
        dq.get(), keys, values, result.get(), position_offset);
    cuda_ops::check(cudaGetLastError(), "attention_kernel");
    result.download(out.data());
}
}

struct KVCache::Storage {
    explicit Storage(std::size_t capacity)
        : kv(2 * capacity * mc26::NUM_KV_HEADS * mc26::HEAD_DIM) {}
    cuda_ops::DeviceBuffer<float> kv;
};

KVCache::KVCache(std::size_t capacity) : capacity_(capacity) {
    if (!capacity || capacity > mc26::MAX_POSITION_EMBEDDINGS)
        throw std::invalid_argument("KV cache capacity");
    storage_ = std::make_unique<Storage>(capacity);
}
KVCache::~KVCache() = default;
KVCache::KVCache(KVCache&&) noexcept = default;

void KVCache::attend(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    constexpr auto width = mc26::NUM_KV_HEADS * mc26::HEAD_DIM;
    const std::size_t rows = q.size(0);
    if (q.ndim() != 2 || q.size(1) != mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM ||
        k.ndim() != 2 || k.size(0) != rows || k.size(1) != width ||
        v.shape() != k.shape() || out.shape() != q.shape() || rows > capacity_ - length_)
        throw std::invalid_argument("KV cache append shape or length");
    if (!rows) return;
    float* keys = storage_->kv.get();
    float* values = keys + capacity_ * width;
    cuda_ops::check(cudaMemcpy(keys + length_ * width, k.data(), k.size() * sizeof(float),
                               cudaMemcpyHostToDevice), "append cached keys");
    cuda_ops::check(cudaMemcpy(values + length_ * width, v.data(), v.size() * sizeof(float),
                               cudaMemcpyHostToDevice), "append cached values");
    gpu_attention(q, keys, values, length_, out);
    length_ += rows;
}

static inline float accurate_exp(float x) {
    return static_cast<float>(std::exp(static_cast<double>(x)));
}

Linear::Linear(const ModelLoader& loader, const std::string& weight, const std::string& bias)
    : weight_(loader.load_weight(weight)) {
    if (!bias.empty() && loader.has(bias)) bias_ = loader.load_weight(bias);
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

PhiMoE::PhiMoE(const ModelLoader& loader, std::size_t layer_idx) {
    const std::string base = "model.layers." + std::to_string(layer_idx) + ".block_sparse_moe";
    gate_ = loader.load_weight(base + ".gate.weight");
    experts_.reserve(mc26::NUM_EXPERTS);
    for (std::size_t e = 0; e < mc26::NUM_EXPERTS; ++e)
        experts_.emplace_back(loader, base + ".experts." + std::to_string(e));
}

void PhiMoE::forward(const Tensor& x, Tensor& y) const {
    const std::size_t rows = x.size(0), width = x.size(1);
    Tensor logits({rows, mc26::NUM_EXPERTS});
    tensor_ops::matmul_transposed(x, gate_, logits);
    const auto experts = layer_ops::route_experts(logits);

    // Group the two assignments of each token into contiguous batches for each expert.
    std::array<std::size_t, mc26::NUM_EXPERTS + 1> offsets{};
    for (const int e : experts) ++offsets[e + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto next = offsets;
    std::vector<std::size_t> tokens(experts.size()), slots(experts.size());
    for (std::size_t i = 0; i < experts.size(); ++i) {
        slots[i] = next[experts[i]]++;
        tokens[slots[i]] = i / 2;
    }

    const Tensor packed = tensor_ops::gather_rows(x, tokens);
    Tensor outputs(packed.shape());
    for (std::size_t e = 0; e < experts_.size(); ++e) {
        const auto count = offsets[e+1] - offsets[e];
        if (!count) continue;
        Tensor input({count, width}), output;
        std::copy_n(packed.data() + offsets[e]*width, input.size(), input.data());
        experts_[e].forward(input, output);
        std::copy_n(output.data(), output.size(), outputs.data() + offsets[e]*width);
    }
    y = layer_ops::combine_experts(outputs, slots);
}

PhiAttention::PhiAttention(const ModelLoader& loader, std::size_t layer_idx)
    : q_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.q_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.q_proj.bias"),
      k_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.k_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.k_proj.bias"),
      v_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.v_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.v_proj.bias"),
      o_proj_(loader, "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.weight", "model.layers." + std::to_string(layer_idx) + ".self_attn.o_proj.bias") {}

void PhiAttention::forward(const Tensor& x, Tensor& y, KVCache* cache) const {
    const std::size_t s = x.size(0);
    Tensor q, k, v; q_proj_.forward(x, q); k_proj_.forward(x, k); v_proj_.forward(x, v);
    tensor_ops::apply_rope(q, k, s, mc26::NUM_ATTENTION_HEADS, mc26::NUM_KV_HEADS,
                           mc26::HEAD_DIM, mc26::ROPE_THETA, cache ? cache->size() : 0);
    Tensor out({s, mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM});
    if (cache) cache->attend(q, k, v, out);
    else layer_ops::attention_context(q, k, v, out);
    o_proj_.forward(out, y);
}

void layer_ops::attention_context(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    const std::size_t s = q.size(0);
    if (q.ndim() != 2 || q.size(1) != mc26::NUM_ATTENTION_HEADS * mc26::HEAD_DIM ||
        k.ndim() != 2 || k.size(0) != s || k.size(1) != mc26::NUM_KV_HEADS * mc26::HEAD_DIM ||
        v.shape() != k.shape() || out.shape() != q.shape())
        throw std::invalid_argument("attention_context shape");
    if (!s) return;
    if (cuda_ops::available()) {
        cuda_ops::DeviceBuffer<float> dk(k.size()), dv(v.size());
        dk.upload(k.data());
        dv.upload(v.data());
        gpu_attention(q, dk.get(), dv.get(), 0, out);
        return;
    }
    const std::size_t group = mc26::NUM_ATTENTION_HEADS / mc26::NUM_KV_HEADS;
    for (std::size_t qi = 0; qi < s; ++qi) for (std::size_t qh = 0; qh < mc26::NUM_ATTENTION_HEADS; ++qh) {
        const std::size_t kh = qh / group;
        float maxv = -std::numeric_limits<float>::infinity();
        for (std::size_t ki = 0; ki <= qi; ++ki) {
            if (qi - ki >= mc26::SLIDING_WINDOW) continue;
            float score = 0.0f;
            for (std::size_t d = 0; d < mc26::HEAD_DIM; ++d) score += q.at(qi, qh * mc26::HEAD_DIM + d) * k.at(ki, kh * mc26::HEAD_DIM + d);
            maxv = std::max(maxv, score / std::sqrt(static_cast<float>(mc26::HEAD_DIM)));
        }
        float denom = 0.0f;
        for (std::size_t ki = 0; ki <= qi; ++ki) if (qi - ki < mc26::SLIDING_WINDOW) {
            float score = 0.0f;
            for (std::size_t d = 0; d < mc26::HEAD_DIM; ++d) score += q.at(qi, qh * mc26::HEAD_DIM + d) * k.at(ki, kh * mc26::HEAD_DIM + d);
            denom += accurate_exp(score / std::sqrt(static_cast<float>(mc26::HEAD_DIM)) - maxv);
        }
        for (std::size_t d = 0; d < mc26::HEAD_DIM; ++d) {
            float value = 0.0f;
            for (std::size_t ki = 0; ki <= qi; ++ki) if (qi - ki < mc26::SLIDING_WINDOW) {
                float score = 0.0f;
                for (std::size_t z = 0; z < mc26::HEAD_DIM; ++z) score += q.at(qi, qh * mc26::HEAD_DIM + z) * k.at(ki, kh * mc26::HEAD_DIM + z);
                value += accurate_exp(score / std::sqrt(static_cast<float>(mc26::HEAD_DIM)) - maxv) / denom * v.at(ki, kh * mc26::HEAD_DIM + d);
            }
            out.at(qi, qh * mc26::HEAD_DIM + d) = value;
        }
    }
}

PhiDecoderLayer::PhiDecoderLayer(const ModelLoader& loader, std::size_t layer_idx)
    : input_norm_weight_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".input_layernorm.weight")),
      input_norm_bias_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".input_layernorm.bias")),
      post_norm_weight_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.weight")),
      post_norm_bias_(loader.load_weight("model.layers." + std::to_string(layer_idx) + ".post_attention_layernorm.bias")),
      attention_(loader, layer_idx), moe_(loader, layer_idx) {}

void PhiDecoderLayer::forward(const Tensor& x, Tensor& y, KVCache* cache) const {
    Tensor normed(x.shape()), attn;
    tensor_ops::layer_norm(x, input_norm_weight_, input_norm_bias_, mc26::NORM_EPS, normed);
    attention_.forward(normed, attn, cache);
    tensor_ops::add_inplace(attn, x);
    Tensor post(attn.shape()), ff;
    tensor_ops::layer_norm(attn, post_norm_weight_, post_norm_bias_, mc26::NORM_EPS, post);
    moe_.forward(post, ff);
    tensor_ops::add_inplace(ff, attn);
    y = std::move(ff);
}
