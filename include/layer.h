#pragma once

#include "config.h"
#include "model_loader.h"
#include "tensor.h"
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

class Linear {
public:
    Linear() = default;
    Linear(const ModelLoader& loader, const std::string& weight, const std::string& bias = "");
    void forward(const Tensor& x, Tensor& y) const;
    void forward_device(const float* x, float* y, std::size_t rows) const;
private:
    ModelWeight weight_;
    PackedMatrix packed_;
    ModelWeight bias_;
};

class PhiMLP {
public:
    PhiMLP(const ModelLoader& loader, const std::string& prefix);
    void forward(const Tensor& x, Tensor& y) const;
private:
    friend class PhiMoE;
    ModelWeight w1_, w2_, w3_;
};

class PhiMoE {
public:
    PhiMoE(const ModelLoader& loader, std::size_t layer_idx);
    void forward(const Tensor& x, Tensor& y) const;
    void forward_device(const float* x, float* y, std::size_t rows, bool residual = false) const;
private:
    struct DeviceWeights;
    std::shared_ptr<const DeviceWeights> device_weights_;
    ModelWeight gate_;
    std::vector<PhiMLP> experts_;
};

namespace layer_ops {
std::vector<int> route_experts(const Tensor& logits);
Tensor combine_experts(const Tensor& packed, const std::vector<std::size_t>& slots);
void attention_context(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out);
}

struct CacheRow {
    float *keys, *values;
    unsigned position;
};

// One layer of one request. Keys already include RoPE at their absolute positions.
class KVCache {
public:
    explicit KVCache(std::size_t capacity);
    ~KVCache();
    KVCache(KVCache&&) noexcept;
    std::size_t size() const { return length_; }
    CacheRow append_device(std::size_t rows);
    void attend(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out);
private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
    std::size_t capacity_, length_ = 0;
};

// Consecutive token rows belonging to one request in a packed forward pass.
struct AttentionSpan {
    std::size_t rows;
    KVCache* cache;
};

namespace layer_ops {
std::size_t append_cache_rows(const std::vector<AttentionSpan>& spans, CacheRow* output, std::size_t rows);
}

struct RotaryTable;
namespace layer_ops {
std::shared_ptr<const RotaryTable> make_rotary_table();
}

class PhiAttention {
public:
    PhiAttention(const ModelLoader& loader, std::size_t layer_idx,
                std::shared_ptr<const RotaryTable> rotary_table = {});
    void forward(const Tensor& x, Tensor& y, KVCache* cache = nullptr) const;
    void forward(const Tensor& x, Tensor& y, const std::vector<AttentionSpan>& spans) const;
    void forward_device(const float* x, float* y, std::size_t rows,
                        const CacheRow* metadata, std::size_t longest) const;
private:
    std::shared_ptr<const RotaryTable> rotary_table_;
    Linear q_proj_, k_proj_, v_proj_, o_proj_;
};

class PhiDecoderLayer {
public:
    PhiDecoderLayer(const ModelLoader& loader, std::size_t layer_idx,
                std::shared_ptr<const RotaryTable> rotary_table = {});
    void forward(const Tensor& x, Tensor& y, KVCache* cache = nullptr) const;
    void forward(const Tensor& x, Tensor& y, const std::vector<AttentionSpan>& spans) const;
    void forward_device(float* hidden, std::size_t rows, const CacheRow* metadata, std::size_t longest) const;
private:
    ModelWeight input_norm_weight_, input_norm_bias_;
    ModelWeight post_norm_weight_, post_norm_bias_;
    PhiAttention attention_;
    PhiMoE moe_;
};
