#pragma once

#include "layer.h"
#include <string>
#include <vector>

class PhiTinyMoEModel {
public:
    explicit PhiTinyMoEModel(const std::string& model_file);

    // Called on every MPI rank. Join student threads before returning.
    void generate_decode(std::size_t max_new_tokens) const;

private:
    void serve_queue(int worker, std::size_t steps) const;
    void serve_remote(std::size_t steps) const;
    void forward(const std::vector<int>& input_ids, std::vector<KVCache>& caches, Tensor& logits) const;

    void decode_batch(const std::vector<std::vector<int>>& input_ids,
                      std::size_t max_new_tokens,
                      Tensor& logits,
                      std::vector<std::vector<int>>& generated_ids) const;

    ModelWeight embeddings_;
    ModelWeight final_norm_weight_, final_norm_bias_;
    Linear lm_head_;
    std::vector<PhiDecoderLayer> layers_;
};
