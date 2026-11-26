#pragma once

#include "layer.h"
#include <atomic>
#include <functional>
#include <string>
#include <vector>

class PhiTinyMoEModel {
public:
    explicit PhiTinyMoEModel(const std::string& model_file);

    // Called on every MPI rank. Join student threads before returning.
    void generate_decode(std::size_t max_new_tokens) const;

private:
    struct Request;
    struct ReadyQueue;
    struct PrefixHistory;
    using Refill = std::function<std::vector<std::vector<int>>(std::size_t)>;
    using Completion = std::function<void(std::size_t, Tensor&&, std::vector<int>&&)>;
    void serve_queue(ReadyQueue& queue, int worker, std::size_t steps, std::size_t batch_limit) const;
    void serve_remote(std::size_t steps) const;
    void serve_urgent(ReadyQueue& queue, int device, std::size_t steps, std::size_t limit) const;
    Tensor forward_batch(const std::vector<Request*>& group, std::vector<int>& next) const;
    void decode_batch(std::vector<std::vector<int>> inputs, std::size_t steps,
                      PrefixHistory& history, const Completion& complete, const Refill& refill = {},
                      std::atomic<bool>* decoding = nullptr) const;

    ModelWeight embeddings_;
    ModelWeight final_norm_weight_, final_norm_bias_;
    Linear lm_head_;
    std::vector<PhiDecoderLayer> layers_;
};
