#include "model.h"
#include "config.h"
#include "online_env.h"
#include <mpi.h>
#include <algorithm>
#include <future>
#include <stdexcept>
#include <utility>

namespace {
enum MessageTag { prompt_tag, tokens_tag, logits_tag };

// mpirun exposes the node's allocation to each process. Select the device before
// constructing resident weights. A per-rank CUDA mask exposes just device zero.
void bind_local_gpu() {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) return;
    MPI_Comm local;
    int rank, local_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_free(&local);
    if (cuda_ops::available()) {
        int count;
        cuda_ops::check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        cuda_ops::check(cudaSetDevice(count == 1 ? 0 : local_rank), "bind rank to GPU");
    }
}

// The dispatcher thread owns one worker and retains the evaluator's request ID.
// The worker returns every logit and the actual number of generated tokens.
void decode_on_rank(int rank, const std::vector<int>& prompt, std::size_t steps,
                    Tensor& logits, std::vector<std::vector<int>>& generated) {
    logits = Tensor({1, steps, mc26::VOCAB_SIZE});
    generated.resize(1);
    auto& tokens = generated.front();
    tokens.resize(steps);
    MPI_Status status;
    MPI_Sendrecv(prompt.data(), static_cast<int>(prompt.size()), MPI_INT, rank, prompt_tag,
                 tokens.data(), static_cast<int>(steps), MPI_INT, rank, tokens_tag,
                 MPI_COMM_WORLD, &status);
    int count;
    MPI_Get_count(&status, MPI_INT, &count);
    tokens.resize(count);
    MPI_Recv(logits.data(), static_cast<int>(logits.size()), MPI_FLOAT, rank, logits_tag,
             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

std::vector<KVCache> make_request_caches(std::size_t prompt_length, std::size_t max_new_tokens,
                                         std::size_t layer_count) {
    if (!prompt_length || prompt_length > mc26::MAX_POSITION_EMBEDDINGS)
        throw std::invalid_argument("invalid prompt length");
    std::vector<KVCache> caches;
    if (!cuda_ops::available()) return caches;

    // The prompt produces the first token. Only subsequent steps append a KV row.
    const auto additional = std::min(max_new_tokens - 1, mc26::MAX_POSITION_EMBEDDINGS - prompt_length);
    caches.reserve(layer_count);
    for (std::size_t i = 0; i < layer_count; ++i) caches.emplace_back(prompt_length + additional);
    return caches;
}
}

PhiTinyMoEModel::PhiTinyMoEModel(const std::string& model_file) {
    bind_local_gpu();
    const ModelLoader loader(model_file);

    embeddings_ = loader.load_weight("model.embed_tokens.weight");
    final_norm_weight_ = loader.load_weight("model.norm.weight");
    final_norm_bias_ = loader.load_weight("model.norm.bias");
    lm_head_ = Linear(loader, "lm_head.weight", "lm_head.bias");
    layers_.reserve(mc26::NUM_LAYERS);
    for (std::size_t i = 0; i < mc26::NUM_LAYERS; ++i) layers_.emplace_back(loader, i);
}

void PhiTinyMoEModel::forward(const std::vector<int>& input_ids, std::vector<KVCache>& caches,
                              Tensor& logits) const {
    if (input_ids.empty()) throw std::invalid_argument("empty input");
    const std::size_t s = input_ids.size();
    if (s > mc26::MAX_POSITION_EMBEDDINGS) throw std::invalid_argument("sequence is too long");
    const std::vector<std::size_t> rows(input_ids.begin(), input_ids.end());
    Tensor hidden = tensor_ops::gather_rows(embeddings_, rows);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        Tensor next;
        layers_[i].forward(hidden, next, caches.empty() ? nullptr : &caches[i]);
        hidden = std::move(next);
    }
    Tensor normed(hidden.shape());
    tensor_ops::layer_norm(hidden, final_norm_weight_, final_norm_bias_, mc26::NORM_EPS, normed);
    Tensor last({1, mc26::HIDDEN_SIZE});
    std::copy_n(&normed.at(s - 1, 0), mc26::HIDDEN_SIZE, last.data());
    lm_head_.forward(last, logits);
    logits.reshape({1, mc26::VOCAB_SIZE});
}

void PhiTinyMoEModel::serve_remote(std::size_t steps) const {
    for (;;) {
        MPI_Status status;
        MPI_Probe(0, prompt_tag, MPI_COMM_WORLD, &status);
        int count;
        MPI_Get_count(&status, MPI_INT, &count);
        std::vector<std::vector<int>> inputs(1);
        inputs.front().resize(count);
        MPI_Recv(inputs.front().data(), count, MPI_INT, 0, prompt_tag, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        if (count == 0) return;
        Tensor logits;
        std::vector<std::vector<int>> generated;
        decode_batch(inputs, steps, logits, generated);
        const auto& tokens = generated.front();
        MPI_Send(tokens.data(), static_cast<int>(tokens.size()), MPI_INT, 0, tokens_tag, MPI_COMM_WORLD);
        MPI_Send(logits.data(), static_cast<int>(logits.size()), MPI_FLOAT, 0, logits_tag, MPI_COMM_WORLD);
    }
}

void PhiTinyMoEModel::serve_queue(int worker, std::size_t steps) const {
    std::vector<std::vector<int>> input_ids;
    std::vector<std::size_t> request_ids;
    std::vector<int> priorities;

    while (online_dequeue_requests(input_ids, request_ids, priorities, 1)) {
        Tensor logits;
        std::vector<std::vector<int>> generated_ids;
        if (worker == 0) decode_batch(input_ids, steps, logits, generated_ids);
        else decode_on_rank(worker, input_ids.front(), steps, logits, generated_ids);

        online_submit_output(request_ids, std::move(logits), std::move(generated_ids));
    }
    if (worker != 0) MPI_Send(nullptr, 0, MPI_INT, worker, prompt_tag, MPI_COMM_WORLD);
}

void PhiTinyMoEModel::generate_decode(std::size_t max_new_tokens) const {
    if (!max_new_tokens) throw std::invalid_argument("max_new_tokens must be positive");
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank != 0) return serve_remote(max_new_tokens);

    // One rank-0 thread per remote GPU can block in MPI without delaying local
    // inference, other submissions or arrivals. All threads drain the same queue.
    std::vector<std::future<void>> dispatchers;
    for (int peer = 1; peer < size; ++peer)
        dispatchers.emplace_back(std::async(std::launch::async, &PhiTinyMoEModel::serve_queue,
                                            this, peer, max_new_tokens));
    serve_queue(0, max_new_tokens);
    for (auto& dispatcher : dispatchers) dispatcher.get();
}

void PhiTinyMoEModel::decode_batch(
    const std::vector<std::vector<int>>& input_ids,
    std::size_t max_new_tokens,
    Tensor& logits,
    std::vector<std::vector<int>>& generated_ids) const {
    const std::size_t batch = input_ids.size();
    logits = Tensor({batch, max_new_tokens, mc26::VOCAB_SIZE});
    generated_ids.assign(batch, {});

    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<int> tokens = input_ids[b];
        auto caches = make_request_caches(tokens.size(), max_new_tokens, layers_.size());
        generated_ids[b].reserve(max_new_tokens);

        for (std::size_t step = 0; step < max_new_tokens; ++step) {
            Tensor one_logits;
            forward(tokens, caches, one_logits);

            const int next_token = tensor_ops::argmax(one_logits);
            std::copy_n(one_logits.data(), mc26::VOCAB_SIZE,
                        &logits.at(b, step, 0));
            generated_ids[b].push_back(next_token);

            if (next_token == mc26::EOS_TOKEN_ID) break;
            if (caches.empty()) tokens.push_back(next_token);
            else tokens.assign(1, next_token);
        }
    }
}
