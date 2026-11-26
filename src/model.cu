#include "model.h"
#include "config.h"
#include "online_env.h"
#include <array>
#include <deque>
#include <map>
#include <mutex>
#include <mpi.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <future>
#include <list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
enum MessageTag { prompt_tag, tokens_tag, logits_tag, credit_tag, refill_tag, late_tokens_tag, late_logits_tag };
constexpr std::size_t refill_step = 2;

// Both ranks must agree whether this batch will send exactly one credit, even on early EOS.
bool can_refill(std::size_t initial, std::size_t limit, std::size_t steps) {
    return initial < limit && steps > refill_step;
}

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

std::size_t batch_limit(const char* name, std::size_t fallback) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    std::size_t limit = 0;
    const char* end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, limit);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !limit)
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    return limit;
}

// Each message contains consecutive length-prefixed prompts. An empty message stops the worker.
void send_prompts(int worker, const std::vector<std::vector<int>>& inputs, int tag = prompt_tag) {
    std::vector<int> packet;
    for (const auto& prompt : inputs) {
        packet.push_back(static_cast<int>(prompt.size()));
        packet.insert(packet.end(), prompt.begin(), prompt.end());
    }
    MPI_Send(packet.data(), static_cast<int>(packet.size()), MPI_INT, worker, tag, MPI_COMM_WORLD);
}

std::vector<std::vector<int>> receive_prompts(int tag = prompt_tag) {
    MPI_Status status;
    MPI_Probe(0, tag, MPI_COMM_WORLD, &status);
    int count;
    MPI_Get_count(&status, MPI_INT, &count);
    std::vector<int> packet(count);
    MPI_Recv(packet.data(), count, MPI_INT, 0, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    std::vector<std::vector<int>> inputs;
    auto it = packet.cbegin();
    while (it != packet.cend()) {
        const int length = *it++;
        if (length <= 0 || length > packet.cend() - it) throw std::runtime_error("invalid MPI prompt");
        inputs.emplace_back(it, it + length);
        it += length;
    }
    return inputs;
}

void submit_result(std::size_t id, Tensor&& logits, std::vector<int>&& tokens) {
    std::vector<std::vector<int>> generated;
    generated.emplace_back(std::move(tokens));
    online_submit_output({id}, std::move(logits), std::move(generated));
}

// The first integer identifies the batch slot, including when EOS finishes a row early.
void receive_results(int worker, const std::vector<std::size_t>& ids, std::size_t steps,
                     int header_tag = tokens_tag, int output_tag = logits_tag) {
    const auto count = ids.size();
    std::vector<std::vector<int>> headers(count, std::vector<int>(steps + 1));
    std::vector<Tensor> outputs;
    outputs.reserve(count);
    std::vector<MPI_Request> pending(2 * count);
    for (std::size_t i = 0; i < count; ++i) {
        outputs.emplace_back(std::vector<std::size_t>{1, steps, mc26::VOCAB_SIZE});
        MPI_Irecv(headers[i].data(), static_cast<int>(headers[i].size()), MPI_INT, worker,
                  header_tag, MPI_COMM_WORLD, &pending[2*i]);
        MPI_Irecv(outputs[i].data(), static_cast<int>(outputs[i].size()), MPI_FLOAT, worker,
                  output_tag, MPI_COMM_WORLD, &pending[2*i+1]);
    }
    // Messages with the same source and tag arrive in send order. A header
    // carries the actual slot, including when an early EOS completed first.
    for (std::size_t i = 0; i < count; ++i) {
        MPI_Status status[2];
        MPI_Waitall(2, &pending[2*i], status);
        int length;
        MPI_Get_count(&status[0], MPI_INT, &length);
        const auto& header = headers[i];
        submit_result(ids.at(header.front()), std::move(outputs[i]), {header.begin()+1, header.begin()+length});
    }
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

namespace {
// The graph contains decoder kernels only. A timed forward supplies fresh
// hidden states and KV metadata, including the current cache positions.
class DecodeGraphs {
    static constexpr std::size_t max_rows = 32;
    static constexpr std::size_t scratch_bytes = 64ul << 20;
    struct Storage {
        cuda_ops::DeviceBuffer<float> hidden{max_rows*mc26::HIDDEN_SIZE};
        cuda_ops::DeviceBuffer<CacheRow> metadata{max_rows*mc26::NUM_LAYERS};
        cuda_ops::DeviceBuffer<unsigned char> scratch{scratch_bytes};
        cudaStream_t stream{};
        Storage() { cuda_ops::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"graph capture stream"); }
        ~Storage() { cudaStreamDestroy(stream); }
    };
    std::unique_ptr<Storage> storage_;
    std::array<cudaGraphExec_t,max_rows+1> plans_{};
    std::size_t limit_;
public:
    static thread_local DecodeGraphs* current;
    explicit DecodeGraphs(std::size_t limit) : limit_(limit) { current = this; }
    ~DecodeGraphs() {
        current = nullptr;
        for (auto plan : plans_) if (plan) cudaGraphExecDestroy(plan);
    }

    bool run(const std::vector<PhiDecoderLayer>& layers, float* hidden, const CacheRow* metadata,
             std::size_t rows, std::size_t longest) {
        if (!rows || rows>max_rows || longest>64 || layers.size()!=mc26::NUM_LAYERS) return false;
        if (rows!=limit_ && rows!=1 && rows!=2 && rows!=4 && rows!=8) return false;
        if (!storage_) storage_=std::make_unique<Storage>();
        auto& s=*storage_;
        if (!plans_[rows]) {
            cudaGraph_t graph = nullptr;
            cuda_ops::check(cudaStreamBeginCapture(s.stream,cudaStreamCaptureModeThreadLocal),"begin decoder graph");
            try {
                cuda_ops::ScratchFrame scratch(s.scratch.get(),scratch_bytes,s.stream);
                for (std::size_t l=0;l<layers.size();++l)
                    layers[l].forward_device(s.hidden.get(),rows,s.metadata.get()+l*rows,64);
            } catch (...) {
                cudaStreamEndCapture(s.stream,&graph);
                if (graph) cudaGraphDestroy(graph);
                throw;
            }
            cuda_ops::check(cudaStreamEndCapture(s.stream,&graph),"end decoder graph");
            const auto status=cudaGraphInstantiate(&plans_[rows],graph,nullptr,nullptr,0);
            cudaGraphDestroy(graph);
            cuda_ops::check(status,"instantiate decoder graph");
        }
        const auto bytes=rows*mc26::HIDDEN_SIZE*sizeof(float);
        cuda_ops::check(cudaMemcpyAsync(s.hidden.get(),hidden,bytes,cudaMemcpyDeviceToDevice,cuda_ops::forward_stream()),"stage decoder state");
        cuda_ops::check(cudaMemcpyAsync(s.metadata.get(),metadata,rows*layers.size()*sizeof(CacheRow),
                                       cudaMemcpyDeviceToDevice,cuda_ops::forward_stream()),"stage decoder cache positions");
        cuda_ops::check(cudaGraphLaunch(plans_[rows],cuda_ops::forward_stream()),"launch decoder graph");
        cuda_ops::check(cudaMemcpyAsync(hidden,s.hidden.get(),bytes,cudaMemcpyDeviceToDevice,cuda_ops::forward_stream()),"return decoder state");
        return true;
    }
};
thread_local DecodeGraphs* DecodeGraphs::current = nullptr;

}

struct PhiTinyMoEModel::Request {
    std::size_t slot;
    std::vector<int> input;
    std::vector<KVCache> caches;
    Tensor logits;
    std::vector<int> generated;
    std::vector<int> original_prompt;
};

namespace {
struct PrefixCopy {
    CacheRow source, destination;
    unsigned rows;
};

__global__ void copy_prefix_kv(const PrefixCopy* copies) {
    const auto& copy = copies[blockIdx.y];
    if (blockIdx.x >= copy.rows) return;
    constexpr unsigned width = mc26::HEAD_DIM * mc26::NUM_KV_HEADS;
    for (unsigned d = threadIdx.x; d < width; d += blockDim.x) {
        const auto i = blockIdx.x * width + d;
        copy.destination.keys[i] = copy.source.keys[i];
        copy.destination.values[i] = copy.source.values[i];
    }
}
}

// One worker owns the history for one invocation, including all layer buffers.
struct PhiTinyMoEModel::PrefixHistory {
    struct Entry {
        std::vector<int> prompt;
        std::vector<KVCache> caches;
    };
    static constexpr unsigned max_prompt = 32;
    std::list<Entry> entries;
    bool enabled;
    bool lru;

    PrefixHistory() {
        const char* policy = std::getenv("MC_PREFIX_CACHE");
        lru = policy && std::strcmp(policy, "lru") == 0;
        enabled = lru || (policy && std::strcmp(policy, "fifo") == 0);
        if (policy && !enabled && std::strcmp(policy, "off") != 0)
            throw std::invalid_argument("MC_PREFIX_CACHE must be off, fifo or lru");
    }

    void restore(Request& request, std::vector<PrefixCopy>& copies) {
        if (request.caches.empty() || request.input.size() > max_prompt) return;
        request.original_prompt = request.input;
        auto source = entries.end();
        std::size_t longest = 0;
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            // Recompute the last prompt row for the language head.
            const auto limit = std::min(request.input.size() - 1, it->prompt.size());
            std::size_t n = 0;
            while (n < limit && request.input[n] == it->prompt[n]) ++n;
            if (n > longest) { source = it; longest = n; }
        }
        if (source == entries.end()) return;
        for (std::size_t l = 0; l < request.caches.size(); ++l)
            copies.push_back({source->caches[l].append_device(0), request.caches[l].append_device(longest),
                              static_cast<unsigned>(longest)});
        request.input.erase(request.input.begin(), request.input.begin() + longest);
        if (lru) entries.splice(entries.end(), entries, source);
    }

    void prepare(std::vector<Request>& requests, std::size_t limit, std::size_t steps) {
        if (!enabled || steps > mc26::MAX_DECODE_TOKENS) return;
        std::vector<PrefixCopy> copies;
        for (std::size_t first = 0; first < requests.size();) {
            const auto end = first + std::min(limit, requests.size() - first);
            std::size_t tokens = 0;
            for (auto i = first; i < end; ++i) tokens += requests[i].input.size();
            if (tokens <= mc26::MAX_POSITION_EMBEDDINGS)
                for (auto i = first; i < end; ++i) restore(requests[i], copies);
            first = end;
        }
        if (copies.empty()) return;
        cuda_ops::DeviceBuffer<PrefixCopy> device(copies.size());
        device.upload(copies.data());
        // Keep the grid within the CUDA y-dimension limit even with large custom batch caps.
        for (std::size_t first = 0; first < copies.size(); first += 65535) {
            const auto count = std::min<std::size_t>(65535, copies.size() - first);
            copy_prefix_kv<<<dim3(max_prompt, count), 256, 0, cuda_ops::forward_stream()>>>(device.get() + first);
            cuda_ops::check(cudaGetLastError(), "restore prompt KV");
        }
    }

    void remember(std::vector<Request>& requests) {
        for (auto& request : requests) {
            if (request.original_prompt.empty()) continue;
            if (entries.size() == 64) entries.pop_front();
            entries.push_back({std::move(request.original_prompt), std::move(request.caches)});
        }
    }
};

Tensor PhiTinyMoEModel::forward_batch(const std::vector<Request*>& group, std::vector<int>& next) const {
    next.resize(group.size());
    std::vector<std::size_t> tokens, last_rows;
    std::vector<AttentionSpan> spans;
    for (const auto* request : group) {
        tokens.insert(tokens.end(), request->input.begin(), request->input.end());
        last_rows.push_back(tokens.size() - 1);
        spans.push_back({request->input.size(), nullptr});
    }

    if (cuda_ops::available() && tokens.size() <= mc26::MAX_POSITION_EMBEDDINGS) {
        constexpr auto width = mc26::HIDDEN_SIZE;
        cuda_ops::DeviceBuffer<float> hidden(tokens.size()*width), last(group.size()*width), norm(group.size()*width);
        tensor_ops::gather_device(TensorInput(embeddings_).device_data, embeddings_.size(0), width, tokens, hidden.get());
        // Pack metadata for all layers into one transfer before the first layer.
        // Each entry still points to the KV cache owned by that request and layer.
        std::vector<CacheRow> positions(layers_.size() * tokens.size());
        std::size_t longest = 0;
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            for (std::size_t r = 0; r < group.size(); ++r) spans[r].cache = &group[r]->caches[l];
            longest = std::max(longest, layer_ops::append_cache_rows(spans, positions.data() + l*tokens.size(), tokens.size()));
        }
        cuda_ops::DeviceBuffer<CacheRow> metadata(positions.size());
        metadata.upload(positions.data());
        const bool captured = tokens.size()==group.size() && DecodeGraphs::current &&
            DecodeGraphs::current->run(layers_,hidden.get(),metadata.get(),tokens.size(),longest);
        if (!captured) {
            for (std::size_t l = 0; l < layers_.size(); ++l)
                layers_[l].forward_device(hidden.get(),tokens.size(),metadata.get()+l*tokens.size(),longest);
        }
        tensor_ops::gather_device(hidden.get(), tokens.size(), width, last_rows, last.get());
        tensor_ops::norm_device(last.get(), final_norm_weight_, final_norm_bias_, norm.get(), group.size());
        Tensor logits({group.size(), mc26::VOCAB_SIZE});
        cuda_ops::DeviceBuffer<float> output(logits.size());
        lm_head_.forward_device(norm.get(), output.get(), group.size());
        cuda_ops::DeviceBuffer<int> sampled(group.size());
        tensor_ops::argmax_device(output.get(), mc26::VOCAB_SIZE, sampled.get(), group.size());
        output.download(logits.data());
        sampled.download(next.data());
        return logits;
    }
    Tensor hidden = tensor_ops::gather_rows(embeddings_, tokens);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        for (std::size_t r = 0; r < group.size(); ++r)
            spans[r].cache = group[r]->caches.empty() ? nullptr : &group[r]->caches[i];
        Tensor next;
        layers_[i].forward(hidden, next, spans);
        hidden = std::move(next);
    }
    Tensor last({group.size(), mc26::HIDDEN_SIZE});
    for (std::size_t r = 0; r < group.size(); ++r)
        std::copy_n(&hidden.at(last_rows[r], 0), mc26::HIDDEN_SIZE, &last.at(r, 0));
    Tensor normed(last.shape()), logits;
    tensor_ops::layer_norm(last, final_norm_weight_, final_norm_bias_, mc26::NORM_EPS, normed);
    lm_head_.forward(normed, logits);
    for (std::size_t r = 0; r < group.size(); ++r) {
        const float* row = logits.data() + r * mc26::VOCAB_SIZE;
        next[r] = std::max_element(row, row + mc26::VOCAB_SIZE) - row;
    }
    return logits;
}

void PhiTinyMoEModel::serve_remote(std::size_t steps) const {
    PrefixHistory history;
    const auto limit = batch_limit("MC_BATCH_SIZE", 1);
    for (;;) {
        auto inputs = receive_prompts();
        if (inputs.empty()) return;
        // Keep each send buffer alive until its transfer completes. This lets
        // later completions enter MPI while earlier logits are still in flight.
        const auto initial = inputs.size();
        struct Output { Tensor logits; std::vector<int> header; };
        std::deque<Output> outputs;
        std::vector<MPI_Request> pending;
        pending.reserve(2*initial);
        Refill refill;
        if (can_refill(initial, limit, steps)) refill = [](std::size_t free) {
            const int credit = static_cast<int>(std::min<std::size_t>(free, std::numeric_limits<int>::max()));
            MPI_Send(&credit, 1, MPI_INT, 0, credit_tag, MPI_COMM_WORLD);
            return credit ? receive_prompts(refill_tag) : std::vector<std::vector<int>>{};
        };
        decode_batch(std::move(inputs), steps, history, [&](std::size_t slot, Tensor&& output, std::vector<int>&& tokens) {
            const bool late = slot >= initial;
            tokens.insert(tokens.begin(), static_cast<int>(late ? slot-initial : slot));
            outputs.push_back({std::move(output), std::move(tokens)});
            const auto& result = outputs.back();
            const auto next = pending.size();
            pending.resize(next+2);
            MPI_Isend(result.header.data(), static_cast<int>(result.header.size()), MPI_INT, 0,
                      late ? late_tokens_tag : tokens_tag, MPI_COMM_WORLD, &pending[next]);
            MPI_Isend(result.logits.data(), static_cast<int>(result.logits.size()), MPI_FLOAT, 0,
                      late ? late_logits_tag : logits_tag, MPI_COMM_WORLD, &pending[next+1]);
        }, refill);
        MPI_Waitall(static_cast<int>(pending.size()), pending.data(), MPI_STATUSES_IGNORE);
    }
}

// Drain only arrivals visible through the course API. Idle workers take the
// highest priority first, then shorter prompts to reduce prefill service time.
struct PhiTinyMoEModel::ReadyQueue {
    struct Prompt {
        std::vector<int> tokens;
        std::size_t id;
    };
    // Negative priority sorts the most important requests first. Each bucket
    // preserves arrival order among requests of equal priority and length.
    std::map<std::pair<int, std::size_t>, std::deque<Prompt>> ready;
    std::mutex mutex;
    const int worker_count;
    std::atomic<int> busy{0};
    std::atomic<bool> local_decoding{false}, finished{false};

    explicit ReadyQueue(int workers) : worker_count(workers) {}

    bool urgent_window() const {
        return local_decoding.load(std::memory_order_acquire) &&
               busy.load(std::memory_order_relaxed) == worker_count;
    }

    bool take(std::size_t limit, std::vector<std::vector<int>>& inputs, std::vector<std::size_t>& ids,
              bool nonblocking = false, bool urgent_only = false) {
        inputs.clear();
        ids.clear();
        std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
        if (nonblocking) {
            if (!lock.try_lock()) return false;
        } else {
            lock.lock();
        }
        if (urgent_only && !urgent_window()) return false;
        const std::size_t pending = online_pending_requests();
        if (pending || (!nonblocking && ready.empty())) {
            std::vector<std::vector<int>> arrivals;
            std::vector<std::size_t> arriving_ids;
            std::vector<int> priorities;
            online_dequeue_requests(arrivals, arriving_ids, priorities, std::max(limit, pending));
            for (std::size_t i = 0; i < arrivals.size(); ++i)
                ready[{-priorities[i], arrivals[i].size()}].push_back({std::move(arrivals[i]), arriving_ids[i]});
        }
        std::size_t side_rows = 0;
        while (!ready.empty() && ids.size() < limit) {
            auto first = ready.begin();
            auto& bucket = first->second;
            if (urgent_only) {
                const auto length = bucket.front().tokens.size();
                // Keep this lane on the stream-aware packed GPU path, including long custom prompts.
                if (-first->first.first < 5 || length > mc26::MAX_POSITION_EMBEDDINGS - side_rows) break;
                side_rows += length;
            }
            ids.push_back(bucket.front().id);
            inputs.push_back(std::move(bucket.front().tokens));
            bucket.pop_front();
            if (bucket.empty()) ready.erase(first);
        }
        return !ids.empty();
    }
};

void PhiTinyMoEModel::serve_queue(ReadyQueue& queue, int worker, std::size_t steps, std::size_t limit) const {
    PrefixHistory history;
    std::vector<std::vector<int>> inputs;
    std::vector<std::size_t> ids;
    while (queue.take(limit, inputs, ids)) {
        struct Occupied {
            std::atomic<int>& count;
            explicit Occupied(std::atomic<int>& n) : count(n) { count.fetch_add(1, std::memory_order_relaxed); }
            ~Occupied() { count.fetch_sub(1, std::memory_order_relaxed); }
        } occupied(queue.busy);
        const bool may_refill = can_refill(inputs.size(), limit, steps);
        if (worker == 0) {
            Refill refill;
            if (may_refill) refill = [&](std::size_t free) {
                std::vector<std::vector<int>> incoming;
                std::vector<std::size_t> late_ids;
                if (free && queue.take(free, incoming, late_ids, true))
                    ids.insert(ids.end(), late_ids.begin(), late_ids.end());
                return incoming;
            };
            decode_batch(std::move(inputs), steps, history, [&](std::size_t slot, Tensor&& logits, std::vector<int>&& tokens) {
                submit_result(ids[slot], std::move(logits), std::move(tokens));
            }, refill, &queue.local_decoding);
        } else {
            send_prompts(worker, inputs);
            // Original results may arrive before or after the credit. Receive the two streams independently.
            std::future<void> extra;
            if (may_refill) extra = std::async(std::launch::async, [&] {
                int credit = 0;
                MPI_Recv(&credit, 1, MPI_INT, worker, credit_tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (!credit) return;
                std::vector<std::vector<int>> incoming;
                std::vector<std::size_t> late_ids;
                queue.take(credit, incoming, late_ids, true);
                send_prompts(worker, incoming, refill_tag);
                receive_results(worker, late_ids, steps, late_tokens_tag, late_logits_tag);
            });
            receive_results(worker, ids, steps);
            if (extra.valid()) extra.get();
        }
    }
    if (worker != 0) send_prompts(worker, {});
}

void PhiTinyMoEModel::serve_urgent(ReadyQueue& queue, int device, std::size_t steps, std::size_t limit) const {
    cuda_ops::check(cudaSetDevice(device), "bind urgent lane");
    struct Lane {
        cudaStream_t stream{};
        Lane() { cuda_ops::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create urgent stream"); }
        ~Lane() { cudaStreamDestroy(stream); }
    } lane;
    // Each lane owns graph plans, scratch and prefix history. Only the model weights are shared.
    cuda_ops::ScratchFrame frame(nullptr, 0, lane.stream);
    DecodeGraphs graphs(limit);
    PrefixHistory history;
    std::vector<std::vector<int>> inputs;
    std::vector<std::size_t> ids;
    while (!queue.finished.load(std::memory_order_acquire)) {
        if (queue.urgent_window() && queue.take(std::min<std::size_t>(limit, 2), inputs, ids, true, true)) {
            decode_batch(std::move(inputs), steps, history, [&](std::size_t slot, Tensor&& out, std::vector<int>&& tokens) {
                submit_result(ids[slot], std::move(out), std::move(tokens));
            });
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(250));
        }
    }
}

void PhiTinyMoEModel::generate_decode(std::size_t max_new_tokens) const {
    if (!max_new_tokens) throw std::invalid_argument("max_new_tokens must be positive");
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const auto limit = batch_limit("MC_BATCH_SIZE", 1);
    DecodeGraphs graphs(limit);
    if (rank != 0) return serve_remote(max_new_tokens);

    ReadyQueue queue(size);
    std::future<void> urgent;
    if (cuda_ops::available()) {
        int device;
        cuda_ops::check(cudaGetDevice(&device), "identify urgent GPU");
        urgent = std::async(std::launch::async, &PhiTinyMoEModel::serve_urgent,
                            this, std::ref(queue), device, max_new_tokens, limit);
    }
    std::vector<std::future<void>> dispatchers;
    struct Stop {
        std::atomic<bool>& flag;
        ~Stop() { flag.store(true, std::memory_order_release); }
    } stop{queue.finished};
    for (int peer = 1; peer < size; ++peer)
        dispatchers.emplace_back(std::async(std::launch::async, &PhiTinyMoEModel::serve_queue,
                                            this, std::ref(queue), peer, max_new_tokens, limit));
    serve_queue(queue, 0, max_new_tokens, limit);
    for (auto& dispatcher : dispatchers) dispatcher.get();
    queue.finished.store(true, std::memory_order_release);
    if (urgent.valid()) urgent.get();
}

void PhiTinyMoEModel::decode_batch(std::vector<std::vector<int>> inputs, std::size_t steps,
                                   PrefixHistory& history, const Completion& complete, const Refill& refill,
                                   std::atomic<bool>* decoding) const {
    const auto prefill_limit = batch_limit("MC_PREFILL_BATCH", 1);
    // Both waves own their requests until completion. Active pointers survive late admission.
    std::array<std::vector<Request>, 2> waves;
    std::vector<Request*> active;
    std::size_t next_slot = 0;
    auto add = [&](std::vector<std::vector<int>> incoming, bool initial) {
        if (incoming.empty()) return;
        auto& wave = waves[initial ? 0 : 1];
        wave.reserve(incoming.size());
        std::size_t packed_rows = active.size();
        for (auto& input : incoming) {
            packed_rows += input.size();
            auto caches = make_request_caches(input.size(), steps, layers_.size());
            wave.push_back({next_slot++, std::move(input), std::move(caches),
                            Tensor({1, steps, mc26::VOCAB_SIZE}), {}, {}});
        }
        if (initial || packed_rows <= mc26::MAX_POSITION_EMBEDDINGS)
            history.prepare(wave, initial ? prefill_limit : wave.size(), steps);
        for (auto& request : wave) active.push_back(&request);
    };
    add(std::move(inputs), true);
    bool contacted = false;
    for (std::size_t step = 0; !active.empty(); ++step) {
        if (refill && step == refill_step) {
            contacted = true;
            const auto free = batch_limit("MC_BATCH_SIZE", 1) - active.size();
            add(refill(std::min(free, prefill_limit)), false);
        }
        const auto group_limit = step == 0 ? prefill_limit : active.size();
        std::vector<Request*> continuing;
        for (std::size_t first = 0; first < active.size();) {
            const auto count = std::min(group_limit, active.size() - first);
            std::vector<Request*> group(active.begin() + first, active.begin() + first + count);
            std::vector<int> sampled;
            const bool pure_decode = decoding && std::all_of(group.begin(), group.end(),
                [](const Request* r) { return !r->generated.empty() && r->input.size() == 1; });
            if (pure_decode) decoding->store(true, std::memory_order_release);
            Tensor logits = forward_batch(group, sampled);
            if (pure_decode) decoding->store(false, std::memory_order_release);
            for (std::size_t r = 0; r < group.size(); ++r) {
                auto& req = *group[r];
                const int next = sampled[r];
                std::copy_n(&logits.at(r, 0), mc26::VOCAB_SIZE, &req.logits.at(0, req.generated.size(), 0));
                req.generated.push_back(next);
                if (next == mc26::EOS_TOKEN_ID || req.generated.size() == steps) {
                    complete(req.slot, std::move(req.logits), std::move(req.generated));
                } else {
                    if (req.caches.empty()) req.input.push_back(next);
                    else req.input.assign(1, next);
                    continuing.push_back(&req);
                }
            }
            first += count;
        }
        active = std::move(continuing);
    }
    if (refill && !contacted) refill(0);
    for (auto& wave : waves) history.remember(wave);
}
