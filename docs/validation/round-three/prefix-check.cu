// Compile against an isolated source copy with the model internals exposed.
#include "model.cu"
#include <cassert>
#include <cmath>
#include <cstdio>

using Model = PhiTinyMoEModel;
using History = Model::PrefixHistory;
using Request = Model::Request;
using Prompt = std::vector<int>;

namespace {
std::vector<Prompt> schedule;
std::size_t cursor;
struct Result { Tensor logits; Prompt tokens; };
std::vector<Result> received;
std::size_t observed, hits;
void check(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }

Request request(Prompt prompt) {
    const auto capacity = prompt.size() + 7;
    std::vector<KVCache> caches;
    caches.emplace_back(capacity);
    return {0, std::move(prompt), std::move(caches), Tensor{}, {}, {}};
}

std::size_t exercise(History& history, Prompt prompt, std::size_t expected) {
    std::vector<Request> batch;
    batch.push_back(request(prompt));
    history.prepare(batch, 1, 8);
    auto& req = batch.front();
    const auto used = req.caches.front().size();
    check(used == expected && req.input == Prompt(prompt.begin()+used,prompt.end()), "wrong prefix");
    constexpr auto width = mc26::HEAD_DIM * mc26::NUM_KV_HEADS;
    const auto row = req.caches.front().append_device(prompt.size()-used);
    std::vector<float> keys(prompt.size()*width), values(keys.size());
    if (used) {
        cuda_ops::check(cudaMemcpy(keys.data(), row.keys, used*width*sizeof(float), cudaMemcpyDeviceToHost), "read keys");
        cuda_ops::check(cudaMemcpy(values.data(), row.values, used*width*sizeof(float), cudaMemcpyDeviceToHost), "read values");
        for (std::size_t i=0; i<used*width; ++i)
            check(keys[i] == prompt[i/width] && values[i] == -keys[i], "KV content mismatch");
    }
    for (std::size_t i=used*width; i<keys.size(); ++i) {
        keys[i] = prompt[i/width];
        values[i] = -keys[i];
    }
    cuda_ops::check(cudaMemcpy(row.keys,keys.data(),keys.size()*sizeof(float),cudaMemcpyHostToDevice),"test keys");
    cuda_ops::check(cudaMemcpy(row.values,values.data(),values.size()*sizeof(float),cudaMemcpyHostToDevice),"test values");
    history.remember(batch);
    return used;
}

void test_policy(const char* name) {
    setenv("MC_PREFIX_CACHE", name, 1);
    History history;
    exercise(history, {1,2,3,4}, 0);
    exercise(history, {1,2,9,4}, 2);
    exercise(history, {1,2,3,4}, 3);
    exercise(history, {1,7,3,4}, 1);
    exercise(history, {8,2,3,4}, 0);
    exercise(history, {1}, 0);
    exercise(history, Prompt(32,77), 0);
    exercise(history, Prompt(32,77), 31);
    exercise(history, Prompt(33,77), 0);
    History fresh;
    exercise(fresh, {1,2,3,4}, 0);
    History eviction;
    for (int i=0; i<64; ++i) exercise(eviction, {i+10, 2, 3}, 0);
    exercise(eviction, {10,2,5}, 2);
    exercise(eviction, {10,2,3,4}, std::string(name)=="lru" ? 3 : 2);
    check(eviction.entries.size() == 64, "history size");
    std::vector<Request> no_device;
    no_device.push_back({0,{10,2,3},{},Tensor{}, {}, {}});
    eviction.prepare(no_device,1,8);
    check(no_device.front().input == Prompt({10,2,3}) && no_device.front().original_prompt.empty(),
          "fallback must preserve complete input");
    std::vector<Request> long_generation;
    long_generation.push_back(request({10,2,3}));
    eviction.prepare(long_generation, 1, mc26::MAX_DECODE_TOKENS + 1);
    check(long_generation.front().caches.front().size() == 0, "unsupported generation used cached KV");
    std::vector<Request> oversized;
    while (oversized.size() * 32 <= mc26::MAX_POSITION_EMBEDDINGS)
        oversized.push_back(request(Prompt(32,77)));
    history.prepare(oversized, oversized.size(), 8);
    for (const auto& r : oversized)
        check(r.caches.front().size() == 0 && r.original_prompt.empty(), "oversized packed prefill used cache");
}
}

std::size_t online_pending_requests() { return schedule.size()-cursor; }
std::size_t online_dequeue_requests(std::vector<Prompt>& items, std::vector<std::size_t>& ids,
                                    std::vector<int>& priorities, std::size_t max) {
    // Deliver at most one microbatch at a time through the public API.
    while (cursor < schedule.size() && items.size() < std::min<std::size_t>(2,max)) {
        ids.push_back(cursor);
        priorities.push_back(1);
        items.push_back(schedule[cursor++]);
    }
    return ids.size();
}
void online_submit_output(const std::vector<std::size_t>& ids, Tensor&& logits, std::vector<Prompt>&& tokens) {
    received.at(ids.at(0)) = {std::move(logits),std::move(tokens.at(0))};
}

// A deterministic early EOS in the fixture exercises the real completion path.
int prefix_test_token(int token, std::size_t slot, std::size_t step) {
    return slot==0 && step==1 ? mc26::EOS_TOKEN_ID : token;
}
void prefix_test_observe(std::size_t rows) {
    if (observed++ < 2) check(rows==0,"history leaked across invocation or within the first batch");
    hits += rows>0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    test_policy("fifo");
    test_policy("lru");
#ifdef PREFIX_CLOCK_CHECK
    test_policy("clock");
#endif
    setenv("MC_BATCH_SIZE","2",1);
    setenv("MC_PREFILL_BATCH","2",1);
    Model model("/mc/project-data/model.bin");
    schedule={{17,41,399,12},{32,33,34},{17,41,399,12},{17,41,7,12},
              {17,11,7,12},{32,33,34},{17,41,399,12,9},{17}};
    auto run = [&](const char* policy) {
        setenv("MC_PREFIX_CACHE",policy,1);
        cursor=observed=hits=0; received.clear(); received.resize(schedule.size());
        model.generate_decode(8);
        check(observed==schedule.size() && (std::string(policy)=="off" ? hits==0 : hits>0),
              "expected restored rows on later batches");
        return std::move(received);
    };
    const auto control=run("off");
    std::vector<const char*> policies{"fifo","fifo","lru"};
#ifdef PREFIX_CLOCK_CHECK
    policies.push_back("clock");
#endif
    for (const char* policy : policies) {
        const auto result=run(policy);
        double worst=0;
        for (std::size_t r=0; r<result.size(); ++r) {
            check(result[r].tokens==control[r].tokens && !result[r].tokens.empty(),"token IDs");
            check(result[r].logits.shape()==control[r].logits.shape(),"output shape");
            for (std::size_t i=0; i<result[r].logits.size(); ++i) {
                const double ref=control[r].logits[i], test=result[r].logits[i];
                check(std::isfinite(test),"nonfinite logit");
                worst=std::max(worst,std::abs(test-ref)/(1+std::abs(ref)));
            }
        }
        check(result[1].tokens.size()==2 && result[1].tokens.back()==mc26::EOS_TOKEN_ID, "EOS");
        std::printf("%s max normalized logit error %.8g\n",policy,worst);
        check(worst<0.01,"logit difference");
    }
    MPI_Finalize();
}
