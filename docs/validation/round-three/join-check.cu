// Supply online arrivals through the public interface of a separate test executable.
#include "model.cu"
#include <atomic>
#include <cmath>
#include <cstdio>

namespace {
using Tokens=std::vector<int>;
struct Result { Tensor logits; Tokens tokens; };
std::vector<Result> outputs;
std::vector<Tokens> prompts;
std::mutex arrivals_mutex;
std::size_t cursor;
std::atomic<int> joined{0};
bool all_eos;
}

std::size_t online_pending_requests() {
    std::lock_guard<std::mutex> lock(arrivals_mutex);
    return prompts.size()-cursor;
}
std::size_t online_dequeue_requests(std::vector<Tokens>& inputs,std::vector<std::size_t>& ids,
                                    std::vector<int>& priorities,std::size_t limit) {
    std::lock_guard<std::mutex> lock(arrivals_mutex);
    if (!limit || cursor==prompts.size()) return 0;
    inputs.push_back(prompts[cursor]);
    priorities.push_back(1);
    ids.push_back(cursor++);
    return 1;
}
void online_submit_output(const std::vector<std::size_t>& ids,Tensor&& logits,std::vector<Tokens>&& tokens) {
    outputs.at(ids.at(0))={std::move(logits),std::move(tokens.at(0))};
}
int join_test_sample(int sampled,int marker,std::size_t step) {
    return all_eos || (marker%3==0 && step==1) ? mc26::EOS_TOKEN_ID : sampled;
}
void join_test_count(int count) { joined+=count; }

int main(int argc,char** argv) {
    int support=0,rank=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_MULTIPLE,&support);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    if (support<MPI_THREAD_MULTIPLE) MPI_Abort(MPI_COMM_WORLD,2);
    setenv("MC_BATCH_SIZE","4",1); setenv("MC_PREFILL_BATCH","4",1);
    PhiTinyMoEModel model("/mc/project-data/model.bin");
    for (int i=0;i<24;++i) prompts.push_back({31,17,41+i%4,200+i});
    auto run=[&](bool admit) {
        if (admit) unsetenv("MC_TEST_DISABLE_JOIN"); else setenv("MC_TEST_DISABLE_JOIN","1",1);
        setenv("MC_PREFIX_CACHE",admit ? "fifo" : "off",1);
        outputs.clear(); outputs.resize(prompts.size()); cursor=0; joined=0;
        MPI_Barrier(MPI_COMM_WORLD);
        model.generate_decode(8);
        MPI_Barrier(MPI_COMM_WORLD);
        return std::move(outputs);
    };
    for (bool early : {false,true}) {
        all_eos=early;
        auto control=run(false);
        auto trial=run(true);
        if (rank) continue;
        double worst=0;
        for (std::size_t r=0;r<trial.size();++r) {
            const auto& t=trial[r]; const auto& c=control[r];
            if (t.tokens.empty() || t.tokens!=c.tokens || c.logits.shape()!=t.logits.shape())
                MPI_Abort(MPI_COMM_WORLD,3);
            if ((early && t.tokens.size()!=1) || (!early && prompts[r].back()%3==0 && t.tokens.size()!=2))
                MPI_Abort(MPI_COMM_WORLD,4);
            for (std::size_t i=0;i<t.logits.size();++i) {
                const double a=t.logits[i],b=c.logits[i];
                if (!std::isfinite(a) || !std::isfinite(b)) MPI_Abort(MPI_COMM_WORLD,5);
                worst=std::max(worst,std::abs(a-b)/(1+std::abs(b)));
            }
        }
        std::printf("all_early=%d join_count=%d worst_logit_error=%.8g\n",early,int(joined),worst);
        if (worst>0.01 || (!early && !joined) || (early && joined)) MPI_Abort(MPI_COMM_WORLD,6);
    }
    MPI_Finalize();
}
