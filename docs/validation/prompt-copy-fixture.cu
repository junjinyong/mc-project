// Synthetic sampling is confined to this diagnostic binary. Both arms run the real model.
#include "model.cu"
#include <cmath>
#include <cstdio>

using Model = PhiTinyMoEModel;
using Tokens = std::vector<int>;
namespace {
const int eos = mc26::EOS_TOKEN_ID;
const std::vector<Tokens> prompts{
    {11,12,13,14,15,16,17,18}, {21,22,23,24,25}, {31,32,33,34},
    {41,42,eos,44}, {51,52,53}, {61,62,63}, {71,72,71,73,74}, {81}
};
const std::vector<Tokens> outputs{
    {11,12,13,14,15,16,17,18}, {21,99,21,22,97,24,25,96}, {31,32,99,31,32,33,97,96},
    {41,42,eos}, {eos}, {61,eos}, {71,73,74,71,72,71,73,74}, {81,87,88,89,90,91,92,93}
};
struct Result { Tokens tokens; Tensor logits; };
std::size_t full, partial, miss, early, restored;
void require(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
}

int fixture_token(std::size_t slot, std::size_t generated) { return outputs.at(slot).at(generated); }
void fixture_step(std::size_t slot, std::size_t generated, std::size_t cache_length,
                  std::size_t positions, std::size_t used) {
    require(cache_length == prompts.at(slot).size() + generated - 1, "committed KV length");
    if (positions == 3) {
        full += used == 3;
        partial += used == 2;
        miss += used == 1;
    }
    early += positions > used && outputs[slot][generated - 1] == eos;
}
void fixture_restored(std::size_t rows) { restored += rows; }

std::size_t online_pending_requests() { throw std::logic_error("unexpected scheduler call"); }
std::size_t online_dequeue_requests(std::vector<Tokens>&, std::vector<std::size_t>&,
                                    std::vector<int>&, std::size_t) { throw std::logic_error("unexpected dequeue"); }
void online_submit_output(const std::vector<std::size_t>&, Tensor&&, std::vector<Tokens>&&) {
    throw std::logic_error("unexpected submit");
}

int main(int argc, char** argv) {
    MPI_Init(&argc,&argv);
    {
        setenv("MC_PREFIX_CACHE","fifo",1);
        setenv("MC_PREFILL_BATCH","8",1);
        Model model("/mc/project-data/model.bin");
        auto run = [&](const char* mode) {
            setenv("MC_PROMPT_COPY",mode,1);
            Model::PrefixHistory fifo;
            std::vector<Result> result;
            for (int repeat=0; repeat<2; ++repeat) {
                std::vector<Result> wave(prompts.size());
                model.decode_batch(prompts,8,fifo,[&](std::size_t i, Tensor&& logits, Tokens&& tokens) {
                    require(tokens == outputs.at(i),"committed tokens or EOS");
                    wave.at(i) = {std::move(tokens),std::move(logits)};
                });
                for (auto& r : wave) {
                    require(!r.tokens.empty(),"missing completion");
                    result.push_back(std::move(r));
                }
            }
            return result;
        };
        const auto control=run("0");
        full=partial=miss=early=restored=0;
        const auto candidate=run("2");
        double worst=0;
        for (std::size_t i=0; i<control.size(); ++i) {
            const auto& a=control[i];
            const auto& b=candidate.at(i);
            require(a.tokens==b.tokens && a.logits.shape()==b.logits.shape(),"output shape");
            for (std::size_t j=0; j<a.tokens.size()*mc26::VOCAB_SIZE; ++j) {
                const double ref=a.logits[j], value=b.logits[j];
                require(std::isfinite(ref) && std::isfinite(value),"nonfinite logit");
                worst=std::max(worst,std::abs(value-ref)/(1.0+std::abs(ref)));
            }
        }
        require(full && partial && miss && early && restored,"missing verification or cache case");
        require(worst < 0.01,"divergent committed logits");
        std::printf("PASS full=%zu partial=%zu miss=%zu rejected_at_eos=%zu restored_rows=%zu max_normalized_logit_error=%.8g\n",
                    full,partial,miss,early,restored,worst);
    }
    MPI_Finalize();
}
