// This driver uses private model hooks only in a disposable source copy.
#include "model.cu"
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {
using Prompt = std::vector<int>;
std::vector<Prompt> schedule;
std::vector<Tensor> logits;
std::vector<Prompt> outputs;
std::size_t cursor;
int first_wave = 0;
std::FILE* raw_logits = nullptr;

Prompt make_prompt(int salt, int len) {
    Prompt p(len, 17);
    for (int j=1;j<len;++j) p[j]=100+((salt*29+j*13)%6300);
    return p;
}

uint64_t fingerprint(const void* data, size_t bytes) {
    uint64_t hash=14695981039346656037ull;
    auto x=static_cast<const unsigned char*>(data);
    for (size_t i=0;i<bytes;++i) hash=(hash^x[i])*1099511628211ull;
    return hash;
}

void run(PhiTinyMoEModel& model, int label, int salt, int count, int rows, int byte) {
    schedule.clear();
    for (int i=0;i<count;++i) schedule.push_back(make_prompt(salt+i, rows+(i%2)));
    cursor=0;
    logits.clear(); logits.resize(count);
    outputs.clear(); outputs.resize(count);
    first_wave=1;
#ifdef CHECK_RECORDED
    model.graphs_->poison(byte);
#endif
    const auto old_launches=fixture_launches;
    model.generate_decode(8);
    if (old_launches==fixture_launches || cursor!=size_t(count) || first_wave)
        throw std::runtime_error("missing graph replay, dequeue or first-wave verification");
    for (int i=0;i<count;++i) {
        const auto& t=logits[i];
        if (outputs[i].empty() || outputs[i].size()>8 || t.size()!=8*mc26::VOCAB_SIZE)
            throw std::runtime_error("bad captured output size");
        auto tail=outputs[i].size()*mc26::VOCAB_SIZE;
        for (size_t j=0;j<t.size();++j) {
            if (!std::isfinite(t[j]) || (j>=tail && t[j]!=0))
                throw std::runtime_error("unwritten or stale logit");
        }
        if (std::fwrite(t.data(),sizeof(float),t.size(),raw_logits)!=t.size())
            throw std::runtime_error("cannot write diagnostic logits");
        std::printf("output %d %d %zu %016llx %016llx", label,i,outputs[i].size(),
                    (unsigned long long)fingerprint(outputs[i].data(),outputs[i].size()*sizeof(int)),
                    (unsigned long long)fingerprint(t.data(),t.size()*sizeof(float)));
        for (const auto token:outputs[i]) std::printf(" %d",token);
        std::puts("");
    }
    std::fprintf(stderr,"case %d requests %d graph launches %zu\n",label,count,fixture_launches-old_launches);
}
}

std::size_t online_pending_requests() { return schedule.size()-cursor; }
std::size_t online_dequeue_requests(std::vector<Prompt>& prompts,std::vector<std::size_t>& ids,
                                    std::vector<int>& priorities,std::size_t limit) {
    while (cursor<schedule.size() && prompts.size()<limit) {
        ids.push_back(cursor); priorities.push_back(1); prompts.push_back(schedule[cursor++]);
    }
    return ids.size();
}
void online_submit_output(const std::vector<std::size_t>& ids, Tensor&& t, std::vector<Prompt>&& seqs) {
    logits.at(ids.at(0))=std::move(t);
    outputs.at(ids[0])=std::move(seqs.at(0));
}
void fixture_first_wave(std::size_t restored, bool last) {
    if (first_wave && restored) throw std::runtime_error("prefix restored from previous invocation");
    if (last) first_wave=0;
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    if (argc!=2 || !(raw_logits=std::fopen(argv[1],"wb")))
        throw std::runtime_error("expected diagnostic output file");
    {
        setenv("MC_BATCH_SIZE","16",1); setenv("MC_PREFILL_BATCH","16",1);
        setenv("MC_PREFIX_CACHE","fifo",1);
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        if (fixture_launches) throw std::runtime_error("graph replay before invocation");
#ifdef CHECK_RECORDED
        if (fixture_graphs!=16) throw std::runtime_error("expected all sixteen bounded shapes");
        std::fprintf(stderr,"constructor recorded %zu graphs, %zu kernel nodes, %zu replays\n",
                     fixture_graphs,fixture_nodes,fixture_launches);
#endif
        run(model,1,451,3,4,0xff);
        run(model,2,941,16,4,0xa5);
        run(model,3,1321,5,61,0xff);
        run(model,1,451,3,4,0x5a);
        run(model,2,941,16,4,0xff);
    }
    if (std::fclose(raw_logits)!=0) throw std::runtime_error("failed to close diagnostic output");
    MPI_Finalize();
    return 0;
}
