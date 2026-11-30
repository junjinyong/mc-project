// Diagnostic only. Specify any public input row. All model objects are unmodified.
#include "model.h"
#include "online_env.h"
#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace {
using Prompt = std::vector<int>;
struct Request { std::size_t id; int priority; Prompt prompt; };
using Wave = std::vector<Request>;
std::vector<Wave> waves;
std::size_t wave;
bool reported;
void read(std::istream& in, void* out, std::size_t bytes) {
    if (!in.read(static_cast<char*>(out),bytes)) throw std::runtime_error("truncated input");
}
std::vector<Prompt> dataset() {
    std::ifstream in("/mc/project-data/inputs.bin",std::ios::binary);
    std::uint32_t n, maxlen;
    read(in,&n,4); read(in,&maxlen,4);
    std::vector<Prompt> result(n);
    for (auto& p:result) {
        std::uint32_t len; read(in,&len,4);
        if (!len || len>maxlen) throw std::runtime_error("bad prompt length");
        p.resize(len); read(in,p.data(),4*len);
    }
    return result;
}
struct Shape { int peers, length, priority; };
}
std::size_t online_pending_requests() { return wave<waves.size()?waves[wave].size():0; }
std::size_t online_dequeue_requests(std::vector<Prompt>& prompts,std::vector<std::size_t>& ids,
                                    std::vector<int>& priorities,std::size_t limit) {
    if (wave==waves.size()) return 0;
    if (waves[wave].size()>limit) throw std::runtime_error("wave overflow");
    for (const auto& r:waves[wave++]) {
        prompts.push_back(r.prompt);
        ids.push_back(r.id);
        priorities.push_back(r.priority);
    }
    return ids.size();
}
void online_submit_output(const std::vector<std::size_t>& ids,Tensor&& t,std::vector<Prompt>&& generated) {
    if (ids.at(0)!=0) return;
    if (reported || generated[0].size()!=1) throw std::runtime_error("invalid target output");
    reported=true;
    const float* values=t.data();
    std::vector<int> tokens(t.size(2));
    std::iota(tokens.begin(),tokens.end(),0);
    std::partial_sort(tokens.begin(),tokens.begin()+3,tokens.end(),[&](int a,int b){return values[a]>values[b];});
    if (tokens.front()!=generated[0].front()) throw std::runtime_error("argmax mismatch");
    std::uint64_t hash=14695981039346656037ull;
    auto bytes=reinterpret_cast<const unsigned char*>(values);
    for (std::size_t j=0;j<tokens.size()*sizeof(float);++j) hash=(hash^bytes[j])*1099511628211ull;
    for (int i=0;i<3;++i) std::printf("\t%d\t%.8f",tokens[i],values[tokens[i]]);
    std::printf("\t%016llx\n",static_cast<unsigned long long>(hash));
}
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    if (argc!=2) throw std::runtime_error("supply a diagnostic dataset row");
    const auto data=dataset();
    const int row=std::stoi(argv[1]);
    const auto& target=data.at(row);
    setenv("MC_BATCH_SIZE","16",1); setenv("MC_PREFILL_BATCH","16",1); setenv("MC_PREFIX_CACHE","fifo",1);
    {
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        for (int prefix:{0,1,2,3}) for (bool group_source:{false,true}) {
            if (!prefix && group_source) continue;
            for (const Shape sh:std::vector<Shape>{{0,0,2},{1,1,2},{2,1,2},{8,1,2},{15,1,2},{1,16,2},{7,16,2},{15,16,2},{15,31,2},{15,0,0},{15,0,2}}) {
                waves.clear(); wave=0; reported=false;
                if (prefix) {
                    Prompt earlier(target.begin(),target.begin()+prefix);
                    earlier.push_back((target.at(prefix)+7)%32000);
                    earlier.resize(16,19);
                    Wave first{{30,1,earlier}};
                    if (group_source) for (int i=0;i<15;++i)
                        first.push_back({std::size_t(40+i),1,Prompt(16,100+i)});
                    waves.push_back(std::move(first));
                }
                Wave current{{0,sh.priority,target}};
                for (int i=0;i<sh.peers;++i) {
                    const auto& sibling=data.at((row+i*43+17)%data.size());
                    auto p=sh.length?Prompt(sh.length,137+i):sibling;
                    current.push_back({std::size_t(i+1),1,std::move(p)});
                }
                waves.push_back(std::move(current));
                std::printf("case\t%d\t%d\t%d\t%d\t%d",prefix,group_source,sh.peers,sh.length,sh.priority);
                model.generate_decode(1);
                if (!reported || wave!=waves.size()) throw std::runtime_error("missing request");
            }
        }
    }
    MPI_Finalize();
}
