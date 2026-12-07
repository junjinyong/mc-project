#pragma once
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <nmmintrin.h>

// Diagnostic copy only. Record bounded host metadata in RAM until inference ends.
namespace diag {
struct Event { char kind; int batch, slot, a, b; std::uint64_t key, value; };
struct Result { int id; std::vector<int> tokens; std::uint64_t sum; int first,second; float a,b; };
inline int rank = 0, batch = -1, forward = -1;
inline std::vector<Event> ev;
inline std::vector<std::pair<int,std::vector<int>>> input_rows;
inline std::vector<Result> outputs;
inline std::vector<float> first_logits;
inline std::mutex result_lock;
inline std::vector<std::array<int,4>> assignments;
inline void mapping(int worker,int ordinal,int first,const std::vector<std::size_t>& ids) {
    std::lock_guard<std::mutex> guard(result_lock);
    for(std::size_t j=0;j<ids.size();++j) assignments.push_back({worker,ordinal,first+int(j),int(ids[j])});
}
inline bool replaying = false;
inline std::string path(const char* file) {
    return std::string(std::getenv("MC_DIAG_DIR")) + "/" + std::to_string(rank) + "-" + file;
}
inline std::uint64_t prompt_key(const std::vector<int>& p) {
    std::uint64_t h = 14695981039346656037ull;
    for (int x : p) h = (h ^ static_cast<unsigned>(x)) * 1099511628211ull;
    return h;
}
inline std::uint64_t checksum(const float* row, std::size_t size) {
    std::uint64_t h = 0;
    for (std::size_t i = 0; i + 1 < size; i += 2) {
        std::uint64_t pair;
        std::memcpy(&pair, row + i, sizeof(pair));
        h = _mm_crc32_u64(h, pair);
    }
    if (size % 2) {
        std::uint32_t bits;
        std::memcpy(&bits, row + size - 1, sizeof(bits));
        h = _mm_crc32_u32(h, bits);
    }
    return h;
}
inline void event(char kind, int slot, int a, int b, std::uint64_t key=0, std::uint64_t value=0) {
    ev.push_back({kind,batch,slot,a,b,key,value});
}
inline void output(int id, const Tensor& logits, const std::vector<int>& tokens, bool root) {
    const float* row = logits.data();
    const auto n = logits.size(2);
    int first=0,second=1;
    if (row[second]>row[first]) std::swap(first,second);
    for (std::size_t i=2;i<n;++i) {
        if (row[i]>row[first]) { second=first; first=int(i); }
        else if (row[i]>row[second]) second=int(i);
    }
    Result r{id,tokens,checksum(row,n),first,second,row[first],row[second]};
    if (root) {
        std::lock_guard<std::mutex> guard(result_lock);
        if (!first_logits.empty()) {
            if (id<0 || (std::size_t(id)+1)*n>first_logits.size()) throw std::runtime_error("diagnostic id");
            std::memcpy(first_logits.data()+std::size_t(id)*n,row,n*sizeof(float));
        }
        outputs.push_back(std::move(r));
    } else {
        event('W',id,first,second,r.sum,prompt_key(tokens));
    }
}
inline void setup() {
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    ev.reserve(64000); outputs.reserve(1024); input_rows.reserve(1024);
    if (!rank && std::getenv("MC_DIAG_RAW") && !replaying)
        first_logits.resize(1024ul*mc26::VOCAB_SIZE);
}
inline std::FILE* open(const char* name, const char* mode="w") {
    auto* f=std::fopen(path(name).c_str(),mode);
    if (!f) throw std::runtime_error("cannot create diagnostic " + path(name));
    return f;
}
void routes_to_file(const std::string&);
inline void flush() {
    auto* f=open("events.txt");
    for (const auto& x:ev) std::fprintf(f,"%c %d %d %d %d %llu %llu\n",x.kind,x.batch,x.slot,x.a,x.b,
        (unsigned long long)x.key,(unsigned long long)x.value);
    std::fclose(f);
    f=open("assignments.txt");
    for(const auto& x:assignments) std::fprintf(f,"%d %d %d %d\n",x[0],x[1],x[2],x[3]);
    std::fclose(f);
    f=open("inputs.txt");
    for (const auto& x:input_rows) {
        std::fprintf(f,"%d",x.first);
        for (auto v:x.second) std::fprintf(f," %d",v);
        std::fputc('\n',f);
    }
    std::fclose(f);
    f=open("results.txt");
    for (const auto& x:outputs) {
        std::fprintf(f,"%d %llu %d %d %.9g %.9g",x.id,(unsigned long long)x.sum,x.first,x.second,x.a,x.b);
        for (auto tok:x.tokens) std::fprintf(f," %d",tok);
        std::fputc('\n',f);
    }
    std::fclose(f);
    if (!first_logits.empty()) {
        f=open("first.bin","wb");
        auto written=std::fwrite(first_logits.data(),sizeof(float),first_logits.size(),f);
        if (written!=first_logits.size()) throw std::runtime_error("incomplete first logit rows");
        std::fclose(f);
    }
    routes_to_file(path("routes.bin"));
}
}
