#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace host_history {
constexpr int max_requests=1024, max_slots=16, max_tokens=8, max_context=4096;
struct Span { int offset, size; };
struct Row { int batch, slot, initial, restored, n; Span prompt, source; int output[max_tokens]; };
struct Mapping { int rank, batch, slot, n, returned; int prompt[max_context], output[max_tokens]; };
inline Row rows[max_requests]{};
inline Mapping assignments[max_requests]{};
inline int words[2*max_requests*max_context]{};
inline int count=0, position=0, batch=-1, rank=-1, slots[max_slots]{};
inline char directory[4096];

inline Span save(const std::vector<int>& a) {
    if (size_t(position)+a.size()>sizeof(words)/sizeof(words[0])) throw std::runtime_error("host history words");
    Span s{position,int(a.size())};
    std::memcpy(words+position,a.data(),a.size()*sizeof(int)); position+=s.size;
    return s;
}
inline void add(int slot,bool initial,const std::vector<int>& prompt) {
    if (count==max_requests || slot<0 || slot>=max_slots) throw std::runtime_error("host history row");
    auto& row=rows[count];
    slots[slot]=count++; row.slot=slot; row.batch=batch; row.initial=initial; row.prompt=save(prompt);
}
inline void prefix(int slot,int restored,const std::vector<int>& source) {
    auto& r=rows[slots[slot]]; r.restored=restored; r.source=save(source);
}
inline void output(int& n,int* out,const std::vector<int>& tokens) {
    if (tokens.empty() || tokens.size()>max_tokens) throw std::runtime_error("host history token limit");
    n=tokens.size(); std::memcpy(out,tokens.data(),n*sizeof(int));
}
inline void completed(int slot,const std::vector<int>& tokens) {
    auto& r=rows[slots[slot]]; output(r.n,r.output,tokens);
}
inline void submitted(size_t id,const std::vector<int>& tokens) {
    if (id>=max_requests) throw std::runtime_error("host history submission");
    auto& r=assignments[id]; output(r.returned,r.output,tokens);
}
inline void map(int worker,int order,int first,const std::vector<size_t>& ids,
                const std::vector<std::vector<int>>& inputs) {
    for (size_t i=0;i<ids.size();++i) {
        if (ids[i]>=max_requests || inputs[i].size()>max_context) throw std::runtime_error("host history mapping");
        auto& a=assignments[ids[i]];
        a.rank=worker; a.batch=order; a.slot=first+i; a.n=inputs[i].size();
        std::memcpy(a.prompt,inputs[i].data(),a.n*sizeof(int));
    }
}
inline void span(std::FILE* f,const int* p,int n) {
    std::fprintf(f," %d",n);
    for(int i=0;i<n;++i) std::fprintf(f," %d",p[i]);
}
inline void flush() {
    char name[4200]; std::snprintf(name,sizeof(name),"%s/%d.txt",directory,rank);
    auto* f=std::fopen(name,"w");
    if (!f) {std::perror("host trace flush"); return;}
    for (int i=0;i<count;++i) {
        const auto& r=rows[i];
        std::fprintf(f,"W %d %d %d %d",r.batch,r.slot,r.initial,r.restored);
        span(f,words+r.prompt.offset,r.prompt.size); span(f,words+r.source.offset,r.source.size);
        span(f,r.output,r.n); std::fputc('\n',f);
    }
    if (!rank) for (int i=0;i<max_requests;++i) {
        const auto& r=assignments[i];
        if (!r.n) continue;
        std::fprintf(f,"M %d %d %d %d",i,r.rank,r.batch,r.slot);
        span(f,r.prompt,r.n); span(f,r.output,r.returned); std::fputc('\n',f);
    }
    if(std::fclose(f)) std::perror("host trace close");
}
inline void setup() {
    const char* d=std::getenv("MC_HOST_HISTORY");
    if (!d || std::strlen(d)>=sizeof(directory)) throw std::runtime_error("MC_HOST_HISTORY directory required");
    std::strcpy(directory,d); MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    // Fault all used record pages before timing. Register the writer after model initialization starts.
    std::memset(rows,0,sizeof(rows));
    if (!rank) std::memset(assignments,0,sizeof(assignments));
    std::memset(words,0,1024*100*sizeof(int));
    std::atexit(flush);
}
}
