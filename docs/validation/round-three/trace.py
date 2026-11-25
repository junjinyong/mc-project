"""Add diagnostic events to an isolated model source. The evaluator remains unchanged."""
import sys
import re
from pathlib import Path
p=Path(sys.argv[1])/"src/model.cu"
s=p.read_text()
def edit(old,new):
    global s
    assert s.count(old)==1, old
    s=s.replace(old,new)

edit('#include <future>','''#include <future>
#include <chrono>
#include <cstdio>
namespace r3 {
struct Event { long long time; int worker,batch; const char* name; long a,b,c; };
std::mutex mutex;
std::vector<Event> events;
thread_local int worker=0,batch=0;
void mark(const char* name,long a=0,long b=0,long c=0) {
    auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    std::lock_guard<std::mutex> lock(mutex);
    events.push_back({time,worker,batch,name,a,b,c});
}
struct Run {
    int rank;
    explicit Run(int r):rank(r) { events.clear(); events.reserve(16000); batch=0;worker=r; }
    ~Run() {
        const auto file=std::string(std::getenv("MC_TRACE_PREFIX"))+"-"+std::to_string(rank)+".tsv";
        FILE* out=std::fopen(file.c_str(),"w");
        if (!out) std::abort();
        for(const auto& e:events) std::fprintf(out,"%lld %d %d %s %ld %ld %ld\\n",e.time,e.worker,e.batch,e.name,e.a,e.b,e.c);
        std::fclose(out);
    }
};
}''')
edit('    MPI_Comm_size(MPI_COMM_WORLD, &size);\n    const auto limit',
     '    MPI_Comm_size(MPI_COMM_WORLD, &size);\n    r3::Run run(rank);\n    const auto limit')
edit('        if (inputs.empty()) return;', '        if (inputs.empty()) return;\n        ++r3::batch;')
edit('    online_submit_output({id}', '    r3::mark("submit",id);\n    online_submit_output({id}')
marker='            for (std::size_t i = 0; i < arrivals.size(); ++i)\n                ready['
edit(marker,'''            for (std::size_t i=0;i<arrivals.size();++i)
                r3::mark("release",arriving_ids[i],priorities[i],arrivals[i].size());
'''+marker)
loop=next(line for line in s.splitlines() if 'while (queue.take(' in line)
edit(loop,'    r3::worker=worker;\n'+loop+'''
        if (!ids.empty()) {
            ++r3::batch;
            for (std::size_t i=0;i<ids.size();++i) r3::mark("original",ids[i],i);
        }''')
edit('            Tensor logits = forward_batch(group, sampled);','''            r3::mark("begin",step,group.size());
            Tensor logits = forward_batch(group, sampled);
            r3::mark("end",step,group.size());''')
if 'if (lru) entries.splice' in s:
    def record_prefix(match):
        return match[0] + f'\n        for (const auto& req : {match[1]}) r3::mark("reuse",req.slot,req.caches.empty()?0:req.caches[0].size());'
    s,n=re.subn(r'history\.prepare\((\w+),[^;]+\);',record_prefix,s)
    assert n==1
if 'credit_tag' in s:
    edit('                return incoming;','                for (auto id:late_ids) r3::mark("join",id);\n                return incoming;')
    s,n=re.subn(r'(if \(may_refill\) extra\s*=\s*std::async\(std::launch::async,\s*)\[&\] \{',
                r'\1[&,ordinal=r3::batch] {\n                r3::worker=worker; r3::batch=ordinal;',s)
    assert n==1
    s,n=re.subn(r'(                send_prompts\(worker,\s*incoming,\s*refill_tag\);)',
                r'                for(auto id:late_ids) r3::mark("join",id);\n\1',s)
    assert n==1
p.write_text(s)
