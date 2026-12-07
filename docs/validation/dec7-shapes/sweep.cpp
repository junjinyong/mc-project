// Use the original fixed-source fixture to read an arbitrary public row and hash the returned first logits.
#define main original_margin_entry
#define online_submit_output report_first_row
#include "../goal-gpu/prefill-margin.cpp"
#undef main
#undef online_submit_output
#include <chrono>

namespace {
struct Schedule { int prefix, producer_rows, consumer_rows, live, live_length; };
int observed, short_live, new_steps;

Prompt sibling(int phase, int slot, int n, int salt, int first_target) {
    Prompt p(n);
    for (int i=0; i<n; ++i) p[i]=1050+((salt*1231+slot*113+phase*1051+i*17)%26000);
    p[0]=400+phase*40+slot;
    if (p[0]==first_target) p[0]+=1000;
    return p;
}

Wave create_wave(const Prompt& focus, int restored, int wanted, int available, int phase,
                 int salt, int first_target, int focus_id, bool full, int& actual) {
    const int first=int(focus.size())-restored;
    const int extra=std::clamp(wanted-first, full?available-1:0, (available-1)*39);
    actual=first+extra;
    int peers=std::min(available-1,extra);
    if (!full && peers) {
        const int least=(extra+38)/39;
        peers=least+salt%(peers-least+1);
    }
    const int earlier=salt%(peers+1);
    Wave w{{std::size_t(focus_id),2,focus}};
    for (int i=0; i<peers; ++i) {
        const int len=extra/peers+(i<extra%peers);
        w.push_back({std::size_t(phase*100+i+10),i<earlier?3:1,sibling(phase,i,len,salt,first_target)});
    }
    return w;
}

std::vector<Schedule> schedules(int length) {
    std::vector<Schedule> cases{{0,0,length,0,0}};
    for (int pt=1; pt<=16; ++pt) for(int ct=1; ct<=16; ++ct)
        cases.push_back({std::min(1,length-1),16*pt-((pt+11*ct)%16),16*ct-((7*pt+ct)%16),0,0});
    for (int t=1; t<=38; ++t) for (int p=0; p<=std::min(3,length-1); ++p) {
        const int pt=1+(13*t+11*p)%38;
        cases.push_back({p,16*pt-(t%16),16*t-((t+3*p)%16),0,0});
    }
    for (int p=0; p<length; ++p) {
        for (int rows:{16,32,127,128,239,240})
            cases.push_back({p,32+((p+rows)%19)*16,rows,0,0});
        for (int live:{1,4,8})
            cases.push_back({p,64+((p+live)%15)*16,32+live*17,live,live==1?1:live==4?19:37});
    }
    return cases;
}

void evaluate(PhiTinyMoEModel& model, const Prompt& target, int index, const Schedule& s) {
    waves.clear(); wave=0; reported=false; observed=-1; short_live=0;
    const int salt=43+index*3;
    int producer_rows=0, new_rows=0;
    if (s.prefix) {
        Prompt producer=target;
        producer.at(s.prefix)=(producer.at(s.prefix)+7)%32000;
        waves.push_back(create_wave(producer,0,s.producer_rows,16,1,salt,target[0],1000,
                                    s.live!=0,producer_rows));
    }
    if (s.live) {
        Wave earlier;
        for (int i=0; i<s.live; ++i)
            earlier.push_back({std::size_t(400+i),1,sibling(3,i,s.live_length,salt,target[0])});
        waves.push_back(std::move(earlier));
    }
    waves.push_back(create_wave(target,s.prefix,s.consumer_rows-s.live,16-s.live,2,salt+7,
                                target[0],0,false,new_rows));
    new_steps=s.live?3:1;
    std::printf("case\t%d\t%d\t%d\t%d\t%d\t%d",index,s.prefix,producer_rows,new_rows+s.live,
                s.live,s.live_length);
    model.generate_decode(new_steps);
    if (!reported || wave!=waves.size()) throw std::runtime_error("missing target or unconsumed wave");
    if (short_live) std::printf("early_eos\t%d\t%d\n",index,short_live);
}
}

void online_submit_output(const std::vector<std::size_t>& ids,Tensor&& t,std::vector<Prompt>&& generated) {
    if (ids.at(0)>=400 && ids[0]<416 && generated.at(0).size()<std::size_t(new_steps)) ++short_live;
    if (ids[0]!=0) return;
    observed=generated.at(0).at(0);
    generated[0].resize(1);
    report_first_row(ids,std::move(t),std::move(generated));
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    if (argc<2 || argc>3) throw std::runtime_error("supply public input row and optional case number");
    const Prompt target=dataset().at(std::stoi(argv[1]));
    const int filter=argc==3?std::stoi(argv[2]):-1;
    setenv("MC_BATCH_SIZE","16",1); setenv("MC_PREFILL_BATCH","16",1); setenv("MC_PREFIX_CACHE","fifo",1);
    {
        PhiTinyMoEModel model("/mc/project-data/model.bin");
        const auto cases=schedules(target.size());
        evaluate(model,target,0,cases.front());
        const int normal=observed;
        const auto start=std::chrono::steady_clock::now();
        int completed=1;
        for (int index=1; index<int(cases.size()); ++index) {
            if (filter>=0 && filter!=index) continue;
            evaluate(model,target,index,cases[index]); ++completed;
            std::fflush(stdout);
            if (observed!=normal) {
                std::printf("difference\t%d\t%d\t%d\n",index,normal,observed);
                evaluate(model,target,index,cases[index]);
                std::printf("repeat\t%d\t%d\n",index,observed);
                break;
            }
            if (std::chrono::steady_clock::now()-start>std::chrono::seconds(88)) break;
        }
        std::printf("completed\t%d\t%zu\n",completed,cases.size());
    }
    MPI_Finalize();
}
