#include "layer.cu"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

static void evaluate(int rows, int longest) {
    const int run = rows <= 16 ? 1 : (rows + 15)/16;
    const int groups = (rows + run - 1)/run;
    std::mt19937 rng(7103 + rows * 43 + longest);
    std::vector<float> q(rows*query_width), k(groups*longest*kv_width), v(k.size());
    std::uniform_real_distribution<float> sample(-2.0f, 2.0f);
    for (auto* data : {&q,&k,&v}) for (auto& value : *data) value=sample(rng);
    cuda_ops::DeviceBuffer<float> dq(q.size()), dk(k.size()), dv(v.size()), out(q.size());
    dq.upload(q.data()); dk.upload(k.data()); dv.upload(v.data());
    std::vector<CacheRow> meta(rows);
    for(int i=0;i<rows;i++) {
        const int seq=i/run, first=(seq==0 ? longest-run : (seq*13)%(longest-run+1));
        const int pos=first+i%run;
        meta[i]={dk.get()+seq*longest*kv_width,dv.get()+seq*longest*kv_width,unsigned(pos)};
    }
    cuda_ops::DeviceBuffer<CacheRow> device_meta(rows);
    device_meta.upload(meta.data());
    auto launch=[&]{attend_device(dq.get(), nullptr, nullptr, out.get(),0,device_meta.get(),rows,longest);};
    for(int j=0;j<12;++j) launch();
    cudaEvent_t begin,end;
    cudaEventCreate(&begin); cudaEventCreate(&end);
    cudaEventRecord(begin);
    constexpr int repeats=64;
    for (int j=0;j<repeats;++j) launch();
    cudaEventRecord(end); cuda_ops::check(cudaEventSynchronize(end),"fixed attention");
    float ms; cudaEventElapsedTime(&ms,begin,end);
    cudaEventDestroy(begin); cudaEventDestroy(end);
    out.download(q.data());
    std::uint64_t hash=14695981039346656037ull;
    auto bytes=reinterpret_cast<const unsigned char*>(q.data());
    for(std::size_t i=0;i<q.size()*sizeof(float);++i) hash=(hash^bytes[i])*1099511628211ull;
    printf("%d\t%d\t%.4f\t%016llx\n",rows,longest,ms*1000/repeats,(unsigned long long)hash);
}
int main(int argc,char** argv) {
    if (argc==3) {evaluate(std::atoi(argv[1]),std::atoi(argv[2]));return 0;}
    for(int rows:{1,4,16,129,241,273,287}) for(int length:{32,39}) evaluate(rows,length);
}
