#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <immintrin.h>
#include <map>
#include <string>
#include <vector>

template<class T> T read(std::ifstream& f) {
    T value;
    f.read(reinterpret_cast<char*>(&value),sizeof(T));
    return value;
}

int main() {
    std::ifstream f("/mc/project-data/model.bin",std::ios::binary);
    struct Entry { std::vector<unsigned> shape; unsigned long long offset, bytes; };
    std::map<std::string, Entry> entries;
    const auto count=read<unsigned>(f);
    for (unsigned i=0; i<count; ++i) {
        std::string name(read<unsigned>(f),0);
        f.read(name.data(),name.size());
        Entry e;
        e.shape.resize(read<unsigned>(f));
        for (auto& d:e.shape) d=read<unsigned>(f);
        e.offset=read<uint64_t>(f);
        e.bytes=read<uint64_t>(f);
        entries[name]=e;
    }
    for (int layer : {0,15,31}) {
        for (std::string tag : {"self_attn.q_proj","self_attn.o_proj","block_sparse_moe.experts.0.w1","block_sparse_moe.experts.0.w2","block_sparse_moe.experts.7.w3"}) {
            auto e=entries.at("model.layers."+std::to_string(layer)+"."+tag+".weight");
            std::vector<float> w(e.bytes/4);
            f.seekg(e.offset);
            f.read(reinterpret_cast<char*>(w.data()),e.bytes);
            float maximum=0;
            for (float x:w) maximum=std::max(maximum,std::abs(x));
            int exp;
            std::frexp(maximum,&exp);
            const float scale=std::ldexp(1.f,std::clamp(14-exp,-80,80));
            std::vector<uint16_t> h;
            std::array<unsigned,65536> hist{};
            std::array<int,32> eh{};
            for (float x:w) {
                uint16_t z=_cvtss_sh(x*scale,_MM_FROUND_TO_NEAREST_INT);
                h.push_back(z); ++hist[z]; ++eh[(z&32767)>>10];
            }
            std::array<int,32> windows{};
            for (int l=0; l<25; ++l) for(int d=0;d<8;++d) windows[l]+=eh[l+d];
            const int lo=std::max_element(windows.begin(),windows.end())-windows.begin();
            int full=0, all11=0, all12=0, all10=0, total=0, max_out=0, common_tile=0, one_gap=0,two_gap=0, any_low=0;
            std::array<int,257> out_hist{};
            int narrow4=0, narrow8=0;
            for (unsigned row=0;row<e.shape[0];row+=16) for (unsigned col=0;col<e.shape[1];col+=16) {
                int low=32767,high=0,outliers=0,idx=0; std::array<int,256> values;
                for (int r=0;r<16;++r) for(int c=0;c<16;++c) {
                    const int mag=h[(row+r)*e.shape[1]+col+c]&32767;
                    values[idx++]=mag>>3; low=std::min(low,mag); high=std::max(high,mag);
                    const int ex=mag>>10; outliers += (ex<lo || ex>=lo+8); any_low+=((mag&7)!=0);
                }
                ++total; full+=outliers; max_out=std::max(max_out,outliers); common_tile+=(outliers==0);
                all10+=high-low<=0xff8; all11+=high-low<=0x1ff8; all12+=high-low<=0x3ff8;
                const int compact_base=std::max(0,high-0x1ff8);
                unsigned lanemask=0;
                for(int r=0;r<16;++r) for(int c=0;c<16;++c) {
                    if((h[(row+r)*e.shape[1]+col+c]&32767)<compact_base)
                        lanemask |= 1u << ((r%8)*4 + (c%8)/2);
                }
                narrow8+=high-low<=0x3ff8 && __builtin_popcount(lanemask)<=8;
                narrow4+=high-low<=0x3ff8 && __builtin_popcount(lanemask)<=4;
                ++out_hist[outliers];
                std::sort(values.begin(),values.end());
                std::array<int,255> gaps{};
                for(int j=1;j<256;++j) gaps[j-1]=std::max(0,values[j]-values[j-1]-1);
                std::nth_element(gaps.begin(),gaps.end()-2,gaps.end());
                int a=gaps[253],b=gaps[254],span=values.back()-values.front();
                one_gap += span-std::max(a,b)<1024;
                two_gap += span-a-b<1024;
            }
            int unique=0; double entropy=0;
            for (auto cnt:hist) if(cnt) { double p=double(cnt)/w.size(); ++unique; entropy-=p*std::log2(p); }
            std::sort(hist.begin(),hist.end(),std::greater<>());
            unsigned top=0; for(int i=0;i<256;++i) top+=hist[i];
            int over4=0,over8=0;for(int i=0;i<257;i++){if(i>4)over4+=out_hist[i];if(i>8)over8+=out_hist[i];}
            std::printf("%d %s %.2f %d %.4f %.4f %.4f %.4f %d %.5f %.4f %d %.4f %.4f %d %.4f %.4f %.4f %.4f\n",
                layer,tag.c_str(),entropy,unique,double(top)/w.size(),double(all10)/total,double(all11)/total,
                double(all12)/total,lo,double(full)/w.size(),double(common_tile)/total,max_out,
                double(over4)/total,double(over8)/total,any_low,double(one_gap)/total,double(two_gap)/total,double(narrow4)/total,double(narrow8)/total);
        }
    }
}
