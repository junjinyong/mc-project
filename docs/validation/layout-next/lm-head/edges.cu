#include "layer.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

int main() {
    ModelLoader loader("/mc/project-data/model.bin");
    auto original=loader.load_weight("lm_head.weight");
    PackedMatrix packed{TensorInput(original)};
    constexpr int hidden=mc26::HIDDEN_SIZE, vocab=mc26::VOCAB_SIZE;
    cuda_ops::DeviceBuffer<unsigned char> arena(64u<<20);
    cuda_ops::ScratchFrame frame(arena.get(),64u<<20,nullptr);
    const float inf=std::numeric_limits<float>::infinity();
    const float nan=std::numeric_limits<float>::quiet_NaN();
    for (int rows : {1,16}) {
        std::vector<float> zeros(rows*hidden,0.0f), biases(vocab), first(rows*vocab), second(rows*vocab);
        std::vector<int> ids(rows), oracle(rows);
        cuda_ops::DeviceBuffer<float> x(zeros.size()), b(vocab), y(first.size());
        cuda_ops::DeviceBuffer<int> ids_dev(rows);
        x.upload(zeros.data());
        for (int test=0;test<7;++test) {
            std::fill(biases.begin(),biases.end(),-11.0f);
            switch(test) {
                case 0: biases[127]=biases[128]=biases[vocab-1]=5; break;
                case 1: biases[0]=nan; biases[360]=inf; break;
                case 2: biases[173]=nan; biases[vocab-1]=inf; break;
                case 3: std::fill(biases.begin(),biases.end(),-inf); break;
                case 4: std::fill(biases.begin(),biases.end(),nan); break;
                case 5: biases[1]=0.0f; biases[4]=-0.0f; break;
                case 6: biases[127]=biases[vocab-1]=inf; biases[0]=-inf; break;
            }
            b.upload(biases.data());
            if(!packed.project(x.get(),b.get(),y.get(),rows)) return 2;
            tensor_ops::argmax_device(y.get(),vocab,ids_dev.get(),rows);
            y.download(first.data()); ids_dev.download(oracle.data());
            if(!tensor_ops::project_greedy_head(x.get(),rows,{packed.view(),b.get(),y.get()},ids_dev.get())) return 3;
            y.download(second.data()); ids_dev.download(ids.data());
            if(std::memcmp(first.data(),second.data(),first.size()*sizeof(float)) || ids!=oracle) return 4;
            for(int r=0;r<rows;++r) {
                auto p=second.begin()+r*vocab;
                if(std::max_element(p,p+vocab)-p!=ids[r]) return 5;
            }
            std::printf("ok rows=%d case=%d first=%d\n",rows,test,ids[0]);
        }
    }
}
