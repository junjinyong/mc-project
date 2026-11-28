#!/usr/bin/env bash
# Compile the exact staged-copy implementation with known GPU rows and guarded host destinations.
set -euo pipefail
src=${1:?snapshot directory}
work="$PWD/obj/validation/width24-decision/scatter-check-$SLURM_JOB_ID"
mkdir -p "$work"
cat > "$work/check.cu" <<'CPP'
#include "tensor.h"
#include "config.h"
#include <algorithm>
#include <cstdio>
struct PhiTinyMoEModel {
    struct Request {
        std::vector<float> data;
        float* next_logits() { return data.data()+1; }
    };
    struct LogitTransfer;
};
CPP
sed -n '/^struct PhiTinyMoEModel::LogitTransfer {/,/^};$/p' "$src/src/model.cu" >> "$work/check.cu"
cat >> "$work/check.cu" <<'CPP'
int main() {
    constexpr int cols=mc26::VOCAB_SIZE;
    PhiTinyMoEModel::LogitTransfer transfer;
    std::vector<std::vector<PhiTinyMoEModel::Request>> waves;
    int index=0;
    for (int rows : {24,16,1,24,8}) {
        float* device=transfer.acquire();
        auto& wave=waves.emplace_back(rows);
        std::vector<PhiTinyMoEModel::Request*> group;
        std::vector<float> input(rows*cols);
        for (int r=0;r<rows;++r) {
            group.push_back(&wave[r]);
            wave[r].data.assign(cols+2,-1);
            for (int c=0;c<cols;++c) input[r*cols+c]=float(index*1000000+r*cols+c);
        }
        cuda_ops::check(cudaMemcpy(device,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice),"fixture upload");
        transfer.start(group);
        if (index==2) transfer.finish();
        ++index;
    }
    transfer.finish();
    std::size_t count=0;
    for (std::size_t i=0;i<waves.size();++i) {
        for (std::size_t r=0;r<waves[i].size();++r) {
            auto& y=waves[i][r].data;
            if (y.front()!=-1 || y.back()!=-1) return 1;
            for (int c=0;c<cols;++c)
                if (y[c+1]!=float(i*1000000+r*cols+c)) return 2;
            count+=cols;
        }
    }
    std::printf("matched %zu FP32 values and all guard words\n",count);
}
CPP
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$src/include" \
    "$work/check.cu" "$src/obj/tensor.o" -o "$work/check"
"$work/check"
