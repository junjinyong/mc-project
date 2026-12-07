#!/usr/bin/env bash
set -euo pipefail
d=$PWD/obj/validation/dec7/host
base=$PWD/obj/validation/round-four/goal-densenorm
v=$PWD/docs/validation/dec7-host
python3 -B "$v/prepare.py" "$d/build"
cd "$d/build"
# Link the release's frozen layer, tensor, loader, evaluator and main objects without rebuilding them.
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-Wall -Xcompiler=-Wextra \
    -Xcompiler=-march=native -Xcompiler=-fopenmp -Xcompiler=-pthread -I/usr/local/cuda/include \
    -I"$base/include" -I"$v" $(mpicc --showme:compile) -c -o model.o model.cu
mpicc -std=c++17 -O3 -march=native -fopenmp -pthread -o main \
    "$base"/obj/{main,online_env,layer}.o model.o "$base"/obj/{model_loader,tensor}.o \
    -L/usr/local/cuda/lib64 -lstdc++ -lcudart -lm -lgomp -lmpi -lmpi_cxx
instructions() {
    /usr/local/cuda/bin/cuobjdump --dump-sass "$1" | sed -n -E 's:^.*(/\* 0x[[:xdigit:]]+ \*/)$:\1:p'
}
instructions "$base/obj/model.o" > release.sass
instructions model.o > host.sass
test -s release.sass
cmp release.sass host.sass
sha256sum main "$base/main" host.sass
