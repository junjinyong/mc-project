# Starter CPU baseline · November 25, 2026

Source revision `e5fab2f`, stock Makefile, one MPI rank, one compute node and one RTX 3090 allocation. The starter executes its tensor operations on the CPU. Every run used one request, seed 42, validation enabled and warm-up disabled.

## Reproduction

Run from the repository on the login node. The first command builds on a compute node. The launcher obtains its own Slurm allocation.

```bash
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:1 make
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 1 -v --seed 42
```

The build succeeded. Default run 99285 on b5 finished initialization and entered prefill/decode. Slurm revoked the allocation at its two-minute limit before the evaluator printed validation or weighted E2E. The limit includes model loading and cannot be used as the request latency.

A second unprofiled run on b7 (99289) used the same executable and command with `OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE OMP_DISPLAY_ENV=TRUE`. The runtime confirmed 16 threads. It also timed out during inference with exit code 205 from the launcher. Neither run produced a validation verdict, a mismatch count or a completed E2E measurement. Obtaining those values for the default run requires a course-approved allocation long enough for the evaluator to finish.

## CPU profile

Job 99287 on b7 ran the original executable with the same launcher settings, plus a wall-clock timer around each `GOMP_parallel` call. The runtime reported one OpenMP thread. The timer identified the six worker functions by their executable offsets using `nm -n -C main`. The diagnostic stopped after 58 seconds of process lifetime. The last complete snapshot spans 45.756 seconds from the first timed OpenMP call during inference. Model loading is outside this window.

| Region | Calls | Wall time (s) | Share of window |
| --- | ---: | ---: | ---: |
| `matmul_transposed` parallel loop | 1,313 | 29.831 | 65.2% |
| Other timed loops (normalization, bias, residual add, SiLU and multiply) | 1,025 | 3.323 | 7.3% |
| Outside the six timed loops | — | 12.603 | 27.5% |

Times include OpenMP dispatch and synchronization inside each call. The remainder pools all uninstrumented work, including serial attention and time between operators. The percentages apply only to the captured window.

To reproduce the bounded profile after building, run this from the login node. The profiler compiles on the allocated node and loads only into the inference executable. [Standalone timer](profiling/omp-region-timer.c)

```bash
salloc -p mc -N 1 --ntasks-per-node=1 --exclusive --gres=gpu:1 \
  mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self \
    --mca oob_tcp_if_exclude lo,docker0 -x UCX_TLS=rc,sm,self \
    -x UCX_NET_DEVICES=mlx5_0:1 -x UCX_MEMTYPE_CACHE=n --np 1 --map-by ppr:1:node \
    bash -ec 'gcc -O2 -shared -fPIC docs/profiling/omp-region-timer.c -ldl -o obj/baseline-omp-timer.so
      exec timeout 58s env OMP_DISPLAY_ENV=TRUE LD_PRELOAD=./obj/baseline-omp-timer.so \
        ./main -n 1 -v --seed 42 -o obj/profile-outputs.bin'
nm -n -C main | rg 'omp_fn'
```

## First optimization to test

Test a custom FP32 CUDA implementation of `matmul_transposed` with reusable weights kept on the GPU. The CPU matrix-product loop accounts for the largest measured share. The source shows attention projections and expert MLPs call this operator repeatedly. Whether kernel speed outweighs transfer and launch costs is an open question. Compare validated, unprofiled grading E2E on the same request before claiming a speedup. [CPU matrix product](../src/tensor.cu) · [Callers](../src/layer.cu)
