# Starter CPU baseline · November 25, 2026

Historical measurements used the CPU starter at `e5fab2f` with one MPI rank, one node, one allocated RTX 3090, seed 42, one request, validation on and warm-up off.

## Reproduction

For reproduction use a checkout of `6b7cda2`, which adds the profiling tool and has the same starter sources, Makefile and launcher as `e5fab2f`. From the login node run

```bash
srun --partition=mc --nodes=1 --ntasks=1 --gres=gpu:1 make
NODES=1 GPUS_PER_NODE=1 RANKS_PER_NODE=1 ./run.sh -n 1 -v --seed 42
```

Both unprofiled jobs timed out during inference at the two-minute partition limit. Job 99285 used the defaults. Job 99289 used `OMP_NUM_THREADS=16 OMP_WAIT_POLICY=PASSIVE OMP_DISPLAY_ENV=TRUE` and confirmed 16 threads. Neither produced validation or E2E metrics.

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

The matrix-product loop dominated the measured CPU window. Subsequent experiments measured [CUDA operators](cuda-correctness.md) and [GPU-resident weights](weight-residency.md).
