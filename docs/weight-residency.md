# GPU-resident FP32 weights

At `26b794e`, rank 0 uploaded all 1,957 FP32 parameters once during model construction. They occupy 15,020,881,152 bytes (13.99 GiB), including all experts, embeddings, the output head and biases. Prefill and decode ran inside the evaluator. The comparison used the [prior CUDA checkpoint](cuda-correctness.md). [Weight storage](../src/tensor.cu)

## Matched validation runs

Each version ran once per seed on one node, GPU and MPI rank in FP32, with warm-up off. Both versions had zero mismatches, so grading E2E equaled the priority-weighted mean from scheduled arrival to submission. The evaluator reports model loading separately.

| Seed | Requests | Grading E2E before | Grading E2E after | Speedup | Mismatches after | Model load before → after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1 | 21,874.777 ms | 2,457.730 ms | 8.90× | 0/1 | 9.442 → 11.521 s |
| 17 | 2 | 29,933.123 ms | 3,298.633 ms | 9.07× | 0/2 | 9.487 → 11.476 s |

All 17 operator and composed-layer checks passed against the CPU oracle. Both course runs passed validation, with maximum absolute logit differences of `9.53674e-5` and `9.91821e-5` respectively. Each output binary matched its counterpart from `9738f82` byte for byte.

To reproduce the November 25 measurements, run the following in a checkout of `26b794e` with the single-GPU launcher defaults.

```bash
srun -p mc -N 1 -n 1 --cpus-per-task=4 --gres=gpu:1 bash docs/validation/check-kernels.sh
./run.sh -n 1 -v --seed 42 -o obj/validation/resident-42.bin
./run.sh -n 2 -v --seed 17 -o obj/validation/resident-17.bin
```

## Where the time went

A separate Nsight Systems capture for seed 42 passed validation. On one GPU, the evaluator calls `cudaDeviceSynchronize` immediately before and after `online.run`. We grouped activity in the exported SQLite trace by these boundaries. During setup, the new run recorded 1,957 host-to-device transfers. Their byte sizes and multiplicities matched the entire model index and took 1.093 s of device copy time. The table covers only the subsequent online interval. [Evaluator boundaries](../src/main.cpp) · [Trace commands](cuda-correctness.md#transfer-profile)

| Online activity | Before | After |
| --- | ---: | ---: |
| Host → GPU | 101.809 GB, 38,374 copies, 11.516 s | 1.944 GB, 25,484 copies, 0.115 s |
| GPU → host | 1.316 GB, 20,774 copies, 0.075 s | 1.316 GB, 20,774 copies, 0.079 s |
| GPU kernel execution | 20,518 launches, 1.348 s | 20,518 launches, 1.377 s |
| Host calls to `cudaMalloc` and `cudaFree` | 58,636 each | 45,746 each |

Resident weights removed 99.865 GB of online uploads from the seed-42 request. The remaining 46,258 synchronous copies included activations, indices and outputs. The host spent 2.070 s in `cudaMemcpy`, including waits for GPU work. The [next checkpoint](incremental-decode.md) measured the cost of these transfers and repeated prefix computation.
