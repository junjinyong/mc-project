# GPU-resident FP32 weights

On November 25, 2026, we tested whether repeated parameter uploads explained the 21.9 s single-request latency at the [CUDA correctness checkpoint](cuda-correctness.md). The model file contains 1,957 FP32 parameter tensors totaling 15,020,881,152 bytes (13.99 GiB), which fit on one 24 GiB RTX 3090. Rank 0 now uploads each parameter once during model construction and passes its device pointer to the existing kernels. This includes all 16 experts in every layer, the embedding, the output head, biases and normalization parameters. Prefill and decode still run inside the online evaluator. [Weight storage](../src/tensor.cu) · [Model initialization](../src/model.cu)

## Matched validation runs

Each cell records one unprofiled run with one node, one GPU, one MPI rank, FP32 and warm-up off. Grading E2E is the priority-weighted mean from scheduled arrival to submission. The evaluator reports model loading separately.

| Seed | Requests | Grading E2E before | Grading E2E after | Speedup | Mismatches after | Model load before → after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1 | 21,874.777 ms | 2,457.730 ms | 8.90× | 0/1 | 9.442 → 11.521 s |
| 17 | 2 | 29,933.123 ms | 3,298.633 ms | 9.07× | 0/2 | 9.487 → 11.476 s |

All 17 operator and composed-layer checks passed against the CPU oracle. Both course runs passed validation, with maximum absolute logit differences of `9.53674e-5` and `9.91821e-5` respectively. Each output binary matched its counterpart from `9738f82` byte for byte.

To reproduce from the repository root, use the allocated build and validation script followed by the launcher with its single-GPU defaults.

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

Repeated parameter staging was a major cause of the original latency. The change removed 99.865 GB of online uploads for one request. The remaining 46,258 synchronous memory copies include intermediate tensors, per-operator indices and outputs. The host spent 2.070 s inside `cudaMemcpy` in the new trace, including waits for queued GPU work. Host API durations overlap GPU activity. The next experiment is to keep intermediate tensors on the GPU between adjacent operators, starting with one expert MLP. Recheck its output against the existing oracle, then count copies and compare unprofiled grading E2E.
