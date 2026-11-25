# Incremental decode on one RTX 3090

Revision `e031325` adds three cumulative changes to `26b794e`. Each November 25 timing below is one unprofiled run on one node, one RTX 3090 and one MPI rank, with warm-up off and zero mismatches. In these runs grading E2E equals the priority-weighted mean from scheduled arrival to submission. [Starting measurements](weight-residency.md)

| Implementation | Seed 42, one request | Seed 17, two requests | Mismatches |
| --- | ---: | ---: | --- |
| Resident weights | 2,457.730 ms | 3,298.633 ms | 0/1, 0/2 |
| + Resident expert MLP intermediates | 2,150.726 ms | 2,817.928 ms | 0/1, 0/2 |
| + Request-local KV caches | 784.998 ms | 837.440 ms | 0/1, 0/2 |
| + Single-row FP32 matrix–vector kernel | 732.814 ms | 775.314 ms | 0/1, 0/2 |

The final speedups were 3.35× and 4.25×. Every retained stage produced output files byte-identical to the starting version for both seeds. Maximum absolute logit differences from the course answers remained `9.53674e-5` and `9.91821e-5` respectively.

For a burst workload we built the starting revision separately and ran it and the final binary in the same allocation with seed 73 and 16 requests. Grading E2E fell from **19,883.326 ms to 5,467.939 ms (3.64×)**. Throughput rose from 0.409 to 1.345 requests/s. Both passed with 0/16 mismatches, the same maximum logit difference of `1.44958e-4`, and byte-identical outputs. The evaluator schedules these arrivals over 1.5 s and rank 0 processes them serially, so later requests wait. At the measured throughput, a 1,024-request run on this configuration would take roughly 13 minutes. The partition limit was two minutes. This single-GPU experiment did not run the full grading workload.

## What changed

1. **Expert MLP.** Keep both branches on the GPU through the down projection and reuse the input buffer for the output. Avoiding nine transfers per expert call removed 28,566 copies over 3,174 calls. All 17 existing test groups passed. [Tensor operators](../src/tensor.cu)
2. **Incremental decode.** Prefill stores rotated keys and unrotated values per request and layer. Each decode step processes one token using its absolute RoPE position and the causal window. A composed-layer test compares five prompt tokens and three single-token steps against the full CPU result. A second test crosses the 2,047-token window boundary. [Request lifetime](../src/model.cu) · [Cached attention](../src/layer.cu)
3. **Single-row matrix product.** Each thread computes one output in the original FP32 order, with four-float loads when the inner dimension is divisible by four. Multi-row inputs use the tiled kernel. All 19 test groups passed, including exact agreement on 18 matrix-product outputs. [Kernel and dispatch](../src/tensor.cu)

A warp reduction failed the synthetic vocabulary projection. The CPU returned `-0.747616291` and the reduction returned `-0.747661114`, outside tolerance. The retained kernel preserves accumulation order. The table excludes a trial that reused a stale binary. A forced rebuild, source hash checks and Nsight confirmed the kernel used for the reported result.

## Separate GPU profiles

The table summarizes one validated Nsight Systems run per stage for seed 42. Counts and durations cover the interval between the two evaluator synchronizations around online inference.

| Implementation | CPU↔GPU copies | GPU kernel launches | Total GPU kernel time |
| --- | ---: | ---: | ---: |
| Resident weights | 46,258 | 20,518 | 1,377 ms |
| Resident MLP | 17,692 | 20,518 | 1,381 ms |
| KV cache | 13,008 | 8,808 | 568 ms |
| Single-row kernel | 13,008 | 8,808 | 522 ms |

With KV caching, all matrix products took 487.5 ms. After specialization the 2,817 single-row calls took 312.9 ms and the 967 remaining tiled calls took 128.5 ms. The combined matrix-product time fell to 441.4 ms. The final trace still copied 246.8 MB to the GPU and 181.5 MB back during inference.

Splitting that seed-42 trace at each greedy token selection gives 177.5 ms of GPU kernel execution for prefill and 49.2–49.3 ms for each of seven decode steps. Each decode step launched 901 kernels. Grouping single-row products by output width shows that the 4,096→448 expert projections took 151.1 ms across the request, compared with 11.1 ms for the vocabulary projection. These are device execution times from the profiled run. The paired E2E timings below were collected without profiling.

In the same trace, layer normalization took 67.7 ms across 520 launches and the attention kernel took 4.13 ms across 256 launches (0.8% of total kernel time). The latter covers the score, softmax and value computation. Projection kernels and host transfers are counted separately. Recheck this split for longer prompts and GPU-local batches before investing in tiled attention. [Attention kernel](../src/layer.cu)

### FP32 roofline estimate for seed 42

The trace contains an 18-token prefill and seven single-token decode passes. Count Q/K/V/O, router, active expert and vocabulary projection weights once per matrix call, with four bytes per weight and two FLOPs per multiply-add. The prefill grouped tokens into 384 nonempty expert calls across 32 layers. Each decode pass used 64. The ideal times use the RTX 3090 FE peaks of 35.6 TFLOP/s for ordinary FP32 and 936 GB/s for device memory. [Hardware specifications, table 9](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)

| Matrix work | FLOPs | Modeled weight reads | Ideal compute | Ideal weight reads | Measured matrix kernel time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 37.18 GFLOP | 11.67 GB | 1.04 ms | 12.47 ms | 164.8 ms |
| Each decode pass | 2.31 GFLOP | 4.63 GB | 0.065 ms | 4.94 ms | 39.5 ms |

Across the request, weight streaming alone would take 47.1 ms at peak under this model. The estimate omits cache effects, activations, other operators, launches, transfers and queue wait. The 4,096→448 single-row projection launched 14 one-warp blocks per call on an 82-SM GPU. Its 1,126 calls averaged 134.2 µs for 7.34 MB of logical weights each (54.7 GB/s effective). A focused experiment can compare the existing kernel with independent projections grouped into one grid, preserving the FP32 accumulation order. Measure DRAM traffic and active warps to distinguish memory access costs from insufficient parallel work.

## Refactor regression check

On November 25, 2026, we built `e031325` separately and compared it with the refactor on one RTX 3090. Both versions in each pair used the same allocation, seed and launcher settings. Each pair passed course validation with zero mismatches and byte-identical output files.

| Seed | Requests | Paired runs | Before | After | Change in grading E2E |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1 | 4 | 729.958 ms | 731.599 ms | +0.22% |
| 17 | 2 | 1 | 780.822 ms | 778.748 ms | −0.27% |
| 73 | 16 | 1 | 5,447.770 ms | 5,443.805 ms | −0.07% |

Seed 42 shows arithmetic means with alternating execution order. Individual runs spanned 724.6–739.2 ms before and 723.1–736.5 ms after. All 19 GPU test groups passed. With GPUs hidden, RoPE, attention and a decoder layer matched the CPU oracle exactly on the tested inputs. A separate 2,049-position CPU attention check passed the analytic window test (maximum absolute error `1.53e-5`). Per-run timing and mismatch summaries are retained in [the historical run table](validation/historical-runs.tsv).

## Reproduction

Run from the repository root on the login node. Use revision `e031325` for the historical checkpoint above or the current tree to validate current sources. The script builds on a compute node and compares to the frozen CPU starter. The launcher allocates its own node. Set the GPU count explicitly to reproduce this single-GPU experiment. The historical summary uses the prefixes `mlp1`, `kv2` and `ordered3`.

```bash
squeue -p mc
squeue --me -p mc
export MC_BATCH_SIZE=1
srun -p mc -N 1 -n 1 -c 4 --gres=gpu:1 bash -ec 'make -B -j4 && bash docs/validation/check-kernels.sh'
GPUS_PER_NODE=1 ./run.sh -v -n 1 --seed 42 -o obj/validation/check-42.bin
GPUS_PER_NODE=1 ./run.sh -v -n 2 --seed 17 -o obj/validation/check-17.bin
GPUS_PER_NODE=1 ./run.sh -v -n 16 --seed 73 -o obj/validation/check-73.bin
```

After the suite, reproduce the additional CPU window check with `srun -p mc -N 1 -n 1 -c 4 env CUDA_VISIBLE_DEVICES="" obj/validation/gpu-check compare-cpu window`.
