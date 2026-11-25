# Incremental decode on one RTX 3090

On November 25, 2026, we tested three cumulative changes against the GPU-resident FP32 weights at `26b794e`. Each timing below comes from one unprofiled run per configuration, on one node, one GPU and one MPI rank with warm-up off. The course's grading E2E measures priority-weighted latency from scheduled arrival to submission. [Starting measurements](weight-residency.md)

| Implementation | Seed 42, one request | Seed 17, two requests | Mismatches |
| --- | ---: | ---: | --- |
| Resident weights | 2,457.730 ms | 3,298.633 ms | 0/1, 0/2 |
| + Resident expert MLP intermediates | 2,150.726 ms | 2,817.928 ms | 0/1, 0/2 |
| + Request-local KV caches | 784.998 ms | 837.440 ms | 0/1, 0/2 |
| + Single-row FP32 matrix–vector kernel | 732.814 ms | 775.314 ms | 0/1, 0/2 |

The final speedups were 3.35× and 4.25×. Every retained stage produced output files byte-identical to the starting version for both seeds. Maximum absolute logit differences from the course answers remained `9.53674e-5` and `9.91821e-5` respectively.

For a burst workload we built the starting revision separately and ran it and the final binary in the same allocation with seed 73 and 16 requests. Grading E2E fell from **19,883.326 ms to 5,467.939 ms (3.64×)**. Throughput rose from 0.409 to 1.345 requests/s. Both passed with 0/16 mismatches, the same maximum logit difference of `1.44958e-4`, and byte-identical outputs. The evaluator schedules these arrivals over 1.5 s and rank 0 processes them serially, so later requests wait. At the measured throughput, a 1,024-request run on this configuration would take roughly 13 minutes. The partition limit was two minutes. The full grading workload remains unmeasured.

## What changed

1. **Expert MLP.** Each expert used to copy its inputs and outputs around five successive CUDA kernels. Keep the input and both branches on the device until the down projection finishes, then return the result. Reuse the input buffer for the output. All 17 existing comparison groups passed. The measured reduction of 28,566 copies matched nine avoided copies per expert call across 3,174 calls. [Implementation](../src/tensor.cu)
2. **Incremental decode.** Each request now allocates one GPU KV cache per decoder layer inside inference. Prefill appends the whole prompt. Each subsequent forward processes one token, appends its rotated key and value, and attends over the causal window using absolute positions. The caches are destroyed at the end of the request. A new CPU-oracle test compares a first decoder layer executed as five prompt tokens and three single tokens with the full eight-token output, for two independent inputs. An analytic attention test crosses the 2,047-token sliding-window boundary with single-token appends. Both passed, together with the original checks. [Request lifetime](../src/model.cu) · [Cached attention](../src/layer.cu) · [Test cases](validation/check-kernels.cpp)
3. **Single-row matrix–vector kernel.** Dispatch single-row inputs to a custom FP32 kernel. Each thread computes one output in the original accumulation order. It uses four-float loads for aligned row lengths and scalar loads for other lengths. Multi-row inputs continue to use the tiled kernel. The final suite passed 19 groups. All 18 matrix-product outputs matched the CPU oracle exactly, including expert and vocabulary shapes, partial blocks and zero dimensions. [Kernel and dispatch](../src/tensor.cu)

An earlier single-row kernel split the inner product across a warp and reduced partial sums with shuffle instructions. On the synthetic vocabulary projection the CPU returned `-0.747616291` and the kernel returned `-0.747661114`, exceeding the existing tolerance. We discarded this kernel at the operator gate. We also excluded a trial that reused the previous binary. The replacement was force-built after checking source hashes on the compute node, and Nsight confirmed the new kernel executed.

## Separate GPU profiles

The table summarizes one validated Nsight Systems run per stage for seed 42. Counts and durations cover the interval between the two evaluator synchronizations around online inference.

| Implementation | CPU↔GPU copies | GPU kernel launches | Total GPU kernel time |
| --- | ---: | ---: | ---: |
| Resident weights | 46,258 | 20,518 | 1,377 ms |
| Resident MLP | 17,692 | 20,518 | 1,381 ms |
| KV cache | 13,008 | 8,808 | 568 ms |
| Single-row kernel | 13,008 | 8,808 | 522 ms |

With KV caching, all matrix products took 487.5 ms. After specialization the 2,817 single-row calls took 312.9 ms and the 967 remaining tiled calls took 128.5 ms. The combined matrix-product time fell to 441.4 ms. The final trace still copied 246.8 MB to the GPU and 181.5 MB back during inference.

## Reproduction

Run from the repository root. The validation script builds on the compute node and compares to the frozen CPU starter. The launcher obtains its own Slurm allocation. In the recorded experiments we reused each allocation for its related runs and captured each profile separately from the latency measurements. Local raw logs, traces and output files are under `obj/validation/`, with prefixes `mlp1`, `kv2` and `ordered3`.

```bash
squeue -p mc
squeue --me -p mc
srun -p mc -N 1 -n 1 -c 4 --gres=gpu:1 bash -ec 'make -B -j4 && bash docs/validation/check-kernels.sh'
./run.sh -v -n 1 --seed 42 -o obj/validation/check-42.bin
./run.sh -v -n 2 --seed 17 -o obj/validation/check-17.bin
./run.sh -v -n 16 --seed 73 -o obj/validation/check-73.bin
```
