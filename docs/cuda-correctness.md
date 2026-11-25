# FP32 CUDA correctness checks

This version runs matrix products, bias and residual additions, SiLU, elementwise multiplication, layer normalization, RoPE, grouped-query attention, expert selection and combination, row gathering and greedy token selection on one GPU. Rank 0 still owns request scheduling. The CPU builds expert batches and stages each operator's inputs and outputs. Weights and intermediate tensors cross PCIe on each call. Decode still recomputes the whole prefix.

## Reproduce the operator checks

From the repository root, use one Slurm allocation for the suite. Pass individual names after the script path to repeat a particular check, for example `matmul` or `route`.

```bash
srun -p mc -N 1 -n 1 --cpus-per-task=4 --gres=gpu:1 bash docs/validation/check-kernels.sh
```

The [script](validation/check-kernels.sh) builds the CPU oracle from starter revision `6b7cda2` and links a second binary to the current implementation. The [test driver](validation/check-kernels.cpp) uses deterministic signed inputs and exercises the first decoder layer with course weights. For operations extracted from the model, the driver also uses explicit expected indexing, causal-window averages and tie cases. Each floating-point output must be finite and within `2e-5 + 2e-5 * abs(reference)`. Expert and token identities must agree.

## Results on November 25, 2026

The final suite passed all 17 groups, comparing 113 output tensors and 5,112,291 values.

| Check | Evidence |
| --- | --- |
| Transposed matrix product | Exact agreement across 13 outputs, including zero dimensions, partial tiles, aliased output, expert shapes and the 32,064-row vocabulary projection. |
| Bias, residual, SiLU, multiplication and normalization | Exact agreement. Cases include in-place inputs and constant normalization rows. |
| RoPE and attention | RoPE maximum absolute difference was `5.02e-6`. An analytic 2,049-position test checked the 2,047-position window, causality and query-to-K/V head mapping (`1.53e-5`). Attention with trained weights differed by at most `7.15e-7`. |
| Router, gather, combine and token selection | Five boundary patterns repeated over 259 rows exercised thread-block boundaries, close scores and ties. Both expert IDs matched the starter throughout. Gathered rows, mixed outputs and greedy token IDs matched exactly. |
| Composed layers | Linear, expert MLP and MoE outputs matched exactly on lengths 1, 5 and 17. The full first decoder layer differed by at most `1.19e-7`. |

An early routing test used hand-written expert IDs and failed at the 0.02 cutoff. Rounding a score to a multiple of the FP32 value 0.001 can put it just above that cutoff. The revised test executes the original router directly to obtain the expected IDs.

## End-to-end validation

All runs below used one node, one RTX 3090, one MPI rank and no warm-up. Use `./run.sh -n 1 -v --seed 42` for the single-request comparison.

| Version | Seed | Requests | Mismatches | Grading E2E |
| --- | ---: | ---: | ---: | ---: |
| CPU starter | 42 | 1 | Unavailable | Slurm timeout during inference |
| CUDA matrix product only | 42 | 1 | Unavailable | Slurm timeout during inference |
| CUDA tensor operators and attention | 42 | 1 | 0 | 20,777.041 ms |
| All GPU operators above | 42 | 1 | 0 | 21,874.777 ms |
| All GPU operators above | 17 | 2 | 0 | 29,933.123 ms |

The seed-42 validator reported a maximum absolute logit error of `9.53674e-5` and mean absolute error of `1.27494e-5` for both completed versions. The output binaries for the two completed seed-42 runs had identical SHA-256 hashes. For the two-request run, reproduce with `./run.sh -n 2 -v --seed 17`. Maximum absolute logit error was `9.91821e-5`. Each latency is a single observation. The [original CPU run](cpu-baseline.md) timed out, so its full-request speedup is unknown.

## Transfer profile

A separate Nsight Systems 2025.1.3 run on seed 42 also passed validation. The following totals cover CUDA activity for the single-request process. Nsight reports decimal MB and device activity duration.

| Activity | Count | Volume | Time |
| --- | ---: | ---: | ---: |
| Host to device | 38,374 | 101.809 GB | 11.516 s |
| Device to host | 20,774 | 1.316 GB | 0.075 s |
| All GPU kernels | 20,518 | | 1.348 s |
| Matrix product (subset of kernels) | 10,810 | | 1.256 s |

The current matrix product uploads its weight operand on every call. The next experiment is to keep immutable weights on the GPU, preserving the operator boundaries already checked above. Repeat the same seed and compare H2D bytes, unprofiled grading E2E and mismatches.

To repeat the trace inside a single-GPU Slurm allocation, prefix the rank executable `./main -n 1 -v --seed 42` with `/usr/local/cuda/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none -o obj/validation/cuda-seed42`. Collect totals with `/usr/local/cuda/bin/nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_gpu_kern_sum obj/validation/cuda-seed42.nsys-rep`. Choose a fresh output prefix for another capture.
