# Eight-GPU optimization experiments

Use one MPI rank per RTX 3090, two nodes, 1,024 requests, validation on and warm-up off for full-workload comparisons. The fixed starting implementation is `40857b3`. Compact run records are in `obj/benchmarks/runs/<label>-*/result.json`; reproduce a row with `python3 docs/validation/benchmark.py run LABEL --nodes 2 --gpus 4 --seed SEED` after building its snapshot. Unless specified, the worker and prefill caps are both 16.

| Snapshot | Seed | Weighted E2E (ms) | Mismatches | Requests/s |
| --- | ---: | ---: | ---: | ---: |
| batch16-40857b3 | 42 | 16,060.8 | 0/1,024 | 33.20 |
| smallgate-v1 | 42 | 14,103.6 | 0/1,024 | 37.30 |
| pool-v1 | 42 | 11,899.9 | 0/1,024 | 44.97 |

**Small-row expert projections.** The original decode trace spent 407 ms in separate gate/up projections for two to four routed tokens. One warp now reads contiguous FP32 gate and up weights for one output channel, shares both weight loads across the routed tokens, reduces the dot products and applies SiLU and multiplication. Under the full workload, seed 42 improved by 12.19%. On one GPU the 32-request seed-73 validation passed with zero mismatches. [Original Nsight evidence](kernel-profile.md)

The six-shape MLP test matched the frozen CPU reference within `1.12e-7`. In the repeat Nsight Systems capture (job 99963), two- to four-row decode gate/up kernels took **36.7 ms**, down from 407.0 ms. Total decode kernels fell to 661.9 ms. The seven decode forwards still issued 28,249 allocations and as many frees, taking 298.3 and 265.8 ms of host API time respectively. Test stream-ordered allocation reuse next.

**Allocation reuse.** On devices supporting stream-ordered memory pools, buffers allocate and release on the same default stream as the kernels. Retaining free blocks across synchronous transfers reduced full-workload seed-42 latency by 15.6% relative to smallgate-v1. The six-shape MLP and packed decoder passed their CPU comparisons. Job 99975 provides the full-workload result.
