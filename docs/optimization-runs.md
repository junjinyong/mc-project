# Eight-GPU optimization experiments

Use one MPI rank per RTX 3090, two nodes, 1,024 requests, validation on and warm-up off for full-workload comparisons. The fixed starting implementation is `40857b3`. Compact run records are in `obj/benchmarks/runs/<label>-*/result.json`; reproduce a row with `python3 docs/validation/benchmark.py run LABEL --nodes 2 --gpus 4 --seed SEED` after building its snapshot. Add `--batch 32` for rows marked 32/32, or the indicated cap for other settings. The benchmark tool uses 16/16 unless overridden.

## November 25 default-launcher validation at `c0bf31f`

The frozen implementation at `c0bf31f` was rebuilt on a compute node from its Git revision. All three runs used the same executable, two nodes with four GPUs each, one rank per GPU, caps 32/32, validation on and warm-up off. The held-out seed was drawn after freezing the inference changes and before running the final series. The component suite passed 20 GPU groups and four CPU fallback checks.

| Seed | Weighted and grading E2E (ms) | Mismatches | Requests/s | Slurm job |
| --- | ---: | ---: | ---: | ---: |
| 42 | 181.295 | 0/1,024 | 646.39 | 100121 |
| 73 | 191.063 | 0/1,024 | 643.82 | 100127 |
| 1352393831 | 186.237 | 0/1,024 | 650.24 | 100132 |

Build with `make -j4` on a compute node. From the login node, run `./run.sh -v -n 1024 --seed SEED` at this revision for each seed above. The archived runs supplied a unique output path with `-o` for cleanup after validation. [Evaluator logs and binary fingerprint](validation/evaluation-c0bf31f.txt)

## Development runs

| Snapshot | Seed | Weighted E2E (ms) | Mismatches | Requests/s |
| --- | ---: | ---: | ---: | ---: |
| batch16-40857b3 | 42 | 16,060.8 | 0/1,024 | 33.20 |
| smallgate-v1 | 42 | 14,103.6 | 0/1,024 | 37.30 |
| pool-v1 | 42 | 11,899.9 | 0/1,024 | 44.97 |
| grouped-v1, warp reduction | 42 | 8,991.7 | 1/1,024 | 57.60 |
| grouped-ordered | 42 | 8,473.2 | 0/1,024 | 61.27 |
| native-fp32 | 42 | 2,885.5 | 0/1,024 | 157.21 |
| dense-tc | 42 | 1,428.2 | 0/1,024 | 266.58 |
| dense-tc | 73 | 1,465.8 | 0/1,024 | 266.71 |
| experts-tc | 42 | 878.3 | 0/1,024 | 360.47 |
| parallel-norm | 42 | 619.0 | 0/1,024 | 443.14 |
| parallel-norm, caps 32/32 | 42 | 430.3 | 0/1,024 | 552.60 |
| warp-router, caps 32/32 | 42 | 282.9 | 0/1,024 | 623.27 |
| warp-router, caps 32/32 | 73 | 269.8 | 0/1,024 | 619.13 |
| priority-v1, caps 32/32 | 42 | 238.9 | 0/1,024 | 646.36 |
| priority-v1, caps 24/24 | 42 | 275.2 | 0/1,024 | 585.05 |
| warp-attn, caps 32/32 | 42 | 248.2 | 1/1,024 | 607.84 |
| batched-sample, caps 32/32 | 42 | 213.3 | 0/1,024 | 639.57 |
| batched-sample, caps 48/48 | 42 | 265.2 | 0/1,024 | 629.07 |
| kv-metadata, caps 32/32 | 42 | 201.4 | 0/1,024 | 637.70 |
| kv-metadata repeat, caps 32/32 | 42 | 226.5 | 0/1,024 | 637.90 |
| kv-metadata, caps 32/32 | 73 | 233.8 | 0/1,024 | 650.54 |
| posted-mpi, caps 32/32 | 42 | 184.6 | 0/1,024 | 646.89 |
| posted-mpi, caps 32/32 | 73 | 193.3 | 0/1,024 | 644.95 |

**Small-row expert projections.** The original decode trace spent 407 ms in separate gate/up projections for two to four routed tokens. One warp now reads contiguous FP32 gate and up weights for one output channel, shares both weight loads across the routed tokens, reduces the dot products and applies SiLU and multiplication. Under the full workload, seed 42 improved by 12.19%. On one GPU the 32-request seed-73 validation passed with zero mismatches. [Original Nsight evidence](kernel-profile.md)

The six-shape MLP test matched the frozen CPU reference within `1.12e-7`. In the repeat Nsight Systems capture (job 99963), two- to four-row decode gate/up kernels took **36.7 ms**, down from 407.0 ms. Total decode kernels fell to 661.9 ms. The seven decode forwards still issued 28,249 allocations and as many frees, taking 298.3 and 265.8 ms of host API time respectively. Test stream-ordered allocation reuse next.

**Allocation reuse.** On devices supporting stream-ordered memory pools, buffers allocate and release on the same default stream as the kernels. Retaining free blocks across synchronous transfers reduced full-workload seed-42 latency by 15.6% relative to smallgate-v1. The six-shape MLP and packed decoder passed their CPU comparisons. Job 99975 provides the full-workload result.

**Grouped experts.** Dispatch one grid across channels and four-row tiles drawn from all active experts. Slots map both routed choices back to their token. A first version with a warp reduction passed the CPU component tests and 32-request evaluator, but one request failed token validation at full scale (grading E2E 9,081.7 ms). The retained 16-channel, 64-K tile accumulates each dot in ascending K order. It matched all standalone MoE outputs exactly and passed the full evaluator. In the first grouped version, the one-GPU trace still counted 35,672 synchronous memcpy calls in seven decode forwards (job 99978). Next, keep activations, routing and KV appends on device.

**GPU-resident inference.** Hidden activations stay on the GPU between layers. Device kernels generate expert tiles, apply rotary embeddings, append per-request keys and values, and read each request’s attention window. Only final logits return to the host from the batched forward. MoE, packed decoder, cached decoder and sliding-window CPU comparisons passed, including reordered requests. Seed 42 improved 65.9% from grouped-ordered at identical batch caps (job 100020). The single-GPU 32-request seed-73 check passed with zero mismatches.

In the GPU-resident seed-73 Systems trace (job 100025), 16 requests packed 274 prompt rows and then ran seven decode passes. Of 241.5 ms of prefill kernel time, 139.2 ms went to dense projections and 84.0 ms to experts. Of 333.5 ms of decode kernels, dense projections took 176.5 ms, experts 87.9 ms and layer norms 57.8 ms. The seven passes issued 245 synchronous copies; measured transfer time was 0.92 ms. The longer host API durations include waiting for earlier GPU work. Reproduce with `MC_PROFILE_REQUESTS=128` and the Systems capture in [the projection guide](kernel-profile.md).

**Tensor Core dense projections.** Store attention and language-head matrices as 16×16 half-precision tiles with a power-of-two scale per matrix. Split FP32 activations into a leading FP16 value and an FP16 residual. Multiply both by the same weights with WMMA, then combine their FP32 accumulators across short K segments. Bias is applied after rescaling. Packed and cached decoder tests agreed with the frozen CPU implementation within `2.39e-7`. Full evaluator jobs 100031 and 100032 passed on seeds 42 and 73. Seed 42 was 50.5% faster in weighted E2E than the resident-FP32 snapshot.

**Grouped Tensor Core experts.** Group the two selected slots per token into 16-row expert tiles. Gate and up share packed inputs and one grid, then activation and packing feed the down projection. The device retains a scaled FP16 representation of each expert matrix and the host retains its original FP32 weights. The maximum absolute error in the standalone MoE CPU comparison was `8.65e-7`. Packed and cached decoder tests also passed. Job 100036 reduced seed-42 weighted E2E by 38.5% from dense-tc.

**Parallel layer normalization.** The experts-tc Systems trace (job 100037, 286 prefill rows and seven 16-row decode passes) attributed 57.4 of 164.4 ms of decode kernel time to normalization, 55.5 ms to Tensor Core products, and 32.4 ms to the 16-output router projection. Each normalization block now reduces mean and centered variance across warps. Twelve CPU comparisons passed, maximum absolute error `2.63e-6`. At unchanged caps, job 100043 improved full-run latency by 29.5%.

**Batch size and router projection.** Raising both batch caps from 16 to 32 on parallel-norm reduced weighted E2E by 30.5% with zero mismatches. The next change assigns one warp to each router dot product and selects both experts in the same block, retaining quantization and tie handling. At fixed caps of 32/32, seed 42 improved another 34.3%. Both full seeds passed (jobs 100049 and 100051), as did routing, MoE and packed decoder CPU checks. The launcher now defaults to two nodes and caps 32/32.

**Dispatch by priority.** In the warp-router Systems trace (job 100052), 580 packed prefill rows took 80.9 ms, including 51.4 ms of Tensor Core kernels and 7.5 ms of attention. Seven decode passes of 32 rows took 107.7 ms, including 62.2 ms of Tensor Core kernels and 10.9 ms of attention. Since a full batch can occupy a worker for this long, rank 0 now drains arrived requests and dispatches by descending reported priority, FIFO within a priority. Idle workers immediately take available work, and EOS and submission still operate per request. At matched caps on seed 42, weighted E2E fell 15.6% from 282.9 to 238.9 ms (job 100059).

**Rejected latency candidates.** On priority-v1, caps 24/24 increased seed-42 latency to 275.2 ms from 238.9 ms at 32/32. A warp-reduced attention dot product with parallel exponentiation passed the CPU head, window, cached-window and packed decoder checks, then produced one incorrect token on the full workload and measured 248.2 ms (grading 250.7 ms). Reverted its change in reduction order.

**Tensor Core counters.** Nsight Compute job 100071 sampled the first dense query during prefill (601 prompt rows) and the first grouped gate/up during decode (32 rows). The prefill launch measured 426 µs, 46.4% SM throughput, 25.3% DRAM throughput and 91.9% L2 sector hits. The decode expert launch measured 94 µs, 25.5% SM throughput and **91.2% DRAM throughput, 830 GB/s**. The latter has little remaining DRAM bandwidth on this GPU. Both captures passed validation. Reproduce on the annotated warp-router binary with `MC_BATCH_SIZE=32 MC_PROFILE_REQUESTS=256` and the `prefill-dense` and `decode-expert` profiling actions.

**Batched sampling.** Compute the greedy token for every row of the language-head output in one grid before copying logits to host. Each request receives its complete logits at the original generation step, with the same lowest-index tie break. This removes a second upload and launch per request per step. The argmax component and 32-request validation passed. At caps 32/32 the full evaluator measured 213.3 ms with zero mismatches (job 100081), 10.7% below priority-v1. Raising the caps to 48/48 increased latency by 24.3% with similar throughput. Keep 32/32.

**KV metadata and service time.** Replace 32 per-layer metadata uploads with a single host-to-device transfer per packed forward. Cache pointers, positions and request ownership are unchanged. The two seed-42 repeats averaged 214.0 ms, close to the preceding 213.3 ms single measurement. No standalone weighted-latency gain is established. In the diagnostic 8-GPU run (job 100099, seed 42), all 1,024 request IDs were accounted for. Weighted dispatch-to-submission service was 188.1 of 219.2 ms. Across 18 full batches, mean worker prefill was 84.4 ms and seven decode forwards took 105.2 ms. Mean time in the entire worker batch was 249.3 ms, including output handling and any waits on MPI. Two remote full batches took 375.6 and 606.6 ms despite ordinary forward times. Test posting receive buffers before the GPU finishes.

**MPI result delivery.** Rank 0 posts all return headers and FP32 logit buffers when it dispatches a batch. Each worker issues nonblocking sends as requests finish, retains their buffers, and waits before releasing them. Receive order preserves the slot header even for early EOS. Two-rank seed 73 passed 0/128, followed by full eight-GPU checks on seeds 42 and 73 (jobs 100108 and 100112). Compare with the KV-metadata repeats above.
