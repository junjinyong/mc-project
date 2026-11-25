# GPU-local batching

Each free MPI worker takes up to `MC_BATCH_SIZE` requests already available on rank 0. It starts immediately on a partial batch. The launcher defaults to 16. `MC_PREFILL_BATCH` defaults to the worker cap and can independently limit how many of those requests share one prefill forward pass. A decode pass uses one new token per active GPU request. The CPU fallback uses the full prefix for each request.

Linear projections, normalization and expert routing operate on consecutive token rows. The MoE groups rows by their selected experts. Attention spans identify each request's rows, absolute RoPE offset and layer-local KV cache. Prompts can have different lengths without padding. The output head reads the last row of each span. Requests reaching EOS or the token limit submit their full logits and generated tokens by request ID, including through MPI. Other members of the batch continue decoding. [Worker and output mapping](../src/model.cu) · [Attention and routing](../src/layer.cu)

## Scaling on four RTX 3090s

These unprofiled runs used one node, four MPI ranks, 128 requests, seed 17, validation on and warm-up off. Batch sizes are upper bounds. The evaluator's weighted latency starts at scheduled arrival. Commit `5328f0c` measured 10,661.8 ms at 5.604 requests/s in the new baseline run.

| Worker cap | Single-request prefill E2E (ms) | Single-request prefill (requests/s) | Packed prefill E2E (ms) | Packed prefill (requests/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10,624.6 | 5.634 | 10,624.6 | 5.634 |
| 2 | 8,789.1 | 7.062 | 7,820.2 | 7.935 |
| 4 | 8,172.9 | 7.493 | 6,307.9 | 9.806 |
| 8 | 7,601.0 | 8.673 | 5,415.6 | 12.332 |
| 16 | 8,058.3 | 9.631 | 4,867.0 | 15.986 |
| 32 | 9,120.2 | 10.641 | 5,359.9 | 17.458 |
| 64 | — | — | 8,053.9 | 11.515 |

The packed-prefill columns use the same cap for prefill and decode. With prefill held at one, raising the decode cap from 8 to 32 improved throughput but increased weighted E2E by 20%. A request that generates all eight tokens completes only after its batch has processed all prompts and seven decode steps.

At a fixed worker cap of 16, prefill caps 1, 4, 8 and 16 gave **8,058.3, 5,810.8, 5,473.9 and 4,867.0 ms**. At worker cap 32, prefill 16 and 32 gave 5,392.3 and 5,359.9 ms. For this workload a larger packed prefill generally helped, with diminishing gains in the last comparison. A separate seed-73 run at 16/16 gave 5,853.1 ms and 13.869 requests/s with 0/128 mismatches.

## Grading workload

The following measurements used 1,024 requests on four GPUs with warm-up off. These are course-evaluator runs on the listed seeds. The course score uses five grader-selected seeds.

| Seed | Worker cap | Prefill cap | Grading E2E (ms) | Throughput (requests/s) | Mismatches |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 8 | 8 | 38,063.4 | 13.746 | 0/1,024 |
| 42 | 16 | 16 | 29,333.0 | 17.977 | 0/1,024 |
| 42 | 32 | 32 | 29,426.2 | 18.555 | 0/1,024 |
| 42 | 64 | 64 | 30,397.6 | 20.289 | 0/1,024 |
| 42, default launcher repeat | 16 | 16 | 29,999.8 | 17.756 | 0/1,024 |
| 73, default launcher | 16 | 16 | 31,685.9 | 15.777 | 0/1,024 |

Keep 16/16 as the default. It won the 128-request comparison, while the 0.3% gap between 16 and 32 in the first full-size comparison was smaller than the 2.3% difference between the two 16/16 runs. The 64/64 run finished the last request sooner but had a higher weighted mean latency. An isolated request on one GPU took 682.0 ms and matched the archived single-request output byte for byte.

The generated lengths in the first full run were all eight. The packed decoder regression test separately checks removing a sequence and reordering the remaining requests. It compares all 49,152 layer outputs to independent full-prefix CPU results for three different prompt lengths (maximum absolute error `1.19e-7`).

A separate rank-0 timing build repeated seed 42 at 16/16. Workers took four singletons, one batch of 12 and 63 batches of 16, accounting for all 1,024 IDs. The workers served 257, 269, 241 and 257 requests. In this diagnostic run, weighted E2E was 31,273.5 ms and weighted service from dequeue return to submission was 3,627.1 ms, including remote round trips. The residual was **27,646.4 ms (88.4%)**, mostly time in the queue. Use the uninstrumented rows above for performance comparisons.

The 15 seed-17 trials at 128 requests produced byte-identical output to the pre-batching binary, including all logit rows. The full-size seed-42 trials at caps 8, 16, 32 and 64 also matched each other byte for byte. A 17-request seed-42 run with worker cap 3 and prefill cap 2 matched its archived output. The final suite passed 20 GPU groups and four CPU fallback checks.

## Phase and kernel evidence

A separate Nsight Systems build annotated forward passes on one GPU. For 24 requests with seed 73 it captured one group of eight. Two packed prefill passes handled 94 and 63 token rows. Each of seven decode passes handled eight rows. Timings below cover these forward calls and exclude sampling, MPI and queue wait. The profiled run passed with zero mismatches.

| Metric for the captured group | Prefill | Decode |
| --- | ---: | ---: |
| Sum of forward intervals | 1,021.0 ms | 1,283.1 ms |
| GPU kernels | 6,210 calls / 427.9 ms | 13,816 calls / 764.6 ms |
| Tiled matrix multiplication | 391.1 ms | 482.4 ms |
| Single-row fused expert gate/up | 7.8 ms | 166.9 ms |
| Host-to-device plus device-to-host copies | 6,286 / 2.66 GB | 26,214 / 0.97 GB |

The tiled FP32 kernel used 38 registers per thread and 2,112 bytes of static shared memory per block in both phases. Its 16×16 tile stays fixed as batch size changes. Larger groups change the row count, grid geometry and working set. Shared projections use all packed rows, each expert sees only its routed rows, and attention runs separately per request.

The 4,096→2,048 query projection is identifiable by its 128 output tiles. Across 32 layers, prefill processed 157 valid rows in 31.46 ms (84.29 GFLOPs, **2.68 TFLOP/s**). Decode processed 56 in 37.62 ms (30.06 GFLOPs, **0.80 TFLOP/s**). These effective rates count two FLOPs per multiply-add on valid rows. They are about 7.5% and 2.2% of the RTX 3090 FE's 35.6 TFLOP/s FP32 peak. DRAM utilization and warp stalls were not measured. Compare row-specific tiles with these shapes before attributing the remaining gap to compute saturation or register pressure. [Hardware peak and model dimensions](incremental-decode.md#fp32-roofline-estimate-for-seed-42)

The follow-up at the default cap of 16 measured 407.0 ms in two- to four-row expert gate/up projections across seven decode steps. A two-row launch reached 11.3% SM throughput and 6.7% DRAM throughput. Test this kernel with the batch caps held fixed and evaluate full-workload weighted E2E. [Nsight Systems and Compute measurements](kernel-profile.md)

## Reproduction

Run each launcher invocation from the login node. Reuse one allocation for repeated trials where possible.

```bash
squeue -p mc
squeue --me -p mc
srun -p mc -N 1 -n 1 -c 8 --gres=gpu:1 make -j6
MC_BATCH_SIZE=8 MC_PREFILL_BATCH=1 ./run.sh -v -n 128 --seed 17 -o obj/decode8.bin
MC_BATCH_SIZE=8 MC_PREFILL_BATCH=8 ./run.sh -v -n 128 --seed 17 -o obj/packed8.bin
cmp obj/decode8.bin obj/packed8.bin
./run.sh -v -n 1024 -o obj/grading-42.bin
```

Historical evaluator results are consolidated in [the historical run table](validation/historical-runs.tsv). Selected default-run logs remain in `obj/validation/batching/`. The commands above regenerate comparison outputs.

## Benchmark preparation check

On November 25, 2026, the [benchmark tool](validation/benchmark.py) built commit `40857b3` and a separate working-tree snapshot on a compute node. All 14 source, header and launcher/build file hashes matched. Two unprofiled seed-42 runs on one node, four GPUs, 1,024 requests, caps 16/16 and warm-up off measured **30,862.0 and 29,280.7 ms weighted E2E**. Both had zero mismatches and their output binaries matched byte for byte. The 5.12% difference is a same-source repeat and illustrates why marginal gains need replication. Jobs 99896 and 99905 have raw logs and manifests in `obj/benchmarks/runs/`. [Reproduction workflow](../.agents/skills/mc-inference-experiment/SKILL.md)

The same commit on two nodes with four GPUs each measured **16,060.8 ms weighted E2E**, 33.20 requests/s and zero mismatches (job 99915). The seed, request count, batch caps and warm-up matched the four-GPU runs. This is the eight-GPU baseline for future implementation comparisons. Reproduce with `python3 docs/validation/benchmark.py run batch16-40857b3 --nodes 2 --gpus 4 --seed 42` after building that label from `40857b3`.
