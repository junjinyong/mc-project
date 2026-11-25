# Expert projections and independent GPU request workers

On November 25, 2026, we tested two changes against `c00800c` on one node. All timings below use the course evaluator with validation on and warm-up off. Grading E2E includes queueing, inference, communication and submission on rank 0.

## Single-token expert projection

The seed-42 trace identified 1,126 single-row 4,096→448 projections taking 151.1 ms of the 522.2 ms of total GPU kernel time. The original launch used only 14 one-warp blocks. The new kernel computes one expert's gate and up branches together, then writes `SiLU(gate) × up`. One thread owns each output and keeps the original FP32 accumulation order. The 448 outputs span 112 four-thread blocks. Multi-row expert projections and the down projection keep their prior implementation. [CUDA implementation](../src/tensor.cu)

In a separate seed-42 Nsight run, the fused kernel, including activation and multiplication, took **103.7 ms across 563 calls**. The whole request issued **7,119 launches** and used **476.5 ms of GPU kernel time**, compared with 8,808 and 522.2 ms in the original trace. The following latency measurements were collected without Nsight. [Original trace and dimensions](incremental-decode.md#fp32-roofline-estimate-for-seed-42)

| Single GPU | Original | Fused projection | Comparison |
| --- | ---: | ---: | --- |
| 1 request, seed 42 | 734.9 ms | 692.7 ms | Same allocation, original first |
| 1 request, seed 42 | 723.9 ms | 683.2 and 671.8 ms | Second allocation, final binary before and after original |
| 16 requests, seed 73 | 5,578.5 ms | 5,119.1 ms | Same allocation, fused first |

## Request distribution

Each MPI rank selects a node-local GPU before loading the full model. Rank 0 runs inference locally and starts one host dispatcher thread for each remote rank. Each free worker takes one request from the evaluator's FIFO queue. The dispatcher retains the request ID until the worker returns generated tokens and the full logit tensor. Rank 0 submits each result immediately. Each request keeps its KV cache on one device. [Worker implementation](../src/model.cu) · [Launcher](../run.sh)

| Requests and seed | GPUs | Grading E2E (ms) | Throughput (requests/s) | Mismatches |
| --- | ---: | ---: | ---: | ---: |
| 16, seed 73 | 1 | 5,102.6 | 1.436 | 0/16 |
| 16, seed 73 | 4 | 1,268.0 | 5.089 | 0/16 |
| 16, seed 73, final repeat | 1 | 5,083.4 | 1.441 | 0/16 |
| 16, seed 73, final repeat | 4 | 1,261.9 | 5.096 | 0/16 |
| 17, seed 42, default launcher | 4 | 1,319.0 | 4.779 | 0/17 |
| 128, seed 17 | 4 | 10,661.7 | 5.617 | 0/128 |

The first two rows used the same worker binary in one allocation with four GPUs reserved. Changing only the rank count gave a **4.02× speedup in grading E2E** and **3.54× higher throughput**. The final repeats restored the lifetime of the multi-row scratch buffer to match the original path. The seed-42 single-request and seed-73 burst outputs matched the original byte for byte, including the full logit tensors. The final kernel suite passed 19 GPU groups and four CPU fallback checks.

## Where the 128-request burst spends time

A separate profiling build timestamped the interval from the return of dequeue on rank 0 until just before submission. This includes local inference or the entire remote round trip. Four distinct device PCI bus IDs served 32, 32, 33 and 31 requests in rank order. All 128 request IDs were unique, and output matched the uninstrumented run byte for byte.

For that run, the priority-weighted mean service interval was **694.4 ms**. Subtracting it from the same run's **10,629.3 ms** weighted E2E leaves **9,934.9 ms (93.5%)** before service, including release lag, queue wait and timestamp overhead. The production run took 22.79 s to submit its last result. Extrapolating its throughput to 1,024 requests gives about 182 s before model loading or validation. The partition limit was 120 s. The official size was first measured in the [subsequent batching experiments](gpu-batching.md#grading-workload).

## Experiments proposed at this checkpoint

1. Test FP32 decode with up to two requests already queued on one GPU. At this checkpoint `decode_batch` processed each request serially. The subsequent [batching experiments](gpu-batching.md) compare independent prefill and decode caps on the 128- and 1,024-request workloads.
2. Compare batch sizes one and two on the single-request check and the same 128-request burst. Record output agreement, batch service time and unprofiled grading E2E before trying four. A separate Tensor Core experiment can target the prefill query projection, where one prompt supplies multiple rows. Keep the FP32 path as the reference and validate routing, generated tokens and full logits before expanding coverage.

## Reproduction

Use revision `5328f0c` to reproduce these historical worker timings. From a later checkout, set `MC_BATCH_SIZE=1` to isolate the one-request-per-worker path. Run from the login node and let each launcher invocation request its own allocation.

```bash
squeue -p mc
squeue --me -p mc
export MC_BATCH_SIZE=1
srun -p mc -N 1 -n 1 -c 8 --gres=gpu:1 make -j6
GPUS_PER_NODE=1 ./run.sh -v -n 1 --seed 42 -o obj/one-42.bin
GPUS_PER_NODE=1 ./run.sh -v -n 16 --seed 73 -o obj/one-73.bin
./run.sh -v -n 16 --seed 73 -o obj/four-73.bin
cmp obj/one-73.bin obj/four-73.bin
./run.sh -v -n 128 --seed 17 -o obj/four-128.bin
```

The historical timings are summarized in [the historical run table](validation/historical-runs.tsv). To repeat the kernel checks on one GPU, run `bash docs/validation/check-kernels.sh` on a compute node and then `CUDA_VISIBLE_DEVICES="" obj/validation/gpu-check compare-cpu window`.
