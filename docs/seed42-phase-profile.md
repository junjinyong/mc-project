# Seed-42 latency variation on b5 and b6

November 27, 2026. The frozen implementation at `df9c6ae` scored 157.957 ms in job 101495 and 125.803 ms in job 101503 on the same hardware and seed. Both had zero mismatches. The model loaded in 26.779 and 13.763 s **outside the timer**. The measured workload lasted 1.580 and 1.573 s. The older run logs contain aggregate scores only. [Historical runs](latency-round-four.md#frozen-release-and-normal-launcher)

We tested whether the variation occurs before assignment, during prefill or decode, or after the worker completes. The specific hypothesis was that a longer batch service interval delays both the requests on that worker and subsequent assignments. A slow trace dominated by time before first observation or after completion with steady forward durations would contradict this explanation. All jobs used the same two exclusive nodes, eight RTX 3090s, one MPI rank per GPU, caps 16/16, FIFO prefix reuse, 1,024 requests, seed 42 and no warm-up. The scoring binary was the archived release. Only isolated diagnostic builds have timestamps.

## Historical reproduction and observer effect

Six matched pairs alternated scorer/probe order on consecutive placements of b5/b6. The unprofiled scorer averaged **125.685 ms** (124.342–126.886) and the host probe averaged **125.940 ms** (124.651–127.766). Their paired mean difference was **+0.255 ms**, with individual differences from −2.234 to +1.888 ms. An approximate paired t interval for the mean is −1.19 to +1.70 ms (95%, six differences, conditional on these allocations). An unchanged scorer/scorer pair, job 103119, returned 125.606 and 124.231 ms. These observations support using the probe to resolve a tens-of-milliseconds change. Sub-millisecond tuning still needs uninstrumented comparisons. [Measurements and executable hashes](validation/seed42-phases/measurements.tsv)

The historical 157.957 ms observation came after the previous implementation had run on the same allocation. Replaying the same predecessor and release order produced **132.764 → 123.869 ms** in job 103142. Running the predecessor and then the host probe produced **131.389 → 127.987 ms** in job 103145. Model load took 14.672 and 13.698 s for those two second arms. The previous binary running first is insufficient by itself to reproduce the outlier. These are diagnostic controls; their differences do not estimate probe overhead.

## Where an ordinary seed-42 request spends time

The table averages the six host-only traces above, giving each run equal weight. All had total priority 1,970, 8,192 generated tokens and zero mismatches. The largest minimum-RTT clock calibration half-width across these runs was 1.56 µs.

| Priority-weighted phase | Mean ms | Min–max ms across runs |
| --- | ---: | ---: |
| Scheduled arrival to first observation (residual) | 10.64 | 8.16–13.05 |
| First observation to assignment | 16.80 | 14.29–18.90 |
| Assignment to worker wave | 0.10 | 0.09–0.13 |
| All-new prefill forwards | 20.43 | 18.92–22.18 |
| Mixed forwards with late admissions | 5.92 | 4.24–7.38 |
| Pure decode forwards | 66.77 | 66.22–67.11 |
| Other time inside worker service | 3.56 | 3.31–3.84 |
| Worker completion to rank-0 submission | 1.71 | 1.46–1.99 |
| **Total weighted E2E** | **125.94** | **124.65–127.77** |

Pure width-16 decode contributed **50.11 ms** of the 66.77 ms of pure decode; this is weighted time across the participating requests. It is a subset of the table. The per-forward median at that width averaged **10.264 ms**. Looking only at first-time graph widths gives 3.17 ms of weighted time for their entire forwards, including ordinary computation. The host waited 59.78 ms in the blocking next-token-ID read across all forward types; that interval includes unfinished GPU work. It is already in the forward rows.

The fastest and slowest host-only traces differed by 3.114 ms. Their combined pre-assignment intervals differed by +2.135 ms, pure decode by +0.605 ms, and prefill plus mixed by −0.194 ms (slow minus fast). These are observations of ordinary variation on this day. They cannot assign the historical 32.153 ms gap to any phase.

### Why requests waited for assignment

In the same six host-only traces, **16.375 of 16.799 priority-weighted ready-queue ms (97.48%)** elapsed while all eight workers already had an assigned batch. The remaining 0.424 ms includes transitions when at least one worker had submitted its last output. For each worker and batch, take the interval from its first initial assignment through its last rank-0 submission, including any refill. For each request intersect its first-observation-to-assignment interval with the time covered by eight distinct workers, then weight the intersection by priority. All required timestamps are on rank 0. This measures outstanding batches, including host and communication time. Six-run mean ready-queue waits within priorities 5–10 and 1–2 were **0.314 and 22.680 ms**, respectively, using each cohort's own priority sum.

The dispatcher takes whatever has arrived when a worker asks for work. An initially partial batch can ask for one refill after two forwards. Under a burst, an arrived request can wait for that refill or for a subsequent batch. The separate 10.640 ms scheduled-arrival-to-first-observation residual includes evaluator release timing and waiting for the dispatcher to dequeue. The current traces do not distinguish those two contributions. [Dispatch and refill](../src/model.cu)

### Prefill/decode placement and KV handoff

Each GPU keeps each assigned request through its prompt forward and subsequent decode steps. A refill can put fresh and incumbent requests in the same forward. In the six host-only seed-42 traces, the shares of **summed worker forward wall time** were 21.69% all-new prefill, 7.31% mixed and 71.01% pure decode. Use the clock-aligned forward-to-end intervals, counting a forward once per worker. On average **98.45% of pure prefill worker-time overlapped pure decode on at least one other worker**, while 50.79% of prefill worker-time occurred with three or more workers in pure prefill simultaneously. These are host forward intervals; they measure the observed flexible schedule and cannot predict a specialized pool's E2E. In particular, a fixed two-prefill-worker cap would change concurrency during bursts.

A handoff after prefill needs the prompt KV at the decode worker. At the current FP32 layout each prompt token has 32 layers × 2 (K,V) × 4 heads × 128 channels × 4 bytes = 128 KiB. Without destination prefix reuse, the 19,803 prompt tokens across 1,024 requests represent 2.596 GB, or 2.417 MiB per request. The measurements below use uniform 19-token prompts and one contiguous payload. Each transfer goes from source GPU to pinned host memory, across MPI, and from pinned memory to the destination GPU. Timing ends when the destination confirms completion. The measured source GPU reported no CUDA peer access to either local destination. Jobs 103159 and 103160 used b5/b6 with the production UCX transport and one transfer at a time. Each job ran five warm-ups followed by 31 timed transfers per size and route, with destination byte verification. Entries are the two job medians, in milliseconds.

| Route | 1 request, 2.375 MiB | 16 requests, 38 MiB |
| --- | ---: | ---: |
| b5 GPU0 → b5 GPU1 (same NUMA node) | 0.414 / 0.411 | 6.497 / 6.482 |
| b5 GPU0 → b5 GPU2 (cross-NUMA) | 0.411 / 0.414 | 6.476 / 6.517 |
| b5 GPU0 → b6 GPU0 (InfiniBand) | 0.419 / 0.420 | 6.415 / 6.426 |

The test excludes packing the real per-layer allocations, contention, decode-queue admission and overlap with inference. A batched copy exposes its full duration to requests that must await the whole payload. Chunked handoff can change that tradeoff. Static phase specialization could isolate decodes from new prompts and form more uniform batches, but its two queues and fixed capacities also introduce waiting. There is no scored phase-disaggregated implementation in this comparison. [Transfer fixture](validation/kv-handoff.cpp) · [Allocation runner](validation/kv-handoff.sh)

To repeat on an available pair after checking the partition queue, run `salloc -p mc -N2 --ntasks-per-node=4 --nodelist=b5,b6 --exclusive --gres=gpu:4 -t 2:00 bash docs/validation/kv-handoff.sh` from the repository root.

## Where a full-width decode forward spends time

Jobs 103147 and 103151 collected 77 and 79 sampled width-16 pure decode forwards across the eight workers. Over these 156 samples the host forward took **10.281 ms**, the CUDA-event interval around the 32-layer graph averaged **9.832 ms**, and the graph-end-to-logits/argmax-end device interval averaged **0.355 ms**. The mean per-sample graph share of wall time was **95.75%**. This includes on-stream gaps between kernels. It identifies the region to inspect for compute, memory traffic and idle time. In these two matched pairs the unprofiled release scored 125.565/125.321 ms and the device-sampled probe 126.956/126.649 ms. The observed end-to-end cost, including the host probe, was +1.392/+1.328 ms; these runs are excluded from the six-pair host comparison.

The next profiling question is which kernels and inter-kernel gaps account for the measured 9.832 ms. A short one-rank Nsight Systems capture of a steady width-16 graph can separate expert projections, dense projections, attention and dispatch gaps. This addresses the ordinary service cost. Attribution of the historical outlier requires observing another slow run with the host probe active.

## Measurement

The host trace records monotonic timestamps in preallocated per-writer buffers. A refill helper and its dispatcher use separate buffers. Records map every request, including late admissions and early completions, to the forwards it participated in. The worker reports the number of fresh requests in each group, so a forward shared by newly admitted and already decoding requests is counted as mixed. Clock calibration uses 16 MPI round trips per peer after the measured workload, and file writes occur during model destruction. The protected evaluator and CUDA synchronization points are unchanged.

All times in the phase breakdown use the evaluator's request priority weights. First observation is the return of the public dequeue API. The scheduled-arrival-to-observation residual includes the producer release, polling and small differences between the boundary timestamps. Handoff covers assignment through the worker's receipt of the initial or refill wave. Worker gaps include KV setup, prefix restoration, refill, output draining and time between a request's forwards. Result return runs from the worker's completion callback through rank 0's submission call. Prefill, mixed and decode are host-wall durations on the request's critical path. The blocking token-ID read can wait for earlier GPU execution.

An additional diagnostic samples one in four eligible pure width-16 replays on each worker. Sampling starts after a graph for that width has been instantiated. It records three CUDA events on the replay stream, before graph launch, after the graph, and after the logits head and argmax. Events are allocated before the measured workload and read after the course synchronization. Device elapsed time can include stream idle intervals. These samples cover steady full-width decode only. [Host and GPU instrumentation](validation/seed42-phases/prepare.py) · [Event boundaries](validation/seed42-phases/gpu-samples.h) · [Analysis and closure checks](validation/seed42-phases/analyze.py)

## Reproduction

From the repository root, use the archived scoring executable at `obj/validation/round-four/release/main` (SHA-256 `1560055cb311e8e9ae461d76e2f29120e3f629edd2042b26605a6bf76902b4d7`). If that local artifact is unavailable, build `df9c6ae` separately with `make -B -j6` on a compute node and place its executable there. The optional historical-predecessor test uses `d9f09fa` under `round-four/base/main`. Prepare fresh diagnostic directories once. Each preparation modifies only the disposable model source and headers.

```bash
r="$PWD/obj/validation/seed42-phases"
d=docs/validation/seed42-phases
for mode in trace gpu; do
    mkdir -p "$r/$mode"
    git archive df9c6ae Makefile include src run.sh | tar -x -C "$r/$mode"
done
python3 "$d/prepare.py" "$r/trace"
python3 "$d/prepare.py" "$r/gpu" --gpu
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 make -C "$r/trace" -j6
srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 make -C "$r/gpu" -j6
pair() {
    salloc -p mc -N2 --ntasks-per-node=4 --nodelist=b5,b6 \
        --exclusive --gres=gpu:4 -t 2:00 bash "$d/run.sh" "$@"
}
pair off on
pair on off
python3 "$d/analyze.py" "$r/runs" "$r/summary.tsv"
```

Repeat the two orders as listed in the run ledger. Use `pair old off` and `pair old on` to reproduce the predecessor condition, or `pair off gpu` and `pair gpu off` for the device samples. The runner validates outputs before discarding them. [Runner](validation/seed42-phases/run.sh)
