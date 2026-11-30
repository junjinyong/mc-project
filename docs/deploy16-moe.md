# Deployment comparison and full-width MoE headroom

**November 29, 2026.** The shipped cap-16 executable averaged **112.793 ms** unprofiled Weighted E2E and the experimental cap-16 executable averaged **113.103 ms**. Each arm validated 6,144 requests with zero mismatches. Both used two exclusive nodes, eight RTX 3090s, 1,024 requests, FIFO prefix KV, caps 16/16 and warm-up off. These are six pairs, four on seed 42 and two on 73. [Original evaluator results and SHA-256 hashes](validation/deploy16/comparison.tsv)

| Seed and node pair | Deploy first, experiment − deploy (ms) | Experiment first, experiment − deploy (ms) | Deploy mean | Experiment mean |
| --- | ---: | ---: | ---: | ---: |
| 42, b1/b7 | +0.790 | −1.223 | 113.103 | 112.887 |
| 42, b5/b6 | +1.064 | +0.332 | 111.211 | 111.909 |
| 73, b1/b7 | +0.376 | +0.517 | 114.066 | 114.513 |

We reused the exact executable hashes from the previous study, deployment `0c75c176cda7` and experiment `c99113cc99a4`. Both used the same MPI/UCX launcher settings, and the two runs within each pair were sequential. The seed-42 aggregate was **112.157 vs 112.398 ms**. The earlier single deployment run at 133.721 ms and seed-42 experimental mean at 114.502 ms used different allocations. The 19.219 ms gap did not reproduce, including on the original deployment nodes. Its historical cause is unknown. [Previous measurements](width24-decision.md#frozen-comparison)

## How much time serves expert weights

We captured three steady full-width pure decode steps on one worker in each of two real eight-GPU runs (seed 42). Nsight Systems measured gate/up plus down at **4.344 and 4.270 ms** across 32 layers. Routing, expert tile construction, input packing, activation and final combination took another **0.849 and 0.844 ms**, excluding the preceding RMSNorm. Results below concern the two projections; improving the other operations is a separate opportunity. The diagnostic runs had 0/1,024 mismatches but the profiler altered scheduling: their Weighted E2E was 190.275 and 171.539 ms. Use the six unprofiled pairs for scoring. [Device timings, exact route fingerprints and encoded payload sizes](validation/deploy16/timings.tsv)

After the second online evaluation, a standalone read-only kernel replayed the exact active expert IDs on the same worker GPU (device 1, PCI 0000:82:00.0). It streamed the actual model's packed tile headers and valid payload words into a checksum, using eight timed repetitions per shape. Each group streamed all 32 layers, separately for gate/up and down. The online inference completed every operation before this microbenchmark began. Nsight maps CUDA ordinal 1 to the replay PCI address and GPU UUID bd79138f-ebd7-f795-02a7-ef21099ac247. [Expert masks](validation/deploy16/online-masks.tsv) · [Packed stream implementation](validation/deploy16/packed-stream.cu) · [Per-shape measurements](validation/deploy16/packed-stream.tsv)

| Per width-16 step, job 107296 | Gate/up | Down | Both |
| --- | ---: | ---: | ---: |
| Production kernels, ms | 2.758 | 1.513 | 4.270 |
| Selected packed weights and headers, decimal GB | 2.008 | 1.004 | 3.012 |
| Same-layout weight-only stream, ms | 2.426 | 1.294 | 3.720 |
| Difference from the measured stream, ms | **0.332** | **0.219** | **0.550** |

**0.550 ms per step is an engineering reference.** Even a projection that did its arithmetic and intermediate I/O in the measured stream time would only recover that amount. This benchmark has different instructions and access ordering, so it gives neither a guaranteed speedup nor a universal limit. Replaying the first online capture on another 3090 yielded a similar 0.552 ms difference. The device's 936.096 GB/s peak and 6,291,456-byte L2 give a separate optimistic lower bound of **3.211 ms** for the second capture by dividing the 3.012 GB of distinct active weights, less one fully useful L2, by peak bandwidth. That leaves **at most 1.059 ms per step** for these two projections under the current representation and kernel organization. The measured contiguous read bandwidth on b3 was 870.188 GB/s. Re-encoding weights or prefetching during other operations changes the assumptions.

A separate Nsight Compute capture instrumented all 64 production projection kernels of one real full-width forward. Its route differs from the Systems captures and was joined to its own per-layer expert masks. Gate/up read **2,270.7 MB** from DRAM for **2,239.5 MB** of selected weight payload and headers, wrote 84.6 MB, and reached 85.4% of sustained DRAM throughput (duration-weighted). Down read **1,123.9 MB** for **1,119.7 MB**, wrote 24.4 MB and reached 75.7%. Thus reading each selected weight approximately once already explains most aggregate reads. [64 hardware-counter observations](validation/deploy16/dram.tsv)

In two seed-42 production worker traces, priority-weighted requests averaged **4.701 and 4.769** pure width-16 decode steps. Saving the entire 0.550 ms stream gap at each such step would directly save about **2.6 ms per weighted request**, or about **5.0 ms** at the optimistic 1.059 ms bound. These projections hold routing, batch widths and queue timing fixed. Partial batches, prefill, and earlier availability of workers can change end-to-end latency. [Exposure by width](validation/deploy16/exposure.tsv)

## Kernel gaps in the two online captures

On November 30 we re-exported the saved Systems reports from jobs 107285 and 107296. Each covers rank 1 of eight GPUs and marks three successive pure width-16 decode forwards on seed 42. In each of the six 32-layer graphs, 544 kernels spanned 8.158–8.369 ms. The sum of intervals uncovered by graph kernels was 20.32–20.84 µs per graph (about 0.25%). The largest single internal gap was 0.224 µs.

For each complete marked forward, we clipped and merged all recorded kernel and memcpy intervals on the worker GPU across streams. The complement was 4.405–5.870 ms within the 13.076–14.414 ms forward. The longest individual gap per forward was 3.167–4.722 ms, before the decoder graph. The four transitions between marked forwards contained another 0.297–0.477 ms each without recorded kernel or copy activity. These figures describe the instrumented worker. Earlier, lighter CUDA-event sampling of the same release measured 8.474 ms in the graph and 8.891 ms for the complete forward across 152 samples. Production host stalls, prefill, mixed batches, and time between separate request batches require measurements covering those intervals. Warp stall reasons also require instruction-scheduler counters. [Lighter observer](expert-padding.md#controlled-access-suppression) · [Graph interval calculation](validation/width24-decision/graph.py)

## One model-equivalent check

Down's lower measured bandwidth motivated distributing each warp's existing output work across two warps per CTA instead of four, only at 16 token rows. This doubles the block count and preserves K ranges, packed weights and accumulation order. We expected shorter fixed-shape service if block scheduling limited down throughput. The MoE, cached-decoder and packed-decoder CPU fixtures passed. At layer 15, all 65,536 output floats per case matched byte for byte. Across four repetitions per arm, the complete fixed twelve-expert projection was **161.265 → 161.369 µs**, and the two-expert case was **93.107 → 93.827 µs**. The instrumented variant also passed 192/192 and selected different expert routes from its Systems control, which prevents attributing their raw kernel-time change to the CTA setting.

Two unprofiled seed-42 pairs in reverse orders on b1/b7 yielded **111.722 → 111.790 ms** weighted E2E, with 0/2,048 mismatches per arm. The per-pair changes were −0.107 and +0.243 ms. No reproducible gain was demonstrated. The production code and launcher remain at `b38deb8`. [Diagnostic patch](validation/deploy16/down2.patch) · [CPU and fixed-route checks](validation/deploy16/check-down.sh) · [Online scoring](validation/deploy16/down2.tsv)

## Reproduction

From the repository root, use fresh snapshot names when regenerating builds. To rerun the exact binaries in the archived comparison, use the following from the login node. Repeat each command in the opposite order, using the same node list for each seed and both orders.

```bash
squeue -p mc
squeue --me -p mc
sbatch -p mc -N2 -w 'b[1,7]' --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/deployed16 42/w16-matched-cta
sbatch -p mc -N2 -w 'b[1,7]' --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/w16-matched-cta 42/deployed16
```

The deployment binary was a compute-node `make -B -j6` build of `b38deb8`. Use the [matched snapshot builder](validation/width24-decision/snapshot.sh) with label `matched16-cta` for the experimental source. For a fresh profile, archive `src`, `include` and `Makefile` at `b38deb8` into `obj/validation/deploy16/profile-src`, run the instrumenter below, then submit the jobs sequentially after checking the queue. The compute capture reuses the Systems build; the online profile uses the deployment binary on the other seven ranks.

```bash
v=docs/validation/deploy16
r=obj/validation/deploy16
python3 -B "$v/prepare.py" "$r/profile-src"
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 "$v/profile.sh" systems
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 "$v/profile.sh" compute
sbatch -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 "$v/online-profile.sh"
```

The [analyzer](validation/deploy16/analyze.py) joins per-layer routes to per-matrix sizes, separates NCU from Systems runs and computes priority-weighted step counts from the host traces. Representative original Nsight reports are retained under the ignored experiment directory.
