# Expert padding in online decode

November 27, 2026. We compared inference `11829d0` with [the build that suppresses padded-row I/O](https://github.com/junjinyong/mc-project/commit/b38deb8). The question was how much latency padding costs after [lossless expert weight packing](expert-register-packing.md). Timing, routing and hardware counter runs used separate builds. The online evaluator used two nodes, eight RTX 3090s, one rank per GPU, caps 16/16, FIFO, warm-up off and 1,024 requests per seed.

## Evaluator result

Adopted `b38deb8`. Ten uninstrumented matched pairs reduced mean weighted E2E from **113.208 to 111.135 ms**, saving **2.073 ms (1.83%)**. The candidate won nine pairs and all five seed averages. The individual differences ranged from 0.902 ms slower to 5.652 ms faster. Each seed ran once in each execution order, with one exclusive node pair per comparison. Both builds had **0/10,240 mismatches** and identical weighted and grading E2E within each run. This compares directly to the control measured in the same jobs. [Per-run scores, nodes and binaries](validation/expert-padding/scores.tsv)

| Seed | Control mean ms | Masked mean ms | Saved ms |
| ---: | ---: | ---: | ---: |
| 42 | 114.414 | 111.501 | 2.913 |
| 73 | 116.110 | 114.121 | 1.990 |
| 1352393831 | 114.685 | 111.960 | 2.726 |
| 1491460648 | 108.850 | 107.792 | 1.059 |
| 1834304344 | 111.981 | 110.302 | 1.679 |

The rebuilt repository executable also passed `./run.sh -v -n 1024 --seed 42 -o /dev/null` in job 103733 at **110.875 ms**, 0/1,024 mismatches.

The measured gain covers about 15% of the 13.895 ms gap between the previous historical release mean and 100 ms. This particular implementation leaves weight traffic and Tensor Core instruction count intact. Other algorithms for computing the same routed products may have a different limit.

## Measured occupancy

We recorded the real top-two routing counts for every forward, expert and layer on all eight GPUs for seeds 42 and 73. Device-side counters advanced separately in each layer, including graph replay. Each rank wrote its results after the measured interval. The analyzer checked per-layer GPU invocation counts against each worker’s forward count, each layer against two routes per actual token, and all first admissions against 1,024 requests. The probe and control on seed 42 scored 114.872 and 112.474 ms in job 103707. The probe changes timing enough to affect batch composition. The two seed surveys agree closely on tile fill. Both reported zero mismatches.

| Pure decode width | Mean active experts per layer (seed 42 / 73) | Mean valid rows per issued tile (42 / 73) | Valid share (42 / 73) |
| ---: | ---: | ---: | ---: |
| 1 | 2.00 / 2.00 | 1.00 / 1.00 | 6.25% / 6.25% |
| 2 | 3.63 / 3.64 | 1.10 / 1.10 | 6.89% / 6.87% |
| 4 | 6.13 / 6.08 | 1.31 / 1.32 | 8.16% / 8.23% |
| 16 | 11.98 / 12.04 | 2.67 / 2.66 | 16.69% / 16.61% |

At width 16, each active expert fits in one tile. Sixteen tokens give 32 routed rows distributed across roughly 12 active experts. The traces contain 296 and 304 pure width-16 decode forwards, a total of 19,200 layer calls. Among active tiles, 55.7% and 56.4% had just one or two valid rows. On seed 42 the mean by expert ID ranged from 2.22 to 2.99 rows when active (2.21–2.96 on seed 73). Across all decode widths, the tile-weighted means were 2.01 and 2.05 rows. Pure prefill averaged 9.16 and 9.22, mixed forwards 6.91 and 7.54. Prefill counts refer to token rows processed after FIFO prefix reuse. [Totals by phase and width](validation/expert-padding/routes.tsv) · [Full occupancy histograms](validation/expert-padding/occupancy.tsv) · [Per-expert totals](validation/expert-padding/experts.tsv)

## What the bytes count

For a layer with `R` input rows, let `T` be the sum of `ceil(expert_rows / 16)` over the actual experts. There are `16T − 2R` padded rows. Empty experts and capacity-only blocks return before the product. For each padded row the following table counts the footprint of distinct intermediate addresses separately at each producing or consuming stage. The same allocation may hold different intermediates at different times.

| Intermediate | Padded writes per row (bytes) | Padded reads per row (bytes) |
| --- | ---: | ---: |
| Packed gate/up input, high and residual FP16 | 4H | 4H |
| Gate and up split-K partials, FP32 | 8IS | 8IS |
| Packed middle activations, high and residual FP16 | 4I | 4I |
| Down partial output, FP32 | 4H | 0 |

Here H = 4,096, I = 448 and S is the kernel's actual split count. At width 16, S = 3 and the total is 74,240 bytes per padded row. For one **32-layer width-16 forward** the traced routes imply **147.83 MB read + 231.55 MB written** on seed 42, and **148.70 + 232.92 MB** on seed 73. For widths 1 and 4 the corresponding seed-42 totals were 160.73 and 255.21 MB. Decimal MB. This accounting excludes expert weights, original token activations, real rows and routing metadata. The real input tensor is read only for valid rows. All 16 output rows of a warp share a weight fragment.

Counting repeated four-byte activation components requested by different output warps instead gives about 7.09 GB of padded reads per width-16 forward on seed 42. Gate/up shares activation addresses across 56 output tiles and down across 256. Caches and coalescing make this logical count inappropriate for a DRAM bandwidth estimate.

## Controlled access suppression

The diagnostic omits input packing and SiLU for padded rows, suppresses their split-K and down stores, and places zeros in the missing MMA input registers without reading those rows. Real rows keep their routing, arithmetic and output addresses. The MMA instructions and weight fetches still run for every active tile. The mask applies when there are at most 16 token rows, which also includes short prefills and mixed forwards. Larger prefills retain the control path. The MoE, cached decoder and packed decoder CPU fixtures passed. Fixed-route outputs for widths 1, 4 and 16 were byte-identical.

On one RTX 3090 in job 103721 we used identical synthetic inputs and routes with real layer-15 weights, one five-kernel MoE, warm cache policy matched across arms. Nsight Compute recorded one invocation of each kernel. L2 numbers are 32-byte read/write sectors. DRAM numbers are device-wide transactions counted during each kernel and can include writebacks. Differences represent the net effect of the variant, including cache behavior, saved SiLU work and code generation. Job 103720 accidentally selected the control binary for both labels in a shell wrapper. It was discarded. The replacement job verified distinct executable hashes and used the same GPU for both arms.

| Width / active experts | DRAM read MB, control → mask | DRAM write MB | L2 read MB | L2 write MB | Complete MoE µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 2 | 16.72 → 16.78 | 4.01 → 2.30 | 27.60 → 18.20 | 3.57 → 0.26 | 51.02 → 49.66 |
| 4 / 8 | 68.50 → 67.09 | 7.41 → 2.70 | 98.51 → 71.03 | 9.11 → 0.67 | 111.85 → 102.30 |
| 16 / 12 | 103.29 → 101.58 | 8.61 → 4.29 | 141.63 → 113.92 | 12.47 → 2.35 | 175.33 → 162.43 |

Complete times are the medians of four separate CUDA-event observations per arm, in balanced order. At width 16 the mask saved 1.71 MB of DRAM reads, 4.32 MB of DRAM writes and 37.84 MB of L2 traffic per layer. Multiplying the 12.897 µs fixed-layer improvement by 32 gives an **estimate of 0.413 ms per decode forward** if every layer behaved like that case. [Per-kernel hardware counters](validation/expert-padding/counters.tsv) · [Unprofiled fixed-input repeats](validation/expert-padding/fixed-repeats.tsv)


## Online decode timings

A separate seed-42 CUDA-event probe sampled steady width-16 decode across all eight workers in control/mask/mask/control order on b1/b3 (job 103724). Averaging the two runs per build, the 32-layer device graph took **8.698 → 8.474 ms** per forward (154 control and 152 masked samples, **0.224 ms saved**). The fixed-layer extrapolation above is larger than this online measurement. Complete sampled forwards averaged 9.149 → 8.891 ms. Across each full traced invocation, priority-weighted pure decode time fell from 58.828 to 57.635 ms per request. The separately observed ready-to-assignment interval rose from 15.022 to 16.575 ms. These instrumented runs have their own batch composition and cannot establish the uninstrumented score. [Device samples and weighted phases](validation/expert-padding/events.tsv)

## Burst and background arrivals

We regrouped the two masked seed-42 traces from job 103724 by scheduled arrival. The offline analysis joined request IDs to the evaluator's generated burst labels and checked all 1,024 priorities in each trace. Each cell averages the two runs after weighting requests by priority within the cohort. A request retains its arrival cohort until submission, even when its decode extends past a burst.

| Arrival cohort | Requests | Scheduled arrivals/s | Rank 0 first sees request to dispatch (ms) | Pure prefill (ms) | Mixed prefill/decode (ms) | Pure decode (ms) | Of pure decode, at width 16 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Three bursts | 656 | 3,382–3,405 | 24.6 | 24.0 | 4.8 | 62.2 | 56.9 |
| Background | 368 | 282 | 1.8 | 13.7 | 6.9 | 49.2 | 16.3 |

Measured from scheduled arrival through rank-0 submission, weighted E2E averaged **129.54 ms for burst arrivals** (130.18 and 128.91 ms by run) and **79.63 ms for background arrivals** (81.56 and 77.70 ms). Of the 49.91 ms difference, 24.86 ms accrued before dispatch (31.92 vs. 7.07 ms) and 25.05 ms after dispatch (97.62 vs. 72.57 ms). Weighting the cohorts by their priority totals of 1,275 and 695 reproduces the two evaluator scores to within 0.001 ms using the last submission and evaluator elapsed time as the clock anchor. The two full traces averaged 111.94 ms.

The table attributes elapsed forward time to participating requests. The evaluator also counts time before rank 0 first sees the request, handoff, gaps and result return. Burst arrivals accounted for 65% of priority weight and 96% of weighted ready-to-dispatch time. For 24.3 of the 24.6 ms of mean burst waiting, all eight workers had outstanding assignments, measured on rank 0 from dispatch to the last submission in a batch. This measures assigned work and includes its result return. Within bursts, requests of priority 5 or higher waited 1.4 ms for dispatch, compared with 33.4 ms for lower priorities.

Shortening a width-16 decode step would serve two purposes during a burst. The requests already assigned would finish their sequential token steps sooner, and the workers could accept queued work sooner. For background arrivals, two-thirds of pure decode time was at widths below 16 and the average dispatch wait was already under 2 ms. Forward latency at the batch sizes that form naturally is the stronger target there.

### Completions during and after each burst

In the same two seed-42 traces we counted scheduled arrivals and all rank-0 submissions inside each burst window, irrespective of when the completed requests arrived. Ranges span the two runs. Outstanding requests include both scheduled arrivals awaiting assignment and requests already assigned to workers.

| Burst | Duration (ms) | Arrivals | Submissions in window | Outstanding at end | Of those, awaiting assignment | Submissions in next 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 77.8 | 263 | 22–23 | 263–269 | 141–145 | 118–128 |
| 2 | 46.8 | 159 | 17–19 | 163–168 | 64–67 | 102–121 |
| 3 | 68.7 | 234 | 26–29 | 232–235 | 109–132 | 119–123 |

The three windows totaled 193.3 ms. They received 656 requests (3,394/s) and recorded 67 and 69 submissions in the two runs (352/s averaged over both). Of those submissions, 66 and 63 belonged to requests scheduled before the corresponding burst. Across the first 100 ms after each burst, the system completed 1,185 requests/s on average while arrivals averaged 293/s. These are observed window rates. Peak sustainable capacity would need a continuously backlogged benchmark. The last request from each burst finished 186–268 ms after that burst ended, rounded to the nearest millisecond across all six observations.

We reconstructed the evaluator time origin by matching the priority-weighted mean of the rank-0 submission timestamp minus the scheduled arrival to the printed weighted E2E. The last reconstructed submission matched the evaluator's elapsed time within 0.001 ms in each run. The nearest submit or assignment to a burst boundary was over 0.02 ms away. [Evaluator timestamps and weighting](../src/online_env.cpp)

## Raising the online batch cap

Larger decode batches can reuse expert weights across more token rows. We tested whether that benefit reduced weighted E2E on release `b38deb8`, changing the worker and prefill caps together. Each comparison used the same uninstrumented executable on the same two exclusive nodes, eight GPUs, FIFO, warm-up off and 1,024 requests. The order in the table is the execution order. Each arm passed with zero mismatches.

| Job and nodes | Seed | Caps in run order | Weighted E2E in run order (ms) | Throughput in run order (requests/s) |
| --- | ---: | --- | --- | --- |
| 103831, b1/b7 | 42 | 16 → 32 | 112.564 → 127.685 | 662.3 → 653.6 |
| 103831, b1/b7 | 73 | 32 → 16 | 131.516 → 113.662 | 663.4 → 656.7 |
| 103835, b5/b6 | 73 | 16 → 24 | 114.019 → 126.678 | 662.7 → 663.0 |
| 103835, b5/b6 | 42 | 24 → 16 | 127.003 → 112.162 | 658.9 → 658.9 |

Relative to its own matched 16/16 control, 24/24 raised the two-seed mean by 13.750 ms and 32/32 by 16.488 ms. Keep 16/16. At more than 16 rows the current forward uses separate Q/K/V projections and the expert kernels use the general padding path. The sweep measures these implementation choices together with queueing, prefill and decode. A decode-only cap or a larger-batch kernel needs a separate comparison. [Q/K/V dispatch](../src/layer.cu) · [Expert dispatch](../src/tensor.cu)

For an individual reproduction, use `MC_BATCH_SIZE=24 MC_PREFILL_BATCH=24 ./run.sh -v -n 1024 --seed 42 -o /dev/null` and substitute the cap and seed from the table. For paired scoring, keep the table's two seeds and their run order within each two-node allocation, using the MPI options from `run.sh`. All eight runs used executable SHA-256 `4a2e0a97b5a4cc7face026a75dc0d93e3d7be4c97166026f564c6aee6336892a`.

### Larger initial batches under backlog

The control dispatches the highest-priority requests already available, up to 16, and permits one refill of an initially partial batch after two forwards. The hypothesis was that admitting eight more requests only under sustained load could shorten the queue enough to compensate for slower forwards. The candidate counts all ready requests after dequeue. At an initial dispatch with at least 64 waiting, it takes 24 immediately. Otherwise it follows the control. Prefill stays capped at 16 (a group of 24 starts as 16 + 8), the decoder can replay graphs at both 16 and 24, and partial-batch refill follows the control. The threshold was chosen from the baseline backlog observations and does not use the evaluator's burst labels. This tests one threshold at the instant of dispatch.

| Seed | Control weighted E2E (ms) | Backlog policy (ms) | Extra latency (ms) | Enlarged batches |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 110.789 | 120.121 | 9.333 | 11 |
| 73 | 114.330 | 122.951 | 8.620 | 9 |
| Mean | 112.560 | 121.536 | 8.976 | 10 |

Both arms had zero mismatches in 2,048 requests each. Job 103901 on b5/b6 ran control then candidate for seed 42 and reversed their order for seed 73. The eight-GPU evaluator used one rank per GPU, 1,024 requests per seed, FIFO and no warm-up. Retain the 16/16 release. To reproduce, apply the [candidate patch](validation/expert-padding/backlog-cap.patch) to an isolated `b38deb8` snapshot, build it on a compute node, and run `bash docs/validation/round-four/evaluate.sh 42/real-rows 42/queue64-b24 73/queue64-b24 73/real-rows` in a two-node exclusive allocation with those snapshot labels. The candidate binary SHA-256 was `f5ace07fbab9a98865ebba831b85293c2aec4430c357c51e543da382449cfcea`.

Job 103911 separately logged rank-0 submission timestamps on seed 42 in control/candidate/candidate/control order. Burst arrivals averaged **129.91 → 140.91 ms**, and background arrivals **78.39 → 82.93 ms**. Across the first 100 ms following each of the three bursts in both runs, submissions fell from 716 to 673, or **1,193 → 1,122 requests/s**. Each trace passed validation and reconstructed the printed score within 0.05 ms when aligned to the last submission and evaluator elapsed time. The diagnostic measures the policy's net effect. To explain it, profile time per pure decode step at 16 and 24, followed by the separate prefill chunks and priority-weighted dispatch delays. Width 24 needs a step shorter than 1.5 times the width-16 step to increase pure decode tokens/s.

### Pure decode at widths 16 and 24

On release `b38deb8`, job 103944 used one RTX 3090, one rank, seed 42, 384 requests, FIFO, prefill cap 16 and decode caps 16/24/24/16. Each row pools the two invocations at its width. We sampled every fourth eligible pure decode forward after the first graph capture and counted one generated token per active row. Different caps change the batches and their expert routes. All four runs validated with zero mismatches.

| Active requests | Sampled steps | 32-layer device graph (ms) | Full sampled forward (ms) | Tokens/s during those forwards |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 77 | 8.462 | 8.941 | 1,789 |
| 24 | 50 | 10.868 | 11.413 | 2,103 |

Width 24 increased pure decode throughput by 17.5% while increasing per-token step latency by 27.6%. The per-worker break-even for tokens/s is 13.412 ms at width 24 given the measured 8.941 ms at width 16. A separate Nsight Systems run on 192 requests (103945) measured three steady forwards at each width on the same GPU. Q/K/V input projections spanned 1.326 vs. 2.201 ms across 32 layers. The graph grew from 544 to 736 kernel nodes as Q/K/V went from three to nine launches per layer. Gate/up averaged 2.866 vs. 3.384 ms and down 1.580 vs. 1.907 ms. These are service measurements. The online policy comparison above includes queueing and prefill.

To test the Q/K/V contribution, we added a [24-row grouped kernel](validation/expert-padding/grouped-qkv24.patch) on top of the same backlog admission policy. It packs Q/K/V input once and reuses each weight fragment across both 16-row tiles inside a warp. Both tiles keep the 32 original eight-tile reduction ranges. A component comparison against the three release projections covered layers 0, 15 and 31 with two input tensors per layer. All 442,368 FP32 outputs matched bit for bit. The change applies to any forward with exactly 24 input rows.

In job 103962, the same GPU ran the old and new 24-row kernels on seed 42. Across three Nsight Systems samples per build, grouped Q/K/V reduced its 32-layer span from 2.202 to 1.981 ms. The full traced decoder graph fell from 10.885 to 10.624 ms and had 544 nodes after grouping. All 192 requests passed in both runs. To reproduce the width comparisons, prepare the [release CUDA-event probe](validation/seed42-phases/prepare.py) and [steady-graph marker](validation/decode-first/mark.py) in isolated snapshots. In each, select the configured full width, look up the captured graph at that width, and keep the existing pure-decode filter. Run one MPI rank on one reserved GPU with the caps, counts and order above. The 24-row kernel comparison uses cap 24 in both arms and the same three-marked-step analysis as the [original graph experiment](decode-qkv.md#reproduction).

The unprofiled eight-GPU comparison used b1/b7, FIFO, prefill cap 16, warm-up off and 1,024 requests per seed. Jobs 103963 and 103967 ran the three builds in opposite orders. The 24-row policy activates only with at least 64 requests ready. All three builds had 0/2,048 mismatches per arm.

| Seed | Release cap 16 (ms) | Backlog 24, existing Q/K/V (ms) | Backlog 24, grouped Q/K/V (ms) |
| ---: | ---: | ---: | ---: |
| 42 | 111.978 | 119.071 | 119.758 |
| 73 | 114.894 | 123.207 | 120.596 |
| Mean weighted E2E | 113.436 | 121.139 | 120.177 |

The new kernel improved the two-seed mean under the same backlog policy by 0.962 ms, with opposite signs in the two seeds. That policy still took 6.741 ms longer than the cap-16 release. Further 24-row kernel or admission changes would need to move weighted E2E by more than this observed gap. The scorer hash for the grouped build was `4c2a9c07df01fefc9a1d2b438aa0f960f8f81bf1b568b7a54aeb13f4c03440bf`. Apply the backlog patch and then the grouped Q/K/V patch to `b38deb8` to reproduce.

## Reproduction

Start from the repository root, check both Slurm queues before each allocation, and build snapshots on compute nodes. The control executable is the archived `11829d0` in `obj/validation/round-four/expert-packed`. The masked source is commit `b38deb8` in the history of `main`. Create the following directories only for a fresh reproduction.

```bash
r="$PWD/obj/validation/expert-padding"
mkdir -p "$r/survey" "$r/mask"
git archive 11829d0 Makefile src include run.sh | tar -x -C "$r/survey"
git archive b38deb8 Makefile src include run.sh | tar -x -C "$r/mask"
python3 docs/validation/expert-padding/survey.py "$r/survey"
ln -s ../expert-padding/mask obj/validation/round-four/real-rows
squeue -p mc
squeue --me -p mc
salloc -p mc -N2 --ntasks-per-node=4 -c6 --exclusive --gres=gpu:4 -t 2:00 \
    bash docs/validation/expert-padding/survey.sh 42/control 42/probe 73/probe
salloc -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 make -C "$r/mask" -j6
salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
    bash docs/validation/round-four/evaluate.sh 42/expert-packed 42/real-rows
```

Run `analyze.py OUTPUT SURVEY/42-probe SURVEY/73-probe` from [the validation directory](validation/expert-padding/) with the job-specific survey paths. Compile the [fixed-route harness](validation/expert-layout/shape.cu) against each snapshot's tensor and loader objects with both `EXPERT_REGISTER_PACKING` and `EXPERT_ALL_PACKED` defined, as in the [expert layout study](expert-register-packing.md#reproduction). Run `bash docs/validation/expert-padding/fixed.sh BASE_HARNESS MASKED_HARNESS` in a one-GPU job. For online device events, prepare and build a separate masked snapshot at `$r/gpu-masked` with [the GPU-event instrumenter](validation/seed42-phases/prepare.py) and `--gpu`. In a two-node allocation, set `MC_COMPARE_ROOT=$r/events` and `MC_COMPARE_BIN_ROOT=$r` in the environment and run `bash docs/validation/decode-first/compare.sh 42/gpu-expert 42/gpu-masked 42/gpu-masked 42/gpu-expert`.
