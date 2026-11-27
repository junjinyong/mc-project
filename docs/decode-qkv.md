# Grouped projections for small decode batches

November 27, 2026. The previous [seed-42 trace](seed42-phase-profile.md) attributed 66.77 ms of priority-weighted request latency to pure decode. In 156 steady width-16 samples its 32-layer graph averaged 9.832 ms per forward. The control for this experiment is inference revision `df9c6ae`. Candidate `739a472` groups the three attention input projections for 1–16 rows, including short prefill batches that take this same path.

## Evaluator result

Adopted on `main`. Across ten paired, uninstrumented comparisons, mean weighted E2E fell from **125.707 to 123.177 ms**, a **2.529 ms (2.01%)** reduction. Each arm had zero mismatches in 10,240 requests. Both passes used the same five seeds, 1,024 requests per run, two exclusive four-GPU nodes, caps 16/16, FIFO and warm-up off. We reversed the execution order within each seed for the second pass. Each pair ran sequentially on one placement. The first pass saved 1.594 ms and the second saved 3.464 ms. The candidate won seven of ten pairs and all five seed averages. The recent paired control is the baseline for this change. [All scores, node placements, executable hashes and device samples](validation/decode-first/measurements.tsv)

| Seed | Control mean (ms) | Grouped mean (ms) | Saved (ms) |
| ---: | ---: | ---: | ---: |
| 42 | 125.183 | 124.168 | 1.016 |
| 73 | 128.338 | 125.933 | 2.405 |
| 1352393831 | 127.951 | 124.975 | 2.976 |
| 1491460648 | 122.703 | 118.436 | 4.267 |
| 1834304344 | 124.357 | 122.376 | 1.981 |

## Hypothesis and implementation

Nsight Systems job 103187 marked three steady width-16 replays on rank 4 after graph capture. Q/K/V occupied 1.663 ms per forward across 32 layers. Each layer packed the same normalized FP32 input three times, launched three projection grids and finished three separate split-K reductions. Each grid had to complete before the next could begin. The entire baseline graph showed only about 0.007 ms of time between kernels per replay. The hypothesis was that eliminating redundant packing and grouping independent GPU work would reduce the Q/K/V interval and weighted E2E. A smaller node count alone would be insufficient.

The candidate packs one 16-row tile, places Q, K and V output blocks into one Tensor Core grid, then reduces into the original three output buffers in a single launch. Each output keeps its previous power-of-two weight scale, bias, K ranges, FP32 summation order and destination. The Q product retains 16 K splits and K/V retain 32. Larger prefills use their existing projections. The graph loses 192 nodes over the 32 layers.

## Device measurements

On b5/b6 the three Nsight Systems replays averaged **1.663 → 1.378 ms** for the Q/K/V region (−0.284 ms, 17.1%). Its boundaries are the first input pack and the last projection reduction in each layer. The 32-layer graph changed from 736 to 544 nodes. Expert gate/up still took 3.694 ms on the candidate and down took 1.972 ms. These account for about 58% of its traced graph span. Node tracing substantially perturbs the serving workload. Its weighted scores of 170.428 and 199.736 ms are excluded from all performance comparisons. [Control replays](validation/decode-first/nsys-103187.tsv) · [Grouped replays](validation/decode-first/nsys-103211.tsv)

On b1/b3 a separate CUDA-event probe alternated control, candidate, candidate, control under seed 42. Averaging the two runs per build, the full 32-layer replay took **9.741 → 9.694 ms** (154 control and 161 candidate samples). Complete sampled forwards took **10.182 → 10.134 ms**. Priority-weighted time across pure decode forwards changed from **66.791 to 65.368 ms** per request. Each run serves live arrivals, so group membership and active experts can differ. The isolated Q/K/V timing does not determine how much each request saves.

## Correctness

Job 103200 built the candidate on one GPU, then passed the frozen CPU fixtures for linear, cached decoder, packed decoder and sliding-window KV. Maximum absolute differences were 0, 1.79e−7, 1.79e−7 and 1.53e−5, respectively. One GPU passed the online evaluator for all 16 requests at seed 42. All twenty scored runs checked complete logits with the course evaluator. The rebuilt repository executable passed the default launcher on seed 42 at **124.971 ms**, 0/1,024, job 103229, using `./run.sh -v -n 1024 --seed 42 -o /dev/null`.

## Reproduction

Use the project root on the login node. The historical control and candidate scoring executables live at `obj/validation/round-four/release/main` and `obj/validation/decode-first/grouped/main`. To reconstruct missing binaries, archive `Makefile include src run.sh` at their respective revisions into those directories and run `make -j6` through a Slurm compute step. Each comparison uses two exclusive nodes, one rank per RTX 3090, FIFO prefix reuse, caps 16/16, validation on and warm-up off. One allocation executes its arguments sequentially. Check the partition and user queue before each allocation.

```bash
squeue -p mc
squeue --me -p mc
salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
    bash docs/validation/decode-first/compare.sh 42/base 42/grouped
python3 docs/validation/decode-first/ledger.py obj/validation/decode-first/runs
```

For graph-node timings, make separate source snapshots at `obj/validation/decode-first/profile-{base,grouped}`, apply `python3 docs/validation/decode-first/mark.py SNAPSHOT` once per snapshot and run `bash docs/validation/decode-first/profile.sh LABEL SCORING_EXECUTABLE` in a two-node allocation as above with `-c6`. The other seven ranks use the matching uninstrumented executable. Run `python3 docs/validation/decode-first/profile.py DATABASE` on the resulting `profiles/JOB/graph.sqlite`. For lower-overhead whole-graph timings, prepare the control under `obj/validation/seed42-phases/gpu` and the candidate under `obj/validation/decode-first/gpu-grouped` with [the event probe](validation/seed42-phases/prepare.py) and its `--gpu` flag before building. Pass `42/gpu-base 42/gpu-grouped` to the comparison script. Timing probes are confined to these diagnostic snapshots.
