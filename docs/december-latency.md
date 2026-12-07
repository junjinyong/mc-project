# December 7 latency search

The release entering this search was `52a4a54`. Its November two-pass result was 102.573 ms at 0/10,240 mismatches. The target is at most 99.5 ms on each of two separate five-seed passes, with every candidate run scoring 0/1,024 mismatches. Official pairs use uninstrumented runs on the same two exclusive nodes, eight GPUs, fixed seeds, 1,024 requests, caps 16/16, FIFO prefix reuse and warm-up off.

**Outcome.** The search ended after the three measured follow-up hypotheses. The strongest repeatable candidate was the two projection changes with lazy graph capture, **100.360 ms** across the two complete passes. The target of at most 99.5 ms in both passes was missed by 0.860 ms on the ten-run mean. All final candidate checks, including the normal launcher, had zero mismatches.

## Verified projection changes

The narrower decode O kernel and shared prefill Q/K/V reduced the mean of ten matched comparisons from **102.531 to 100.360 ms**, a **2.171 ms** saving. The candidate won nine of ten pairs and passed all 10,240 requests in the matched runs. Each control also passed. Four additional uninstrumented observations of the same frozen candidate bring its total to 0/14,336. The separately built normal launcher passed another 1,024. The first five-seed pass was **102.659 → 100.094 ms** and the reversed pass was **102.402 → 100.625 ms**. Their gaps to 99.5 ms were 0.594 and 1.125 ms. The historical 102.573 ms baseline is 2.213 ms above the new ten-run mean. Use the matched 2.171 ms to attribute the effect. [Frozen combined build and exact operator checks](validation/dec7-prefill/combo.md) · [Every completed scorer observation](validation/dec7-scores.tsv) · [Pair verification](validation/dec7-pairs.py)

| Matched change | Result |
| --- | --- |
| Decode O reduction in one CUDA block | Release 102.530 → 101.120 ms over ten pairs, 1.410 ms saved. Applying the same scheme to Q/K/V increased L2 reads and slowed down its fixed projection. |
| Shared prefill Q/K/V on the O candidate | Standalone, shared prefill saved 0.603 and 2.888 ms against the release on seeds 42 and 1352393831. On seed 42 in opposite orders, adding shared prefill saved 1.472 and 2.004 ms, mean 1.738 ms. Its fixed large-width saving predicts about 0.35 ms of direct service per weighted request. Worker availability and schedule variability also affect the evaluator. These marginal measurements cover one seed. |
| Two input tiles per expert prefill warp | The representative 241-row MoE increased from 360.115 to 427.290 µs per layer. Fixed outputs matched. The recorded exposure of the one profitable small-width group estimated at most about 0.055 ms direct saving if its gain held throughout the group. The local falsifier stopped this arm before official scoring. |

The MatMul reduction order, precision and routing rules are unchanged by the projection changes. The K/V path stores an additional 256 MiB of lane-packed weights per GPU at model construction. Each worker still serves its own requests with adaptive batch sizes up to 16, FIFO exact prefix reuse and greedy decoding.

## Online correctness investigation

The November prepared-graph scorer returned 306 instead of 450 at the first generated token for public input row 400. Allocation 139239 repeated the original seed twice on the identical candidate binary. Both runs passed. In allocation 139248 the **unchanged release** produced the same erroneous token on the same row and seed, on b1/b5. Constructor-time graph creation is therefore unnecessary for this particular failure. A later pass alone cannot repair a version that has already failed official verification.

Two full captured admission histories reproduced 1,551,456 expert selections and all returned first-row checksums under the alternate graph policy. Across independently scheduled runs, row 646 crossed a router rounding boundary at layer 0, token 6. Both routes produced its correct first token. Row 400 selected the same experts and retained a margin of about 0.0824 across the eight instrumented live histories. A separate unmodified-release sweep reproduced the correct first token in all 553 cases, including actual late refill and a crossed grid of producer and consumer tile sizes. [Online capture, routes and replay](validation/dec7-trace/README.md) · [Fixed-shape sweep](validation/dec7-shapes/README.md)

A lighter host-only recorder kept all release device kernels intact and ran three additional real histories. Rank 0, the workers and the reference agreed on all 3,072 sequences. Row 400 remained correct in a late mixed forward and in a prefill that restored two tokens from an earlier prefix producer. The original mismatch was reproduced by the uninstrumented release but never during a captured history. The underlying cause of that specific wrong token remains open. [Host-only histories](validation/dec7-host/README.md)

The original graph change also broadened eligible batch widths. A separate variant prepares only plans that the release would already replay. Trace 111431 estimated 0.760 ms of priority-weighted first-use overhead for those widths. On controlled reentry, both variants made exactly the same 29 graph and 35 eager decisions, produced identical logits and started each invocation with an empty FIFO. Constructor-time recording issued zero replays. This isolates recording time without changing the eligible graph widths. [Existing-width graph check](validation/dec7-trace/cold.md)

Constructor capture at the release's original widths reached **103.733 and 99.716 ms** in two five-seed passes (0/10,240), compared with release controls of 102.613 and 102.755 ms. The first pass includes **118.062 ms** on seed 1491460648, versus **96.297 ms** in its reversed pair. Both passed. The profiler was disabled during these runs and their exact time difference has no established cause. The whole two-pass mean was 101.725 ms. The projection-only candidate was faster over the complete measurements and improved both passes against the release, so it retained lazy capture. The historical broader graph build remains disqualified by its observed mismatch.

## Follow-up hypotheses

| Change | Pre-change evidence and decision record |
| --- | --- |
| Narrow-row Q/K/V and attention-output reduction inside a block | [Fixed-shape checks and hardware counters](validation/dec7-dense/README.md) |
| Reuse weight fragments between two prefill MoE tiles | [Exposure, exactness and kernel timings](validation/dec7-service/prefill-experts.md) |
| Share the prefill activation pack across Q/K/V and group K/V products | [Exposure, fixed-shape checks and reproduction](validation/dec7-prefill/README.md) |

## Release reprofile

A matched seed-42 host trace (139347) reduced weighted pure decode from 51.701 to 50.436 ms and pure prefill from 18.877 to 18.324 ms. Assignment rose 0.478 ms and mixed forwards rose 0.736 ms in the same pair. Instrumented overall E2E changed from 102.422 to 102.061 ms. The separate uninstrumented matched five-seed results above determine the release. [Request phases and cohorts](validation/dec7-prefill/release-phases.md)

## Reproduce the deployed build

The final implementation keeps lazy graph capture at the existing widths. Compute-node job 139325 rebuilt the normal launcher binary from the project root. Every source, header, the Makefile and launcher matched the frozen projection candidate. The independently linked ELF hashes were `7414539b05b0079463fd2cd71473969d26922ae665a7b36f726c600ed5940f38` (root) and `91fabba071420deeb366a51288d8b51f5ce0b5251fd1420a3962fdc4b76388b7` (scorer). They had the same host instructions, normalized read-only data, and all 35,952 CUDA instruction/control words in 50 corresponding functions. The identity check normalizes nvcc's build-specific anonymous namespace IDs. [Verification script](validation/dec7-release.sh)

Run these commands from the project root on the login node, allowing the launcher to make its own allocation. Job 139332 on b5/b6 reported **104.499922 ms weighted and grading E2E**, **0/1,024** mismatches and 661.70 requests/s on seed 42. This standalone run is separate from the matched means.

```bash
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 -t 2:00 make -j6
./run.sh -v -n 1024 --seed 42 -o /dev/null
python3 docs/validation/dec7-pairs.py dec7-combo --require-complete
```

For paired scoring, reconstruct the control from `52a4a54` and the frozen combined source from the [two verified patches](validation/dec7-prefill/combo.md). Place their binaries under `obj/validation/round-four/{goal-densenorm,dec7-combo}/main`. The existing evaluator script runs adjacent arms sequentially. For each of the five seeds, run both orders on exclusive allocations. The release identity check takes the frozen snapshot directory and its ledger label as arguments.

```bash
sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/goal-densenorm 42/dec7-combo
sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/dec7-combo 42/goal-densenorm
```
