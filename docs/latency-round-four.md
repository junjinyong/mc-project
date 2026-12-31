# Five experiments from the 2023 classifiers

November 26, 2026. The 2023 examples classified a fixed input set and optimized throughput. We adapted five implementation ideas to the online decoder and tested them against `d9f09fa`, whose inference code matches the previous five-seed release `3057fbc`. The originating examples, source lines and initial hypotheses are in the [2023 source review](optimization-discovery.md#lessons-from-the-2023-classifiers).

## Individual contributions

Each candidate ran twice on each of seeds 42, 73 and 1352393831. A candidate and its control ran sequentially on the same two exclusive nodes, with the order reversed in the second allocation. All runs used eight RTX 3090s, one MPI rank per GPU, 1,024 requests, caps 16/16, FIFO prefix reuse, validation on and warm-up off. All five candidates scored **0/6,144 mismatches each**, so weighted E2E and grading E2E agree. Controls were shared within the Q/O–graph and logits–affinity comparisons. Savings are control minus candidate. [Run ledger with order, nodes and executable hashes](validation/round-four/standalone.tsv)

| Experiment | Revision | Control → candidate weighted E2E (ms) | Saved (ms) | Pairs faster | Savings per seed, in the order above (ms) |
| --- | --- | ---: | ---: | ---: | --- |
| 1. Reuse Q/O weights across token tiles | `802c240` | 133.740 → 132.705 | +1.035 | 4/6 | +2.835, +1.593, −1.322 |
| 2. Separate compute stream for urgent requests | `9fb6aa8` | 132.852 → 137.414 | −4.562 | 0/6 | −4.573, −3.521, −5.591 |
| 3. Decouple next-token IDs from the full-logit transfer | `b189336` | 133.339 → 129.558 | +3.781 | 6/6 | +2.947, +1.827, +6.570 |
| 4. Reuse hidden and metadata buffers at decode boundaries | `8911f9f` | 133.740 → 131.754 | +1.986 | 5/6 | +2.935, +2.795, +0.228 |
| 5. Pin serving threads to individual local CPU cores | `3de3eeb` | 133.339 → 134.531 | −1.192 | 3/6 | −1.704, −0.867, −1.004 |

## What the profiles explain

1. **Q/O projection.** A 2023 convolution shared one output channel's weights across samples. Our baseline loaded the same weight fragment again for the next 16-token tile. Nsight Compute measured about 28 cycles of long-scoreboard stalls per issued instruction at 241 rows (job 101412). For prefill with at least 128 rows, the candidate uses each register-loaded weight fragment on two adjacent tiles. At 241 and 273 rows, requested global load sectors at L1 fell 25%, warp instructions fell 7.85%, and neither kernel spilled. Registers per thread rose from 84 to 130. Fewer warps could reside on each scheduler, leaving eligible warps at 0.13–0.14 (job 101430). Including the split-K reduction, the sum of Q and O per layer was **3.40 µs slower at 241 rows and 14.69 µs faster at 273** (job 101426). The microbenchmark and counter samples measure different quantities. The seed-to-seed variability makes the online gain uncertain in isolation. [Whole-projection timings](validation/round-four/qo-projections.tsv) · [Issue and memory counters](validation/round-four/qo-counters.tsv)
2. **Urgent stream.** The second-place example overlapped independent batches on one GPU. In our earlier seed-73 trace, 16 of 65 urgent requests became visible while all eight ordinary workers had work assigned. The candidate let rank 0 take up to two already-arrived requests of priority ≥5 into a separate CUDA stream during ordinary decode. It ran their complete greedy generation with separate working buffers and KV state. In job 101448, the seven requests admitted this way were assigned **5.890 ms earlier** on a priority-weighted basis, but their service took **54.029 ms longer**. Ordinary requests also slowed by 5.166 ms E2E. Nsight recorded 12.153 ms of urgent prefill kernels in the first cohort, only 0.739 ms of which overlapped pure incumbent decode (job 101461). Executing two full generations concurrently cost more than the earlier start saved. [Same-request comparison](validation/round-four/urgent-cohorts.txt) · [GPU overlap](validation/round-four/urgent-overlap.txt)
3. **Full-logit downloads.** The 2023 implementations put output copies on a separate stream. Our baseline synchronously downloaded full FP32 logits before reading greedy IDs. The candidate reads the IDs first, then starts a DMA transfer into a reusable pinned slot of up to 32 rows. The next forward can start while that transfer is pending. The slot drains before output-buffer reuse or request completion. On one GPU, the first full group of 16 requests used 0.938 → 0.859 ms of full-output DMA across eight forwards (jobs 101409/101427). DMA overlapped the next host forward for **0.676 ms**, including only **0.016 ms** of measured GPU-compute overlap. The 4.519 ms baseline blocking API time included producer waits, some of which moved to the ID read. These timings support earlier host progress but do not attribute the entire online gain to concurrent GPU execution. A fixed 48-request test covered mixed arrivals and early EOS and reproduced every FP32 logit, including padding (job 101449). [Transfer timing](validation/round-four/logit-transfer.tsv)
4. **Decode buffers.** The first-place classifier reused existing storage for flattening. In pure decode our final gather selected every row in order. Each graph replay also copied hidden and metadata into stable graph buffers and copied hidden out. The candidate feeds these buffers directly and lets the final normalization consume the rows in place. Mixed and prefill batches retain their row mapping. Across seven pure replays the three D2D copies, one gather and one small index upload per pass all disappeared. The median interval from graph end to final normalization fell from **25.312 to 1.728 µs** (jobs 101409/101420). A deterministic test covered graph and eager paths, a mixed refill, and crossing the 64-token graph limit. All 101 generated tokens and 3,238,464 committed FP32 logits matched the baseline exactly (job 101444). [Replay boundaries](validation/round-four/graph-boundary.tsv) · [Per-case comparisons](validation/round-four/graph-correctness.tsv)
5. **Host placement.** The 2023 launchers bound broad CPU sets to node processes. Our initial rank-0 trace saw 2–13 migrations per serving thread on seed 73. The largest cumulative runnable wait within any sampled segment was only 0.301 ms (0.034 ms on seed 42, job 101411). Pinning the local GPU worker near its GPU and seven dispatchers to individual NIC-local cores eliminated observed migration, yet a dispatcher accumulated **23.801 ms** of runnable wait in one seed-73 segment (job 101450). Refill helpers inherit affinity and may contend with their dispatchers. A second candidate (`6c9dd53`) shared a pool of 16 NIC-local logical CPUs. The maximum measured segment wait fell to 0.050 ms on seed 73 and 0.071 ms on seed 42 (job 101463). Across six further matched comparisons the pool averaged **134.911 vs 133.138 ms** for the control and lost all six. Retain the launcher's default placement. [Per-thread scheduler counters](validation/round-four/host-schedule.tsv)

## Combined correctness

The combined Q/O, logits and graph candidate `df9c6ae` passed the CPU-reference linear, packed decoder and cached decoder fixtures and single-GPU online validation at 1 and 96 requests (job 101457). A fixed-group comparison against `d9f09fa` also matched all 73 request records, 264 generated tokens and 8,464,896 finite FP32 logits byte for byte. Cases covered 257 prefill rows, a 33-request synchronous overflow, mixed refill, early termination and crossing context length 64 (job 101460). Independent online schedules can choose different batch compositions, which is why the byte comparison fixes the inputs and groups. [Combined correctness ledger](validation/round-four/combined-correctness.tsv)

## Interactions in the combined model

We kept Q/O weight reuse, the asynchronous full-logit path and direct graph buffers together at `df9c6ae`. Across six matched development comparisons and two additional comparisons on the other two seeds, the combined binary won all eight, with zero mismatches. Averaging repeats within each seed and then giving the five seeds equal weight yielded **131.438 → 125.395 ms**, or **6.043 ms saved**. The dispatcher placement and urgent-stream experiments are preserved under `archive/round-four-affinity-pool` and `archive/round-four-urgent-guard`. The guarded urgent-stream follow-up also lost on seed 1491460648 by 5.117 ms. [Matched follow-up runs](validation/round-four/followup.tsv)

The removal comparisons ran on the three development seeds. Each row compares the combined build with a separate build retaining the other two features. A positive value is the increase in grading E2E when the indicated feature is removed. These effects depend on their companions and cannot be added.

| Feature removed | Revision after removal | With all three (ms) | After removal (ms) | Cost of removal (ms) | Faster with the feature |
| --- | --- | ---: | ---: | ---: | ---: |
| Q/O weight reuse | `3737d69` | 127.325 | 127.487 | +0.161 | 3/6 |
| Full-logit transfer | `aed5848` | 127.042 | 133.472 | +6.431 | 3/3 |
| Direct graph buffers | `ebd1dad` | 127.609 | 128.986 | +1.377 | 3/3 |

The measured contributions are clearest for the output transfer and graph buffers. For Q/O, removal slowed seed 42 by 1.471 ms, slowed seed 73 by 0.102 ms and accelerated seed 1352393831 by 1.090 ms. The combined build has the direct five-seed comparison; its marginal Q/O advantage is unresolved at this precision. All removal arms validated at 0/1,024 on every run. [Removal comparisons and hashes](validation/round-four/ablation.tsv)

Job 101486 repeated a matched **instrumented** seed-73 comparison after combining the changes. For all 1,024 requests, weighted time from first visible to assignment fell from 17.346 to 16.109 ms and assignment to submission from 104.389 to 99.730 ms. The remainder of scheduled-arrival E2E (including time before first observation and timestamp placement) was 12.488 and 11.488 ms. The service interval accounts for 4.658 ms of the 6.895 ms traced difference in that pair. [Phase timings](validation/round-four/service.tsv) · [Instrumentation](validation/round-four/profile-service.py)

## Frozen release and normal launcher

Job 101493 rebuilt all objects at `df9c6ae` with `make -B -j6` on a compute node. Five fresh seed comparisons used that single SHA-256 `1560055cb311e8e9ae461d76e2f29120e3f629edd2042b26605a6bf76902b4d7`. The first pass averaged **132.954 → 137.657 ms**. On nodes b5/b6 at seeds 42 and 1352393831, the release took 157.957 and 148.449 ms. These observations remain in every aggregate below. The first pass alone had intertwined seed, node-pair and order assignments. We then repeated **all five** pairs in the opposite order on their respective original nodes, one allocation at a time. This repeat used the same binary and averaged **131.264 → 124.566 ms**. Across ten matched pairs the release averaged **131.112 ms** against **132.109 ms** for the control (0.997 ms lower; faster in 8/10 pairs, 0/10,240 mismatches in each arm). Each seed had equal weight. The development comparison is reported separately. [First frozen pass](validation/round-four/frozen.tsv) · [Reverse-order pass](validation/round-four/frozen-reverse.tsv)

Both the development and rebuilt combined executables have identical host `.text` bytes and identical 29,856 instruction-encoding words from `cuobjdump --dump-sass` across 38 device functions, despite different full executable hashes. The release's measured gain varies across passes. The two slow runs have no per-request or GPU trace that identifies a cause. The normal course command `./run.sh -v -n 1024` passed at **128.110 ms**, default seed 42, 0/1,024 (job 101502). It ran from a scratch directory containing the root build and unchanged launcher, with `outputs.bin` pointing to `/dev/null`; the evaluator still validated all outputs. [Normal-launcher output](validation/round-four/default-launcher.txt)

## Reproduction

From the repository root, build detached snapshots on a compute node. Use fresh `repro-` labels for a new comparison. The example compares full-logit transfer with its control. Substitute any revision in the table and repeat in reverse order on every seed for that candidate. The [evaluator wrapper](validation/round-four/evaluate.sh) records the executable hash and validates all requests before discarding bulk output.

```bash
r="$PWD/obj/validation/round-four"
mkdir -p "$r"
git worktree add --detach "$r/repro-base" d9f09fa
git worktree add --detach "$r/repro-logits" b189336
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 bash -ec \
  'for label in repro-base repro-logits; do make -C "$1/$label" -j6; done' _ "$r"
eight() { salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
  bash docs/validation/round-four/evaluate.sh "$@"; }
eight 42/repro-base 42/repro-logits
eight 42/repro-logits 42/repro-base
```

For Q/O, link the [projection microbenchmark](validation/discovery-qo.cu) against each snapshot's `obj/tensor.o` and `obj/model_loader.o` on the allocated GPU. For the graph boundary, run the [replay query](validation/round-four/graph-phases.py) on an Nsight Systems SQLite export with NVTX forward ranges. The [host scheduler reducer](validation/round-four/host-schedule.py) accepts per-rank diagnostic logs. On the course cluster, `obj/validation/round-four/{qo,urgent,logits,graph,host}-evidence/` contains the per-experiment diagnostic setup. The [ledger auditor](validation/round-four/summarize.py) accepts the local `ab-jobs.tsv` manifest and `runs/` directory, verifies hashes, validation and allocation identity, and excludes incomplete blocks.
