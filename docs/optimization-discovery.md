# Choosing the next latency experiment

**Decision, November 25, 2026.** Implement bounded, worker-local reuse of the KV state for identical leading prompt tokens computed earlier in the same inference run. On seed 42 the clean unprofiled comparison was **143.591 → 138.783 ms Weighted E2E**. On seed 73 the bracketing controls averaged **146.636 ms** and the probe took **141.823 ms**. Every run used two nodes × four GPUs, caps 16/16, 1,024 requests, validation on, warm-up off and **0 mismatches**. The production implementation and launcher still match `4adcac6`. Its frozen five-seed mean is 144.765 ms. [Five-seed record](latency-round-two.md#frozen-five-seed-result)

## The dense projection investigation

The first question was whether Q/O repeatedly streamed weights in both phases. Re-exporting the retained Systems capture from job 100372 gives the following totals for rank 4's second full batch. Shapes use M input rows, K input channels and N output channels. K and V have the same shape.

| Projection (K → N) | Prefill M | Calls | GPU ms | Decode M | Calls across 7 steps | GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Query (4,096 → 2,048) | 273 | 32 | 5.873 | 16 | 224 | 5.541 |
| Key and value (4,096 → 512) | 273 | 64 | 3.015 | 16 | 448 | 3.467 |
| Output (2,048 → 4,096) | 273 | 32 | 6.360 | 16 | 224 | 5.253 |
| Language head (4,096 → 32,064) | 16 | 1 | 0.311 | 16 | 7 | 2.171 |

Q/O accounted for 78.6% of prefill dense time and 65.7% in decode. Nsight Compute sampled the first Q and O of each phase in fresh, single-GPU seed-73 runs of 128 requests. All four runs validated. Prefill had 241 rows (16 padded tiles, 94.1% filled), decode had 16 (one full tile). Each weight matrix is 16.777 MB. Counters used unlocked clocks and no cache flushing. Times below belong to individual counter samples.

| Job, phase | Op | K splits | DRAM read / write (MB) | DRAM % | Tensor pipe % | Time (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100450 prefill | Q | 1 | 26.775 / 3.774 | 17.16 | 31.12 | 195.42 |
| 100450 prefill | O | 1 | 54.497 / 5.862 | 31.79 | 29.15 | 208.35 |
| 100462 decode | Q | 16 | 16.868 / 2.707 | 83.17 | 14.53 | 25.86 |
| 100462 decode | O | 8 | 16.846 / 2.699 | 81.79 | 14.17 | 26.27 |

Decode streamed approximately one weight footprint. Prefill showed headroom on both pipelines. To test whether inner-loop overhead explained enough time, a diagnostic fully unrolled the eight-tile inner loop only for eligible large-row Q/O products, preserving the high/low FP32 accumulator order. In a repeated-matrix CUDA event benchmark at M=273, Q took 233.98 → 227.94 µs and O took 237.26 → 224.41 µs. At M=241 the improvements were 2.97 and 0.72 µs. The full unprofiled seed-73 probe reached **146.076 ms** against controls of 145.820 and 147.453 ms. That contrast provides little support for a 5 ms E2E gain from unrolling. A larger CTA tiling change remains open.

## The prefix experiment

An earlier shuffled-input analysis found 8.5% shared prompt rows within groups of 16 and 15.2% within groups of 128. That was an estimate on regrouped prompts. We tested whether temporal locality survives the real scheduler and covers the cost of looking up and copying KV. A drop in row count without a repeatable E2E difference would reject the candidate.

The diagnostic remembers at most 64 completed short prompts per GPU. It compares actual token IDs from position zero, copies the longest matching KV prefix across all layers in one GPU launch per incoming batch, and computes at least the final prompt row plus all required decode steps. Logits, generated tokens and isolated matching suffixes are never used as cache entries. The history is constructed and destroyed inside each `generate_decode` invocation. The initial probe retains the completed KV allocations for simplicity. At the short-prompt limit, 64 entries × 39 positions × 32 layers × 2 × 512 FP32 elements gives a ceiling of 312 MiB per worker for retained KV payloads, excluding live requests and allocator overhead.

| Slurm job | Seed | Unprofiled executions in order, Weighted E2E (ms) |
| --- | ---: | --- |
| 100472 | 73 | Base 145.820, dense unroll 146.076, prefix 141.823, base 147.453 |
| 100491 | 42 | Base 143.591, lookup and retention only 145.489, prefix 138.783 |
| 100479 | 42 | Prefix 138.449, base 144.867, base 145.119, prefix 140.591 |

Job 100491 kept lookup and KV ownership in the middle control and recomputed every prompt row. Restoring KV and computing only the suffix improved on that control by **6.706 ms**. Retention alone was 1.898 ms slower than base in that run. In job 100479 all four evaluators validated and emitted results before a live edit of the surrounding shell script produced exit 127. Job 100491 is the clean repeat used for the headline. The two clean seed comparisons give an observed improvement of approximately **4.8 ms** each. Individual base/probe contrasts across these runs span roughly **4–6.7 ms**, depending on order and seed. Use this range to plan a multi-seed confirmation.

The paired request traces in job 100500 measured how this reaches the evaluator. Every cell is a priority-weighted mean in ms except the restored row count. Arrival to assignment is the traced evaluator mean less the measured assignment-to-submit interval. Prefill is included in service.

| Seed, version | Restored / original prompt rows | Prefill | Arrival to assignment | Assignment to submit | Traced E2E | Prefill, priorities 5–10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 base | 0 / 19,803 | 32.756 | 34.009 | 110.437 | 144.446 | 30.714 |
| 42 prefix | 2,790 / 19,803 | 29.218 | 33.586 | 106.829 | 140.415 | 26.890 |
| 73 base | 0 / 19,803 | 33.443 | 35.301 | 111.781 | 147.082 | 32.287 |
| 73 prefix | 2,830 / 19,803 | 29.509 | 32.701 | 107.149 | 139.849 | 27.922 |

1,016 of 1,024 requests reused at least one leading row in each trace. Weighted prefill fell 3.54/3.93 ms and the time before assignment fell 0.42/2.60 ms on seeds 42/73. These are separate instrumented executions. The benefit to high-priority requests and the variable queue response are observed directly. The clean uninstrumented controls above give the performance estimate.

## Coverage of the course suggestions

| Project p. 35 suggestion | Decision from current evidence |
| --- | --- |
| Batching and batch size | Already packs real prompt rows and fills free workers immediately. Cap 12 traded service for extra waiting, and cap 20 cost 7.22 ms on seed 73. Keep 16/16 for the next A/B. |
| Common prompt tokens | Selected. A shared causal prefix yields reusable per-layer keys and values. An equal token following different context needs its own forward. |
| Matmul | Q/O results above rank dense prefill tiling second. For full-batch expert gate/up, measured reads were 0.9968× the combined weight and packed-input footprint across 96 calls. A new weight representation would need a different test. |
| Reduction | Warp-parallel router and normalization reductions already shipped. A previous attention reduction reordered sums and changed a token. Profile remaining normalization separately if its share increases. |
| Kernel fusion | Residual/norm and expert combination are fused. Prior QKV packing yielded a small control difference. Further fusion needs exposed launch or intermediate traffic on the current graph path. |
| KV cache | Already required for incremental decode. The proposed change extends its lifetime only for verified leading prompt tokens inside one timed invocation. |
| Prefill/decode disaggregation | Open. A 273-token prefill produces 34.1 MiB of FP32 KV across layers. Shipping it across one 100 Gbps link costs at least 2.86 ms of ideal serialization before queueing and protocol costs. A phase-specific utilization advantage would need to cover this. |
| Data parallelism | Eight independent complete-model workers are active. All eight had assigned work for over 98% of observed ready-backlog time in the original two traces. |
| Model parallelism | Open for single-request latency. A proposal must quantify layer synchronization and throughput lost by reducing the number of independent workers during bursts. |
| Priority-aware worker specialization | Priority-first dispatch already runs. In seeds 42/73, urgent requests in batches larger than eight account for 22.6%/21.9% of total priority weight. A smaller urgent batch could reduce service at the expense of other queued work. This remains an untested policy. |
| Systems and Compute | Used Systems phase/grid totals, then Compute counters on the two dominant dense shapes. Evaluator comparisons ran without either tool. |
| CPU placement, MPI and overlap | The CPU already schedules and submits. The exposed result callback-to-submit path contributed about 1.3–1.6 weighted ms. Moving GPU-resident operators to the CPU would add transfers. |
| Floating-point-sensitive MoE routing | Retain the existing router tie/quantization rules and full result checks. Changed packed row counts can select different split-K configurations. Validate even mathematically identical prefixes. |

The decisions use the evaluator, integrity and optimization guidance on project pp. 21–24 and 29–35, GPU memory accesses in lecture 20 p. 23, GA102 execution resources in lecture 17 p. 26, the stream overlap conditions in lecture 21 p. 4 and the Systems/Compute guidance in TA session 02 pp. 11 and 27. [Project specification](2026MC-Fall-Project.pdf) · [Course references](inference-experiments.md) · [Worker timelines and cap controls](worker-profile.md) · [Prior successes and failed alternatives](latency-round-two.md) · [Expert traffic](expert-traffic.md)

## First implementation and acceptance test

Implement a request-independent prefix history with worker and invocation ownership, bounded entry count and memory, and a normal full-prefill fallback for unsupported paths. Start with the tested 64-entry FIFO and short-prompt limit of 32. Compute the last prompt row even on a complete prefix match. Preserve absolute RoPE positions, causal attention, full per-request logits, EOS and GPU buffer lifetime through the copy. Release the history between warm-up and measured invocations. Keep batching and projection code fixed for this comparison.

1. Differentially exercise empty history, a one-token shared prefix, divergence and later equal suffixes, a repeated whole prompt, eviction, EOS, cache length boundaries, CPU fallback and a fresh invocation after warm-up. Compare generated lengths and token IDs and validate the complete FP32 logits against the course reference. Run the cached decoder, packed decoder and sliding-window checks on the implementation snapshot.
2. In the same exclusive allocation compare the frozen and candidate executables at caps 16/16 with validation on and warm-up off. Alternate order across repeats. Use development seeds 42, 73 and 1352393831. Require zero mismatches in every run, a repeatable prefill reduction on two seeds, and an equal-weight mean unprofiled improvement of at least 5 ms after averaging repeats within each seed. If a paired difference is close to run-to-run variation, repeat before deciding. A correctness failure rejects the change. If it misses the performance target, retain the baseline and record the measured delta.
3. After freezing a passing implementation, use the normal two-node launcher on the five evaluation seeds for the final comparison. The profiling-only milestone leaves production defaults at `4adcac6`.

### Commands

Run these from the repository root on the login node. Check queue pressure before each allocation and space out submissions when needed. `prepare-discovery.sh` reconstructs each disposable source copy from Git. The clean uninstrumented baseline executable used in the recorded comparisons has SHA-256 `a2bbc0888b568216a7bc193ea2b9f8f13f7df8cb37c18f528a35faa3eae76fb8`.

```bash
d="$PWD/obj/validation/discovery"
queue() { squeue -p mc && squeue --me -p mc; }
one() { queue && srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 00:02:00 "$@"; }
eight() { queue && salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 00:02:00 "$@"; }
for v in base prefix shadow unroll; do bash docs/validation/prepare-discovery.sh "$v"; done
one bash -ec 'for v in base prefix shadow unroll; do make -C "$1/$v" -j6; done' _ "$d"
ab=docs/validation/compare-discovery.sh
eight bash "$ab" 73 "$d/base/main" "$d/unroll/main" "$d/prefix/main" "$d/base/main"
eight bash "$ab" 42 "$d/base/main" "$d/shadow/main" "$d/prefix/main"
```

For the first production A/B, build the proposed implementation separately and set `candidate` to its absolute executable path. For example, use `python3 docs/validation/benchmark.py build prefix-candidate WORKTREE` and `candidate="$PWD/obj/benchmarks/builds/prefix-candidate/main"`. With the shell functions and baseline above:

```bash
for seed in 42 73 1352393831; do
    eight bash "$ab" "$seed" "$d/base/main" "$candidate" "$candidate" "$d/base/main"
done
```

For mechanism checks, prepare and build `trace-base` and `trace-prefix` in the same way. Run `eight env MC_TRACE_SERIES=1 bash "$ab" 42 "$d/trace-base/main" "$d/trace-prefix/main"` and reverse order for seed 73. Run `python3 docs/validation/discovery-trace.py DIR` on a compute node for each per-executable rank directory printed by the runner (the log path without its extension). The analyzer checks all 1,024 requests and uses the existing worker clock calibration.

For dense shapes, export job 100372's `replay.nsys-rep` with `nsys export --type sqlite` on a compute node and run [the shape query](validation/dense-shapes.sql) on the export. For the Q/O counters, prepare `counters`, then use one single-node, single-GPU `salloc` per phase to run `bash docs/validation/profile-dense.sh "$d/counters" prefill` and `decode`. The [shape microbenchmark](validation/discovery-qo.cu) links separately with `obj/tensor.o` and `obj/model_loader.o` from base and unroll via `nvcc -std=c++17 -arch=sm_86 -O3 -Iinclude -Xcompiler=-fopenmp`. It times 20 calls per resident matrix after three warm-ups and samples the outputs against a double-precision CPU sum. [Evaluator runs and binary hashes](validation/discovery-e2e.tsv)

Local evidence under `obj/validation/discovery/` occupies 1.4 MiB after cleanup. It includes the four original counter reports, evaluator logs and rank traces. Run `gzip -dk "$trace"/rank-*.tsv.gz` before reanalyzing an archived trace. The source preparation helper reproduces the disposable builds.

## Lessons from the 2023 classifiers

November 26, 2026. The user supplied four distinct award examples under `~/scalable-high-performace-computing/final-project/examples/`. The top-level `classifier.cu` matches the first-place file byte for byte. The 2023 specification in the sibling `materials/2023CFDS2-Fall-Project.pdf` describes an offline character CNN scored by throughput on four nodes (pp. 2, 8, 11). The five hypotheses below were formulated at `3057fbc`. Source locations refer to each example's `classifier.cu`. [Subsequent profiles and matched evaluator results](latency-round-four.md)

1. **Reuse prefill Q/O weights across adjacent token tiles.** `3rd_shpc090`, lines 1094–1113, loads one output channel's weights once per block and applies them to multiple samples. Our register-packed Q/O kernel shares an activation fragment across output tiles and handles one 16-row input tile per block in the row dimension. Profile outstanding load dependencies and issued instructions at 241 and 273 rows on the frozen kernel. If loads still limit issue, test keeping a weight fragment in registers for a second input tile. Compare spills, eligible warps and full projection time including the split-K reduction. Earlier shared-memory staging and ordinary FP32 tiling regressed. [Current kernel](../src/tensor.cu) · [Q/O controls](latency-round-three.md#qo-and-fp32-investigation)
2. **Overlap a newly arrived urgent request with an existing decode on one GPU.** `2nd_shpc004`, lines 93–108 and 174–200, uses four independent compute streams with separate activation buffers on a GPU. Our optional refill admits work to the incumbent batch. In an earlier seed-73 ingress trace, 63 of 65 urgent arrivals were observed while their eventual worker was busy, with a mean 10.40 ms to assignment for that subset. Profile those intervals on the frozen model for work that could overlap, accounting for the incumbent's memory bandwidth and register use. A bounded second stream would need independent scratch and KV state. Measure incumbent slowdown and total weighted latency alongside urgent wait. [Admission and role experiments](latency-round-three.md) · [Expert bandwidth](expert-traffic.md)
3. **Separate the next-token dependency from the full-logit transfer.** `2nd_shpc004`, lines 225–250, and `3rd_shpc107`, lines 279–285, make a copy stream wait on an output-ready event. Our worker synchronously downloads each full logit row before it downloads sampled IDs. A next forward only needs the IDs. Trace the interval from argmax completion to next launch and distinguish DMA from host copies and waits. If exposed, overlap next-step compute with an event-guarded transfer to a reusable pinned buffer. Deliver every FP32 logit before request submission. An earlier full batch spent 0.764 ms on D2H copies across seven decode passes. [Output path](../src/model.cu) · [Worker trace](worker-profile.md#inside-a-full-decode-batch)
4. **Use existing storage at decode boundaries.** `1st_shpc052`, line 826, implements flattening as a view. In pure decode, our final gather selects every row in its original order. Eligible graph replays also copy hidden and metadata into stable graph buffers and hidden back out. Measure the identity gather, index upload and three D2D copies separately. Test direct use of the hidden rows first, then direct production and consumption of graph buffers with the required lifetimes. The earlier final-layer row-selection trial addressed prefill and mixed batches. [Replay and row selection](../src/model.cu) · [Earlier trial](final-layer-rope.md)
5. **Investigate host placement if dispatch gaps persist.** The 2023 launchers gave a node's process a broad CPU binding. Our launcher leaves ranks unbound, and rank 0 serves a GPU alongside dispatch threads for seven peers. Two historical traces of the same control showed a 16.411 ms weighted E2E difference with only 1.838 ms inside forwards. Measure thread migrations, wake-to-run delays and the allocated CPU/GPU/NIC topology before testing affinity. Those traces do not establish CPU placement as the cause. [Launcher](../run.sh) · [Trace comparison](latency-round-three.md#combined-development-evaluation)

The first-place one-hot compression and first-convolution lookup exploit the old input encoding. Our evaluator already supplies token IDs for the embedding gather. Static partitioning of the complete input also relied on offline arrivals. For any surviving candidate, measure unprofiled eight-GPU weighted E2E against the frozen implementation on matched seeds.

### Two unmeasured follow-ups

6. **Transfer full logits directly into request-owned pinned host storage.** `3rd_shpc107`, lines 279–285 and 963–965, copies a microbatch directly to its final host offset and uses pinned output on remote ranks. Its classifier returned one scalar per input. Our asynchronous path at `b189336` moves a full FP32 vocabulary row per generated token, and `LogitTransfer::finish` still copies each row from a pinned batch buffer into the request's host tensor. Profile this CPU copy on local and remote workers, then compare it with the extra DMA submissions needed for distinct destination rows. Track pinned bytes until MPI sends and evaluator ownership end. Retain direct transfers only if they preserve full logits including EOS padding and improve matched weighted E2E. [Current output path](../src/model.cu) · [Transfer measurements](validation/round-four/logit-transfer.tsv)
7. **Have input layer normalization write the activation layout consumed by Q/K/V.** `3rd_shpc090`, lines 1705–1714 and 1751–1757, writes its dense output in the batch-major order the next projection reads. Our decoder writes normalized FP32 rows, then each Q/K/V projection packs the same input into FP16 high and residual parts. At up to 16 rows all three use one tile layout. Above 16 rows Q uses a lane-packed layout while K/V share the ordinary layout. Profile normalization, packing and all three products together in graph replay and eager prefill. Compare the producer-written layout against shared packing after normalization, including padding, additional stores and projection time. Earlier shared Q/K/V packing changed seed 73 from 195.19 to 192.21 ms on an older build. A fresh gain requires faster matched E2E and equivalent outputs. [Decoder and projections](../src/layer.cu) · [Tile layouts](../src/tensor.cu) · [Earlier shared-pack experiment](latency-round-two.md#baseline-and-early-trials)
