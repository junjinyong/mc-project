# Five-seed latency optimization

Start from `c0bf31f` with two nodes, four RTX 3090s per node, 1,024 requests, validation on and warm-up off. The target is a five-seed arithmetic mean below 150 ms with zero mismatches in every run. Average repeats within a seed first.

Development seeds are 42, 73 and 1352393831. The two held-out seeds, **1491460648** and **1834304344**, were drawn before profiling or changing the baseline. Run them only after freezing the final candidate.

## Baseline and early trials

The first full 32-request batch on one RTX 3090 had 661 prefill rows and seven decode passes (Nsight Systems job 100193, seed 73). Prefill took 90.87 ms, including 36.70 ms of dense Tensor Core work, 19.79 ms of expert Tensor Core work and 9.53 ms of attention. Decode took 106.97 ms, including 18.99 ms of dense projections, 43.68 ms of expert projections and 11.35 ms of attention. These are profiled batch times. The validation measurements below used eight GPUs with caps 32/32, 1,024 requests and no profiler.

| Change from baseline | Seed | Weighted E2E, ms | Comparison and decision |
| --- | ---: | ---: | --- |
| Two prefill row tiles per warp | 42 | 183.79, 180.91 | Paired baseline 190.55, 183.40. The 661-row output projection improved from 560 to 439 µs but the 274-row query projection regressed from 231 to 260 µs. Retain the baseline for the next test. |
| Warp-native operand layout | 42 | 177.95, 182.52 | Paired baseline 183.40, 190.55 in jobs 100203 and 100210. The decoder and expert CPU comparisons passed. Candidate for combination. |
| Per-forward scratch arena | 42 | 190.30 | Baseline 190.55 in job 100210. Avoiding many allocation API calls had little impact on E2E. |
| Share Q/K/V packing and launches | 73, 42 | 192.21, 181.91 | Seed 73 baseline was 195.19 in the same allocation. All three original split-K reductions were preserved. |

All full runs in this table had zero mismatches. Component checks use `docs/validation/check-kernels.sh`. The corresponding immutable local build labels start with `r2-`. The final result uses the normal launcher.

## Short-context attention and the batch limit

In the instrumented baseline on eight GPUs (seed 42, job 100217), the weighted dispatch-to-submission interval was 169.4 ms out of 183.0 ms total. Batches of 32 served 608 requests and contributed 126.2 ms to that weighted service time. Their mean prefill and seven decode passes took 85.0 and 105.9 ms. This points to both GPU execution and the size of batches admitted during bursts.

A block now stages one key cache tile for the four query heads sharing it. Coalesced loads and parallel exponentials retain the original order of each FP32 dot, softmax sum and value accumulation. The two short paths cover up to 32 and 64 positions. Longer contexts use the existing sliding-window kernel. Direct attention, cached and packed decoders, the window comparison and the 96-request evaluator passed. On seed 42 at caps 32/32, the short path measured **171.00 ms** beside a **185.40 ms** baseline (job 100217). On seed 73 it measured **177.29 ms**, and reducing both caps to 24 and 16 gave **166.37 and 160.52 ms** in the same allocation (job 100220). All full runs had zero mismatches.

## Decode and scheduling experiments

All full runs below used two nodes, four GPUs per node, 1,024 requests, validation on and warm-up off. Each reported run had zero mismatches.

| Experiment | Evidence | Decision |
| --- | --- | --- |
| Short attention batch size | At cap 16 seed 42 reached 158.91 ms. At cap 12 seed 73 regressed to 166.63 ms from 160.52 ms at cap 16. | Use caps 16/16 for the next stage. |
| Native MMA layout at cap 16 | With short attention the three development seeds reached 154.70, 163.92 and 169.07 ms (100231). The 1352393831 repeat reached 160.10 ms (100241). | The earlier small gain at cap 32 was inconsistent at cap 16. Use the previous WMMA layout. |
| Residual multiplication with an FP16 accumulator | With the native layout, seed 42 reached 184.32 ms at cap 32 (100223), compared with the native layout's 177.95 and 182.52 ms. | Retain the two FP32 accumulators. |
| Lossless expert weight compression | Store eight common scaled BF16 values in three 32-bit words, with an exact FP16 fallback. Eight requests matched the uncompressed executable byte for byte. At cap 16, seed 1352393831 took 170.42 ms versus 160.10 ms uncompressed in job 100241. Seed 73 measured 163.73 ms. | Unpacking and fallback reads offset the bandwidth savings. |
| Residual and normalization fusion | Retain a hidden row's values across both normalization reductions. Fuse the post-attention addition with normalization and the expert combination with the final addition. Seed 73 reached 159.78 ms beside 162.11 ms for short attention (100247). | Use as the baseline for decode graph replay. |
| CUDA Graph replay | A cap-16 Systems trace of the short-attention implementation showed seven decode passes with 5,873 CUDA kernel launches and 84.08 ms wall time (100228). Capture common decoder shapes on their first timed use. Replay with fresh hidden states and KV pointers. Eight requests matched the eager path's complete logits and tokens byte for byte. Seed 73 reached **150.04 ms** beside **160.73 ms** for eager launch (100251). | Keep. Each invocation owns its plans and scratch storage. |
| Shortest prompt within a priority | A diagnostic collected 1,024 arrived requests through the public dequeue API. At cap 16, seed 73 spent 118.3 ms in weighted dispatch-to-submission service out of 156.7 ms total. A service model fitted to 132 worker batches had a 2.13 ms mean absolute error. It suggested taking shorter ready prompts first within a priority. The unprofiled test measured **153.69 ms** beside **160.73 ms** for FIFO within a priority (100251). | Keep. Equal priority and length retain FIFO order. |
| Combine graph replay and length ordering | Job 100253, caps 16/16, seeds 42, 73 and 1352393831: **139.972, 147.007 and 143.042 ms**, mean **143.340 ms**. | Freeze for the default-launcher five-seed evaluation. |

The two held-out seeds remained unused through this decision. The final series uses one normal launcher run per seed on a build from the frozen commit. If a seed is repeated, average that seed's runs first. The preceding development measurements used an allocation shared between trials.
