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
