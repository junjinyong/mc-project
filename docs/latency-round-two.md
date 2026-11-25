# Five-seed latency optimization

Start from `c0bf31f` with two nodes, four RTX 3090s per node, 1,024 requests, validation on and warm-up off. The target is a five-seed arithmetic mean below 150 ms with zero mismatches in every run. Average repeats within a seed first.

Development seeds are 42, 73 and 1352393831. The two held-out seeds, **1491460648** and **1834304344**, were drawn before profiling or changing the baseline. Run them only after freezing the final candidate.

## Frozen five-seed result

On November 25, 2026, implementation `4adcac6` achieved **144.765 ms** mean Weighted E2E with **0/5,120 mismatches**. On the same five seeds the starting implementation `c0bf31f` averaged **185.984 ms**, a reduction of **41.219 ms (22.16%)**. Each official run used its revision's default launcher on two nodes with four RTX 3090s per node, validation on and warm-up off. The baseline used caps 32/32 and the final used 16/16. Both grading and weighted E2E were identical in every run.

| Seed | Baseline default (ms) | Final default (ms) | Final including same-source development repeats (ms) | Final mismatches per run | Final Slurm job |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 181.295 | 142.981 | 141.477 | 0/1,024 | 100258 |
| 73 | 191.063 | 148.465 | 147.736 | 0/1,024 | 100259 |
| 1352393831 | 186.237 | 144.298 | 143.670 | 0/1,024 | 100260 |
| 1491460648 (held out) | 183.898 | 141.859 | 141.859 | 0/1,024 | 100261 |
| 1834304344 (held out) | 187.429 | 146.223 | 146.223 | 0/1,024 | 100263 |
| **Equal-weight seed mean** | **185.984** | **144.765** | **144.193** | **0 in every run** | |

The final-default column uses one run per seed with a single executable rebuilt from the exact commit. The repeat-inclusive column also includes job 100253 on the three development seeds. Its build manifest matches all 14 source and launcher fingerprints. These development runs shared an allocation. Each seed has equal weight after averaging its repetitions. The first three baseline values are from the previous frozen release. The two additional baseline runs took place after the new candidate was fixed. The frozen implementation passed 20 GPU component groups and four CPU fallback checks, including the sliding-window boundary. [Default-launcher settings, commands, executable fingerprints and evaluator results](validation/evaluation-4adcac6.txt) · [Unprofiled development trials](validation/latency-round-two-trials.tsv)

### Reproduce

From a clean checkout of `4adcac6` on the login node, build on a compute node and launch each seed separately. The temporary output is reused and removed after validation.

```bash
set -e
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c4 --gres=gpu:1 -t 00:02:00 make -j4
(
  unset NODES PARTITION GPUS_PER_NODE RANKS_PER_NODE MC_BATCH_SIZE MC_PREFILL_BATCH
  unset UCX_TLS UCX_NET_DEVICES UCX_MEMTYPE_CACHE
  output=$(mktemp "$PWD/obj/round-two-XXXXXX.bin")
  trap 'rm -f -- "$output"' EXIT
  for seed in 42 73 1352393831 1491460648 1834304344; do
    squeue -p mc
    squeue --me -p mc
    ./run.sh -v -n 1024 --seed "$seed" -o "$output" || exit 1
  done
)
```

## Baseline and early trials

The first full 32-request batch on one RTX 3090 had 661 prefill rows and seven decode passes (Nsight Systems job 100193, seed 73). Prefill took 90.87 ms, including 36.70 ms of dense Tensor Core work, 19.79 ms of expert Tensor Core work and 9.53 ms of attention. Decode took 106.97 ms, including 18.99 ms of dense projections, 43.68 ms of expert projections and 11.35 ms of attention. These are profiled batch times. The validation measurements below used eight GPUs with caps 32/32, 1,024 requests and no profiler.

| Change from baseline | Seed | Weighted E2E, ms | Comparison and decision |
| --- | ---: | ---: | --- |
| Two prefill row tiles per warp | 42 | 183.79, 180.91 | Paired baseline 190.55, 183.40. The 661-row output projection improved from 560 to 439 µs but the 274-row query projection regressed from 231 to 260 µs. Retain the baseline for the next test. |
| Warp-native operand layout | 42 | 177.95, 182.52 | Paired baseline 183.40, 190.55 in jobs 100203 and 100210. The decoder and expert CPU comparisons passed. Candidate for combination. |
| Per-forward scratch arena | 42 | 190.30 | Baseline 190.55 in job 100210. Avoiding many allocation API calls had little impact on E2E. |
| Share Q/K/V packing and launches | 73, 42 | 192.21, 181.91 | Seed 73 baseline was 195.19 in the same allocation. All three original split-K reductions were preserved. |

All full runs in this table had zero mismatches. Component checks use `docs/validation/check-kernels.sh`. The trial ledger records the snapshot labels and executable hashes. The local development source archive retains the build manifests and source files. The final result uses the normal launcher.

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
| Lossless expert weight compression | Store eight common scaled BF16 values in three 32-bit words, with an exact FP16 fallback. Eight requests matched the uncompressed executable byte for byte. At cap 16, seed 1352393831 took 170.42 ms versus 160.10 ms uncompressed in job 100241. Seed 73 measured 163.73 ms. | The matched run regressed. Extra unpacking instructions and fallback reads are possible costs. |
| Residual and normalization fusion | Retain a hidden row's values across both normalization reductions. Fuse the post-attention addition with normalization and the expert combination with the final addition. Seed 73 reached 159.78 ms beside 162.11 ms for short attention (100247). | Use as the baseline for decode graph replay. |
| CUDA Graph replay | A cap-16 Systems trace of the short-attention implementation showed seven decode passes with 5,873 CUDA kernel launches and 84.08 ms wall time (100228). Capture common decoder shapes on their first timed use. Replay with fresh hidden states and KV pointers. Eight requests matched the eager path's complete logits and tokens byte for byte. Seed 73 reached **150.04 ms** beside **160.73 ms** for eager launch (100251). | Keep. Each invocation owns its plans and scratch storage. |
| Shortest prompt within a priority | A diagnostic collected 1,024 arrived requests through the public dequeue API. At cap 16, seed 73 spent 118.3 ms in weighted dispatch-to-submission service out of 156.7 ms total. A service model fitted to 132 worker batches had a 2.13 ms mean absolute error. It suggested taking shorter ready prompts first within a priority. The unprofiled test measured **153.69 ms** beside **160.73 ms** for FIFO within a priority (100251). | Keep. Equal priority and length retain FIFO order. |
| Combine graph replay and length ordering | Job 100253, caps 16/16, seeds 42, 73 and 1352393831: **139.972, 147.007 and 143.042 ms**, mean **143.340 ms**. | Freeze for the default-launcher five-seed evaluation. |

The two held-out seeds remained unused through this decision. The final series uses one normal launcher run per seed on a build from the frozen commit. If a seed is repeated, average that seed's runs first. The preceding development measurements used an allocation shared between trials.

## Frozen profile

After the five unprofiled evaluations, Nsight Systems job 100271 captured the first full 16-request batch on one GPU, seed 73. Validation passed with 0/128 mismatches. The 280-row prefill took 35.69 ms. Across seven decode passes the trace recorded **817 direct kernel-launch API calls, seven graph launches and one graph instantiation**, compared with 5,873 direct calls in the short-attention capture at the same cap (job 100228, 274 prefill rows). GPU kernel time in decode was 73.62 versus 75.52 ms. The first captured decode series took 90.74 ms wall time versus 84.08 ms in the earlier trace. This includes graph construction and node tracing. The unprofiled comparison in job 100251 measures the workload-level benefit. To reproduce the node capture, use the profiling helper from this validation update with `MC_PROFILE_SOURCE` pointing at the frozen source directory. Set `MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16 MC_PROFILE_REQUESTS=128` and run the `build systems` actions on one compute-node rank. The local raw reports for jobs 100193, 100228 and 100271 retain the baseline, pre-graph and frozen timelines.
