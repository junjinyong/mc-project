# December 8 kernel roofline and five controlled experiments

The frozen control is `9111214`, scorer label `five-three`, binary SHA-256 `2074d4f7b7e25f9279fd074266f6fc5d770d4d06320dee93703909fdf30b3e9f`. Each arm changes one projection in `src/tensor.cu`. Matched arms replay the same seeded arrival schedule, FIFO prefix cache, scheduler defaults, 16/16 batch caps and greedy decode. No weight precision or accumulation order was changed.

## Why these five kernels

The deployed release's eight-GPU Nsight Systems job 142327 contains three steady width-16 decode forwards spanning 6.867–7.017 ms. Within each 32-layer forward, expert gate/up took 2.661–2.739 ms, expert down 1.378–1.461 ms, Q/K/V 0.900–0.901 ms and O 0.643–0.646 ms. These four kernels occupied about 81–82% of the marked interval. The fifth kernel is the compensated Q/O projection for wide prefills during bursts. Width 241 exercises the same two-row-tile implementation used for other wide shapes. [Online decoder windows](../five-dec8/graphs.tsv) · [Observed prefill shapes](../async-activation/README.md)

On one RTX 3090, job 142361 sampled a warmed kernel launch with the full release objects. Expert measurements use layer 0, 16 requests, two choices per request and 12 distinct experts. Dense decode uses layer 15 and 16 rows. Prefill uses layer 0 Q and 241 rows. These fixtures hold the routes, weights and shapes constant. The score comparison uses the online evaluator and live routes. [Original Nsight counters](baseline.tsv)

| Kernel | Useful / issued FLOP per DRAM byte | Useful / issued TFLOP/s | GB/s (% of peak) | Issued % of tensor peak | Active warps % | Eligible warps per scheduler | Long scoreboard % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expert gate/up | 3.25 / 38.95 | 2.64 / 31.73 | 815 (87%) | 45% | 49 | 0.35 | 71 |
| Expert down | 3.16 / 37.94 | 2.08 / 24.92 | 657 (70%) | 35% | 68 | 0.36 | 78 |
| Decode Q/K/V | 17.50 / 35.00 | 12.96 / 25.92 | 741 (79%) | 37% | 57 | 0.31 | 82 |
| Decode O | 18.03 / 36.05 | 12.00 / 24.00 | 666 (71%) | 34% | 52 | 0.26 | 67 |
| Prefill Q | 106.72 / 226.72 | 27.76 / 58.97 | 260 (28%) | 83% | 28 | 0.20 | 26 |

The RTX 3090 FE reference peaks for these dense FP16 products with FP32 accumulation are 71 TFLOP/s and 936 GB/s. The crossover is about 75.9 FLOP/byte. The four decode kernels lie on the DRAM side of that roofline, and wide prefill Q lies on the compute side. This identifies the tighter ideal ceiling for each fixed shape. The observed gap also depends on instruction issue, data dependencies, active warps, DRAM transaction size and GPU clock. The initial profile used normal clocks and caches. Its observed SM clocks were 1.50–1.91 GHz. Percentages use the fixed advertised boost-clock peaks. Paired mechanism checks requested base clocks and report the actual clocks. [NVIDIA GA102 white paper, Table 9](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)

Useful work counts two FLOPs per multiply-add on real rows. Issued work counts each warp-wide `mma.sync.m16n8k16` as 4,096 FLOPs and cross-checks the hardware Tensor instruction count against the exact tile count. High and residual input products double issued work. For MoE, 32 routed rows occupy twelve 16-row tiles, creating another 6× factor. For prefill, 241 rows occupy 256 slots. DRAM volume includes measured reads and writes. These intensities omit scalar packing, decompression and epilogue arithmetic. They apply to the sampled kernel and cannot be used directly as a bound on request latency.

For the sampled kernel, the idealized time floor is the larger of issued FLOPs divided by 71 TFLOP/s and measured DRAM bytes divided by 936 GB/s. This holds the arithmetic and traffic fixed and assumes perfect overlap.

| Kernel | Measured µs | DRAM floor µs | Tensor floor µs | Larger floor µs |
| --- | ---: | ---: | ---: | ---: |
| Expert gate/up | 88.8 | 77.3 | 39.7 | 77.3 |
| Expert down | 56.5 | 39.7 | 19.8 | 39.7 |
| Decode Q/K/V | 31.1 | 24.6 | 11.3 | 24.6 |
| Decode O | 22.4 | 15.9 | 7.6 | 15.9 |
| Prefill Q | 145.7 | 40.5 | 121.0 | 121.0 |

The respective global-load sectors per warp request were 4.86, 4.79, 8.99, 8.90 and 16.00. For prefill weights, 32 contiguous 16-byte reads cover exactly sixteen 32-byte sectors. Expert and dense paths mix vector widths, sparse activation lanes and broadcast metadata, so the aggregate ratio alone cannot establish wasted transactions. The first three kernels had zero measured shared load/store bank conflicts. Decode O had 16,384 shared store conflicts. Prefill Q had 6,926 shared load conflicts. [Counter extraction](metrics.py)

## Hypotheses and falsifiers

1. [Expert gate/up](gate.patch) gives each warp two adjacent output tiles to reuse one activation load. The K splits remain identical. Fewer activation requests should shorten the fixed expert path if enough CTAs and registers remain available. The [row packing refinement](rowpack.patch) keeps one output per warp and places both compensated components for one live input row in a contiguous 16-byte vector. Its prediction is fewer load requests with the original CTA count.
2. [Expert down](down.patch) loads two independent compressed weight fragments before consuming either. Fewer long-scoreboard waits should translate into a faster down projection if register pressure permits. A [follow-up](metadata.patch) preloads only eight tile bases across warp lanes and broadcasts them at consumption to avoid holding two full weight fragments live.
3. [Decode Q/K/V](qkv.patch) streams the compressed weight payload through L2, leaving L1 for reused activations and metadata. A paired complete projection tests whether this cache policy helps.
4. [Decode O](output.patch) stores split partials in native lane order to remove bank conflicts. Check both store and load conflicts and the complete O projection. The [second layout](swizzle.patch) XORs the column half for rows 2–3 of each four-row group, after the first attempt moved the same conflicts to the reader.
5. [Wide prefill Q/O](prefill.patch) assigns one output tile to each of eight warps per CTA. The first four warps still stage activations for all eight. This halves the number of accumulators per thread. Higher occupancy must compensate for additional warp issue work.

Each candidate must pass the affected CPU-reference groups, compare against deterministic release outputs and run the unprofiled evaluator. Evaluate small isolated gains using the five-seed scorer with reversed order. Measurements in milliseconds from separate A/Bs need not add.


## Fixed-input outcomes

The initial build and component checks passed in job 142370. The two refined layouts also passed in jobs 142382 and 142395. Job 142411 separately passed the metadata variant through all three MoE component cases. The expert group exercised MoE and cached and packed decoder layers. The projection group exercised linear, attention and both decoder paths. On one GPU, the complete expert outputs and all dense projection buffers at widths 1, 4, 8 and 16 matched byte for byte. Across three layers, nine prefill widths and two operations, all 54 output hashes matched on both orders.

| Target and revision | Complete operation, µs (control → trial) | Paired Nsight Compute observation |
| --- | ---: | --- |
| Gate/up, two N tiles | 155.237 → 176.051 | The register count rose from 54 to 94 per thread. Occupancy fell from 48.84% to 25.44%, bandwidth from 734 to 586 GB/s and target duration rose from 98.592 to 123.296 µs. |
| Gate/up, live input row vectors | 156.468 → 154.010 | Warp global-load requests fell 1,230,979 → 714,883 and sectors fell 5,980,188 → 3,227,676. Gate/up duration fell 98.592 → 97.024 µs. Registers rose 54 → 64, with occupancy steady near 49%. Job 142460 verified 12 additional layer, width and route combinations byte for byte. |
| Down, two K fragments | 156.879 → 157.440 | Long-scoreboard share fell 67.48% → 64.33%, while registers rose 54 → 62 and occupancy fell 66.10% → 53.35%. |
| Down, metadata only | 156.667 → 156.058 | Global load requests fell from 626,885 to 553,157 on the sample (see raw report). Both profiles issued the same number of Tensor instructions. |
| Q/K/V, bypass L1 | 38.432 → 38.160 | DRAM read volume stayed at 19.62 MB. The single replayed product took 31.936 → 32.384 µs. |
| O, native lane order | 22.261 → 22.203 | Shared stores lost all 16,384 bank conflicts and shared loads acquired 16,384. Both product samples took 23.776 µs. |
| O, XOR swizzle | 25.376 → 25.408 | Both shared counters fell to zero in the candidate. Overall service stayed flat. |
| Prefill, eight warps | Q/K/V 357.501 → 373.509, O 233.228 → 248.947 | Registers fell 124 → 90 and occupancy rose 27.85% → 31.25%. Read traffic rose 30.47 → 34.37 MB, long-scoreboard share rose 23.28% → 35.16%, and the Q product took 196.736 → 212.096 µs. |

Expert timings cover the complete fixed-route projection chain including both expert products. The prefill event means average six burst widths and three layers. The two O layouts have separate same-GPU controls. The event comparisons use ABBA order without a profiler. The separate counter comparisons used a deterministic request shape and Nsight replay with base clock control. [Event means](fixed.tsv) · [Paired kernel profiles](mechanisms.tsv)

As a scale estimate, multiplying the fixed layer-0 gate/up regression by 32 layers gives +0.666 ms per full-width decode visit. Multiplying the Q/K/V fixed gain by 32 gives only −0.009 ms per such visit. For the six wide prefill shapes, the two projection regressions together imply about +1.02 ms per 32-layer prefill forward. These extrapolations assume comparable layers and exclude changes in waiting, batching and route mix.

The control disassembly contains dense `HMMA.16816.F32` Tensor instructions. Comparing named functions also shows that source edits to shared helpers can change instruction or control words in neighboring kernels. The down candidate changed only masked down, Q/K/V changed only its product, and both O variants changed three dense projection kernels. The prefill variant changed both large Q/O and paired K/V kernels. Whole-system differences belong to the scored binary. [Static instruction comparison, job 142411](compiled.tsv)

## Online evaluator

The screen pairs used seeds 42 and 73 in opposite orders against the frozen control. Gate/up and Q/K/V failed to win both pairs. Down, native-order O and wide prefill won both, even though local measurements gave little support for those wins. In the native-order O screen the first control took 109.626 ms. The other seed saved only 0.815 ms. For that reason the two-seed result alone was insufficient to change the release.

| Screen candidate | Control → candidate weighted ms | Faster pairs |
| --- | ---: | ---: |
| Expert gate/up | 98.525 → 101.703 | 0/2 |
| Expert gate/up input row refinement | 101.082 → 99.077 | 2/2 |
| Expert down | 98.897 → 97.688 | 2/2 |
| Expert down metadata refinement | 99.263 → 99.080 | 1/2 |
| Decode Q/K/V | 97.293 → 97.523 | 1/2 |
| Decode O | 103.413 → 96.446 | 2/2 |
| Decode O XOR refinement | 98.455 → 98.660 | 1/2 |
| Wide prefill Q/O | 99.673 → 98.302 | 2/2 |

All sixteen completed pairs had zero mismatches. Job 142374 was cancelled before it produced a complete pair and job 142379 supplied the replacement.

The live-row gate/up packing also won both screen seeds and improved the fixed path. Its confirmation compares the release, row packing alone and row packing plus native-order O on the same nodes.

For confirmation, use an independent two-order, five-seed crossover. Judge the paired grading differences including every completed comparable run. Check the direction in both orders, number of wins, median and sensitivity to extreme runs before attributing a release improvement. The seeds are 42, 73, 1352393831, 1491460648 and 1834304344. Keep isolated fixed timings and online estimates separate. [Screen observations](screen.tsv)

### Independent five-seed comparisons

| Candidate | Control → candidate weighted ms | Mean change, ms | Five-seed changes by order, ms | Median paired change, ms | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down, two weight fragments | 98.779 → 98.785 | +0.006 | −0.428 / +0.441 | +0.033 | 5/10 |
| O, native lane order | 98.779 → 98.244 | −0.534 | −0.809 / −0.260 | −0.600 | 6/10 |
| Prefill, eight warps | 97.591 → 98.797 | +1.206 | +1.621 / +0.791 | +1.108 | 1/10 |

All three candidates and their controls had zero mismatches in confirmation. The initial apparent benefit of the prefill change reversed under the larger comparison, in line with its slower fixed burst projections. The down change traded places with its control when the order changed. O retained a much smaller advantage than its two-seed screen suggested. The fixed operator and bank counters give no evidence for a multi-millisecond benefit from removing shared store conflicts. [Individual five-seed runs](confirm.tsv)

### Deployment decision

| Frozen binary | Ten-pair mean weighted E2E, ms | First / opposite order five-seed means, ms | Faster than control | Mismatches |
| --- | ---: | ---: | ---: | ---: |
| Control `9111214` | 97.746 | 98.230 / 97.261 | — | 0/10,240 |
| **Gate/up live-row packing** | **96.589** | **97.361 / 95.817** | **9/10** | **0/10,240** |
| Live-row packing plus native O stores | 96.631 | 96.772 / 96.489 | 7/10 | 0/10,240 |

Deploy live-row packing alone. It saved 1.157 ms (1.18%) on average and 0.837 ms at the paired median. The two five-seed passes saved 0.869 and 1.444 ms. Dropping the most favorable pair still leaves a 0.871 ms saving over the remaining nine. On exactly the same allocations, adding the O layout to live-row packing cost 0.042 ms on average and 0.215 ms at the median. The combination beat the simpler candidate in 4/10 pairs. O's 0.534 ms stand-alone result did not transfer on top of the selected change. The scorer SHA-256 of the selected binary was `3a6ad51805089a5f6ad29bbcc9ede16a8dc1f029db231880cfd0bd4367d463f9`. [Every matched run and binary hash](gate-confirm.tsv)

Compute job 142539 rebuilt the production target. Normalized host instructions, read-only constants and all 54 named CUDA instruction streams matched the scored binary. The production SHA-256 is `28961d976829e1f5e7e34f72e4669820496ed9e636eba870af6fa6ca253653b5`. Job 142542 used the normal launcher `./run.sh -v -n 1024 --seed 42 -o /dev/null` on b1/b7 and scored **99.040 ms weighted and grading E2E, 0/1,024 mismatches**. A fresh Nsight Compute capture of the selected kernel reproduced the reduced 4.515 sectors per global load request and measured 97.440 µs at profiler-controlled base clocks. The matched profiling job measured 97.024 µs. [Release counters](release-counters.tsv)

The final online Nsight Systems job 142545 validated all 1,024 requests, with 151.917 ms of instrumented weighted E2E. In three marked full-width forwards the 32 input-pack kernels took 0.0502–0.0505 ms versus 0.0583–0.0584 ms in release-control job 142327. The entire graph took 7.253–7.327 ms versus 6.867–7.017 ms. The sampled gate/up and down kernels also took longer on the new trace. The two online captures ran independently and did not hold expert routes or worker batch membership fixed. Only the fixed-route A/B isolates the gate/up memory mechanism. Only unprofiled evaluator runs establish its contribution to scoring. [Full online windows](windows.tsv) · [Extraction from the Nsight Systems export](windows.py)

## Reproduction

Export each arm from revision `9111214` to `obj/validation/roofline/ARM`. Set `RF_BASE_SNAPSHOT` to the absolute path to the clean control export. For each candidate apply its patch to the export. The following example assumes the working directory is the repository root.

```bash
root=obj/validation/roofline
for arm in base gate rowpack down metadata qkv output swizzle prefill; do
    mkdir -p "$root/$arm"
    git archive 9111214 Makefile run.sh src include | tar -x -C "$root/$arm"
    if [[ $arm != base ]]; then
        git apply --directory="$root/$arm" "docs/validation/roofline/$arm.patch"
    fi
done
export RF_BASE_SNAPSHOT="$PWD/$root/base"
```

The `rf-rows-output` scorer uses a separate export with the O patch followed by the gate/up row-packing patch. Its CPU checks in job 142479 passed MoE, linear, attention, cached decoder and packed decoder.

Build each directory with `make -C "$root/$arm" -j6` on a compute node. Run the affected groups with [operator-checks.sh](../round-three/operator-checks.sh). In fresh single-GPU allocations run `bash docs/validation/roofline/profile.sh base expert qkv output prefill` for the initial profile and `bash docs/validation/roofline/local.sh FAMILY` for matched evidence. Families are `expert`, `dense`, `prefill`, `swizzle` and `metadata`. Use `rowpack` for the gate/up input-layout refinement. Use [metrics.py](metrics.py) on exported CSV files and [results.py](results.py) in `fixed` mode on the resulting fixed-output directories.

For the unprofiled evaluator, link the built directories under `obj/validation/round-four/` with the scorer labels in the score tables. After checking the partition and personal queues, request two exclusive four-GPU nodes for the [paired runner](../round-four/evaluate.sh). For example, use `sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 docs/validation/round-four/evaluate.sh 42/five-three 42/rf-down`. Pass job IDs to [the score extractor](../follow3/results.py) in `scores` mode. Then use `python3 docs/validation/roofline/results.py scores FILE.tsv` to group completed pairs by candidate and order. Every seed has 1,024 requests. Profiler wall times are excluded from the scoring files.
