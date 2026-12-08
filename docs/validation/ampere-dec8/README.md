# Ampere memory and pipeline experiments

The control is inference revision `f9dd0ba` (scorer label `rf-rowpack`). The existing [release Systems trace](../roofline/windows.tsv) places expert gate/up at 2.76–2.81 ms and down at 1.65–1.70 ms per full-width decoder forward. Its combine kernel takes 0.073–0.074 ms across 32 layers. Fresh Nsight Compute job 142663 sampled gate/up, down and 241-row prefill Q on the control. At profiler-controlled clocks, down used 604 GB/s, with long-scoreboard stalls on 67.66% of active warp cycles, gate/up read 69.01 MB per sampled launch, and prefill Q had 0.21 eligible warps per scheduler and 124 registers per thread.

## Ideas and decision rule

The external reading supplied review questions about warp addresses, alignment, reuse distance, staging depth and resident warps. All CUDA changes were written against the course implementation. The Ampere and PTX references supplied the supported instruction semantics. [Global memory access](https://github.com/tensormux/kernel-skills/blob/master/skills/cuda/optimize-global-memory-access/SKILL.md) · [Launch configuration](https://github.com/tensormux/kernel-skills/blob/master/skills/cuda/choose-launch-configuration/SKILL.md) · [Shared tiling](https://github.com/tensormux/kernel-skills/blob/master/skills/cuda/optimize-shared-memory-tiling/SKILL.md) · [NVIDIA Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) · [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

| Candidate | Hypothesis that can be tested |
| --- | --- |
| Down input | Pack live intermediate rows in the native gate/up row layout. A single aligned vector load per live half-row should reduce global load requests during down. Test the entire expert chain to include the producer cost. |
| Down output | Store each valid down result directly in its routed slot in token-major order. The two rows consumed by residual combination then have contiguous columns and no tile-index calculation. Extra scatter and slot lookups in the producer may outweigh the saving. |
| Gate/up L2 | Give the streaming packed gate/up weight payload Ampere's L2 evict-first hint. Reusable activation and metadata lines can retain normal priority. Test whether the cache preference reduces traffic or duration. |
| Wide prefill | Stage two future groups of activations with three shared-memory buffers and wait only for the group about to be consumed. It may hide copy latency at the cost of 8 KiB more shared memory per CTA. Compare complete Q/K/V and O across burst shapes. |

Use CPU fixtures and fixed GPU outputs before scoring. Screen each complete implementation with seeds 42 and 73 on eight GPUs using 1,024 requests, caps 16/16, FIFO and warm-up off. Advance candidates supported by fixed evidence and/or replicated scorer improvement to five seeds in two orders. Deploy only after a paired E2E gain and acceptable correctness. Always compare against a control in the same allocation.

The width-specific L2 follow-up was chosen after fixed job 142703. Giving every narrow gate/up payload evict-first improved the whole expert chain by 1.741 µs at one row and 0.944 µs at four rows, but cost 2.449 µs at 16 rows with 12 experts. Test a fifth candidate, `tiny`, applying the hint only at widths 1–4. Dispatch by the actual row count known at launch. An unprofiled scorer gain must survive comparisons against both the unchanged control and the width-independent hint.

## Measured mechanisms

The three expert candidates passed the MoE, cached-decoder and packed-decoder CPU comparisons in job 142688. The width-specific L2 version passed the same three groups in job 142722. Prefill passed linear, attention and both decoder groups. Each expert fixed comparison tested widths 1, 4, 16 and 24 with two routing distributions at width 16. All fixed expert output bytes matched. All 54 prefill output hashes matched at layers 0, 15 and 31 over nine widths. The matched counter captures used Nsight Compute base clock control. CUDA event timings used unprofiled ABBA runs; clocks and route distribution affect comparisons across fixtures. [Fixed timings](fixed.tsv) · [Counter observations](counters.tsv)

- **Down input.** Down needed 4.407 sectors per global load request versus 4.788, and ran in 59.072 versus 61.952 µs in the matched counter capture. At 16 rows and 12 active experts (the mean full-width count in an [earlier online route trace](../../expert-traffic.md)), the entire chain fell from 154.055 to 151.214 µs. The same 16 rows on two experts changed from 87.629 to 87.734 µs. Repeating the 12-expert saving for all 32 layers would save 0.091 ms per full-width forward. It is an extrapolation from one layer and route.
- **Down output.** Direct routed-slot stores changed the same 12-expert chain from 154.137 to 153.933 µs. Down itself took 61.184 versus 61.024 µs. Its output layout affects only a short combine kernel and has little leverage in this sample.
- **Gate/up L2.** Gate/up read 68.95 versus 69.00 MB and wrote 0.98 versus 2.78 MB of DRAM traffic during the capture. A difference in writeback timing does not establish a reduction over the whole workload. Fixed full-width service became 2.449 µs slower for 12 experts and 4.323 µs faster for two.
- **Prefill pipeline.** At width 241 Q/K/V fell from 262.704 to 259.179 µs and O from 168.603 to 166.262 µs. At width 281 these changes reversed to +2.934 and +2.070 µs. Repeating the two width-241 service savings for 32 layers gives 0.188 ms per prefill batch before queue effects. The sampled 241-row Q still used 124 registers/thread and roughly 28% occupancy in both arms. [All widths](fixed.tsv)

## Unprofiled evaluator

Each pair shares a seed, binary hash per arm and two exclusive nodes, with 1,024 requests, eight GPUs, 16/16 caps, FIFO and warm-up off. A negative delta favors the candidate. Seeds 42 and 73 used opposite orders. [Initial screen](screen.tsv) · [Width-specific L2 screen](conditional.tsv)

| Candidate | Paired control, ms | Candidate, ms | Change, ms | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Down input | 96.388 | 97.380 | +0.993 | 1/2 |
| Down output | 96.388 | 96.721 | +0.333 | 1/2 |
| Gate/up L2, first screen | 97.521 | 98.586 | +1.065 | 1/2 |
| Prefill pipeline | 97.521 | 95.692 | −1.829 | 2/2 |
| Gate/up L2, repeated control comparison | 96.428 | 94.805 | −1.623 | 2/2 |
| Gate/up L2 at widths 1–4 | 96.428 | 97.037 | +0.609 | 1/2 |

All screen arms passed every request. The conditional hint reproduced the one- and four-row fixture gains (−1.487 and −1.076 µs), but lost both direct evaluator comparisons against the unconditional narrow hint. Direct slot stores also lacked an online gain or a material fixed full-width benefit.

The two screens gave opposite mean deltas for the unconditional cache hint. Down input reduced fixed service, while its first six confirmation pairs depended on pass. These findings motivated a second five-seed crossover for the hint and down input. Job 142762 reached the allocation time limit before the control finished. Its two completed candidates are listed for audit and excluded from paired means. Fresh same-node pairs 142769 and 142774 recovered both comparisons. All complete pairs, including the 115.436 ms prefill run in job 142756, enter the mean.

| Five-seed confirmation, two passes | Paired control, ms | Candidate, ms | Change, ms | Faster pairs | Mismatches per arm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down input | 96.102 | 95.996 | −0.107 | 5/10 | 0/10,240 |
| Prefill pipeline | 96.630 | 98.899 | +2.269 | 3/10 | 0/10,240 |

Down input changed E2E by +0.610 and −0.823 ms in the two balanced passes. Prefill still lost by 0.529 ms on the other nine pairs when the slowest candidate observation is removed as a sensitivity check. Keep the two-stage prefill pipeline. [Five-seed A/B observations, in run order](confirm.tsv)

Job 142795 on seed 1352393831 produced one request-token mismatch at index 400, position zero (306 versus 450), independently in down-input and unconditional L2 candidates. Their weighted/penalty-adjusted E2E were 97.043/98.013 and 98.702/99.689 ms, respectively. The paired control passed all requests. The same first-token error occurred on earlier unmodified release runs; the online cause remains unresolved. Both candidates passed their fixed-route byte checks. [Historical replay evidence](../dec7-trace/README.md)

The second set of ten matched down-input pairs changed weighted E2E from 98.059 to 98.611 ms and grading E2E to 98.708 ms. Pooling both full five-seed crossovers gives **97.081 → 97.303 ms weighted**, **97.081 → 97.352 ms grading**, 12/20 grading wins and 1/20,480 mismatches versus zero. Job 142833 (seed 73) took 121.237 ms against 98.615 ms. Removing only that pair would give a 0.905 ms grading gain on the remaining 19; the source of the slow run was unmeasured. Keep the original down layout. [Second crossover](l2-confirm.tsv)

In the cache-hint confirmation the control averaged 98.059 ms, the hint 97.221 ms weighted and 97.320 ms grading. It won 5/10 pairs; the paired median grading difference was −0.033 ms. Two slow controls, jobs 142804 and 142841 (103.687 and 103.941 ms, rounded), accounted for most of the mean. All ten pairs enter the primary result. For the deployment decision, repeat those two seeds (73 and 1834304344) with only control and unconditional L2 in both orders. Require an additional grading gain with at least three wins across the four sensitivity pairs and no additional mismatches in that audit. Otherwise retain the release. [Matched cache-hint confirmation](l2-confirm.tsv)

### Release decision

**Keep the inference code deployed at `f9dd0ba`.** In the four predeclared two-arm repeats, the L2 hint changed weighted E2E from **100.431 to 103.950 ms** and grading E2E by **+3.519 ms**, with 1/4 faster pairs. The control had 0/4,096 mismatches and the hint 0/4,096. The largest loss was 116.565 versus 103.685 ms. Even excluding that pair, the other three averaged a 0.399 ms loss. The retest did not meet the adoption condition. These two seeds test sensitivity to unusually slow controls; the preceding five-seed result remains the estimate for that broader seed set. The four other variants also lacked a repeatable scoring advantage. All candidate patches and sources of architectural guidance are indexed above. [Two-seed sensitivity audit](audit.tsv)

## Reproduction

From the repository root export the control from `f9dd0ba` and each independent patch as shown below. Snapshot names also identify the executables in the evaluator logs.

```bash
out=obj/validation/ampere-dec8
for name in control downrow slots evict stages tiny; do
    mkdir -p "$out/$name"
    git archive f9dd0ba Makefile run.sh src include | tar -x -C "$out/$name"
    if [[ $name == control ]]; then
        label=rf-rowpack
        profile=rowpack
    else
        git apply --directory="$out/$name" "docs/validation/ampere-dec8/$name.patch"
        label=a86-$name
        profile=$label
    fi
    mkdir -p obj/validation/{round-four,roofline}
    # In a fresh experiment tree, point both runners at the same frozen build.
    ln -s "../ampere-dec8/$name" "obj/validation/round-four/$label"
    ln -s "../ampere-dec8/$name" "obj/validation/roofline/$profile"
done
```

Build with `make -C "$out/$name" -j4` on a compute node. Run [operator-checks.sh](../round-three/operator-checks.sh) with the snapshot directory and groups `moe cached_decoder packed_decoder` for expert changes, or `linear attention cached_decoder packed_decoder` for prefill. In a single-GPU allocation run `bash docs/validation/ampere-dec8/fixed.sh NAME`. It captures matched Nsight Compute counters, then compares unprofiled ABBA timings and output bytes or hashes. [Fixed results extractor](fixed-results.py) · [Nsight counter extractor](../roofline/metrics.py)

Check both queues and repeat each score on two exclusive four-GPU nodes. For example, submit `sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 docs/validation/round-four/evaluate.sh 42/rf-rowpack 42/a86-downrow 42/a86-slots`. Reverse the arm order on the next seed. Pass the job IDs to `python3 docs/validation/follow3/results.py scores`, then pass its TSV to `python3 docs/validation/roofline/results.py scores --control rf-rowpack FILE.tsv`.
