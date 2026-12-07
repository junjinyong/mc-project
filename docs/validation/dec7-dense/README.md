# December 7 narrow-row dense reduction

Baseline `52a4a54`. In the release's seed-42 Nsight Systems capture (111331), 32 layers of grouped Q/K/V and O products consumed about 0.90 and 0.64 ms per width-16 decode forward. Their separate split-K finish kernels added about 0.139 and 0.077 ms. In the unchanged dense kernels, Nsight Compute job 111277 measured Q/K/V partial writes and finish reads of 4.20 and 4.44 MB in L2, respectively. O wrote 2.10 and read 2.38 MB. The deployed seed-42 host trace (111431) observed 4.407 pure width-16 decode forwards per priority-weighted request. That gives about 0.95 ms of direct exposure in full-width finish kernels alone. [Counters](../goal-gpu/dense-counters.tsv) · [Release phases](../goal-cycle/release-phase-42.tsv)

**Hypothesis before coding.** Make a CTA own all K splits for a single 16-column output tile. Each warp computes the same original MMA groups and split sums. Combine the FP32 split sums in their original order inside shared memory and write only final rows. Test Q/K/V and O separately on fixed shapes. Keep the FP32 reduction order for bitwise checks. The previous prefill split experiments studied large row tiles with limited independent output work. The narrow-row mechanism removes a materialized partial array on the newer packed-weight path. A 5–15% reduction in the full-width product+finish region, scaled by the 4.407 full-width steps, suggests 0.39–1.16 ms direct from full width plus 0–0.4 ms from narrower rows. If occupied workers shorten by around 1–3%, the observed 21.64 ms before assignment could deliver approximately 0–0.65 ms indirect. The new CTA geometry may lower DRAM parallelism. Reject if complete fixed projections regress across representative shapes, output bits differ, or the full unprofiled evaluator fails to improve reproducibly. Exclude head initially since its product is already close to the measured weight-stream limit.

## Fixed results

On one RTX 3090 with the layer-15 weights (139241), the shared reduction accelerated O at all four tested widths while grouped Q/K/V regressed at all four. At 16 rows, complete Q/K/V went from 38.342 to 41.483 µs and O from 26.992 to 22.763 µs. The O-only variant (139243) measured 26.800 to 22.587 µs at 16 rows and 25.803 to 22.021 µs at one. At the release trace's 4.407 full-width steps, 32 times 4.213 µs directly saves about 0.59 ms on a weighted request. The same trace recorded 2.429 narrower pure-decode visits per weighted request. Interpolating fixed timings between 1, 4, 8 and 16 rows adds 0.303 ms there and 0.012 ms from eligible prefill or mixed shapes, for 0.909 ms direct across all such forwards. This estimate assumes the measured layer is representative of the 32 layers. The four operators passed their frozen CPU references. For all four widths, the candidate and control produced byte-identical FP32 buffers across both projections. [ABBA fixed timings](fixed.tsv)

One Nsight Compute sample per product (139245) measured width-16 O L2 writes of 2.10 versus 0.27 MB, with around 78% sustained DRAM throughput for both. The fused Q/K/V kernel likewise cut L2 writes from 4.21 to 0.21 MB, but L2 read volume more than doubled (26.26 to 60.32 MB) and DRAM throughput fell from 82.73% to 64.30%. In the original block, four warps consume the same K range for adjacent output tiles. In the fused version, neighboring warps at the same moment consume different K ranges for a single output tile. This offers one explanation for reduced activation sharing; the counters measure all memory traffic together. Limit the online candidate to O. [Hardware counters](counters.tsv)

## Reproduction

The benchmark compares to the `goal-densenorm` build of the release sources. Recreate that control using the [original snapshot recipes](../goal-cycle/reproduction.md). To reproduce O-only from a fresh directory, run the following from the repository root. For the Q/K/V plus O check, substitute `fused` for `o-local` to select [the combined patch](fused.patch).

```bash
tag=o-local
d=obj/validation/dec7/dense/$tag
mkdir -p "$d"
git archive 52a4a54 Makefile run.sh include src | tar -x -C "$d"
git apply --directory="$d" "docs/validation/dec7-dense/$tag.patch"
squeue -p mc
squeue --me -p mc
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 docs/validation/dec7-dense/fixed.sh "$tag"
```

Job 139245 used the fixed binaries built in 139241. The [counter script](counters.sh) records GPU shape, memory traffic and scheduler metrics, with clock control and cache flushing disabled. Use `sbatch -p mc -N1 -n1 -c4 --gres=gpu:1 -t 2:00 docs/validation/dec7-dense/counters.sh "$fixed_job"`, setting `fixed_job` to the completed job ID of the combined fixed check.

## Official scoring

The evaluator uses two exclusive nodes, four GPUs per node, one rank per GPU, 1,024 requests, 16/16 caps, FIFO prefix reuse and warm-up off. The [run ledger](scores.tsv) includes each completed arm, even if the opposite arm was interrupted. Pair two adjacent runs of the same seed and job. Job 139248 reproduced the original prepared-graph investigation's rare first-token discrepancy (input 400, output 306 versus 450) in the unchanged release. Its 103.157959 ms weighted latency becomes 104.189538 ms for grading. Preserve this control when reporting the paired latency and keep zero mismatches as a separate candidate requirement.

For a sequential baseline-then-candidate pair, use the score script below after building the O-only snapshot. Reverse the two arguments for the opposite order. The [original score exporter](../width24-decision/scores.py) reads the job directories and records hashes, order and both evaluator metrics.

```bash
ln -s ../dec7/dense/o-local obj/validation/round-four/dec7-o-local
sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/goal-densenorm 42/dec7-o-local
```

| Five-seed pass | Release weighted (ms) | O-only weighted (ms) | Weighted change (ms) | Release grading (ms) | Grading change (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 102.762 | 100.866 | -1.896 | 102.969 | -2.102 |
| 2 | 102.299 | 101.374 | -0.925 | 102.299 | -0.925 |
| Mean | 102.530 | 101.120 | -1.410 | 102.634 | -1.514 |

Each pass uses one complete same-seed pair per seed. In pass two the candidate and control ran in the opposite order for each seed. The candidate improved 8/10 matched pairs. The mean weighted change was -1.602 ms with release first and -1.218 ms with O-only first. The O-only build had zero mismatches across 12,288 requests in this standalone comparison, including completed candidate arms in interrupted allocations 139256 and 139273. Two separate comparisons in 139282 and 139283 also scored 0/2,048, bringing the observed total for this binary through job 139291 to 0/14,336. [Overall search ledger](../dec7-scores.tsv) Across the ten matched pairs, the release had 1/10,240 mismatches. The individually verified O-only change is suitable as a fallback, above the 99.5 ms target in both five-seed passes.
