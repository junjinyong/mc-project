# Vocabulary epilogue and hierarchical greedy selection

Release `4bcb43c` finishes a split-K vocabulary projection for each active sequence, then launches one block per row to reread all 32,064 FP32 logits for greedy selection. In Systems job 139883 on b3, a 16-row forward spent 279.421 µs in the vocabulary product, 8.624 µs in the split reduction and 25.809 µs in argmax (four launches per kernel, means). The earlier [dense counters](../../goal-gpu/dense-counters.tsv) measured 199.1 MB of DRAM reads in the product. The hypothesis was to shorten the 34.433 µs output tail by sharing its first read with the reduction. A 10–30 µs saving on approximately seven decode passes would save 0.07–0.21 ms directly per weighted request, with extra effects on prefill and worker queueing requiring online evaluation. Reject wrong logits or greedy IDs, or a lack of reproducible fixed savings.

The [candidate](candidate.patch) retains the native head product and split order at 1–16 rows. A warp computes the final 128 consecutive vocabulary scores in its group, writes every FP32 logit and saves its best value and earliest index. A second kernel selects the best of 251 group winners per row. The original projection and sampling path handles wider batches. The normal model source activates the fast path for its vocabulary head. Frozen scorer SHA-256 is `baca493822ab662dbe73ef1394907e92a8dd56da1d82b2a625d2e34fc856f710`.

## Fixed outputs and cost

Job 139892 on b5 timed the complete head and ID selection in control, candidate, candidate, control order within one process. Each round followed eight warm-up calls and timed 64 forwards with CUDA events. Both arms used the real vocabulary weights and deterministic activations. All full logit buffers and generated IDs matched the release path and all IDs matched an independent CPU `std::max_element`. At 19 rows both arms invoke the original projection. Three CPU-reference linear cases also passed. [Raw rounds](fixed.tsv) · [Fixture](fixed.cu)

| Output rows | Direct, µs | Fused, µs | Saving, µs |
| ---: | ---: | ---: | ---: |
| 1 | 304.336 | 282.160 | 22.176 |
| 4 | 308.992 | 285.919 | 23.073 |
| 8 | 310.224 | 287.136 | 23.088 |
| 16 | 312.736 | 290.056 | 22.680 |

A separate 16-row candidate Systems capture in job 139892 measured 279.139 µs product, 7.440 µs group reduction and 2.160 µs for final IDs. The measured output tail fell from 34.433 to 9.600 µs. Job 139902 checked seven crafted bias patterns at rows 1 and 16, including ties across group boundaries, positive and negative infinity, a NaN at index zero, a later NaN, all NaNs, signed zeros and a winner in the last partial group. All 14 produced byte-identical logits, identical GPU IDs and the expected first maximal token from the CPU. [Edge fixture](edges.cu)

## Reproduction

Create the frozen source snapshot and run the [driver](check.sh) in a single-GPU Slurm allocation. Set `LOGIT_PROFILE=1` to collect Systems reports for both paths.

```bash
d=$(mktemp -d obj/validation/lm-head-repro.XXXXXX)
git archive 4bcb43c Makefile run.sh include src | tar -x -C "$d"
git apply --directory="$d" docs/validation/layout-next/lm-head/candidate.patch
squeue -p mc
squeue --me -p mc
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 \
    docs/validation/layout-next/lm-head/check.sh "$d"
```
