# Frozen-binary packing recheck

The question is whether the release's original 99.263 ms five-seed result recurs and whether token-centric expert packing improves weighted E2E under the same conditions. The release executable is `cc0477893a25a640ed48b0e275bb51c27cf4d1fabb27c0a8143ea0de1d0d90b4` and the packing executable is `8c352f571d9697e70ed2f38baa76a332cb1920260bb13684f191e6ce4af2bbab`. Both match the previous experiments.

## Result and deployment

Adopt token-centric expert packing. Over the ten fresh pairs the release averaged **100.013 ms** and packing averaged **99.269 ms**. The 0.745 ms improvement in weighted E2E also applies to grading E2E, with 0/10,240 mismatches per arm. The candidate won 7/10 pairs and 4/5 seed means. Its median paired saving was 0.521 ms. Dropping any single pair still leaves a mean saving of 0.430–0.978 ms. All pairs are included in the deployment decision. [Fresh scored runs](recheck.tsv)

| Predefined five-seed pass | Release ms | Packing ms | Saved ms |
| --- | ---: | ---: | ---: |
| A | 100.277 | 99.759 | 0.518 |
| B, opposite order | 99.749 | 98.778 | 0.971 |

The first five distinct seeds in chronological order averaged 99.419 ms on the release and 99.419 ms on packing. Repeating those seeds with each order reversed averaged 100.608 and 99.118 ms. The first release average was within 0.156 ms of the historical 99.263 ms. The full fresh release mean was 0.751 ms higher. These chronological averages regroup the same ten pairs. Across all 30 matched pairs from the three studies, release and packing averaged 102.107 and 100.881 ms, a 1.226 ms saving, with 22 wins and 0/30,720 mismatches per arm. [Historical 99.263 ms release measurement](../layout-next/README.md) · [Earlier 20 packing comparisons](README.md)

Job 142091 rebuilt the production target on b3. The source matched the frozen packing snapshot, as did the host instructions, normalized constants and all 54 named CUDA functions. The regular executable SHA-256 was `4914daa496924861974ea1e64058c246086b52640c83cc18da8f4611e651b157`. On b3/b5, job 142096 ran `./run.sh -v -n 1024 --seed 42 -o /dev/null` and returned **97.924 ms**, 0/1,024 mismatches.

A fresh seed-42 Systems trace on rank 1 in job 142098 captured three width-16 decode graphs. Across all 32 layers the new packer occupied 0.05853–0.05869 ms per graph, compared with 0.17033–0.17181 ms in the older release trace. The mean packing time fell by 0.112 ms per full-width forward. The two captures have different online routes. The instrumented evaluator passed all 1,024 requests and its latency is excluded from the A/B. [New graph windows](recheck-graph.tsv) · [Previous graph windows](graph.tsv)

## Test design

Run two opposite-order comparisons per seed, using 42, 73, 1352393831, 1491460648 and 1834304344. Each pair runs unprofiled and sequentially on the same two exclusive four-GPU nodes with 1,024 requests, caps 16/16, FIFO and warm-up off. For pass A, run release first on seeds 42, 1352393831 and 1834304344, and packing first on the other two. Reverse every pair for pass B. Interleave these predefined pass labels in submission order so that each seed is measured once early and once late. Use every completed pair, retain slow runs, and retry only incomplete allocations. Check the partition and personal Slurm queues before submitting. Overlap up to two disjoint comparisons on a quiet partition and keep at most one in flight while other eligible jobs are pending.

Compare the two fresh five-seed release means to the historical 99.253 and 99.272 ms, and report the difference from 99.263 ms across all ten fresh release runs. For packing, keep the previous adoption condition: both fresh five-seed grading means and the pooled difference must improve, with zero mismatches. Report the median paired difference and the pooled result across the earlier 20 pairs and the new ten to make the influence of slow runs visible. Stop after the fixed comparisons.

## Reproduction

Use the frozen snapshot build instructions in the [original packing experiment](README.md#reproduction). After checking both Slurm queues, request two exclusive nodes with four GPUs each and pass the two corresponding `SEED/LABEL` arguments to [evaluate.sh](../round-four/evaluate.sh). The [scored runs](recheck.tsv) identify each job, node pair, seed, order and executable. Run [compare.py](compare.py) on this TSV to reproduce the pass means. Rebuild the deployed source with `make` on a compute node and invoke the normal launcher from the login node.
