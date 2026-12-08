# December 8 follow-up on the 99 ms release

All three candidates start at release `e08b197`. The deployment decision uses the uninstrumented evaluator on 1,024 requests, eight independent workers across two exclusive nodes, decode and prefill caps 16/16, FIFO on, and warm-up off. Each paired comparison uses the same seed and nodes. Opposite orders across five seeds test whether a small difference survives run variability.

The first packing comparison favored the new kernel in nine of ten pairs, but the two five-seed mean differences had opposite signs. Two slow executions occurred in different arms. Before further runs, we fixed a confirmation rule: compare the unchanged packing executable and release for two further opposite-order passes on the same five seeds. Retain the change only if both confirmation means and the pooled difference favor packing, with zero mismatches. Include every completed pair and stop after confirmation.

| Packing comparison | Pairs | Release ms | Candidate ms | Change ms | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, first order | 5 | 100.270 | 102.273 | +2.003 | 4 |
| Original, opposite order | 5 | 104.638 | 99.195 | −5.443 | 5 |
| Independent confirmation, first order | 5 | 104.307 | 101.459 | −2.848 | 3 |
| Independent confirmation, opposite order | 5 | 103.398 | 103.822 | +0.424 | 3 |
| All comparisons | 20 | 103.153 | 101.687 | −1.466 | 15 |

Both arms scored 0/20,480 mismatches. The median paired change was −1.176 ms over all twenty pairs and −0.210 ms in the independent confirmation. The confirmation missed the prespecified two-order condition. Keep `e08b197` deployed and retain the candidate as an experimental patch. The pooled scorer advantage and the fixed-kernel gain are real observations, while their repeatability at five-seed scale remains uncertain. Job 141393 was interrupted after its control completed. Its unpaired observation is listed and excluded from the comparisons. Job 141433 supplied the missing full pair. Seeds were 42, 73, 1352393831, 1491460648 and 1834304344. [Original runs](scores.tsv) · [Independent confirmation](confirmation.tsv)

A subsequent frozen-binary recheck met both five-seed conditions and deployed packing. [New scores and deployment](recheck.md)

## Vocabulary head ablation

The earlier standalone vocabulary fusion screen changed direction between seeds. The ablation reverses only the [vocabulary head patch](../layout-next/lm-head/candidate.patch) on the combined release, so the other three layout and fusion changes remain in both arms. The alternative writes vocabulary logits before running the separate greedy reduction. Its three linear and five greedy CPU-reference cases passed in job 141398.

Over ten pairs the release and unfused head averaged 101.871 and 100.004 ms, respectively, with zero mismatches. The candidate was faster in 5/10 pairs. Its median paired change was −0.307 ms, and the five-seed means changed by +0.473 and −4.206 ms. In job 141424 the shared release control reached 115.694 ms. The other nine pairs averaged a change of −0.027 ms. Retain the grouped greedy head because its removal did not improve both orders. [Individual scorer results](scores.tsv)

## Expert input packing

A previous width-16 online Systems capture measured 0.180–0.183 ms per 32 layers in the input packer. The per-expert grid visits padded tile rows, and for each real token the two selected experts cause two FP32 reads and two high/residual conversions. The [candidate](routed.patch) uses the existing reverse route map to write both copies in the same native layout. It changes only the masked widths up to 16. Wider prefill batches still write zero padding. The falsifier is an unchanged complete expert stage or failure to improve the official scorer.

The [fixed check](fixed.sh) holds expert identities and slot order fixed and uses real weights, layers 0 and 15, widths 1, 2, 4, 16 and 24, and two routing distributions. Every one of the 20 output buffers matched the release byte-for-byte. All eight CPU-reference MoE and decoder cases passed. At width 16 with 12 experts the entire five-kernel projection chain fell from 162.177 to 159.975 µs in layer 0 and from 161.459 to 158.566 µs in layer 15 in job 141375. Each observation is the mean of two opposite-order 20-iteration GPU event timings. [All fixed timings](fixed.tsv)

On the December 8 release, rank 1 in eight-GPU job 141387 spent 0.170–0.172 ms in input packing per 32-layer decode graph, or 2.25–2.28% of its 7.47–7.61 ms graph duration. The five expert projection kernels together occupied 4.87–5.01 ms. A separate matched Systems measurement of the 16-row, 12-expert layer-0 fixture reduced the packing kernel from 7.349 to 3.066 µs and the five kernels from 179.102 to 174.805 µs per iteration. These are instrumented service times. [Online graph breakdown](graph.tsv) · [Matched fixed profile](pack-profile.tsv)

## Additional prefix sharing inside one forward

The diagnostic records group membership at the actual forward after FIFO restoration, including ongoing decode rows in mixed refills. For every fresh request it records the full original prompt and remaining length. The offline scan compares complete causal prefixes for each remaining computation row, keeps each final prompt row for logits, and recomputes the tile ceilings per forward. A second bound also permits sharing final rows. The count uses only rows that the release executed. It assumes free KV replication and scheduling. It does not use answer data. [Instrumentation](instrument.py) · [Analysis](prefix.py) · [Counts by run](prefix.tsv)

Across seeds 42 and 73, FIFO had already removed 5,581 rows. Additional within-forward sharing could remove 234 of 34,290 rows in forwards containing arrivals, or 12 of 2,366 activation row tiles of size 16. For the 100 forwards that selected the two-tile Q/O kernel, only 6 of 800 groups of 32 rows would disappear. These are counts along the row dimension before output-column tiling and split-K, not total thread blocks. Neither 16 nor 128 was crossed and sharing final rows did not change the bound. Both diagnostic runs produced zero mismatches. Seed 42 included Systems on one rank, while seed 73 used the host membership trace alone. The respective savings were seven and five 16-row tiles. This fails the feasibility screen for a new per-layer KV fan-out path. There is no measured E2E delta for that hypothetical path.

## Reproduction

Create separate directories under `obj/validation/follow3/` named `no-head`, `pack` and `trace`. Export `git archive e08b197 Makefile run.sh src include` into each. Reverse the vocabulary patch in the first directory and apply the expert patch in the second. In the trace directory run `python3 docs/validation/follow3/instrument.py DIR`, followed by `python3 docs/validation/decode-first/mark.py DIR`. Build the snapshots on a compute node with `make -C DIR -j6`. Run [fixed.sh](fixed.sh) on one GPU, [profile.sh](profile.sh) with seeds 42 and 73 on two exclusive four-GPU nodes, and [pack-profile.sh](pack-profile.sh) with the fixed job ID and the traced seed-42 directory name on one GPU.

Link the frozen release, ablation and pack directories to `obj/validation/round-four/{next-combo,f3-nohead,f3-pack}`, respectively. On a two-node exclusive allocation, [evaluate.sh](../round-four/evaluate.sh) accepts one `SEED/LABEL` per sequential run. [results.py](results.py) extracts individual runs by job ID and [compare.py](compare.py) reads that output to reconstruct paired differences.
