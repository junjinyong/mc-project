# Projection layouts and kernel boundaries

Release `4bcb43c` is the control. Four candidates change where activations are written, read or reduced. Each was checked independently against the release before combining them. The table reports uninstrumented fixed-shape CUDA-event timings on one RTX 3090. The online evaluator below includes queueing and communication.

| Implemented change | Fixed operation and shape | Release → candidate |
| --- | --- | ---: |
| [Warp-native prefill packing](pack/README.md) | Grouped Q/K/V, mean over four observed burst row counts | 265.582 → 260.908 µs |
| [Vector shared keys and queries](attention/README.md) | Grouped attention, 16 decode rows and a 39-token maximum context | 10.176 → 8.904 µs |
| [Decode Q/K/V finish, RoPE and cache stores](decode-finish/README.md) | Full layer attention, 16 active rows | 66.585 → 65.367 µs |
| [Vocabulary projection and tiled greedy selection](lm-head/README.md) | All logits and selected IDs, 16 active sequences | 312.736 → 290.056 µs |

The first RoPE fusion changed K-cache bits. Explicitly matching the original FP32 contraction recovered identical attention and full cache hashes on all 18 fixed cases. The vocabulary change still writes every FP32 logit. Fourteen tests covered NaNs, infinities, signed zeros and equal maxima across tile boundaries. The combined build passed 11 CPU-reference operator cases in job 139903.

## Eight-GPU decision

Deploy all four changes. Using two exclusive nodes, four GPUs per node, 1,024 requests, decode/prefill caps 16/16, warm-up off and FIFO prefix reuse, unprofiled weighted E2E averaged **100.359747 → 99.262656 ms** over ten matched pairs. Both arms passed all 10,240 requests and weighted E2E equaled grading E2E. The new build won seven of ten pairs. Both passes used seeds 42, 73, 1352393831, 1491460648 and 1834304344. Each pair ran on the same allocated nodes with the order reversed for the second pass.

| Five-seed pass | Release, ms | All changes, ms | Saved, ms |
| --- | ---: | ---: | ---: |
| First | 100.815173 | 99.253492 | 1.561682 |
| Reversed | 99.904322 | 99.271821 | 0.632501 |

The two-fusion configuration alone averaged 100.585146 → 99.856794 ms over ten comparisons with the release. It saved 1.623 ms on the first five-seed pass and added 0.166 ms on the opposite-order pass.

In eight allocations that ran the control and both combined variants, the two fusions averaged 99.604435 ms and all four changes averaged 99.061713 ms. Adding the two layouts saved 0.543 ms in this direct comparison, with five of eight pairs favoring the full build. Each seed's backlogs and batch composition evolve during the run, so the variation across allocations limits attribution to single kernels. Jobs 139889, 139915, 139928, 139938 and 139943 did not produce a complete scheduled comparison. Job 139905 produced a control only, and job 139931 completed its control and four-change arm before cancellation. The ledger retains every scored frozen-executable observation. Aggregate comparisons require both executables to finish on the same nodes in the same allocation.

### Individual screens

These two-seed A/B screens compare each change independently with the original release in the same allocation. Positive values mean slower weighted E2E. They include run-to-run variation and cannot be added to allocate the combined saving. The decode reduction/cache-write fusion improved both seeds. The vocabulary change's fixed-shape saving did not predict the sign of its seed-73 evaluator result.

| Candidate | Seed 42 delta, ms | Seed 73 delta, ms | Mean delta, ms |
| --- | ---: | ---: | ---: |
| Warp-native prefill packing | +2.703 | +0.507 | +1.605 |
| Vector shared attention | +1.680 | −0.579 | +0.551 |
| Q/K/V finish, RoPE and cache writes | −2.359 | −3.849 | −3.104 |
| Vocabulary finish and greedy selection | −1.315 | +6.819 | +2.752 |

### Release checks

The frozen combined scorer was `cc0477893a25a640ed48b0e275bb51c27cf4d1fabb27c0a8143ea0de1d0d90b4`. The normal build in job 139942 had SHA-256 `7df048b9aae9ebbcb8166e589d052763b0d899cc1c7d61ebec7f591a62c5975c`. Source, headers, host instructions, normalized read-only data and all 54 named CUDA functions matched the frozen scorer, using the [release comparison routine](../dec7-release.sh).

On b5/b6, the normal launcher in job 139945 returned **101.951588 ms**, 0/1,024 mismatches, on `./run.sh -v -n 1024 --seed 42 -o /dev/null`. This standalone observation is separate from the ten matched comparisons.

Systems job 139935 confirmed that the new decode graph uses `finish_cached_qkv`, which took 4.886 µs for the 16-row layer-15 sample. The earlier release needed 4.495 µs for its split reduction and 2.073 µs for the following rotation and cache write. The fused versions with and without the shared attention layout took 9.014 and 9.295 µs in short attention in this graph. Both combined variants passed the 11 CPU-reference cases in this allocation.

## Reproduction

Export the release and apply these changes to a separate working directory from the repository root. The alignment of the surrounding declaration changed across patches. `git apply -C1` permits the original insertion in that context. The assembled source was compared byte-for-byte against the scored four-change snapshot.

```bash
dir=obj/validation/layout-repro
mkdir -p "$dir"
git archive 4bcb43c Makefile run.sh include src | tar -x -C "$dir"
for patch in attention/candidate.patch pack/candidate.patch decode-finish/exact.patch; do
    git apply --directory="$dir" "docs/validation/layout-next/$patch"
done
git apply -C1 --directory="$dir" docs/validation/layout-next/lm-head/candidate.patch
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 -t 2:00 make -C "$dir" -j6
```

For the two-fusion snapshot, omit the attention and pack patches. The fixed test drivers in the linked notes check each change separately. Compare the uninstrumented executables on a two-node exclusive allocation using the [sequential scorer](../round-four/evaluate.sh). The scorer takes `SEED/LABEL` arguments and reads snapshots under `obj/validation/round-four/LABEL/main`. Exact seeds, executable hashes, nodes and order are recorded in the [online results](scores.tsv).
