# Shared prefill input for Q, K and V

Before the change, release host trace 111431 attributed 24.970 ms to forwards with more than 16 packed rows at 1.0746 such forwards per priority-weighted request. Forwards with at least 128 rows contributed 19.440 ms and 0.6721 exposures. In rank-1 Systems capture 110330, four backlogged prefills spent 12.279 ms in the dense WMMA projections, which are K and V for these shapes, and another 4.938 ms packing activations across all projections. Q and O already use native register-layout kernels; the November 25 shared-pack test predates that layout. Current prefill still packs the same normalized Q/K/V input three times, then runs K and V in separate narrow grids.

**Prediction.** Share one native activation pack between Q, K and V, group K/V in a single wider product grid, and finish all three partial buffers together. A 20–35% gain on the 3.07 ms K/V span plus 0.3–0.6 ms from packing/reduction would save about 0.6–1.1 ms directly on large forwards and 0–0.3 ms on the remaining widths. Faster worker turnover could save a further 0–0.5 ms of assignment wait. Keep the release split-K ranges, accumulation boundaries, scale, and bias. Reject if any fixed Q/K/V outputs differ, the online evaluator finds a mismatch, or the two-order scoring gain does not recur.

## Fixed-input results

Job 139250 ran on one RTX 3090 on b6. For layers 0, 15 and 31, the [fixture](fixed.cu) used the frozen model weights and identical generated inputs at 11 widths from 17 to 287. It compared separate Q/K/V projections with the shared-input path. Each arm warmed up four times and timed 16 iterations with CUDA events, separate first. **All 18,358,272 FP32 elements matched byte-for-byte across 33 cases.** All 11 CPU-oracle cases for linear, attention, packed decoder and cached decoder passed. [All fixed observations](fixed.tsv)

| Observations | Separate mean (µs) | Shared mean (µs) | Reduction |
| --- | ---: | ---: | ---: |
| All 33 | 223.366 | 209.662 | 6.14% |
| 18 at burst widths of 227–287 | 300.985 | 283.819 | 5.70% |
| Three at 241 rows | 293.995 | 283.541 | 3.56% |

Across those 18 burst observations the average 17.17 µs per-layer saving amounts to 0.55 ms per 32-layer forward. At 0.6721 such exposures per priority-weighted request, the extrapolated direct reduction is 0.37 ms if other layers and qualifying forwards behave similarly. The fixed-input timings exclude queueing, other operations and inter-GPU service effects.

The [patch](prefill.patch) applies to `52a4a543a5eeac5068ca698eb27e8b51c33638c4`. A clean indexed application recreated the four changed sources and matched every file in the frozen build's Makefile, launcher, src and include trees byte-for-byte (14 files). Official job 139255 logged the same executable hashes as the control snapshot and the one-GPU fixture build.

| Frozen identity | SHA-256 |
| --- | --- |
| Release executable | `da77282c78d5c0c20597f63c2ed53eb5d7e6e23f7c753d2ddee4eef051c50566` |
| Shared prefill executable | `4d2923df3090caa648abc7ef2a8f3cbe561cb2ab9143a09a8b3bff3794fd79fa` |
| Source patch | `b69bef85fa1a626098099f794f035c492e7f4974cc8c0b8dbc2e2a86ae050735` |

## Reproduce the fixed comparison

From the repository root, create a fresh build directory and run the [fixture driver](check.sh) on a compute node.

```bash
d=$(mktemp -d obj/validation/dec7-prefill-check.XXXXXX)
git archive 52a4a54 Makefile src include run.sh | tar -x -C "$d"
git apply --check --directory="$d" docs/validation/dec7-prefill/prefill.patch
git apply --directory="$d" docs/validation/dec7-prefill/prefill.patch
squeue -p mc
squeue --me -p mc
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 -J dec7-prefill \
    -o "$d/%j.out" docs/validation/dec7-prefill/check.sh "$d"
```
