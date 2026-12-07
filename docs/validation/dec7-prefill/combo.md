# Narrow-row O and shared prefill Q/K/V together

The candidate combines the [O-only reduction](../dec7-dense/o-local.patch) and [shared prefill Q/K/V](prefill.patch) on release `52a4a54`. The O change applies to at most 16 packed rows, and the prefill change applies above 16. Before combining them, the measured large-prefill saving suggested a further 0.37 ms per priority-weighted request on top of O-only. Queueing and any smaller-width gains require an uninstrumented eight-GPU comparison against O-only. A comparison against the release measures the cumulative change.

## Single-GPU checks

Job 139280 finished on b7 in 27 seconds with exit code zero. It used the original [prefill fixture](fixed.cu) from job 139250 and [decode fixture](../dec7-dense/fixed.cu) from job 139243.

| Measurement | Release or separate | Combined | Fixed-output check |
| --- | ---: | ---: | --- |
| Mean prefill Q/K/V over 33 cases (µs) | 223.500 | 210.070 | All 18,358,272 FP32 elements bitwise equal |
| Mean prefill Q/K/V over 18 cases at 227–287 rows (µs) | 301.052 | 284.654 | All cases equal |
| Decode O at 1, 4, 8, 16 rows (µs, ABBA means) | 25.952, 26.092, 26.378, 26.992 | 21.984, 22.048, 22.352, 22.656 | Combined O and Q/K/V output buffers bitwise equal to release |
| CPU-oracle operator cases | 11 | 11 passed | Linear, attention, packed decoder and cached decoder |

The 16.398 µs per-layer large-prefill reduction corresponds to 0.353 ms per weighted request using 32 layers and the previously measured 0.6721 exposures per weighted request. The 4.336 µs width-16 O saving corresponds to 0.611 ms at 4.407 width-16 decode exposures. These are direct fixed-kernel estimates. [Release exposure and original prefill timings](README.md) · [Decode timing model](../dec7-dense/README.md)

The candidate was assembled from a clean `git archive 52a4a54 Makefile run.sh include src` with O applied before prefill. A separate clean archive with patches applied in the opposite order matched all 14 source, header, launcher and Makefile entries byte-for-byte.

| Identity | SHA-256 |
| --- | --- |
| Release executable | `da77282c78d5c0c20597f63c2ed53eb5d7e6e23f7c753d2ddee4eef051c50566` |
| Combined executable | `91fabba071420deeb366a51288d8b51f5ce0b5251fd1420a3962fdc4b76388b7` |
| Combined 14-file SHA-256 manifest | `b7d9e62d310f4ee1a5692455b5ce904a916f847d05f37182b6a89eed4f44511d` |
| Decode fixture output in both arms | `f3a7c6f0a4bf1fc29f2b960ee5f4e9a0fca85c29506c33e7c5e6fbadf81d928d` |

The frozen executable is available as `obj/validation/round-four/dec7-combo/main`. To regenerate the source, extract the archive into `obj/validation/dec7/combo` and apply the two linked patches with `git apply --directory=obj/validation/dec7/combo`. On a compute node, run the existing [prefill check](check.sh) with argument `obj/validation/dec7/combo` and the [decode check](../dec7-dense/fixed.sh) with argument `../combo`. Job 139280 shared a single set of four CPU operator checks between these two fixtures.
