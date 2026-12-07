# Four-channel shared tiles for grouped attention

The short-context attention CTA serves the four query heads sharing a K/V head. Each warp stages row-major FP32 keys in shared memory, then its lanes consume keys along the position dimension. On release `4bcb43c`, a 241-row, 32-position fixed case incurred 221,600 shared-store bank conflicts and 663,792 shared-load warp instructions in one kernel under Nsight Compute. The [earlier burst Systems sample](../../burst-prefill/profile-42.tsv) allocated 2.584 ms to short attention in its selected cohort.

**Hypothesis.** Pad each key row by one four-float vector, use aligned 16-byte shared accesses, and consume each vector's four components in the original FMA order. This can reduce shared instructions and store bank conflicts while preserving query, softmax and output arithmetic. Reject on an output-hash difference or lack of a local gain on representative widths. The global K/V cache and the production prefix copier use the same layout in both arms.

Job 139888 ran A/B/B/A on one RTX 3090 with 12 warm-ups and 64 CUDA-event iterations per case, using groups of up to 16 synthetic requests with deterministic activations and varying positions. Every full context-output hash matched in all four executions. At 16 rows and 39 positions the kernel took 10.176 → 8.904 µs. At 241 rows and 32 positions it took 23.608 → 22.776 µs. The 129-row, 32-position case regressed by 0.280 µs. Eight CPU-reference attention and decoder cases passed. [All timings and hashes](fixed.tsv)

Nsight Compute jobs 139885 and 139896 used the base clock, cache control disabled and one replayed launch after three skipped launches. At 241 rows, shared-store bank conflicts fell to 11,128 and shared-load warp instructions to 293,616. [Counter table](counters.tsv) · [Isolated patch](candidate.patch)

Reproduce from the project root. Export two source snapshots of `4bcb43c` and apply this directory's patch to one. Build and run on a one-GPU allocation. The fixture includes the selected snapshot's layer translation unit to exercise the production kernel.

```bash
for arm in "$direct" "$vector"; do
    make -C "$arm" -j4
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
      -I"$arm/src" -I"$arm/include" docs/validation/layout-next/attention/fixed.cu \
      "$arm"/obj/{tensor,model_loader}.o -o "$arm/fixed-attention"
done
for arm in "$direct" "$vector" "$vector" "$direct"; do "$arm/fixed-attention"; done
bash docs/validation/round-three/operator-checks.sh "$vector" attention packed_decoder cached_decoder
```

For counters, select `short_attention` with `--kernel-name-base function --kernel-name 'regex:.*short_attention.*' --launch-skip 3 --launch-count 1 --clock-control base --cache-control none`. Run the fixture with arguments `16 39` or `241 32`. The [full evaluator comparisons](../README.md) use uninstrumented eight-GPU executables.
