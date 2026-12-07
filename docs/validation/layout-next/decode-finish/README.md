# Fuse decode Q/K/V reduction, rotation and cache append

On `4bcb43c`, each narrow attention layer materialized unrotated Q, K and V after the Tensor Core product. The next kernel read them, rotated Q in place and copied rotated K and unmodified V into the row's KV cache. In Nsight Systems job 139879 on b6, 13 calls per kernel at width 16 with real layer-15 weights averaged 4.495 µs for `finish_decode_qkv` and 2.073 µs for `rotate_and_append`. The unchanged Q/K/V product took 28.163 µs. The profiling fixture replayed a CUDA Graph with per-request cache positions. The release host trace recorded 4.407 full-width pure decode visits per priority-weighted request. Removing 1 µs per layer on those visits would save 0.141 ms directly. A slower complete attention graph or any changed output hash would reject the candidate.

The [patch](exact.patch) pairs opposite RoPE half-head components in the two halves of each warp. Each lane finishes one split-K reduction and exchanges its result for the paired component with `__shfl_xor_sync`. The kernel writes rotated Q, rotated cached K and unrotated cached V to their destinations. Rows above 16 still use the original kernels. The Tensor Core product, its work assignment and the order of its split-K additions stay the same. This differs from the earlier [product and split-K fusion](../../dec7-dense/README.md), which slowed Q/K/V by changing how warps shared inputs.

The first prototype (job 139887) matched V, but its K cache and attention output hashes differed. The shipped rotation rounds the upper-half component multiplied by its coefficient before applying the lower-half fused multiply-add. SASS inspection showed that the prototype contracted the two algebraically equivalent products in a different order on the upper branch. Explicit `__fmul_rn` and `__fmaf_rn` implement the reference contraction.

Job 139890 on b1 replayed 96 timed complete attention graphs per case, with real weights from layers 0, 15 and 31, deterministic FP32 inputs and cache states, and varied positions. At widths 1, 4, 8, 15 and 16, the fused attention graph saved 0.928, 0.944, 1.177, 1.204 and 1.218 µs per layer on average. Both orders favored fusion at each changed width. The 17-row control increased 0.309 µs on average. All 54 full-buffer hashes across 18 cases (attention output, full K and full V) matched in each of the A/B/B/A passes. All 11 CPU-reference linear, attention, packed-decoder and cached-decoder cases passed. The width-16 change corresponds to around 0.172 ms per weighted request on the recorded full-width visits. Queue and other width effects require online measurements. [Complete fixed timings](fixed.tsv) · [Fixture](fixed.cu)

## Reproduction

Create two clean source snapshots and patch the candidate. Submit the [fixture driver](fixed.sh) from the repository root.

```bash
d=$(mktemp -d obj/validation/finish-repro.XXXXXX)
mkdir "$d/base" "$d/candidate"
for arm in base candidate; do
    git archive 4bcb43c Makefile run.sh include src | tar -x -C "$d/$arm"
done
git apply --directory="$d/candidate" docs/validation/layout-next/decode-finish/exact.patch
squeue -p mc
squeue --me -p mc
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 \
    docs/validation/layout-next/decode-finish/fixed.sh "$d/base" "$d/candidate"
```

For a Systems capture on one GPU, set `fixture` to the compiled fixture path from the driver's output directory and run from the compute node. The optional argument limits replay to layer 15 and width 16.

```bash
export TMPDIR="$PWD/$d/tmp"
mkdir -p "$TMPDIR"
/usr/local/cuda/bin/nsys profile --trace=cuda --cuda-graph-trace=node \
    -o "$d/width16" "$fixture" profile
/usr/local/cuda/bin/nsys stats --report cuda_gpu_kern_sum --format csv "$d/width16.nsys-rep"
```

The frozen inference binary built alongside the corrected fixed checks had SHA-256 `e77ce2dc4898ef5293ed0e52fdbec1e2a9f4986d9643630a7aa9cf27c2090d7d`. The retained patch SHA-256 is `060232d506cb057c998cd1908c7df62083fe5d35c57ed299101bb2a5aed46b49`.
