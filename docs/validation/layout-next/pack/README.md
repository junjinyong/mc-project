# Warp packing for prefill projections

On release `4bcb43c`, one thread converted one FP32 activation and issued separate scalar stores for its FP16 high and residual components. Nsight Compute measured 12.608 µs and 262,144 L1TEX store sectors for the 241-row Q input pack. The [candidate](candidate.patch) assigns a 16×16 tile to one warp. Each lane reads four FP32 pairs and writes two aligned 16-byte vectors in the existing Tensor Core layout. The hypothesis was that fewer store transactions would shorten complete Q/K/V and O projections. Changed output hashes or slower representative projections would disfavor this layout.

| One RTX 3090 on b5 | Release | Warp pack |
| --- | ---: | ---: |
| Layer-0 Q pack, 241 rows, Nsight Compute | 12.608 µs | 10.848 µs |
| LSU global store sectors, 32 bytes each | 262,144 | 131,072 |
| Executed global store instructions, warp level | 65,536 | 8,192 |
| Complete Q/K/V per layer, four burst widths | 265.582 µs | 260.908 µs |
| Complete O per layer, four burst widths | 173.974 µs | 171.816 µs |

Profiling jobs 139878 and 139884 sampled a single pack at the base GPU clock with uncontrolled caches. The [counters](pack-counters.tsv) report duration in ns, DRAM traffic in bytes, L1TEX traffic in sectors and SASS instructions in warp executions. Job 139884 also timed complete projections with CUDA events in A/B/B/A order on one GPU. The separate order gains on the four traced widths (227, 251, 281 and 287) were 8.381 and 0.965 µs for Q/K/V, and 3.547 and 0.770 µs for O. In the [fixed table](fixed.tsv) times are µs and changes are candidate minus release. All 54 full-output hashes matched across four passes, covering 41,803,776 FP32 elements per pass. All 11 linear, attention, packed-decoder and cached-decoder CPU-reference cases passed.

Multiplying the 6.831 µs combined fixed saving by 32 layers and [0.6721 large-prefill exposures per weighted request](../../dec7-prefill/README.md) gives a 0.147 ms direct weighted estimate. Online waiting time and smaller prefills can change the observed E2E effect. The frozen candidate scorer SHA-256 was `acba317d044c77804c1c1e078bb82423ee0fd913e3edb8fc1fa3e471cc95ac3f`.

## Reproduction

From the repository root, create fresh snapshots and submit the [ABBA fixture](../../async-activation/fixed.sh). Its historical output label `cp_async_us` is the candidate column for any two snapshots.

```bash
d=obj/validation/layout-pack-repro
mkdir -p "$d"/{release,candidate}
for arm in release candidate; do
    git archive 4bcb43c Makefile run.sh include src | tar -x -C "$d/$arm"
done
git apply --directory="$d/candidate" docs/validation/layout-next/pack/candidate.patch
squeue -p mc
squeue --me -p mc
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 \
  docs/validation/async-activation/fixed.sh "$d/release" "$d/candidate"
```

After the fixture build, use a one-GPU Slurm step from the repository root for the two counter samples. Set `d` as above.

```bash
nv=/usr/local/cuda/bin
export TMPDIR="$PWD/$d/tmp"
mkdir -p "$TMPDIR"
metrics=$(tail -n +2 docs/validation/layout-next/pack/pack-counters.tsv | cut -f1 | paste -sd,)
for arm in release candidate; do
    kernel=pack_activation_tiles
    if [[ $arm == candidate ]]; then kernel=pack_prefill_lanes; fi
    "$nv/nvcc" -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp -I"$d/$arm/include" \
      docs/validation/discovery-qo.cu "$d/$arm/obj/tensor.o" "$d/release/obj/model_loader.o" -o "$d/$arm/q"
    "$nv/ncu" --kernel-name-base function --kernel-name "regex:.*$kernel.*" \
      --launch-skip 2 --launch-count 1 --clock-control base --cache-control none \
      --metrics "$metrics" -o "$d/$arm/pack" "$d/$arm/q" 241
done
```
