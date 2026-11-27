# Lossless expert weights in Tensor Core registers

November 27, 2026. The [previous online trace](decode-qkv.md) put 3.694 ms in gate/up and 1.972 ms in down per steady width-16 decode step across 32 layers. Those two products occupied 58% of the traced graph. The scorer uses eight RTX 3090s, one MPI worker per GPU, 1,024 requests, FIFO prefix reuse, batch caps 16/16 and validation with warm-up off.

## Uninstrumented result

The all-expert build `11829d0` reduced mean weighted E2E from **122.972 to 113.895 ms (−9.078 ms, 7.38%)** against `739a472`. All five same-seed comparisons favored the new build. Both arms passed with **0/5,120 mismatches**. Three control runs preceded the candidate and two followed it. The runs for each seed shared an exclusive allocation. Seed 1834304344 included the gate/up-only build between the two.

| Seed | Control ms | All expert weights packed, ms | Saved ms |
| ---: | ---: | ---: | ---: |
| 42 | 123.457 | 113.527 | 9.931 |
| 73 | 124.822 | 115.798 | 9.024 |
| 1352393831 | 124.475 | 116.971 | 7.503 |
| 1491460648 | 119.981 | 110.357 | 9.623 |
| 1834304344 | 122.126 | 112.820 | 9.306 |

In direct comparisons on seeds 42, 73 and 1834304344 the all-expert build averaged **113.780 ms** versus **116.392 ms** for gate/up-only `d4c69ce`. The all-expert build won all three with zero mismatches on both sides. We adopted it despite the small isolated down-kernel regression. The three-seed difference of 2.612 ms includes online scheduling and all batch shapes. [Individual runs, node allocations and executable hashes](validation/expert-layout/scores.tsv)

The rebuilt repository executable passed the normal launcher in job 103536. `./run.sh -v -n 1024 --seed 42 -o /dev/null` reported **113.922 ms** and **0/1,024** mismatches. Sending the output file to the null device preserves evaluator validation.

## Why change the weight layout?

On the current Q/K/V control at `739a472`, Nsight Compute measured 91.25% and 89.53% of sustained DRAM throughput in gate/up and down for fixed layer-0 inputs, 16 token rows and 12 selected experts. Gate/up read 91.0 MB for 88.1 MB of active FP16 weights. The [earlier traffic survey](expert-traffic.md) found nearly a single pass over the active weights and input on real routes. A previous lossless encoding expanded weights in shared memory and slowed inference. We tested whether a tile-wide lossless encoding consumed directly by the Tensor Core warp could reduce DRAM bytes enough to offset the instructions needed to decode it. Failure to reduce the fixed-shape projection time and uninstrumented weighted E2E would reject it.

During model construction, a warp converts each 16×16 FP16 weight tile into the lane order of the native MMA instruction. If every magnitude has three zero low bits and its range fits eleven bits after dividing by eight, the tile stores the minimum magnitude and encodes each value with eleven magnitude bits and one sign bit. Each lane loads three 32-bit words to recover four FP16 pairs. On compact tiles the low nibbles of the first three pairs carry the fourth pair. An ineligible tile takes the full-width path. At inference each warp expands its own weights directly in registers and uses the original high/residual activation products and FP32 accumulation. Both variants reserve a full tile slot plus a two-byte header. The saving is in bytes fetched during inference. The model still executes the routed experts for every token.

A separate verification kernel called the candidate's actual register decoder on every expert weight and compared the resulting FP16 bits with an independent scalar conversion of the original course FP32 value at its matrix coordinate. Across all 32 layers and 16 experts, **2,818,572,288 weights matched bit-for-bit**. Of 11,010,048 tiles, 98.78% used the twelve-bit path. Both widths were exercised. Gate/up-only and all-expert builds passed the MoE, cached decoder and packed decoder CPU-reference fixtures. Fixed-route layer-0 and layer-15 outputs also matched the control byte-for-byte at width 16 for the all-expert build. [All-weight check](validation/expert-layout/exact.txt)

## Fixed-route diagnostics

These single-GPU measurements use identical real layer weights, synthetic input rows and the same expert assignment. NCU profiled one gate/up and one down launch per case. The complete grouped projection was timed separately with CUDA events, including packing, activation and output combination. Timings from the NCU invocation itself are excluded from the event comparison.

| Layer and layout | Gate/up read MB | Gate/up µs | Down read MB | Down µs | Complete projection µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0, control | 91.02 | 113.25 | 44.30 | 57.12 | 194.35 |
| 0, all expert weights packed | 71.37 | 92.35 | 34.44 | 59.55 | 176.03 |
| 15, control | 91.01 | 114.08 | 44.30 | 57.18 | 194.15 |
| 15, all expert weights packed | 69.58 | 89.06 | 33.53 | 58.56 | 174.18 |
| 15, only gate/up packed | 69.57 | 92.06 | 44.28 | 57.41 | 171.30 |

Gate/up saved 20.90–25.02 µs on these two cases with both products packed. Down used about 22–24% fewer bytes but took 1.38–2.43 µs longer. On layer 15 its DRAM throughput fell from 89.73% to 68.16% as instruction count rose. This motivated a second build that kept down in the previous layout. The fixed shape represents one layer and one batch composition. Online batches also include prefill and other routing patterns. [Counter readings](validation/expert-layout/counters.tsv)

## Decode after the change

On seed 42, matched CUDA-event probes across the eight workers measured **9.721 → 8.731 ms** for the 32-layer graph in steady, width-16 decode (75 control and 74 candidate samples). Sampled complete forwards took **10.228 → 9.158 ms**. Across the entire traced online run, priority-weighted time in pure decode changed from **65.160 to 59.119 ms** per request, and the observed ready-to-assignment interval from **19.048 to 15.312 ms**. These probes serve independent online batches. The request decomposition uses its own timing and cannot be subtracted from the five-seed uninstrumented mean. [Event samples and phase totals](validation/expert-layout/events.tsv)

Three rank-4 Nsight Systems replays in job 103533 placed **3.019 ms in gate/up and 1.824 ms in down** per 32-layer stack, about 53.5% of the 9.052 ms traced graph. The earlier control sample recorded 3.694 and 1.972 ms. Expert identities may differ between these runs. The node-traced score is excluded from the performance result. [Candidate graph samples](validation/expert-layout/graph.tsv) · [Earlier control](validation/decode-first/nsys-103211.tsv)

## Reproduction

Use separate snapshots and check the partition queue and your own jobs before each allocation. For a fresh checkout, the following prepares build directories for the existing paired scorer. Skip the preparation for a label with a verified matching snapshot. The gate/up-only comparison uses the branch `codex/expert-gate-packing`.

```bash
r="$PWD/obj/validation/round-four"
for item in grouped-qkv:739a472 expert-packed:11829d0 expert-gate:d4c69ce; do
    d="$r/${item%:*}"
    mkdir -p "$d"
    git archive "${item#*:}" Makefile include src run.sh | tar -x -C "$d"
done
squeue -p mc
squeue --me -p mc
salloc -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 bash -ec '
    for d in "$@"; do make -C "$d" -j6; done' _ \
    "$r/grouped-qkv" "$r/expert-packed" "$r/expert-gate"
salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
    bash docs/validation/round-four/evaluate.sh 42/grouped-qkv 42/expert-packed
```

For fixed shapes, run `bash docs/validation/expert-layout/profile.sh LABEL SNAPSHOT` on one compute GPU and set `MC_TEST_LAYER=15` for the second layer sample. Jobs 103498/103504 measured control/packed at layer 0. Jobs 103505/103509/103512 measured control/packed/gate-only at layer 15. Validate the affected components with `bash docs/validation/round-three/operator-checks.sh SNAPSHOT moe cached_decoder packed_decoder` on the same compute node. To repeat the exhaustive weight check, run the following inside a one-GPU allocation from the repository root.

```bash
d="$PWD/obj/validation/round-four/expert-packed"
mkdir -p obj/validation/expert-layout
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler=-fopenmp \
    -I"$d/include" -I"$d/src" docs/validation/expert-layout/check-weights.cu \
    "$d/obj/model_loader.o" -o obj/validation/expert-layout/verify
obj/validation/expert-layout/verify
```

For the online probes, use the [decode capture and CUDA-event preparation](decode-qkv.md#reproduction). Build the node probe at `obj/validation/decode-first/profile-expert-packed` and use `expert-packed` as the label for `profile.sh`. Build the CUDA-event candidate at `obj/validation/expert-layout/gpu-packed`. In a two-node allocation, set `MC_COMPARE_ROOT=$PWD/obj/validation/expert-layout/events` and run `bash docs/validation/decode-first/compare.sh 42/gpu-grouped 42/gpu-expert`. Both probes use separate builds from the uninstrumented scorer.
