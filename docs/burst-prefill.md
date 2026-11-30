# Burst prefill at cap 16

**Eight-GPU unprofiled Weighted E2E averaged 112.361 ms for the release and 111.998 ms for the candidate (-0.363 ms).** Ten order-balanced comparisons covered five seeds, 1,024 requests per run, caps 16/16, FIFO prefix KV and warm-up off. Each arm validated 10,240 requests with zero mismatches, so the grading E2E equaled the weighted E2E. Keep the deployed kernel.

| Seed | Release | One output tile per warp | Candidate minus release |
| --- | ---: | ---: | ---: |
| 42 | 112.289 | 112.219 | -0.070 |
| 73 | 113.819 | 113.610 | -0.209 |
| 1352393831 | 112.956 | 113.322 | +0.367 |
| 1491460648 | 108.981 | 108.896 | -0.084 |
| 1834304344 | 113.762 | 111.944 | -1.818 |
| **Mean (ms)** | **112.361** | **111.998** | **-0.363** |

The candidate won 6 of 10 pairs. One seed supplied almost the entire mean gain (−1.818 ms). Across the other four seeds the candidate averaged 0.001 ms slower. Pair differences ranged from -2.384 to +2.055 ms. Each seed ran on the same exclusive nodes in both orders. [Uninstrumented scores, order, nodes and SHA-256 hashes](validation/burst-prefill/scores.tsv)

## Where the time went

On November 30, 2026 we profiled a full 1,024-request seed-42 run on eight RTX 3090s with FIFO prefix reuse, 16/16 caps and warm-up off. Rank 0 recorded when requests entered its ready queue and when it assigned them. Rank 1 marked each pure prefill for Nsight Systems. We selected batches for which at least half of the admitted requests arrived in a burst and at least one observed request still awaited assignment after the last initial admission. Burst labels came from an offline replay. CUDA runtime correlation IDs connect each launch inside an NVTX range to its device kernel. Profiler startup ran in the constructor before the evaluator barrier. A pilot that started the profiler inside the first forward stalled that worker for over a second and was excluded.

| Rank 1 batch | Burst requests / batch | Other requests waiting | Prompt tokens | Rows computed after prefix reuse | Forward wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 15/16 | 123 | 321 | 281 | 32.17 ms |
| 12 | 16/16 | 3 | 301 | 251 | 29.96 ms |
| 14 | 16/16 | 9 | 298 | 227 | 28.47 ms |
| 15 | 16/16 | 85 | 352 | 287 | 32.02 ms |

The four forwards computed 1,046 of 1,272 prompt rows. Across 32 layers, each forward averaged **9.31 ms in Q/O projection**, **6.03 ms in expert gate/up**, **3.20 ms in expert down** and **0.65 ms in short attention**. Q/O accounted for 31.4% of the 118.63 ms summed kernel time. Nsight reported 130 registers per thread for the large-row Q/O kernel. [Baseline Systems and row breakdown](validation/burst-prefill/profile-42.tsv) · [Raw report and executable fingerprints](validation/burst-prefill/profiles.tsv)

## One change

For projections with at least 128 rows, each warp computes one output tile alongside two token tiles. The release used two output tiles alongside two token tiles. The candidate gives each warp half as many accumulators and doubles the number of output CTAs. Every dot product retains its K range, instruction order, compensation and output layout. The hypothesis was that more warps could keep fragment loads and Tensor Cores busy. Doubling the number of CTAs also repeats some activation loads. A repeatable fixed-shape gain would support changing the tile; a deployment gain requires lower unprofiled weighted E2E across matched seeds.

Systems measured **130 → 80 registers per thread**. In base/candidate/candidate/base order on one GPU, the complete Q or O projection, averaged over the two matrices, took **188.56 → 168.37 µs** at 241 rows and **196.71 → 189.13 µs** at 273 rows. The corresponding savings across 64 projections in one large prefill are 1.29 and 0.48 ms if the fixed-shape deltas transfer. In the two seed-42 lightweight release traces, 69.2–71.7% of total priority weight saw an eligible forward. The candidate's Systems sample had five qualifying batches with different row counts (201–244). Use the fixed-shape pairs for the kernel comparison. The observed register and duration changes do not establish achieved occupancy or the exact stall mechanism. [Fixed-shape results](validation/burst-prefill/fixed.txt) · [Candidate Systems sample](validation/burst-prefill/profile-candidate-42.tsv) · [Isolated source change](validation/burst-prefill/one-column.patch)

Both builds matched all 14 full-output fingerprints for Q and O at 127, 128, 129, 227, 251, 281 and 287 rows. Sampled entries of the timed 241/273-row fixtures differed from FP64 CPU dot products by at most 2.02e-7 in normalized error. The candidate passed the starter linear, attention and packed decoder fixtures. [Correctness and fingerprints](validation/burst-prefill/correctness.txt)

## Did other requests get a GPU sooner?

Four additional host-traced pairs used seeds 42 and 73, both execution orders on the same exclusive nodes. All runs passed 0/1,024. For each pair we matched request IDs across builds and weighted their durations by priority. Assignment includes the interval from scheduled arrival to rank-0 assignment. The waiting cohort includes each ID once if it was already in the observed queue after a qualifying admission on any worker in either build. [All cohorts and paired phases](validation/burst-prefill/phases.tsv)

| Cohort | Requests per seed or pair | Assignment, release → candidate | Own pure prefill | E2E in traced runs |
| --- | ---: | ---: | ---: | ---: |
| All | 1,024 | 23.55 → 23.61 ms | 20.41 → 20.41 ms | 113.08 → 112.94 ms |
| Burst arrivals | 656 or 702 | 31.59 → 31.80 ms | 23.31 → 23.22 ms | 129.71 → 129.76 ms |
| Waiting in either build | 437–442 | 60.24 → 60.04 ms | 29.12 → 29.88 ms | 161.57 → 161.93 ms |

Selecting only the IDs that waited in the release gives a 7.22 ms assignment gain. Selecting only those that waited in the candidate gives a 5.35 ms loss. A policy changes which IDs form a backlog, so either one-sided selection exaggerates the effect. The symmetric cohort's assignment gain was 0.21 ms and the whole burst cohort waited 0.20 ms longer. These traces do not show a consistent downstream benefit.

## Reproduction

From the repository root of a fresh checkout, prepare the snapshots below. The published runs used the retained release binary in `deployed16`. Build a fresh control on a compute node when reproducing. The scoring harness records the executable hash, nodes, order and evaluator output in each log.

```bash
v=docs/validation/burst-prefill
r=obj/validation/burst-prefill
s=obj/validation/round-four
for snapshot in "$s/deployed16" "$s/burst-qo" "$r/base-host" "$r/qo-host" "$r/base-marked" "$r/qo-marked"; do
    mkdir -p "$snapshot"
    git archive b38deb8 Makefile src include run.sh | tar -x -C "$snapshot"
done
# Apply from the repository root to each candidate snapshot before adding instrumentation.
git apply --directory="$s/burst-qo" "$v/one-column.patch"
git apply --directory="$r/qo-host" "$v/one-column.patch"
git apply --directory="$r/qo-marked" "$v/one-column.patch"
for label in base-host qo-host; do python3 docs/validation/seed42-phases/prepare.py "$r/$label"; done
for label in base-marked qo-marked; do python3 "$v/mark.py" "$r/$label"; done
one=(-p mc -N1 --gres=gpu:1 -c 8 -t 2:00)
two=(-p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00)
srun "${one[@]}" make -C "$s/deployed16" -j8
sbatch "${one[@]}" "$v/check.sh"        # builds the scored candidate and both host tracers
sbatch "${one[@]}" "$v/verify.sh"       # after the build, with the starter fixtures present
sbatch "${two[@]}" "$v/profile.sh" base-marked 42
sbatch "${two[@]}" "$v/profile.sh" qo-marked 42
sbatch "${two[@]}" docs/validation/round-four/evaluate.sh \
    42/deployed16 42/burst-qo 42/burst-qo 42/deployed16
export MC_COMPARE_BIN_ROOT="$PWD/$r" MC_COMPARE_ROOT="$PWD/$r/traces"
sbatch "${two[@]}" docs/validation/decode-first/compare.sh \
    42/base-host 42/qo-host 42/qo-host 42/base-host
```

The verification script reads the starter fixtures for `linear attention packed_decoder`. Generate them once on a compute node with `bash docs/validation/check-kernels.sh linear attention packed_decoder` if needed. Repeat the scored comparison with the same seed in each pair and reverse the first arm across seeds. Four consecutive loads can approach the partition limit. Job 110383 timed out during its fourth run. The first completed pair was retained and the entire reverse pair was rerun on the same nodes in job 110392. Discard the unpaired third measurement when reproducing the ledger. Two-run allocations avoid this timeout. For the host cohorts, regenerate the offline arrival plan using the [arrival replay instructions](width24-service.md#reproduction). With that plan in `obj/validation/width24-service/seed-42.txt`, run `python3 -B docs/validation/burst-prefill/analyze.py PROFILE_DIRECTORY PLAN` for each Systems run and `python3 -B docs/validation/burst-prefill/phases.py 110347 110361` for the paired host runs. To regenerate a removed export, use `nsys export --type sqlite -o prefills.sqlite prefills.nsys-rep` in the profile directory.
