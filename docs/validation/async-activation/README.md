# Activation-only asynchronous copies in prefill

Release `0630f7d` uses direct 16-byte register loads and inline Tensor Core MMA for large prefills. Disassembling its executable found no LDGSTS instructions. An [earlier 64×64 double-buffered kernel](../goal-kv/prefill64.md) used LDGSTS for both operands, also changed the output tile geometry, and increased weighted E2E from 112.470 to 113.648 ms across seeds 42 and 73.

## Hypothesis

Four warps in the release's 32×128 CTA read the same activation lane fragments. Job 139347 measured 18.324 ms weighted pure prefill on the [release](../dec7-prefill/release-phases.md). Earlier 241-row counters showed few eligible warps and long-scoreboard stalls. The [candidate](candidate.patch) stages only the shared high/residual activation fragments, with 16-byte `cp.async.cg.shared.global` copies, four K tiles per stage and two shared buffers. All weight loads stay direct. The release's splits, MMA and compensation order, 32×128 CTA and launch grid stay fixed. The large-row Q, grouped K/V and O projections take the staged path at 128 or more rows. Fixed output changes, lack of representative fixed speedup, or failure to reproduce a lower uninstrumented grading E2E would disfavor adoption.

## Fixed outputs and timings

Job 139809 ran the direct and staged binaries in A/B/B/A order on one RTX 3090. Each pass measured complete Q/K/V and O operations, with real weights from layers 0, 15 and 31 and deterministic synthetic activation values. All 54 full-output hashes matched across all four executions, covering 41,803,776 FP32 elements per pass. Averaged over four row counts seen in a burst trace (227, 251, 281 and 287), Q/K/V took 277.599 → 263.863 µs and O took 175.223 → 173.712 µs. For O alone, the direction varied by shape and order. The 127-row case uses the direct path in both arms and illustrates measurement variation. Job 139840 also passed all 11 linear, attention, packed-decoder and cached-decoder CPU-reference cases. Maximum absolute differences in those groups were 0, 7.16e-7, 1.79e-7 and 1.79e-7 respectively. The original batch job finished all four passes and hash comparisons before a missing postprocessing script caused its final step to exit. The archived timings were aggregated afterward, and the [self-contained driver](fixed.sh) reproduces the table from those four passes. [All row counts](fixed.tsv)

## Nsight Compute

Jobs 139806 and 139811 sampled one 241-row layer-0 Q product per arm on b7, with the base GPU clock, unchanged caches and three replay passes. The complete operator timings above used CUDA events without the profiler. The LSU sector counter records traffic at L1TEX. Cache hits and reuse affect the separate DRAM byte count. The first baseline profiling attempt hit a lock in the node-wide temporary directory. The retained captures used a private temporary directory on the project filesystem.

| Q product counter | Release | Activation staging |
| --- | ---: | ---: |
| LSU global-load sectors | 12,582,912 | 6,291,456 |
| DRAM bytes read | 31,033,856 | 30,788,608 |
| Eligible warps per active scheduler cycle | 0.14 | 0.21 |
| Long-scoreboard stall, % of active warp cycles | 27.67 | 23.54 |
| Barrier stall, % of active warp cycles | 0 | 8.34 |
| Registers per thread | 130 | 124 |
| Shared memory allocated per block, bytes | 1,024 | 17,408 |
| Q product duration under replay, µs | 191.392 | 195.296 |

Static disassembly found eight LDGSTS sites in the staged Q/O kernel and eight more in the grouped K/V kernel. The unstaged kernels below 128 rows still use no static shared memory. The decrease in LSU global-load sectors accompanied less than 1% fewer measured DRAM bytes in this sample. Barriers introduced an additional wait. The fixed tests measure the full projections, including kernels outside this profiled Q product.

## Online evaluator

**Decision.** Deploy activation staging for prefills of at least 128 rows. Ten matched pairs across five seeds averaged **102.338778 → 101.607535 ms** weighted and grading E2E (0.731243 ms saved). Both five-seed means improved with the order reversed, four of five seed means improved, and six of ten individual pairs favored staging. Both arms passed all 10,240 matched requests. Seed 1491460648 changed by −5.464 ms in one order and +3.303 ms in the other, showing considerable run-to-run variation. The earlier release's 100.360 ms historical mean came from a separate series. Its concurrent time in this comparison was 102.339 ms.

| Five-seed pass | Direct, ms | Staged, ms | Saved, ms |
| --- | ---: | ---: | ---: |
| First | 103.188 | 102.024 | 1.164 |
| Opposite order | 101.490 | 101.191 | 0.298 |

Job 139850 rebuilt the normal executable, SHA-256 `37327b06696544cf38ec63bc70b0e8af1f043a1c1e882b7af76a5d0511e8ea5a`. Its host text, normalized read-only data and 50 named GPU functions matched the frozen staged scorer using the [release comparison routine](../dec7-release.sh). Disassembly of the normal executable confirmed 16 LDGSTS sites. Job 139851 on b5/b6 ran `./run.sh -v -n 1024 --seed 42 -o /dev/null` and scored 101.535094 ms weighted and grading E2E, 0/1,024. This standalone check is separate from the paired means.

Each arm used the frozen executable, eight RTX 3090s, 1,024 requests, batch caps 16/16, FIFO prefix reuse, warm-up off, validation on and output to `/dev/null`. Each pair shared one exclusive two-node allocation. The [ledger](scores.tsv) includes every completed frozen-snapshot observation and its binary hash. Jobs 139825 and 139827 timed out loading their fourth process. The completed first pair in each job counts. The third observations (97.609153 and 106.518468 ms) are unpaired and excluded from paired means. Two-run allocations repeated both arms of the interrupted pairs. Each pair's two arms appear in adjacent order numbers starting at 1, 3 or later odd numbers in the same job.

## Reproduction

From the repository root, export `0630f7d` twice and apply the patch to one copy. The following commands assume fresh snapshot paths.

```bash
dir=obj/validation/async-repro
mkdir -p "$dir"/{direct,staged}
for arm in direct staged; do
    git archive 0630f7d Makefile run.sh include src | tar -x -C "$dir/$arm"
done
git apply --directory="$dir/staged" docs/validation/async-activation/candidate.patch
```

Build the snapshots and run the fixed fixture on one GPU. The counter driver accepts a label and a built snapshot and records its selected metrics in CSV.

```bash
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 -t 2:00 bash -c 'for arm in "$@"; do make -C "$arm" -j6 || exit; done' _ "$dir/direct" "$dir/staged"
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 \
  docs/validation/async-activation/fixed.sh "$dir/direct" "$dir/staged"
# On a subsequent one-GPU allocation:
bash docs/validation/async-activation/counters.sh direct "$dir/direct"
bash docs/validation/async-activation/counters.sh async "$dir/staged"
```

To score, link both rebuilt snapshots under fresh names. Run each adjacent A/B pair sequentially on two exclusive nodes using the [recorded seeds and arm order](scores.tsv). A two-run allocation accommodates the partition's two-minute limit during slower model loads.

```bash
root=obj/validation/round-four
ln -s "$PWD/$dir/direct" "$root/async-repro-direct"
ln -s "$PWD/$dir/staged" "$root/async-repro-staged"
squeue -p mc
squeue --me -p mc
sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/async-repro-direct 42/async-repro-staged
```
