# Reproduce the November 30 optimization cycle

Each label identifies one frozen scorer. Start from a fresh checkout in your own account. All patches below are relative to `docs/validation/` and have suffix `.patch`. The source verification applied every recipe to a fresh `git archive b38deb8` and compared the resulting headers, sources, Makefile and launcher byte-for-byte with all ten single-change and four combined experiment snapshots. The retained `deployed16` control is the original release executable. The scorer logs provide a new executable fingerprint when rebuilding on a different node.

## Individual candidates

The scoring IDs below are the original same-node screens against `deployed16`. Several three-run allocations served two adjacent comparisons. The [dense milestone ledger](../goal-milestones/dense12.tsv) contains both orders on every seed.

| Hypothesis | Scorer label | Patch stems | Build or correctness job | Scoring jobs |
| --- | --- | --- | --- | --- |
| Lossless dense decode weights | `goal-dense12` | `goal-gpu/view`, `goal-gpu/tensor` | 111156 | 111161, 111178, 111180, 111182, 111192, 111193, 111197, 111198, 111214, 111223 |
| Vectorized row normalization | `goal-norm4` | `goal-cycle/norm4` | 111164 | 111200, 111214 |
| Shape-only decoder graphs | `goal-graphs` | `goal-cycle/graphs` | 111188 | 111235, 111255 |
| Urgent admission wave | `goal-urgent-wave` | `goal-queue/goal-urgent-wave` | 111169 | 111199, 111223, 111249 |
| Refill after the first forward | `goal-refill-first` | `goal-queue/goal-refill-first` | 111169 | 111199, 111200 |
| Request-owned KV slab | `goal-kvslab` | `goal-kv/goal-kvslab` | 111170 | 111249, 111252 |
| Recycle remote output buffers | `goal-logitpool` | `goal-kv/goal-logitpool` | 111186, 111196 | 111235, 111255 |
| Split remote logits into two sends | `goal-mpihalf` | `goal-queue/goal-mpihalf` | 111218 | 111258, 111260 |
| Eleven-bit expert payload | `goal-expert11` | `goal-gpu/expert11-view`, `goal-gpu/expert11-tensor` | 111221 | 111273 |
| Large-prefill shared-memory tile | `goal-prefill64` | `goal-kv/goal-prefill64` | 111236 | 111266, 111273 |

## Rebuild sources

Run from the repository root in Bash. Keep the snapshot directory repository-relative for `git apply --directory`. Choose only the snapshots needed for the comparison. For example, the following recreates the original control, dense release and successive combinations in a fresh checkout.

```bash
set -euo pipefail
r=obj/validation/round-four
v=docs/validation
mkdir -p "$r" obj/validation/{goal-cycle,goal-kv,goal-queue,goal-gpu,burst-prefill}
snapshot() {
    local d=$1 patch
    shift
    mkdir "$d"
    git archive b38deb8 Makefile run.sh src include | tar -x -C "$d"
    for patch in "$@"; do git apply --directory="$d" "$v/$patch.patch"; done
}
dense=(goal-gpu/view goal-gpu/tensor)
dn=("${dense[@]}" goal-cycle/norm4)
dng=("${dn[@]}" goal-cycle/graphs)
snapshot "$r/deployed16"
snapshot "$r/goal-dense12" "${dense[@]}"
snapshot "$r/goal-densenorm" "${dn[@]}"
snapshot "$r/goal-dn-graphs" "${dng[@]}"
snapshot "$r/goal-dng-pool" "${dng[@]}" goal-kv/goal-logitpool
snapshot "$r/goal-dng-refill" "${dng[@]}" goal-queue/goal-refill-first
```

For another standalone label, pass just the patch stems in its row, e.g. `snapshot "$r/goal-expert11" goal-gpu/expert11-view goal-gpu/expert11-tensor`. Dense release commit `be653ed` provides the same implementation as the two dense patches. Historical `goal-densenorm`, `goal-dn-graphs` and the two extensions were built in 111230, 111264 and 111277, respectively.

## Build and check

Choose a free compute allocation after inspecting the partition and personal queue. The examples use a single snapshot where possible. One GPU suffices for the kernel fixtures. The MPI fixture needs two GPUs on one node. The candidate check runners independently build the relevant objects. The generic builder accepts optional starter fixture names after the label.

```bash
one=(-p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00)
two=(-p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00)
squeue -p mc
squeue --me -p mc
srun "${one[@]}" make -C "$r/deployed16" -j6
srun "${one[@]}" bash "$v/check-kernels.sh" linear norm attention moe cached_decoder cached_window packed_decoder
sbatch "${one[@]}" "$v/goal-cycle/build.sh" goal-densenorm norm packed_decoder cached_decoder
```

Several fixture runners link unchanged release objects from `obj/validation/burst-prefill/base-host/obj`. For a fresh checkout, use `snapshot obj/validation/burst-prefill/base-host`, run `python3 docs/validation/seed42-phases/prepare.py obj/validation/burst-prefill/base-host`, then `srun "${one[@]}" make -C obj/validation/burst-prefill/base-host -j6`. The graph re-entry fixture additionally reads a plain `b38deb8` source export at `obj/validation/goal-kv/base-src`.

| Check | Slurm runner under `docs/validation/` |
| --- | --- |
| Dense weight reconstruction and six fixed projection comparisons | `goal-gpu/check.sh` |
| Expert reconstruction and fixed routes | `goal-gpu/check11.sh` |
| Norm timing and numerical comparison | `goal-cycle/norm-check.sh` after building dense and dense+norm |
| KV cache and forced EOS checks | `goal-kv/check.sh goal-kvslab` or `goal-kv/check.sh goal-logitpool` |
| Repeated invocation and graph contents | `goal-kv/graph-reentry.sh` after building dense+norm+graphs |
| Large-prefill Q/O checks | `goal-kv/check-prefill.sh` |
| Split MPI protocol with actual peers | `sbatch -p mc -N1 -n2 -c3 --gres=gpu:2 -t 2:00 docs/validation/goal-queue/mpi-check.sh` |

## Score and profile

Every scored process used 1,024 requests with validation enabled, eight MPI ranks, 16/16 caps, FIFO prefix reuse and warm-up off. Each A/B pair ran sequentially on the same two exclusive nodes. Run one allocation below and reverse the label order in the next pair. The five seeds are 42, 73, 1352393831, 1491460648 and 1834304344. Record each complete pair’s evaluator results, binary hashes and node allocation. If one arm times out, rerun the pair. The release launcher independently obtains a Slurm allocation when called from the login node.

```bash
sbatch "${two[@]}" "$v/round-four/evaluate.sh" 42/deployed16 42/goal-dense12
python3 "$v/width24-decision/scores.py" JOB1 JOB2 > obj/validation/goal-cycle/repro.tsv
python3 "$v/goal-cycle/pairs.py" obj/validation/goal-cycle/repro.tsv deployed16 goal-dense12
python3 "$v/goal-cycle/pairs.py" "$v/goal-milestones/dense12.tsv" deployed16 goal-dense12 --balanced
```

Use `--balanced` on the designated ten complete confirmation pairs. The checker verifies the two orders on each of five seeds, binary identities, zero mismatches and the result when dropping the strongest seed. An exploratory multi-arm allocation supports comparisons only between its adjacent validated runs in this analyzer. Intermediate and final experiments that use different controls have separate effects; compare directly to the initial control for the cumulative result.

For the full-load Nsight Systems profile run `sbatch "${two[@]}" "$v/goal-cycle/profile.sh" goal-dense12` after building the scorer. The script attaches the profiler to rank 1 and samples three steady width-16 decode graphs. Job 111247 supplied the [new stage timings against release 107296](../goal-gpu/steady.tsv). Job 111277 measured six fixed dense product/reduction kernels with [Nsight Compute](../goal-gpu/profile-dense.sh) using the fixture executable generated by 111156. For synchronized host phases use `goal-cycle/trace.sh LABEL SEED` in a two-node allocation with `base-host` ready and the offline seed plan at `obj/validation/width24-service/seed-SEED.txt`. The [arrival replay](../../width24-service.md#reproduction) regenerates that plan. The [queue attribution](../goal-queue/hypotheses.md) and [KV discovery](../goal-kv/discovery.md) used the four seed-42/73 release traces from 110347 and 110361. Instrumented E2E is diagnostic. Use plain evaluator runs to score.
