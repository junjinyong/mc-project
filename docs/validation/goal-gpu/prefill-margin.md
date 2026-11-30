# Fixed-input diagnosis of the November 30 token mismatch

Eight-GPU allocation 111383, seed 1352393831, returned token 306 in place of 450 at output [400, 0] on the dense + norm + prepared-graphs build. The release passed in the paired run. The old FP32-Q/O experiment 100759 reported the same row, step and tokens. The evaluator sorts output by input index and this evaluation covered all 1,024 dataset rows. Public row 400 therefore identifies the same 16-token prompt in both runs. The official FP32 reference gives 52.045933 for token 450, 51.963497 for 306 and 51.072418 for 1763, a top-two margin of 0.082436.

Job 111422 compared four frozen builds on one RTX 3090. Instead of using the online arrival clock, the fixture sends controlled batches through the unmodified model's ordinary one-rank generation, KV reuse, projection, routing, language head and argmax. An independent validation lookup supplied the reference numbers above. The fixture accepts any public row on the command line and has no access to reference answers.

| Fixed-input observation | Result across 77 cases per build |
| --- | --- |
| Top two tokens | 450 then 306 in all 308 target rows |
| Release vs dense12 | All 77 pairs had matching FP32-logit fingerprints over 32,064 entries per target |
| Dense12 vs dense + norm | Fingerprints changed in all 77 pairs. Largest absolute change in the top-two margin was 0.00001144 |
| Dense + norm vs dense + norm + prepared graphs | All 77 pairs had matching FP32-logit fingerprints |
| Minimum to maximum margin | Release and dense12, 0.08238220 to 0.08239746. Both norm builds, 0.08238601 to 0.08239746 |

The consumer batch included the target alone, one to fifteen one-token synthetic peers, up to fifteen synthetic 16- or 31-token peers, and fifteen public prompts with the target on either side of the priority sort. The target started cold or reused the first one, two or three KV rows from a completed synthetic prompt. These three lengths cover its shared prefixes with all other public inputs (1,012, six and five peers respectively). Each producer ran alone or with fifteen other prompts. Each scenario started a new invocation and took the first greedy token. Different tested batch shapes produced 36 distinct FP32-logit fingerprints per build. [Per-case logits, margins and fingerprints](prefill-margin.tsv)

The measured change from norm reduction order was over 7,000 times smaller than the reference margin. The fixed schedules preserved the winning token and did not reproduce the official error. Job 111383 sent logits to `/dev/null` and did not record its exact batch composition, prefix producer, expert choices or returned row logits. Online refill, earlier decode steps of co-batched requests and MPI were outside this one-rank test. A change in upstream routing on another execution path remains possible. These results do not identify a causal fix. The [independent synthetic graph check](../goal-kv/graph-reentry.md) compares every FP32 value on repeated multi-step and forced-EOS schedules.

## Reproduction

Use the [recorded source snapshots and build instructions](../goal-cycle/reproduction.md). The fixture links the four model objects without altering them. The b38deb8 fixture uses the release model/layer/loader objects from the norm-only snapshot and the release tensor object from the MPI-only snapshot. The runner checks source equality against the archived release for these components. The MPI-only change is in model code, which is excluded from that link.

```bash
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 0:02:00 -J mc-margin \
  -o obj/validation/goal-gpu/margin-%j.log \
  docs/validation/goal-gpu/prefill-margin.sh 400
```

Per-build output in `obj/validation/goal-gpu/margin-<JOBID>/*.log` includes the top three logits, their token IDs and a 64-bit FNV-1a hash of the entire target logit row. Each run writes compact scalar diagnostics. [Fixture source](prefill-margin.cpp) · [Build and run commands](prefill-margin.sh)
