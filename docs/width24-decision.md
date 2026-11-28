# Width 16 versus conditional width 24

**Keep cap 16. Unprofiled Weighted E2E averaged 112.343 ms at 16 and 112.865 ms at conditional 24, a 0.522 ms loss for 24.** The candidate won two of five seeds. It needs another 2.522 ms to meet the predeclared two-ms adoption margin at this control score.

On November 28, 2026 we froze one cap-16 control and one policy that occasionally dispatches 24 requests to a GPU. Both run the same tensor and layer code, including the 24-token kernels that can also execute during cap-16 prefill. Only `src/model.cu` differs. Both use eight RTX 3090s, 1,024 arrived requests, FIFO prefix KV, no warm-up and full evaluator validation. The release source is `b38deb8`. [Previous width-24 experiments](width24-service.md)

## Frozen comparison

The predeclared seeds are 42, 73, 1352393831, 1491460648 and 1834304344. Each seed gets a 16→24 pair and a 24→16 pair, with both runs in each pair sequential on the same two exclusive nodes. Adopt 24 only for an unprofiled five-seed mean gain of at least 2 ms, a gain on at least four seeds and a gain in both order averages.

The frozen 24 policy requires at least 64 pending requests, a highest pending priority of 1 or 2, and a mean prompt length across the proposed 24 no larger than the observed running mean for initial full batches of 16. It joins prefill when the total prompt rows fit the existing limit. Decode uses grouped Q/K/V with merged partials and a two-warp gate/up CTA at 24 rows. The frozen executable hashes start with `c99113cc99a4` at 16 and `e9c5397b8e91` at 24.

The table gives the mean of both executions per arm. Each paired delta is 24 minus 16 in ms. Across the two arms the evaluator checked 20,480 requests, with zero mismatches. The grading and weighted latencies agreed in every run. [Frozen evaluator scores, nodes, order, hashes and batch counts](validation/width24-decision/final.tsv)

| Seed | 16 | Conditional 24 | Δ, 16 first | Δ, 24 first | Mean Δ | Wide batches by order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 114.502 | 112.755 | −1.957 | −1.536 | −1.747 | 2 / 6 |
| 73 | 113.151 | 115.127 | +0.293 | +3.658 | +1.976 | 3 / 4 |
| 1352393831 | 112.343 | 114.124 | +0.114 | +3.449 | +1.781 | 3 / 4 |
| 1491460648 | 108.883 | 109.773 | +0.663 | +1.117 | +0.890 | 4 / 5 |
| 1834304344 | 112.833 | 112.543 | +0.461 | −1.043 | −0.291 | 2 / 3 |
| Mean | **112.343** | **112.865** | **−0.085** | **+1.129** | **+0.522** | **3.6 per run** |

The mean order effect on the paired difference was 1.214 ms, larger than the mean width difference. Frozen 24 would need to reach **110.343 ms** at the measured control score and satisfy the seed and order criteria. The best policy widened only 2–6 batches. Testing 32 or 40 would require evidence of a workload regime with enough sustained queue savings to offset slower per-request service. This study supplies no scoring gain at 24 to justify that expansion.

A separate normal-launcher check on the production source at cap 16 returned 133.721 ms on seed 42, 0/1,024 mismatches, on b5/b6 in job 105495. Job 105489 built it with `make -B -j6`. The launcher executable hash begins `0c75c176cda7`. This single production run used a different binary and allocation from the matched study. Its difference from the five-seed control cannot be attributed to the common 24-token prefill kernels or to node variation independently. The production inference sources and defaults are still those of `b38deb8`.

## Why a wider batch costs latency

Three marked 32-layer, 544-kernel graphs per build on actual decoder forwards gave the following times in ms. The two starting widths shared one allocation. The frozen candidate was reprofiled in job 105474. Device timings are diagnostic. [Initial graph](validation/width24-decision/graph.tsv) · [Intermediate graph](validation/width24-decision/kernel-graph.tsv) · [Frozen graph](validation/width24-decision/final-graph.tsv)

| Per full decode step | Starting 16 | Starting 24 | Frozen 24 |
| --- | ---: | ---: | ---: |
| Complete forward | 9.473 | 11.795 | 11.368 |
| 32-layer GPU graph | 8.452 | 10.513 | 9.990 |
| Expert gate/up | 2.868 | 3.594 | 3.492 |
| Expert down | 1.586 | 1.752 | 1.749 |
| Q/K/V pack, product, reduction | 1.330 | 1.964 | 1.520 |
| O product and reduction | 0.867 | 1.284 | 1.309 |
| Gaps between kernels | 0.021 | 0.016 | 0.018 |

At 24, 133 of 2,272 pure decode forwards widened in the starting two-seed online survey. They used 13.21–13.33 active experts per layer against 12.06–12.14 at 16. A 16-row expert tile averaged only 3.60–3.63 live rows at 24, and routing spilled beyond 16 rows only 46 times across 4,256 layer executions. With twelve fixed experts and identical routes across kernel variants, gate/up at width 16 versus 24 read 67.74 versus 68.24 MB, yet consumed 91.26 versus 113.76 µs. Sustained DRAM throughput fell from 84.44% to 68.52% and eligible warps per scheduler cycle from 0.41 to 0.30. A full frozen 24 forward delivered about 2,111 active token rows/s versus 1,689 for the starting 16, using the complete-forward durations above. That 25% full-batch throughput gain coexists with about 1.90 ms more wall time for each dependent step. The fixed-route down kernel took 55.65 versus 56.54 µs. Online, widening can add experts as well. [Online route counts](validation/width24-decision/routes.tsv) · [Nsight Compute counters](validation/width24-decision/counters.tsv)

In the final seed-42 paired worker trace (105476), exactly three batches widened. The 72 affected IDs had 4.37% of all priority weight. Their weighted pure decode was **62.21 → 76.68 ms**, own prefill **26.91 → 35.49 ms**, time to dispatch **65.00 → 72.80 ms**, and E2E **162.35 → 197.67 ms**. The other 952 IDs gained **1.26 ms** E2E, from 111.81 to 110.55. Across everyone, dispatch fell 0.23 ms and pure decode rose 0.99 ms. Burst arrivals averaged 132.45 versus 132.53 ms and background arrivals 80.20 versus 81.01 ms. These same-ID cohorts depend on the candidate's actual admissions. Assignment times incorporate earlier changes in which workers return to the queue. A separate seed-42 trace saw the next dispatch to a different GPU just 0.41–6.88 ms after a wide assignment. A long queue alone provides weak evidence that the next eight requests would otherwise wait for a full decode cycle. [Frozen cohorts](validation/width24-decision/final-trace.tsv) · [Earlier admission trace](validation/width24-decision/length-trace.tsv) · [Dispatch intervals](validation/width24-decision/dispatch-spacing.tsv)

## Nine implementation hypotheses

Online changes below are candidate minus its immediate comparator in ms of **unprofiled Weighted E2E**. Negative means faster. Conditions vary by row, so these values cannot be added. Unless stated otherwise the preliminary pairs use seeds 42 and 73. The initial reproduction gave 113.431/117.545 ms on seed 42 and 141.309/123.761 ms on seed 73 for 16/starting 24. The earlier balanced mean was 112.931/117.373 ms. All completed scoring arms had zero mismatches. [All exploratory scores, binary hashes and batch counts](validation/width24-decision/exploration.tsv) · [Fixed-input FP32 checks](validation/width24-decision/fixed.tsv)

| Tested change | Local evidence | Paired online outcome |
| --- | --- | --- |
| 1. Increase gate/up K partitions from two to four | Twelve experts took 15.28 µs longer and the two-expert stress case saved 41.08 µs. Representative 32-layer gate/up grew 0.250 ms. | −0.341 ms, opposite signs. Dropped. |
| 2. Merge adjacent Q/K/V partials before global storage | The original 24-row product wrote 12.36 MB and the finish read 8.07 MB. The fixed projection fell 67.42 → 52.13 µs. The 32-layer Q/K/V span fell about 0.44 ms. Maximum fixed-input difference was 0.00000191. | −1.051 ms on threshold-only admission, −1.898 ms with normal-priority admission, both seeds improved in the latter comparison. Kept. |
| 3. Reuse O weights across two row tiles | Fixed projection 45.37 → 46.78 µs, bit-exact. | +1.417 ms at the initial policy. On the finalist, +0.205/−0.596 ms. Dropped. |
| 4. Widen only when urgent work is absent | Urgent IDs in the original wide batches lost 38–59 ms across four traces. The rule still widened five and seven batches in the first paired test. | −3.773 ms relative to queue depth alone. Kept. |
| 5. Share vocabulary weights across the two activation tiles | Fixed projection 487.95 → 447.73 µs, all 769,536 logits bit-identical. | On the prompt-budget build, five wins in six pairs but a valid +18.476 ms loss, giving +1.000 ms with four seeds equally weighted. On the finalist, −2.070/+1.487 ms. Dropped. |
| 6. Require a per-request prompt budget | Wide groups in the preceding trace had 356–591 raw prompt rows versus 273–304 in earlier full 16s. The budgeted build still widened two to five groups in four tests. | −1.113 ms across four pairs, both seed means improved. Kept. |
| 7. Choose the shortest eight extra normal requests | At two traced decisions this could cut the prompt rows from 478 to 392 and 591 to 428, at a cost of four and eight priority units. | +0.191/+17.229 ms initially, +0.819/+0.261 ms on the finalist. Dropped. |
| 8. Distribute gate/up across twice as many CTAs with two output warps each | Fixed twelve-expert time 187.01 → 183.32 µs, bit-exact. NCU gate/up 113.76 → 108.32 µs, 68.52% → 71.92% sustained DRAM with essentially the same bytes read. Eligible warps changed from 0.30 to 0.28, so higher warp eligibility does not explain this gain. | −1.067 ms over four equally weighted exploratory seeds (six pairs), individual differences −5.421 to +0.748 ms. Kept in the 24 finalist. |
| 9. Scatter full FP32 logits from a CUDA stream host function | All 0.679–0.716 ms of baseline CPU scatter already overlapped GPU graph execution. The callback passed 2,340,672 guarded FP32 destination checks. | +1.338 ms on the vocabulary build, −0.065/+0.580 ms on the finalist. The cap-16 control also had split signs. Dropped. |

The final plateau checks added vocabulary sharing, shortest-extra selection, O weight sharing and asynchronous scatter individually to the same incumbent. None improved repeatably on both seeds. Incomplete allocation 105471 was replaced in full by 105475. All complete observations in the preselected comparisons, including large deviations, count. Intermediate single-seed combinations did not establish independent gains. [Priority observations](validation/width24-decision/priority.txt) · [CPU scatter overlap analysis](validation/width24-decision/overlap.py)

## Reproduction

From the repository root, use new snapshot names and check Slurm before requesting resources. This example builds both frozen sources on a compute node and scores a seed-42 pair. Reverse the argument order for its partner and repeat for each frozen seed. The score tool reads the original evaluator log and binary hash. The decision checker enforces the ten pairs, both orders per seed, common nodes per pair, fixed binaries and zero mismatches.

```bash
squeue -p mc
squeue --me -p mc
v=docs/validation/width24-decision
root=obj/validation/round-four
bash "$v/snapshot.sh" "$root/repro-final16" matched16-cta
bash "$v/snapshot.sh" "$root/repro-final24" cta
srun -p mc -N1 -n1 -c6 -t 2:00 bash -c 'make -C "$1" -j6 && make -C "$2" -j6' _ "$root/repro-final16" "$root/repro-final24"
sbatch -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
  docs/validation/round-four/evaluate.sh 42/repro-final16 42/repro-final24
```

Verify the checked-in ledger or rerun the production launch from the login node.

```bash
python3 -B docs/validation/width24-decision/decision.py \
  docs/validation/width24-decision/final.tsv w16-matched-cta w24-cta
./run.sh -v -n 1024 --seed 42 -o /dev/null
```

Experiment commits are `13547c1` (kernels), `509e0bb` (priority admission), `3430bb6` (prompt cost and host copy) and `51484b9` (frozen source recipes and trace).

[Snapshot builder and candidate patches](validation/width24-decision/snapshot.sh) · [Score exporter](validation/width24-decision/scores.py) · [Five-seed decision checker](validation/width24-decision/decision.py) · [Fixed expert and projection fixture builder](validation/width24-decision/build-fixture.sh)
