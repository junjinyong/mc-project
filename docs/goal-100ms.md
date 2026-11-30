# November 30 search for 100 ms

We started from inference revision `b38deb8`. The preceding session measured 112.361 ms across five seeds. Each scored arm below runs the official evaluator without instrumentation on 1,024 requests, two exclusive nodes, eight GPU workers, decode and prefill caps of 16, a 64-entry worker-local FIFO and warm-up off. Within each pair, the binaries see the same seed and nodes. We average multiple comparisons within each seed and then weight seeds equally. Positive differences mean the candidate took longer. With zero mismatches, weighted and grading E2E are identical. [Evaluator ledger](validation/goal-cycle/scores.tsv) · [Reproduction](validation/goal-cycle/reproduction.md)

## Release decision

The search stopped after the tenth independent hypothesis. Ship the lossless dense-weight layout and vectorized hidden/residual normalization, with the existing lazy CUDA Graph policy. The original and final builds averaged **111.119 → 102.573 ms** in ten uninstrumented same-node comparisons, a direct saving of **8.547 ms (7.69%)**. The final mean is **2.573 ms above 100.0 ms**. Both builds had **0/10,240** mismatches in these pairs. All 18 measured eight-GPU arms for this final scorer passed, 0/18,432. Its scored SHA-256 starts with `da77282c78d5`. The original scorer starts with `0c75c176cda7`.

| Seed | Original mean (ms) | Final mean (ms) | Final minus original (ms) |
| --- | ---: | ---: | ---: |
| 42 | 111.126 | 102.434 | −8.692 |
| 73 | 113.289 | 105.724 | −7.565 |
| 1352393831 | 113.115 | 103.374 | −9.741 |
| 1491460648 | 107.689 | 99.257 | −8.432 |
| 1834304344 | 110.378 | 102.075 | −8.303 |

The earlier and later complete pair for each seed gave two disjoint, uninstrumented five-seed passes of **111.143 → 102.621** and **111.096 → 102.525 ms**. Excluding the strongest seed saved 8.248 ms. AB saved 8.256 ms and BA saved 8.838 ms. With the dense-weight build as the control, adding normalization saved **4.132 ms** (106.590 → 102.458) and won 10/10 pairs, including 3.980 ms after dropping the strongest seed. The dense and norm marginal estimates come from separate cohorts. The initial-to-final comparison supplies the cumulative saving.

The status of all ten changes is reflected in the release. Changes 1–2 shipped. Change 3 improved timings in the screen but failed the zero-mismatch gate in a direct comparison. Changes 4 and 6–7 showed inconsistent gains, and changes 5 and 8–10 regressed. Four exploratory seeds for pooled remote outputs on top of graphs gave a 0.396 ms loss (six pairs, each seed weighted equally). The valid 13.033 ms regression on one seed remains in the ledger.

The final paired seed-42 host trace (111431) measured **57.30 → 50.87 ms** in pure decode and **22.71 → 21.64 ms** waiting for assignment. Burst cohort E2E fell **129.06 → 122.54 ms**, lull **79.08 → 69.72 ms**, and urgent **97.41 → 88.58 ms**. While requests waited in the final build, worker-time attribution included 10.88 ms at width-16 decode and 0.04 ms idle. Of the weighted 21.64 ms awaiting assignment, 20.39 ms came from first assignments whose previous wave was still outstanding at arrival. The separate densenorm Nsight capture measured the normalization kernels themselves at **0.551 → 0.192 ms** per full-width 32-layer forward. [Final trace](validation/goal-cycle/release-phase-42.tsv) · [Device reprofile](validation/goal-cycle/norm.md)

The next measurement would capture and replay the **actual eight-GPU first-token path** of a divergent request. Record batch membership including refills, prefix source and restored length, per-layer expert choices and the returned logit row in a bounded diagnostic trace. Apply the same instrumentation to every request and identify differences offline. The two builds agreed in all 77 controlled public-input cases and five multi-invocation checks. Capturing the actual path would distinguish a numerical or routing difference from a result-association issue, and determine whether the roughly 2.7 ms seen with broader graph coverage can be recovered safely. [Fixed-input diagnosis](validation/goal-gpu/prefill-margin.md)

Verify the two decision contrasts against the full [ledger](validation/goal-cycle/scores.tsv). The checker uses the earliest complete adjacent same-seed pair for each order, verifies original binary identity and zero mismatches, and reports the two separate five-seed passes.

```bash
v=docs/validation/goal-cycle
python3 "$v/pairs.py" "$v/scores.tsv" deployed16 goal-densenorm --first-per-order --balanced
python3 "$v/pairs.py" "$v/scores.tsv" goal-dense12 goal-densenorm --first-per-order --balanced
```

The repository-root build in Slurm job 111422 matched the scored source in every header, source file, Makefile and launcher. Its SHA-256 was `e7d5ec47b77e97d19cdbe5533ef8d020f725f6984aab9fb754ad3562db483507`. Independent compilation directories produced different complete ELF fingerprints. The root and scored binaries shared identical host `.text` and all 33,280 64-bit instruction/control words across 46 CUDA kernels. From the login node, the normal launcher verified seed 42 at **51.367 ms, 0/1** on one GPU (111447), then **102.824 ms, 0/1,024** with the default eight GPUs (111451). Per-run throughput on that final smoke was 664.26 requests/s.

```bash
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 make -j6
NODES=1 GPUS_PER_NODE=1 ./run.sh -n 1 -v --seed 42 -o /dev/null
./run.sh -v -n 1024 --seed 42 -o /dev/null
```

## Why try these changes?

On four release traces, requests spent 22.79–24.88 priority-weighted ms waiting for assignment. Intersecting this wait with **all eight** worker timelines attributed 11.24–12.06 ms to full-width decode, 3.91–5.90 ms to narrower decode and 4.02–4.67 ms to prefill. Idle workers accounted for at most 0.09 ms. A subsequent assignment typically waited for an outstanding wave to return or a worker to offer a refill credit. In these traces all 4,096 requests generated eight tokens. We therefore targeted the service time of occupied workers as well as when their admission credits and results became available. [Worker wait attribution and admission hypotheses](validation/goal-queue/hypotheses.md) · [Admission, cache affinity and available local peers](validation/goal-kv/discovery.md)

## Ten independent hypotheses

The forecasts below were recorded before the corresponding implementation. The score column gives paired candidate minus original release for the isolated change. Except for dense weights, these are screening measurements and do not estimate the marginal benefit on a faster combination. Indirect queue savings depend on which workers release when. Adding the rows would double-count that feedback.

| Change | Predicted direct / indirect saving (ms) | Measured difference (ms) | Evidence |
| --- | --- | ---: | --- |
| 1. Lossless dense-weight layout for small-row Q/K/V, O and vocabulary projection | 1.6–3.2 / 0–1.2 | −5.680 | Ten pairs and five seeds. All 802,422,784 reconstructed weights matched their scaled FP16 values bitwise. [Checks and NCU](validation/goal-gpu/dense12.md) |
| 2. Four adjacent channels per thread for hidden and residual normalization | 0.62–1.42 / 0–0.4 | −3.060 | The two fixed width-16 norms together fell from 13.36 to 8.04 µs per layer. [Hypothesis](validation/goal-cycle/norm.md) · [Double-reference checks](validation/goal-cycle/norm-fixed.tsv) |
| 3. Prepare shape-only decoder graphs and cover intermediate widths | 0.8–2.1 / 0–0.8 | −1.421 | The first width-16 decode had cost about 2.5–3.1 ms more than steady decode. Width 3 still used eager launches. [Graph measurements and semantics](validation/goal-cycle/graphs.md) |
| 4. Offer the existing one-time refill after the first prefill | 0.3–0.8 / 0–1.0 | −0.548 | At the first credit boundary, only 41–72 of the eventual late IDs had already arrived. [Admission replay](validation/goal-queue/hypotheses.md) |
| 5. Protect a queued urgent wave from ordinary fill | 1–3 net after charging displacement | +2.412 | Both seed means regressed when ordinary rows lost their slots. The scorer measures the net effect across all priorities. [Priority and service measurements](validation/goal-queue/hypotheses.md) |
| 6. Allocate one KV slab per request across decoder layers | 0.35–0.65 / 0–0.6 | −0.568 | Individual seeds differed by +1.043 and −2.178 ms. The 512 GPU allocation calls per full wave occupied 0.54–0.67 ms in the retained trace. [Allocation profile](validation/goal-kv/kv-allocation.md) |
| 7. Recycle remote output buffers after MPI completion | 0.3–0.8 / 0–0.6 | −0.749 | Removes repeated host allocation/clearing. Early EOS explicitly clears the unused tail. [Host profile](validation/goal-kv/logit-pool.md) · [Output checks](validation/goal-kv/logit-checks.txt) |
| 8. Send the first half of completed full-batch FP32 logits during decode | 0.25–0.6 / 0–0.5 | +5.439 | Both seeds regressed. Two real MPI ranks returned identical tokens and all 7,919,808 FP32 entries in an EOS stress test. [Protocol and fixture](validation/goal-cycle/mpi.md) |
| 9. Compress expert weights to 11 bits with sparse corrections | 0.3–1.2 / 0–0.6 | +10.260 | One online seed. A controlled layer-15 full-width comparison also rose from 162.23 to 213.81 µs despite lossless reconstruction. [Encoding, fixed routes and correctness](validation/goal-gpu/expert11.md) |
| 10. Cooperatively stage a 64×64 prefill Q/O tile | 1.0–2.6 / 0–1.5 | +1.178 | Both seeds regressed. For 64 projections, 241 rows saved 0.833 ms and 273 rows cost 0.296 ms. Most eligible exposures left a partial row group. [Output bits and shape distribution](validation/goal-kv/prefill64.md) |

The original-to-dense milestone measured 111.563 → 105.883 ms across five seeds and ten pairs. Both orders improved, with 0/10,240 mismatches per arm. Excluding the strongest seed left a 5.128 ms saving. A new Nsight Systems capture measured the 32-layer Q/K/V and O products at 0.894 and 0.636 ms per width-16 step, down from 1.173 and 0.788 ms. The online traces used different routes, so timing the affected products isolates the mechanism better than attributing the entire graph-time change to this layout. [Original milestone scores](validation/goal-milestones/dense12.tsv) · [Reprofile](validation/goal-gpu/steady.tsv)

## Controls that changed the deployment decision

Direct comparison 111383, seed 1352393831 on b1/b5, disqualified the dense + norm + graphs combination. The candidate returned 306 instead of 450 at the first generated token for request row 400. Its weighted E2E was 100.605471 ms, grading E2E 101.611526 ms and mismatches 1/1,024. The matched original took 111.901982 ms with zero mismatches. Across all eight completed direct pairs on five seeds (incomplete order balance), this build reached **100.765 ms raw**, **100.866 ms penalized**, versus **111.485 ms** on the original, with **1/8,192** mismatches in the candidate. The course accepts one error at this workload size. This search requires zero. All comparisons including this one remain in the ledger. An older experiment on another code path saw the same token substitution, so attributing it to CUDA Graph replay solely from this online run would be unwarranted. In a controlled graph-only comparison with five successive invocations, 43 token sequences and all 11,030,016 FP32 logits were byte-identical with or without constructor-time graphs, even after poisoning graph buffers. [Reentry validation](validation/goal-kv/graph-reentry.md)

The remote-output pool initially won three comparisons on top of dense weights, normalization and graphs. Seed 42 improved by 2.114 and 1.064 ms with opposite run orders. On seed 73 the first comparison improved by 1.674 ms, but the reversed comparison in job 111315 took 125.255 ms with the pool versus 112.222 ms without it, a 13.033 ms regression. All 1,024 requests passed in each arm. The adverse sample is included in the order-balanced two-seed mean (+2.045 ms). The high uninstrumented scorer latency is real for that run. Its cause was not isolated. Moving the refill earlier also produced opposite signs on the faster code (+0.762 ms on seed 42 and −2.689 ms on seed 73). Neither screen established a repeatable marginal gain.


## Diagnostic trace of the rejected graph combination

Job 111341 traced the original and the dense + norm + graphs build on the same two nodes, seed 42, 0/1,024 mismatches per arm. The request-weighted pure-decode component dropped **57.61 → 50.02 ms**; prefill fell 18.80 → 17.78 ms and assignment wait 21.95 → 20.78 ms. Burst arrivals fell from 128.84 to 120.72 ms, lull arrivals from 78.60 to 67.08 ms, and urgent arrivals from 95.63 to 87.83 ms. Urgent assignment wait actually rose from 7.32 to 10.66 ms even as urgent completion improved. These are single instrumented cohort measurements. The direct uninstrumented pairs decide the release. [Per-cohort phase measurements](validation/goal-cycle/phase-42.tsv)

On the combined build, intersecting arrival-to-assignment with **all eight** worker timelines attributed 10.63 ms to width-16 decode, 3.89 ms to smaller decode, 3.42 ms to prefill and 0.08 ms to idle workers. Sorting the same wait by how the request entered service attributed 19.52 ms to first assignments on a worker whose previous batch was outstanding at arrival and 1.24 ms to refills. Within requests' own service, width 16 accounted for 4.528 pure decode steps and 36.675 of the 50.015 ms in pure decode. The retained report distinguishes the phase of the waiting request from the contemporaneous activity of other workers. [Per-width request exposure](validation/goal-cycle/decode-widths.tsv) · [Wait attribution command](validation/goal-queue/wait.py)
