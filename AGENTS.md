# SNU Multicore Computing · Final Project

The Fall 2026 project is complete. The submitted inference implementation is `f9dd0ba`, and `a42e97b` contains all ten submitted files, including the final report. [Project summary](README.md) · [Submission fingerprints](docs/validation/submission/files.sha256)

Reply to the user in Korean and write all Markdown in English. The [project specification](docs/2026MC-Fall-Project.pdf) defines the workload and rules. Start with pp. 21–24 for the evaluator and pp. 29–35 for integrity, grading, submission and optimization ideas.

Commit and push verified project milestones to GitHub as work progresses. Use branches when useful for experiments. Stage changes from the repository root with `git add .` and use one concise line for each commit message. Lecture PDFs under `docs/lecture-notes/` are local references excluded from Git.

Keep experiment storage small. Record settings, revision, latency, mismatches and conclusions before discarding old logs. Retain representative before/after profiles and current correctness fixtures. Remove bulk logits after validation or byte comparison and regenerate SQLite/CSV exports from the selected raw reports as needed.

## What earns points

- **Performance (90 points).** Minimize priority-weighted mean latency from scheduled arrival to submission on rank 0, including waiting and communication. For each valid run, `grading E2E = sum(priority × latency) / sum(priority) × (1 + 0.01 × mismatched requests)`. The score uses the reciprocal of the mean across five grader-selected seeds on a log scale.
- Lead performance updates with the evaluator's unprofiled `Weighted E2E latency` in milliseconds for 1,024 requests. Include the seed, GPU count, batch caps and mismatch count. When mismatches change the grading E2E, report both values. Use throughput and kernel timings as supporting evidence.
- Run real prefill and decode for every request, up to eight tokens or EOS. Aim for zero mismatches. The evaluator allows at most `floor(N / 200)`, or five for the official 1,024 requests.
- **Report (10 points).** In `report.pdf`, explain the main optimizations, show performance changes with screenshots, and analyze at least two attempts with little or no gain. Disclose AI assistance and retain experiment evidence, commits or chat logs.

## Files and integrity

| Editable implementation | Responsibility |
| --- | --- |
| `include/tensor.h`, `src/tensor.cu` | Tensor storage and primitive operations |
| `include/layer.h`, `src/layer.cu` | Attention, expert routing, MLP and decoder layers |
| `include/model.h`, `src/model.cu` | Model assembly, prefill/decode and MPI request workers |
| `include/model_loader.h`, `src/model_loader.cu` | Weight loading and representation |
| `run.sh` | Slurm/MPI launcher and reproducible resource defaults |

- Keep `Makefile`, `src/main.cpp`, `src/online_env.cpp`, `include/online_env.h`, `include/config.h` and the course input, answer and weight binaries unchanged. `tools/` contains Python environment and output-inspection helpers. Keep working notes separate from the specified submission files.
- Preserve model semantics, routing and output correspondence. Perform inference inside the timed workload. Use reference answers only for validation. Never hardcode outputs, skip requests, or carry inference results from warm-up into a measured run.
- The TA permits exact prompt-prefix KV reuse across requests within the same timed invocation. Each invocation starts with an empty cache. The TA classifies speculative decoding, including prompt-copy verification by the original model, as a different algorithm and prohibits it.
- The TA also permits constructor-time RoPE tables independent of the inputs, weight conversion, repacking and GPU upload, CUDA Graphs, and computing only the required rows after final-layer attention. Every request still needs its full output. [Implementation status and profile evidence](docs/inference-experiments.md#november-26-course-qa)
- Permitted technologies include x86 intrinsics, Pthreads, OpenMP, MPI and CUDA, including Tensor Cores. Include architecture-specific CUDA instructions beyond the lecture material when the measured bottleneck fits. External compute libraries such as cuBLAS and cuDNN are prohibited.
- Store personal files only in this repository or the user's home directory. Use the designated shared course inputs under `/mc/project-data`. Do not inspect other students' or administrators' private files, even if filesystem permissions allow access.

## Running experiments

Use the repository skill [mc-inference-experiment](.agents/skills/mc-inference-experiment/SKILL.md) for optimization work. Its [benchmark tool](docs/validation/benchmark.py) builds identified snapshots and compares unprofiled evaluator runs under matched conditions.

1. Edit and schedule on the login node. Build, run and profile on Slurm compute nodes. Up to two nodes are allowed, each with four RTX 3090s and 100 Gbps networking between nodes.
2. Check `squeue -p mc` and `squeue --me -p mc` before submitting. On a quiet partition, overlap two or three independent jobs and develop the next candidate while they run. Give each candidate an immutable build and each run a job ID, seed and binary hash. Run each scored A/B pair sequentially on the same exclusive nodes. Reuse allocations, space out submissions under pressure and avoid duplicate pending jobs. Invoke `run.sh` from the login node because it requests its own allocation.
3. Profile before every optimization. Start from the current implementation and identify where requests spend weighted latency under representative load. Record the measured bottleneck, a causal hypothesis and the observation that would refute it before changing code or tuning defaults. If the cause is unclear, narrow the profile first. After a verified gain, profile the new baseline.
4. Build with `make` on a compute node. Use `NODES=1 GPUS_PER_NODE=1 ./run.sh -n 1 -v --seed 42` for a kernel check. The launcher defaults to two nodes, four GPUs per node and one rank per GPU. Test one change and compare outputs and unprofiled grading E2E with seed, request count, GPU/rank layout and warm-up fixed.
5. Record commands, mismatches, timings and unsuccessful attempts. Check several seeds and the live time limit. [Profiling and course references](docs/inference-experiments.md)
6. Reproduce the verified defaults with `./run.sh -v -n 1024`. The last of the ten project files was submitted on December 8, 2026 at 23:13:44 KST, before the December 9 deadline of 08:59:59 KST.

The user expects grading under the server's best operating conditions. Use the fastest repeatable five-seed baseline as a reference and retain all valid runs. A correct change can be adopted when same-node, same-seed pairs show a clear grading E2E gain, even if absolute timings drift or an occasional pair reverses. If baseline drift or disagreement between pairs is large enough to obscure the gain, repeat the comparison in reversed order before deciding.

## Handoff

**Final grade.** The project earned **94.69/100**. Assuming full report credit, the announced scoring formula implies **93.63 ms** on the grading seeds. The December 8 submission check below used different seeds. [Grading seeds, calculation and uncertainty about repeat runs](README.md#final-grading)

**December 8 submission verification.** All ten files pulled from the course submission system matched the repository at `a42e97b`. A clean course skeleton with those files built in Slurm job 143186 and averaged **94.231 ms** weighted and grading E2E (five seeds, 1,024 requests per seed, eight GPUs, caps 16/16, FIFO, warm-up off, 0/5,120 mismatches). [Project retrospective](README.md) · [Evaluator results](docs/validation/submission/scores.tsv) · [Submitted file hashes](docs/validation/submission/files.sha256)

**December 8 final build check.** Slurm job 143103 rebuilt the working sources with `make -B -j4`. Host code, normalized constant data and all 54 compiled CUDA functions matched the frozen `f9dd0ba` scorer. The default launcher (`./run.sh -v -n 1024 --seed "$seed" -o /dev/null`) averaged **96.635 ms** weighted and grading E2E over the same five seeds on eight GPUs, with **0/5,120** mismatches. [Per-seed results and job IDs](docs/validation/roofline/release-recheck.tsv)

**December 8, Ampere follow-up.** Retain the `f9dd0ba` inference implementation. Five candidates passed CPU and fixed-input tests. Three-stage prefill cost 2.269 ms over ten pairs. Repacking down inputs cost 0.271 ms grading E2E over twenty pairs. The gate/up L2 evict-first hint saved 0.740 ms grading across five seeds twice but changed it by +3.519 ms with 1/4 wins on the two influential seeds in a fresh crossover. The layout and hint each produced one previously observed input-400 mismatch in the second study. [All five attempts and release decision](docs/validation/ampere-dec8/README.md)

**December 8, 2026, deployed contiguous live expert-row inputs.** Grouping the high and residual FP16 activation pairs into one vector per live row improved matched eight-GPU weighted and grading E2E **97.746 → 96.589 ms** against `9111214`, with 0/10,240 mismatches per arm (five seeds twice, 1,024 requests, 16/16 caps, FIFO, warm-up off). It won 9/10 pairs, with savings of 0.869 and 1.444 ms by five-seed pass. The normal seed-42 launcher scored 99.040 ms, 0/1,024. Adding the O shared-memory layout scored 96.631 ms. Leave the other four projections unchanged. The width-16 decode projections lie on the DRAM side of the measured roofline, while large prefill Q reached 59 of 71 dense FP16/FP32 Tensor TFLOP/s. [Five kernel experiments and deployment](docs/validation/roofline/README.md) · [Ten paired observations](docs/validation/roofline/gate-confirm.tsv)

**Earlier December 8 baseline, `9111214`.** This release activates only the two routed expert slots per token at narrow widths, bypasses L1 for their expert weight payloads and uses warp-native packing for narrow dense inputs. Against `2d7eee6`, ten matched comparisons over five seeds improved **101.754 → 98.027 ms** weighted E2E and **101.853 → 98.027 ms** grading E2E (1 → 0 mismatches per 10,240, eight GPUs, 1,024 requests, caps 16/16, FIFO, warm-up off). Omitting one 123.101 ms control observation leaves a 1.342 ms weighted gain. Activation alone averaged 99.112 ms. Keep the existing router and attention-value path. The normal seed-42 launch passed at 99.931 ms. [Five candidates, fixed checks, counters and adoption](docs/validation/five-dec8/README.md) · [Confirmation scores](docs/validation/five-dec8/confirm.tsv)

Retain the grouped vocabulary head. After FIFO, intra-batch sharing could remove only 12/2,366 activation row tiles in two traces. The initial 20-pair packing study missed its adoption condition. [Earlier hypotheses and measurements](docs/validation/follow3/README.md)

The same rare first-token error on public input 400 occurred in separate official runs of the historical broader-graph candidate and its unchanged lazy release. Under two recorded online schedules, alternate-policy replays agreed on all 1.55 million expert pairs. All eight fully traced runs, three host-only runs and 553 additional fixed cases returned the correct token for this input. A separate input had a proven shape-dependent router rounding difference and still returned the correct token. The cause of the official row-400 error remains unknown. [Trace, earliest routing differences and replay](docs/validation/dec7-trace/README.md) · [Host-only runs](docs/validation/dec7-host/README.md)

## Earlier evidence

Merged experiments are in the history of `main`. For comparison builds with separate histories, list the preserved snapshots with `git tag --list "archive/*"`.

| Release or decision | Measured result and reference |
| --- | --- |
| Dec 8, `2d7eee6` | Token-centric expert input packing saved 0.745 ms over ten fresh pairs against `e08b197` (100.013 → 99.269 ms). The normal seed-42 launcher passed at 97.924 ms. [Packing recheck](docs/validation/follow3/recheck.md) |
| Dec 8, `e08b197` | Warp-order prefill packing, shared attention tiles, fused narrow Q/K/V with RoPE and KV writes, and grouped greedy logits improved the historical ten-pair mean from 100.360 to 99.263 ms. [Layouts and fusion](docs/validation/layout-next/README.md) · [Scorer observations](docs/validation/layout-next/scores.tsv) |
| Dec 8, `4bcb43c` | Activation-only `cp.async` at 32×128 improved `0630f7d` from 102.339 to 101.608 ms over ten matched pairs. [Fixed tests, counters and release decision](docs/validation/async-activation/README.md) · [Scores](docs/validation/async-activation/scores.tsv) |
| Dec 8, `0630f7d` | A single-block narrow decode O reduction and shared prefill Q/K/V improved `52a4a54` from 102.531 to 100.360 ms across ten matched pairs. This historical mean used a different set of runs from the asynchronous-copy study. [Projection changes](docs/december-latency.md) · [Scores](docs/validation/dec7-scores.tsv) |
| Nov 30, `52a4a54` | Lossless dense decode weights and vectorized normalization improved `b38deb8` from 111.119 to 102.573 ms over ten pairs. Weighted assignment and pure decode in the final seed-42 trace took 21.64 and 50.87 ms. [Results](docs/goal-100ms.md) · [Phases](docs/validation/goal-cycle/release-phase-42.tsv) |
| Nov 30, burst prefill Q/O | Halving output tiles per warp improved two fixed projections, but the five-seed scorer changed only 112.361 → 111.998 ms. Burst assignment wait did not improve. [Burst prefill](docs/burst-prefill.md) |
| Nov 28–29, batch width and MoE | Conditional width 24 lost 0.522 ms over ten pairs, even after its 32-layer graph fell to 9.990 ms. Keep caps at 16/16. The earlier 19 ms deploy/experiment gap at 16 did not recur. A same-route width-16 MoE step took 4.270 ms versus 3.720 ms to stream its packed weights. [Width decision](docs/width24-decision.md) · [Queue and width cohorts](docs/width24-service.md) · [MoE headroom](docs/deploy16-moe.md) |
| Nov 27, `739a472`, `11829d0`, `b38deb8` | Grouped small-row Q/K/V, lossless expert weight packing and masked expert padding improved their respective matched comparisons by 2.530, 9.077 and 2.073 ms. Burst queues formed while workers decoded full batches. [Q/K/V](docs/decode-qkv.md) · [Expert weights](docs/expert-register-packing.md) · [Expert padding and arrivals](docs/expert-padding.md) · [Phase profiling and KV handoff](docs/seed42-phase-profile.md) |
| Nov 26, `3057fbc` and `df9c6ae` | Added a worker-local FIFO for exact prefix reuse, one credit for late admission, register-packed prefill Q/O, expert residual fusion, overlapped logit transfers and direct graph buffers. Row compaction, a rotary lookup table and strict CPU placement did not improve the scorer. [Round three](docs/latency-round-three.md) · [Round four](docs/latency-round-four.md) · [Final layer and RoPE](docs/final-layer-rope.md) · [Discovery](docs/optimization-discovery.md) · [Worker timelines](docs/worker-profile.md) · [Expert traffic](docs/expert-traffic.md) |
| Nov 26, historical prompt-copy test | Prompt-copy verification raised weighted E2E from 133.529 to 137.453 ms and the TA prohibits speculative decoding. [A/B evidence](docs/prompt-copy-ab.md) · [Draft sources](docs/bigram-replay.md) |
| Nov 25, `4adcac6` and earlier | Eight independent workers with resident weights and KV, grouped-query attention, compensated Tensor Core projections and dynamic batches reached 144.765 ms over five seeds. The historical eight-GPU seed-42 baseline at `40857b3` was 16,060.8 ms. [Five-seed result](docs/latency-round-two.md) · [Optimization history](docs/optimization-runs.md) · [Early Nsight results](docs/kernel-profile.md) · [Batching](docs/gpu-batching.md) · [Workers](docs/request-workers.md) · [Incremental decode](docs/incremental-decode.md) · [Weights](docs/weight-residency.md) · [CPU baseline](docs/cpu-baseline.md) |

Maintain this file as the entry point for a new agent. Refresh the handoff after a verified result or decision. Distinguish measurements from hypotheses, remove superseded details, and date historical findings worth keeping. When notes grow, move detailed evidence into English Markdown under `docs/` and link it here. Periodically consolidate those notes and check the links.
