# SNU Multicore Computing · Final Project

Optimize online Phi-tiny-MoE-instruct inference on the course CPU/GPU cluster. Reply to the user in Korean and write all Markdown in English. The [project specification](docs/2026MC-Fall-Project.pdf) defines the workload and rules. Start with pp. 21–24 for the evaluator and pp. 29–35 for integrity, grading, submission and optimization ideas.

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
- Permitted technologies include x86 intrinsics, Pthreads, OpenMP, MPI and CUDA, including Tensor Cores. External compute libraries such as cuBLAS and cuDNN are prohibited.
- Store personal files only in this repository or the user's home directory. Use the designated shared course inputs under `/mc/project-data`. Do not inspect other students' or administrators' private files, even if filesystem permissions allow access.

## Running experiments

Use the repository skill [mc-inference-experiment](.agents/skills/mc-inference-experiment/SKILL.md) for optimization work. Its [benchmark tool](docs/validation/benchmark.py) builds identified snapshots and compares unprofiled evaluator runs under matched conditions.

1. Edit and schedule on the login node. Build, run and profile on Slurm compute nodes. Up to two nodes are allowed, each with four RTX 3090s and 100 Gbps networking between nodes.
2. Check `squeue -p mc` and `squeue --me -p mc` before submitting. On a quiet partition, overlap two or three independent jobs and develop the next candidate while they run. Give each candidate an immutable build and each run a job ID, seed and binary hash. Run each scored A/B pair sequentially on the same exclusive nodes. Reuse allocations, space out submissions under pressure and avoid duplicate pending jobs. Invoke `run.sh` from the login node because it requests its own allocation.
3. Profile before every optimization. Start from the current implementation and identify where requests spend weighted latency under representative load. Record the measured bottleneck, a causal hypothesis and the observation that would refute it before changing code or tuning defaults. If the cause is unclear, narrow the profile first. After a verified gain, profile the new baseline.
4. Build with `make` on a compute node. Use `NODES=1 GPUS_PER_NODE=1 ./run.sh -n 1 -v --seed 42` for a kernel check. The launcher defaults to two nodes, four GPUs per node and one rank per GPU. Test one change and compare outputs and unprofiled grading E2E with seed, request count, GPU/rank layout and warm-up fixed.
5. Record commands, mismatches, timings and unsuccessful attempts. Check several seeds and the live time limit. [Profiling and course references](docs/inference-experiments.md)
6. Put the best verified defaults in `run.sh` and reproduce with `./run.sh -v -n 1024`. Submit with `mc-submit` by December 9, 2026 at 08:59:59 AM. There is no grace day.

## Handoff

**November 27, 2026, seed-42 profiling.** On b5/b6 the frozen release averaged 125.685 ms without instrumentation versus 125.940 ms with request and forward timestamps (six matched pairs, zero mismatches). Repeating the old run order also did not reproduce 157.957 ms. In the six host traces 27.44 ms preceded assignment and 66.77 ms went to pure decode, including 50.11 ms at width 16. All eight workers had outstanding batches for 97.48% of the priority-weighted ready-queue wait. Across 156 steady width-16 samples the 32-layer CUDA Graph occupied 9.832 ms of a 10.281 ms forward. The historical outlier's cause remains unknown. [Phase breakdown, observer effect, GPU samples and reproduction](docs/seed42-phase-profile.md)

**November 26, 2026.** Current inference `df9c6ae` reuses prefill Q/O weights across token tiles, starts each next forward after token IDs return while full logits transfer separately, and uses decoder graph buffers directly. Two nodes, eight GPUs, FIFO prefix reuse and caps 16/16 remain the defaults. Two order-balanced full five-seed passes averaged **131.112 ms** against **132.109 ms** for the previous source, with zero mismatches in 10,240 requests per arm. The first pass and its reverse averaged 137.657 and 124.566 ms on the release. The default launcher reached 128.110 ms on seed 42. Separate removal comparisons favored the output path by 6.431 ms and graph buffers by 1.377 ms; the Q/O difference of 0.161 ms was inconclusive. Urgent parallel compute and strict or pooled CPU placement regressed. Start new profiling here. [Experiments, validation and reproduction](docs/latency-round-four.md) · [Two unmeasured follow-ups from the 2023 classifiers](docs/optimization-discovery.md#two-unmeasured-follow-ups)

**Final-layer rows and RoPE, November 26, 2026.** Six matched eight-GPU comparisons averaged 133.502 ms for the frozen control, 135.586 ms for final-layer row compaction and 135.215 ms for the rotary table, with zero mismatches. Both remain on experiment branches. [Local timings, online results and reproduction](docs/final-layer-rope.md)

**2026-11-26.** Frozen `3057fbc` reached **135.862 ms** on five seeds, **8.903 ms (6.15%) faster** than `4adcac6`, with **0/5,120 mismatches**. Default resources are two nodes, eight GPUs and caps 16/16. Each worker keeps a 64-entry FIFO of completed prompt prefixes, uses register-packed split-K for prefill Q/O, admits one optional refill into a partial batch after two forwards, and fuses expert-down scaling with the residual update. All nine ideas and three branches of idea 8 have correctness and matched latency records. Q/O and refill had uncertain standalone latency but helped when added to the other changes. The combined seed-73 trace measured 30.966 ms before assignment and 107.000 ms in service. This was the control for the subsequent 2023-inspired trials. [Per-idea results and reproduction](docs/latency-round-three.md) · [Five-seed ledger](docs/validation/round-three/frozen.tsv) · [Prefix discovery](docs/optimization-discovery.md) · [2023 award examples and two follow-up hypotheses](docs/optimization-discovery.md#lessons-from-the-2023-classifiers) · [Worker timelines](docs/worker-profile.md) · [Expert traffic](docs/expert-traffic.md)

**Prompt-copy experiment, November 26, 2026.** Keep ordinary greedy decoding. With FIFO enabled, verifying up to two tokens from the same prompt raised mean eight-GPU weighted E2E from 133.529 to 137.453 ms across six matched pairs on three seeds. Both arms scored 0/6,144 mismatches. The seed-73 trace found 26.9% fewer request-level decode calls and 22.6% more target positions. The historical implementation is on `codex/prompt-copy-verifier` and is excluded from submission under the TA ruling. [A/B, diagnostics and reproduction](docs/prompt-copy-ab.md) · [Candidate sources and rules](docs/bigram-replay.md#what-the-draft-reuses)

**2026-11-25.** Frozen implementation `4adcac6` achieved **144.765 ms** mean Weighted E2E on five seeds with the default two-node, eight-GPU launcher, batch caps 16/16, validation on, warm-up off and zero mismatches in 5,120 requests. The same seeds averaged 185.984 ms on `c0bf31f` at its 32/32 defaults. Each GPU owns its weights, hidden states, expert routing and KV cache. Projections use scaled FP16 weights with compensated Tensor Core products and FP32 accumulation. Short-context attention shares keys across four query heads. Residual updates are fused, and common decode shapes replay CUDA Graphs with fresh hidden states and cache positions during the timed run. Rank 0 dispatches only arrived requests, first by priority, then by prompt length. It posts return buffers before the workers finish and receives complete FP32 logits. [Five-seed validation and reproduction](docs/latency-round-two.md#frozen-five-seed-result) · [Current experiments](docs/latency-round-two.md#decode-and-scheduling-experiments)

The earlier seed-42 eight-GPU baseline measured 16,060.8 ms at `40857b3`. [Previous optimization history](docs/optimization-runs.md) · [Baseline Nsight results](docs/kernel-profile.md) · [Batching and grading runs](docs/gpu-batching.md) · [Four-worker baseline](docs/request-workers.md) · [Single-GPU history](docs/incremental-decode.md) · [Resident weights](docs/weight-residency.md) · [CPU profile](docs/cpu-baseline.md)

Maintain this file as the entry point for a new agent. Refresh the handoff after a verified result or decision. Distinguish measurements from hypotheses, remove superseded details, and date historical findings worth keeping. When notes grow, move detailed evidence into English Markdown under `docs/` and link it here. Periodically consolidate those notes and check the links.
