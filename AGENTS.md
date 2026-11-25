# SNU Multicore Computing · Final Project

Optimize online Phi-tiny-MoE-instruct inference on the course CPU/GPU cluster. Reply to the user in Korean and write all Markdown in English. The [project specification](docs/2026MC-Fall-Project.pdf) defines the workload and rules. Start with pp. 21–24 for the evaluator and pp. 29–35 for integrity, grading, submission and optimization ideas.

Stage changes from the repository root with `git add .` and use one concise line for each commit message. Lecture PDFs under `docs/lecture-notes/` are local references excluded from Git.

## What earns points

- **Performance (90 points).** Minimize priority-weighted mean latency from scheduled arrival to submission on rank 0, including waiting and communication. For each valid run, `grading E2E = sum(priority × latency) / sum(priority) × (1 + 0.01 × mismatched requests)`. The score uses the reciprocal of the mean across five grader-selected seeds on a log scale.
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
- Permitted technologies include x86 intrinsics, Pthreads, OpenMP, MPI and CUDA, including Tensor Cores. External compute libraries such as cuBLAS and cuDNN are prohibited.
- Store personal files only in this repository or the user's home directory. Use the designated shared course inputs under `/mc/project-data`. Do not inspect other students' or administrators' private files, even if filesystem permissions allow access.

## Running experiments

1. Edit and schedule on the login node. Build, run and profile on Slurm compute nodes. Up to two nodes are allowed, each with four RTX 3090s and 100 Gbps networking between nodes.
2. Check `squeue -p mc` and `squeue --me -p mc` before submitting. Reuse allocations and release them promptly. Space out submissions under pressure and avoid duplicate pending jobs. Invoke `run.sh` from the login node because it requests its own exclusive allocation.
3. Build with `make` on a compute node. Use `GPUS_PER_NODE=1 ./run.sh -n 1 -v --seed 42` for a kernel check. The launcher defaults to four GPUs and one MPI rank per GPU. Profile a representative workload, pick one measured bottleneck, and test one change. Use multiple requests to expose queueing. Compare outputs and unprofiled grading E2E with seed, request count, GPU/rank layout and warm-up fixed.
4. Record the hypothesis, change, command, mismatches and timing, including unsuccessful attempts. Re-profile verified improvements before choosing the next change. Check several seeds and the live time limit. [Profiling and course references](docs/inference-experiments.md)
5. Put the best verified defaults in `run.sh` and reproduce with `./run.sh -v -n 1024`. Submit with `mc-submit` by December 9, 2026 at 08:59:59 AM. There is no grace day.

## Handoff

**2026-11-25.** Four independent MPI workers on one node each hold the FP32 model and keep a request's KV cache on one GPU. Single-token expert gate/up projections share a kernel. All 19 GPU test groups and four CPU fallback checks passed. The 16-request seed-73 burst improved from 5,103 to 1,268 ms by enabling four workers. The 128-request seed-17 run passed with 0 mismatches, 10,662 ms grading E2E and 5.62 requests/s. A separate profile attributed 93.5% of weighted latency to time before service. Next, test true GPU-local batching of two queued requests while preserving immediate single-request dispatch. The official 1,024-request workload remains unmeasured. [Four-GPU results and reproduction](docs/request-workers.md) · [Single-GPU history](docs/incremental-decode.md) · [Resident weights](docs/weight-residency.md) · [Historical CUDA checks](docs/cuda-correctness.md) · [CPU profile](docs/cpu-baseline.md)

Maintain this file as the entry point for a new agent. Refresh the handoff after a verified result or decision. Distinguish measurements from hypotheses, remove superseded details, and date historical findings worth keeping. When notes grow, move detailed evidence into English Markdown under `docs/` and link it here. Periodically consolidate those notes and check the links.
