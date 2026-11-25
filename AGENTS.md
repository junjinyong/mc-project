# SNU Multicore Computing · Final Project

Optimize online Phi-tiny-MoE-instruct inference on the course CPU/GPU cluster. Reply to the user in Korean and write all Markdown in English. The [project specification](docs/2026MC-Fall-Project.pdf) defines the workload and rules. Start with pp. 21–24 for the evaluator and pp. 29–35 for integrity, grading, submission and optimization ideas.

Stage changes from the repository root with `git add .` and use one concise line for each commit message. Lecture PDFs under `docs/lecture-notes/` are local references excluded from Git.

## What earns points

- Performance is worth 90 points. For each request, latency runs from its scheduled arrival to submission of its result on MPI rank 0. Minimize the priority-weighted mean latency, `sum(priority × latency) / sum(priority)`. Queue wait and communication count. Grading uses the reciprocal of mean E2E latency across five grader-selected seeds, with log-scale scoring.
- Every request must complete real prefill and decode, generating up to eight tokens with the model's EOS behavior. Aim for zero mismatches. Each mismatched request adds 1% to the run's grading latency. More than five mismatches in 1,024 requests invalidates the run.
- The 10-point `report.pdf` needs explanations of the main optimizations, screenshots showing performance changes, and at least two attempted optimizations with little or no gain and an analysis of why. Disclose the scope of AI assistance. Keep experiment evidence and relevant commits or chat logs as work proceeds.

## Files and integrity

| Editable implementation | Responsibility |
| --- | --- |
| `include/tensor.h`, `src/tensor.cu` | Tensor storage and primitive operations |
| `include/layer.h`, `src/layer.cu` | Attention, expert routing, MLP and decoder layers |
| `include/model.h`, `src/model.cu` | Model assembly, prefill/decode and online request handling |
| `include/model_loader.h`, `src/model_loader.cu` | Weight loading and representation |
| `run.sh` | Slurm/MPI launcher and reproducible resource defaults |

- Keep `Makefile`, `src/main.cpp`, `src/online_env.cpp`, `include/online_env.h`, `include/config.h` and the course input, answer and weight binaries unchanged. `tools/` contains Python environment and output-inspection helpers. Keep working notes separate from the specified submission files.
- Preserve model semantics, routing and output correspondence. Perform inference inside the timed workload. Use reference answers only for validation. Never hardcode outputs, skip requests, or carry inference results from warm-up into a measured run.
- Permitted technologies include x86 intrinsics, Pthreads, OpenMP, MPI and CUDA, including Tensor Cores. External compute libraries such as cuBLAS and cuDNN are prohibited.
- Store personal files only in this repository or the user's home directory. Use the designated shared course inputs under `/mc/project-data`. Do not inspect other students' or administrators' private files, even if filesystem permissions allow access.

## Running experiments

1. The shell starts on a login node. Use it for editing, inspection and scheduling. Build, run and profile on Slurm-allocated compute nodes. Each node has four RTX 3090 GPUs. The assignment permits up to two nodes, linked by 100 Gbps networking for MPI.
2. Check partition pressure with `squeue -p mc` and check your existing jobs before requesting resources. Reuse allocations for related experiments and release them promptly. When the queue is long, consolidate runs and space out submissions. When it is quiet, scale up for experiments that need it. Avoid duplicate pending jobs. The supplied `run.sh` requests its own exclusive allocation; invoke it from the login node.
3. Build with `make` and verify the baseline with `./run.sh -n 1 -v --seed 42`. Repeat this cycle for each optimization:
   - Profile the current baseline on a representative workload. Use multiple requests to study queueing and batching.
   - Pick one measured bottleneck, state a hypothesis and implement one change to test it.
   - Validate outputs and compare grading latency before and after. Hold the seed, request count, GPU/rank layout and warm-up setting fixed unless one of them is the variable under test.
   - Record the hypothesis, change, command, mismatches, timing and conclusion, including unsuccessful attempts. Use a verified improvement as the new baseline. Re-profile the retained baseline to choose the next experiment.
4. Use the [course notes for inference experiments](docs/inference-experiments.md) to interpret profiles and choose the next test. They cover Slurm time limits, the online queue, MoE and logit validation, and page references for CPU, CUDA and MPI experiments. Recheck the current partition limit before planning a long run.
5. Check promising configurations across several seeds. Put the best verified defaults in `run.sh` and reproduce with the grader's exact command, `./run.sh -v -n 1024`. The deadline is December 9, 2026 at 08:59:59 AM, with no grace day. The course submission tool is `mc-submit`.

## Handoff

**2026-11-25.** Rank 0 keeps all FP32 weights, expert MLP intermediates and request-local KV caches on one GPU. Single-row products preserve the original FP32 accumulation order. All 19 test groups passed. Grading E2E was 732.814 ms (seed 42, one request), 775.314 ms (seed 17, two), and 5,467.939 ms (seed 73, 16). All outputs matched `26b794e` byte for byte. The 16-request run served 1.345 requests/s with one serial worker. Next, compare independent request workers on multiple GPUs against that burst baseline. The 1,024-request workload remains unmeasured. [Stages, profiles and reproduction](docs/incremental-decode.md) · [Resident weights](docs/weight-residency.md) · [Historical CUDA checks](docs/cuda-correctness.md) · [CPU profile](docs/cpu-baseline.md)

Maintain this file as the entry point for a new agent. Refresh the handoff after a verified result or decision. Distinguish measurements from hypotheses, remove superseded details, and date historical findings worth keeping. When notes grow, move detailed evidence into English Markdown under `docs/` and link it here. Periodically consolidate those notes and check the links.
