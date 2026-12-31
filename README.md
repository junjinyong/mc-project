# Low-Latency MoE Inference on Eight RTX 3090s

Final project for **Multicore Computing (4190.414A, Section 001)** · Fall 2026<br>
Department of Computer Science and Engineering, Seoul National University · Prof. Jaejin Lee

> **94.231 ms** mean priority-weighted end-to-end latency · **0 mismatched requests out of 5,120**<br>
> Measured on an independent rebuild of the submitted code across five validation seeds.

[Architecture](#how-a-request-runs) · [Optimization results](#optimization-results) · [Submitted report (PDF, Korean)](report.pdf) · [Project specification (PDF)](docs/2026MC-Fall-Project.pdf)

## Course context and project goal

Multicore Computing studies how parallelism, memory hierarchies and scheduling shape software performance on CPUs and accelerators. This project put those ideas to work on **Phi-tiny-MoE-instruct**, a mixture-of-experts language model. The CPU starter reached the course's two-minute job limit on a single request. The goal was to serve a stream of 1,024 requests on two four-GPU nodes while preserving the model's outputs. [Starter measurements](docs/cpu-baseline.md)

Requests arrive over 1.5 seconds, with bursts of traffic and higher-priority requests mixed in. Each prompt contains 6–32 tokens and generates up to eight more. The evaluator measures from scheduled arrival to submission on MPI rank 0, then weights each request's latency by its priority. How much work could we give a GPU before the extra wait outweighed the faster matrix multiply? [Workload and evaluator](docs/inference-experiments.md)

## How a request runs

```mermaid
flowchart LR
    arrival(["Request arrives"]) --> queue["Rank 0<br/>Priority queue"]
    queue --> a["Node A · 4 GPUs<br/>Prefill → decode on one worker"]
    queue --> b["Node B · 4 GPUs<br/>Prefill → decode on one worker"]
    a --> result["Rank 0 submits<br/>tokens and logits"]
    b --> result
```

Rank 0 assigns each request to **one** available GPU, choosing higher priority first and shorter prompts to break ties. Every GPU holds a full model replica. Its worker can start a partial batch immediately, up to 16 requests. It processes the prompt (*prefill*), then generates successive tokens (*decode*) using its local key/value (KV) cache. The request stays on that GPU until EOS or the token limit. [Scheduling and worker implementation](src/model.cu) · [Worker traces](docs/seed42-phase-profile.md)

## From bottleneck to speedup

### 1. Keep the decode loop on the GPU

An early Nsight Systems trace counted **35,672 synchronous copies in seven decode forwards**. We kept activations, routing decisions and KV updates on the GPU between layers. This also let dense and grouped expert projections consume GPU-resident inputs directly. Their custom Tensor Core kernels split each FP32 activation into a leading FP16 value and a residual, then accumulated the products in FP32. [GPU experiments and intermediate timings](docs/optimization-runs.md)

### 2. Spend less time waiting and repeating work

Host timestamps separated time waiting for assignment from time already on a worker. Priority dispatch let urgent requests start on the next available worker. Once assigned, a request could reuse an exact prompt prefix from that worker's FIFO cache, which starts empty for each measured run. Prefix reuse alone saved **5.986 ms** in paired tests over three seeds. CUDA Graphs reduced the host work needed to launch repeated decode steps. [Prefix cache experiments](docs/latency-round-three.md) · [Decode graphs and batch scheduling](docs/latency-round-two.md)

### 3. Read fewer bytes per expert projection

Each token routes to two of 16 experts. A full batch of 16 decoding requests can spread just 32 routed rows across many weight matrices. We packed eligible weight tiles into 12 bits per value and recovered the original FP16 bits in registers. Even after packing, the gate/up kernel reached **815 GB/s**, about 87% of peak DRAM bandwidth. Storing each active input row's leading values and residuals together then cut warp global-load requests from **1,230,979 to 714,883** in a fixed 16-token, 12-expert test. [Bitwise weight checks](docs/expert-register-packing.md) · [Nsight Compute counters](docs/validation/roofline/README.md)

## Optimization results

Each row is a separate comparison on eight GPUs, with 1,024 requests per run, validation on and warm-up off. The timings are unprofiled priority-weighted mean latencies, each against the baseline for that experiment.

| Change | Measurement | Before | After |
| --- | --- | ---: | ---: |
| [GPU residency, Tensor Cores and scheduling](docs/optimization-runs.md) | Seed 42 · `40857b3` to `c0bf31f` · batch cap 16 to 32 | 16,060.8 ms | 181.295 ms |
| [Lossless expert weight packing](docs/expert-register-packing.md) | 5 seeds · 5 matched pairs | 122.972 ms | 113.895 ms |
| [Dense decode weights and vectorized normalization](docs/goal-100ms.md) | 5 seeds · 10 matched pairs | 111.119 ms | 102.573 ms |
| [Contiguous inputs for expert gate/up](docs/validation/roofline/gate-confirm.tsv) | 5 seeds · 10 matched pairs, 9 wins | 97.746 ms | 96.589 ms |

### What didn't pay off

- **Larger batches during bursts.** We tuned kernels for 24 rows and allowed the scheduler to widen batches when at least 64 requests were waiting. Only 2–6 batches per run met the policy's conditions. Over ten paired runs, weighted latency rose from **112.343 to 112.865 ms**. The release kept the cap at 16. [Batch-width decision](docs/width24-decision.md)
- **A third asynchronous prefill stage.** Adding a shared-memory buffer let us issue `cp.async` earlier. Q/K/V got faster at 241 prompt rows and slower at 281. Across the full workload the third stage **added 2.269 ms** over ten pairs, so we kept the two-stage pipeline. [Fixed-shape and end-to-end measurements](docs/validation/ampere-dec8/README.md)

## Reproducing the submission

The submitted inference revision is `f9dd0ba`. On December 8 we pulled all ten submitted files, applied them to a clean course skeleton and built with its original Makefile (Slurm job 143186). That build averaged **94.231 ms**. A separate repository rebuild averaged **96.635 ms** on the same five seeds. Both passed all 5,120 requests with batch caps 16/16, FIFO prefix reuse and warm-up off. [Submission results and job IDs](docs/validation/submission/scores.tsv) · [Repository rebuild](docs/validation/roofline/release-recheck.tsv) · [Before/after evaluator screenshot](figure/1.png)

The course environment supplied MPI, CUDA and Slurm, with the model, inputs and reference outputs under `/mc/project-data`. These were the commands for a seed-42 check from the login node. The launcher requests its own two-node allocation. To reproduce the five-seed comparison, repeat the last command for the other four seeds in the submission results.

```bash
sha256sum -c docs/validation/submission/files.sha256
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c4 --gres=gpu:1 -t 2:00 make -j4
./run.sh -v -n 1024 --seed 42 -o /dev/null
```

## Final grading

The project earned **94.69/100**. The course awarded all 90 performance points at 59.44 ms and deducted 8.1 points for each doubling of latency. The five grading seeds were `3023111`, `20261209`, `4190414`, `300301302303` and `8826`.

Assuming full report credit (10/10), the implied grading latency is **93.63 ms** (`59.44 × 2^((90 − 84.69) / 8.1)`), 0.60 ms below the independent validation mean. The course Slurm partition had closed by the time we attempted a rerun on those seeds. The project author suspects the graders may have taken roughly three to five measurements and kept a favorable result. The announcement leaves the repeat count and selection rule unspecified.

OpenAI Codex assisted with profiling, implementation, experiment automation and report drafting. [Submitted report](report.pdf) · [Report source](report.tex) · [Experiment history](AGENTS.md)
