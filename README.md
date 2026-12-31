# Online MoE inference on eight RTX 3090s

**94.231 ms mean priority-weighted end-to-end latency, with 0 mismatches across 5,120 requests.** This was the December 8 independent rebuild of the submission for SNU Multicore Computing, Fall 2026. Each of five seeds scheduled 1,024 requests for Phi-tiny-MoE-instruct on two four-GPU nodes. The clock starts at each request's scheduled arrival and stops when MPI rank 0 submits its output, so queueing and communication count. Each request generates up to eight tokens. [Submitted report (Korean, PDF)](report.pdf) · [Per-seed results and Slurm jobs](docs/validation/submission/scores.tsv)

## Final grading

The final project earned **94.69/100**. The course awarded all 90 performance points at 59.44 ms and deducted 8.1 points for each doubling of latency. The five grading seeds were `3023111`, `20261209`, `4190414`, `300301302303` and `8826`.

If the report earned 10/10, the performance score was 84.69/90, implying a grading latency of **93.63 ms** (`59.44 × 2^((90 − 84.69) / 8.1)`). That is 0.60 ms below the 94.231 ms mean measured on our own five seeds. By the time we tried the published seeds, the course Slurm partition had closed. The project author suspects the graders may have taken roughly three to five measurements and kept a favorable result. The grading announcement leaves the repeat count and selection rule unspecified.

## How latency came down

| Decision | Measurement that motivated or validated it |
| --- | --- |
| Move inference onto the GPU. Keep weights, activations and the KV cache resident, group work by expert, and use Tensor Cores for dense and expert projections. | The CPU starter timed out on one request in two minutes. An early GPU trace counted 35,672 synchronous copies in seven decode forwards. Across this series of GPU and scheduling changes, eight-GPU seed-42 latency fell from 16,060.8 ms (`40857b3`) to 181.295 ms (`c0bf31f`). [CPU profile](docs/cpu-baseline.md) · [GPU experiments](docs/optimization-runs.md) |
| Give each GPU a model replica and let it finish each request's prefill and decode. Rank 0 dispatches by priority. Workers reuse exact prompt prefixes within a run and replay decode with CUDA Graphs. | Larger batches could help a kernel while delaying requests. Even with kernels tuned for 24, raising the cap from 16 during bursts increased weighted E2E from 112.343 to 112.865 ms over ten paired runs. The release kept both prefill and decode caps at 16. [Worker design](docs/request-workers.md) · [Prefix reuse](docs/latency-round-three.md) · [Batch-width experiment](docs/width24-decision.md) |
| Reduce the bytes read by narrow expert projections. Pack weights losslessly and place the active input rows contiguously for the gate and up projections. | Weight packing reduced the five-seed mean from 122.972 to 113.895 ms. In a later comparison, contiguous inputs reduced it from 97.746 to 96.589 ms and won nine of ten same-node pairs. Each comparison used its own control. [Weight packing](docs/expert-register-packing.md) · [Final kernel measurements](docs/validation/roofline/README.md) |

Host timestamps measured how long requests waited for a GPU. Nsight Systems showed copies and kernel execution, and Nsight Compute counters helped explain stalls inside kernels. Unprofiled evaluator runs settled which changes to keep. A third asynchronous prefill stage sped up a 241-row projection but slowed a 281-row one. It cost 2.269 ms on the full workload, so the release kept two stages. [Request timelines](docs/seed42-phase-profile.md) · [Prefill experiment](docs/validation/ampere-dec8/README.md)

## Reproducing the submission

The final inference revision was `f9dd0ba`. A fresh build from the repository averaged 96.635 ms on five seeds. For the independent check, all ten files were pulled from the submission system, applied to a clean copy of the course skeleton, and compiled with its Makefile (Slurm job 143186). This build averaged 94.231 ms on the same seeds. Both builds passed all 5,120 requests with warm-up off and FIFO prefix reuse. [Repository rebuild](docs/validation/roofline/release-recheck.tsv) · [Submission rebuild](docs/validation/submission/scores.tsv)

On the course cluster, with MPI, CUDA and the supplied data under `/mc/project-data`, run from the repository root on the login node. The first command checks the submitted files. Slurm runs the build on a compute node, and the launcher allocates two exclusive nodes for evaluation.

```bash
sha256sum -c docs/validation/submission/files.sha256
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c4 --gres=gpu:1 -t 2:00 make -j4
./run.sh -v -n 1024 --seed 42 -o /dev/null
```

Use the other four seeds in the submission results to reproduce the full comparison. The project used OpenAI Codex for profiling, implementation, experiment automation and report drafting. [Experiment history and handoff](AGENTS.md) · [Course specification](docs/2026MC-Fall-Project.pdf)
