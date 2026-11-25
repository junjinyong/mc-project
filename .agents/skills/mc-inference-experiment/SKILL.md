---
name: mc-inference-experiment
description: Run and evaluate a CUDA or MPI optimization experiment for this repository's online Phi-tiny-MoE inference workload on Slurm. Use for profiling, correctness checks, comparable latency measurements, and optimization handoffs.
---

# Inference experiments

Start at the repository root. Read [AGENTS.md](../../../AGENTS.md) for course constraints and the latest handoff. Follow its current bottleneck until new evidence changes the priority. Check both the partition queue and your own jobs before each allocation. Reuse a build or an allocation where possible. Choose the timing and size of submissions according to demand.

## Choose the next experiment

- State one testable hypothesis and its expected effect on full-workload weighted latency. Preserve a reproducible baseline. A short run helps reject a poor candidate quickly.
- For a CUDA operator, compare against the frozen CPU reference using the affected group in [check-kernels.sh](../../../docs/validation/check-kernels.sh) on a compute node. When shapes, routing or KV ownership change, exercise those cases through the evaluator as well.
- Use Systems for phase, launch and transfer times. Use Compute for representative kernel shapes identified in that trace. The [existing projection capture](../../../docs/kernel-profile.md#reproduction) targets the first full 16-request batch. Adapt its ranges when the measured bottleneck changes. Use an uninstrumented binary for latency comparisons.

## Build, measure and compare

The [benchmark tool](../../../docs/validation/benchmark.py) builds clean snapshots from a Git revision or the working sources, including uncommitted inference changes. A unique label identifies each build. Builds use a Slurm step and can share an existing allocation. Run measurements from the login node because each snapshot's course launcher obtains its own allocation.

```bash
squeue -p mc
squeue --me -p mc
python3 docs/validation/benchmark.py build baseline-40857b3 40857b3
python3 docs/validation/benchmark.py build candidate-v1 WORKTREE
python3 docs/validation/benchmark.py run baseline-40857b3 --seed 42
python3 docs/validation/benchmark.py run candidate-v1 --seed 42
python3 docs/validation/benchmark.py compare "$baseline_run" "$candidate_run"
```

Set the two run variables to the evidence paths printed by the corresponding runs. Defaults are 1,024 requests, one node, four GPUs, one rank per GPU, both batch caps at 16, validation on and warm-up off. For a quick check, pass e.g. `--gpus 1 -n 16` to both runs. Use `--nodes 2 --gpus 4` when evaluating eight GPUs. Use `--keep-output` when a byte comparison is informative. All runs save the evaluator log, source and binary fingerprints, settings and command under `obj/benchmarks/`. For a launcher or scheduling experiment, also reproduce the chosen defaults with the project's normal `./run.sh -v -n 1024` command.

## Interpret the result

Lead with Weighted E2E, mismatches and the matched before/after change. A fast kernel can leave weighted E2E unchanged. Repeat small differences, check other seeds on promising changes, and distinguish GPU-count scaling from an improvement on the same hardware. Use a profiling run to explain a result and the full evaluator run to establish it.

Record the hypothesis, source revision, reproduction command, measurements and keep/revert decision in the relevant English notes. Save meaningful negative results for the report. Update the handoff and push verified milestones. Re-profile after a gain or change the hypothesis when the evidence contradicts it.
