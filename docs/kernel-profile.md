# Projection profile on one RTX 3090

**2026-11-25.** With the worker and prefill caps at 16, expert gate/up projections consumed **677.3 of 1,055.7 ms** of decode GPU kernel time in one full worker batch. Gate and up project each routed token from 4,096 channels to 448. Calls with only two to four routed tokens took **407.0 ms**. These shapes are the first target for a kernel experiment. [Expert MLP and CUDA kernels](../src/tensor.cu)

## Nsight Systems

One MPI rank processed 32 requests with seed 73, validation on and warm-up off. The first full batch contained 274 prefill tokens and ran seven decode steps with 16 active requests each. NVTX identified the phase and the true matrix dimensions at each host launch. GPU durations were attributed to those launches using CUDA correlation IDs.

| Time in the captured forward calls | Prefill (1 pass) | Decode (7 passes) |
| --- | ---: | ---: |
| Wall time | 1,604.3 ms | 2,588.8 ms |
| All GPU kernels | 338.7 ms | 1,055.7 ms |
| Gate/up, two or more rows | 149.3 ms | 528.3 ms |
| Fused gate/up, one row | 1.8 ms | 149.0 ms |
| Query projection | 50.5 ms | 38.4 ms |
| Device time for H2D and D2H copies | 328.8 ms | 130.9 ms |

In decode, two-row gate/up calls took 177.3 ms across 1,190 launches, three-row calls took 137.3 ms across 924, and four-row calls took 92.4 ms across 622. A two-row call took about as long as a four-row call. The seven decode forward passes also issued 29,435 allocations and 29,435 frees, consuming 438 and 390 ms of host API time respectively. CUDA API calls can wait for device work, so these times can overlap GPU execution. Forward times exclude queueing, sampling and submission.

## Nsight Compute

Eight marked launches covered query, expert gate/up, expert down and single-row fused gate/up in each phase. These are individual hardware-counter samples with 14 kernel replays, cache flushing and unlocked clocks. The Systems trace above provides the timing totals. SM and DRAM percentages are the corresponding Nsight Compute Speed Of Light throughput metrics. Eligible warps are averaged per scheduler per active cycle.

| Sample | Rows | Grid blocks | SM | DRAM | Eligible warps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill query | 274 | 2,304 | 89.5% | 40.5% | 1.21 |
| Decode query | 16 | 128 | 46.1% | 22.9% | 0.27 |
| Decode gate or up | 2 | 28 | 11.3% | 6.7% | 0.18 |
| Decode down | 2 | 256 | 57.1% | 32.0% | 0.51 |
| Decode fused gate/up | 1 | 112 | 2.4% | 10.1% | 0.04 |

The two-row gate/up kernel launches 28 blocks for 82 SMs. Its 16×16 tile produces two valid rows while all threads participate in the inner loop. The largest stall was a long-scoreboard dependency on an L1TEX operation, accounting for 7.25 of 15.72 cycles per issued warp instruction. This suggests the launch provides too little independent work to hide memory latency. DRAM throughput was well below saturation in this sample.

Test a gate/up kernel specialized for two to four rows, with more blocks across output channels and a fused gate activation. Preserve FP32 accumulation order for the first comparison. Hold batching at 16/16, check the expert outputs and evaluator mismatches, then compare unprofiled four-GPU weighted E2E on the same seeds. The profiles establish the optimization target. Its impact on grading E2E still requires measurement. [Unprofiled four-GPU baseline](gpu-batching.md#grading-workload)

## What a 100 ms target implies

The default four-GPU run on seed 42 achieved **29,999.8 ms weighted E2E** and 17.76 requests/s. The trace schedules 1,024 arrivals over 1.5 s, or 683 requests/s on average, with three bursts. Perfect throughput scaling to eight identical workers would give about 35.5 requests/s at the current per-GPU rate. Matching the mean arrival rate would still require about 19 times more throughput per GPU. A weighted mean latency target also depends on service times, burst queueing and priorities. [Evaluator](../src/online_env.cpp) · [Grading runs](gpu-batching.md#grading-workload)

For the captured 16-request batch, sum `4 × N × K` bytes and `2 × M × N × K` FLOPs per tagged FP32 projection, counting both matrices in a fused gate/up call. Assume each weight streams from DRAM once per call and is reused across all M rows. Prefill accounts for **14.38 GB and 566.2 GFLOP**. The seven decode steps account for **79.80 GB and 259.1 GFLOP**. At the RTX 3090's peak 936 GB/s, streaming these weights alone takes about **101 ms per batch**. With 16-bit weights the modeled weight time falls to about 50 ms. These are estimates for this batch and weight-access pattern. Cache hits, redundant reads, precision validation, non-projection work and queueing affect the actual result. [NVIDIA GA102 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)

## Reproduction

From the repository root on the login node, check the queue before each allocation. Use separate allocations for Systems and Compute to fit the two-minute limit. The build applies the NVTX instrumentation to copies in `obj/validation/projections/`. Each run writes its reports under its Slurm job ID. [Forward ranges](validation/profile-forward.py) · [Projection ranges](validation/projection-ranges.patch) · [Build and profiling commands](validation/profile-projections.sh)

```bash
profile_gpu() {
    squeue -p mc
    squeue --me -p mc
    salloc -p mc -N1 -n1 -c8 --gres=gpu:1 -t 00:02:00 \
        mpirun --bind-to none --mca pml ucx --mca osc ucx --mca btl self -np 1 \
        env UCX_TLS=rc,sm,self UCX_NET_DEVICES=mlx5_0:1 UCX_MEMTYPE_CACHE=n \
        bash docs/validation/profile-projections.sh "$@"
}
profile_gpu build systems
profile_gpu compute
```

The Systems capture (job 99815) and Compute run (job 99825) both passed validation with **0/32 mismatches**. Their outputs and the Systems output from the reproduction script (job 99832) matched byte for byte. Local evidence is in `obj/validation/nsight16/systems.nsys-rep` and `obj/validation/nsight16/confirmed.ncu-rep`. Open the Systems report to inspect phase and shape ranges, or use `nsys stats --report nvtx_kern_sum`. The Compute report includes the NVTX stack of each sampled launch.
