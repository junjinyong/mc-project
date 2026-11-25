# Course notes for inference experiments

## Cluster and evaluator

- **Lengths.** The workload specifies 6–32 input tokens. The 1,024 prompts in `inputs.bin` range from 6 to 32 tokens with a median of 19. Each request generates up to eight new tokens, stopping at EOS. Prefill produces the first, leaving at most seven decode steps and 39 cached positions for the longest prompt. The evaluator accepts nonempty prompts up to 4,089 tokens, and each attention query can see up to 2,047 positions including itself. [Project, p. 18](2026MC-Fall-Project.pdf#page=18) · [Evaluator bounds](../src/online_env.cpp) · [Model limits](../include/config.h)
- **Slurm.** TA session 01 describes a one-minute lab limit and directs longer jobs to the TAs. On November 25, 2026, the live `mc` partition reported a two-minute maximum. Check `sinfo -p mc -o '%P %l %L'` and the queue before requesting time. [TA session 01, p. 18](lecture-notes/2026MC-Fall-TASession-01-실습서버사용법.pdf#page=18)
- **Queueing.** Rank 0 can dequeue a partial batch immediately when work is available. The 1,024-request workload mixes background arrivals with bursts over 1.5 s. Ordinary priorities are 1–2 and 5–10% of requests get priorities of 5–10. Preserve the request ID with its output row when batching or distributing work. Finish all transfers and CPU writes before submitting host-readable logits and generated tokens. [Project, pp. 21–23](2026MC-Fall-Project.pdf#page=21) · [Queue interface](../include/online_env.h)
- **Numerics.** Each token uses two of 16 experts, each weighted 0.5. The router rounds scores to a 0.001 grid and scans in expert-index order. A candidate displaces the current choice only when its score is more than 0.02 higher. The validator checks lengths, token IDs and finite full-vocabulary logits. Its normalized mean absolute error and Huber limits are tighter for the first token. [Project, p. 16](2026MC-Fall-Project.pdf#page=16) · [Router](../src/layer.cu) · [Validator](../src/main.cpp)

## Experiments suggested by profiles

| Observation | Experiment | Course reference |
| --- | --- | --- |
| Queue wait dominates even with four independent workers | Compare request admission and GPU-local batch sizes using unprofiled weighted E2E. | [Batch scaling](gpu-batching.md#scaling-on-four-rtx-3090s) · [Four-GPU baseline](request-workers.md#request-distribution) |
| Many short launches or repeated copies | Use the Nsight Systems timeline to locate gaps. Test kernel fusion or pinned buffers and asynchronous copies where work can overlap. | [TA session 02, p. 11](lecture-notes/2026MC-Fall-TASession-02-CUDA-profiling.pdf#page=11) · [CUDA streams, p. 4](lecture-notes/2026MC-Fall-Lecture%2021-CUDA%20Streams.pdf#page=4) |
| One GPU kernel dominates | Profile that kernel with `ncu -k`. Examine memory coalescing for bandwidth-bound shapes or test custom Tensor Core code for compute-bound shapes. Revalidate routing and logits. | [Nsight Compute, p. 27](lecture-notes/2026MC-Fall-TASession-02-CUDA-profiling.pdf#page=27) · [Memory accesses, p. 23](lecture-notes/2026MC-Fall-Lecture%2020-Optimizations%20for%20GPUs.pdf#page=23) · [GA102, p. 26](lecture-notes/2026MC-Fall-Lecture%2017-CUDA%20and%20Tensor%20Cores.pdf#page=26) |

For earlier experiments, see the [starter CPU profile](cpu-baseline.md), [weight transfer profile](weight-residency.md) and [request-local KV cache results](incremental-decode.md). The KV cache preserves absolute RoPE positions, the causal window and the mapping of 16 query heads to four K/V heads. [Project, p. 14](2026MC-Fall-Project.pdf#page=14)
