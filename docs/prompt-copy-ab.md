# Two-token prompt lookup on eight GPUs

**Historical experiment.** On November 26, 2026, the user relayed the TA’s ruling that speculative decoding is prohibited for this project. The measurements below predate that clarification. The production implementation uses ordinary greedy decoding and starts each timed invocation with a fresh FIFO prefix cache.

The control is the frozen greedy decoder at `3057fbc`. The candidate proposes at most two consecutive tokens following the latest occurrence of the current token with a successor in the same request's original prompt. Its causal forward computes the original model's full vocabulary logits for the anchor and each candidate position. It emits the matching prefix followed by the target's correction or bonus, respecting EOS and the eight-token limit. Rejected KV positions are made available for overwrite in every layer. The original MPI scheduler, partial-batch refill and 64-entry FIFO prefix cache are shared by both arms. Prompt copying is opt-in in the [archived implementation](https://github.com/junjinyong/mc-project/commit/18d9bd0).

The frozen seed-73 profile put two ordinary decode rounds near 10 ms each for incumbent requests in batches without late admission. Offline prompt lookup saved 455 of 1,792 serial decode calls on 256 requests. The hypothesis was that sharing the model's weights across verification positions would reduce weighted E2E. A flat or higher paired E2E despite fewer serial calls would refute the benefit for this implementation. [Frozen profile](validation/round-three/scheduling-traces.txt) · [Offline replay and course rules](bigram-replay.md#course-ruling-and-online-comparison)

## Unprofiled weighted E2E

Prompt copying increased mean weighted E2E from **133.529 to 137.453 ms**, a **3.924 ms (2.94%) regression**. Each pair ran sequentially on the same two exclusive nodes with eight RTX 3090s, one rank per GPU, 1,024 requests, caps 16/16, FIFO enabled, validation enabled and warm-up off. Each seed was measured in both orders. Every completed primary pair favored ordinary decoding, by 1.372 to 6.208 ms. Both arms had zero mismatches in 6,144 requests each, so their grading E2E equaled their weighted E2E. Keep ordinary decoding as the default. [Per-pair ledger](validation/prompt-copy-ab.tsv)

| Seed | Greedy, ms | Prompt copy, ms | Added latency, ms | Jobs, greedy first / copy first |
| --- | ---: | ---: | ---: | --- |
| 42 | 132.749 | 136.539 | +3.790 | 101080 / 101086 |
| 73 | 134.236 | 137.331 | +3.095 | 101087 / 101082 |
| 1352393831 | 133.602 | 138.489 | +4.887 | 101091 / 101094 |
| Mean | 133.529 | 137.453 | +3.924 | Six pairs |

An independent, unprofiled seed-73 check toggled copying in the **same executable**. Jobs 101097 and 101098 reversed the order on the same node pair. FIFO with copying disabled averaged 133.986 ms. Enabling copying averaged 137.505 ms, **3.519 ms slower**, with zero mismatches in all four runs.

Job 101081 produced a valid candidate result of 134.281 ms on seed 42, then MPI lost its b6 daemon during control initialization. Job 101086 repeated the entire pair. Only complete pairs enter the table. The frozen and experimental binary SHA-256 digests were `64917248137a2234e5dbfcd498969cceef265d3c91816a25b5301e7a411e2935` and `4060f8484180f8248ce5917bdad55b0214df76bfbc8c420f37cb03dff142bec7`.

## Where the saved calls went

Job 101088 traced both modes of the same experimental binary on seed 73. Both emitted 8,192 validated tokens. The count of decode calls summed across requests fell 26.9%. At the worker level, requests shared a batch and finished on different rounds. Pure decode batches needed 12.9% fewer worker forwards, each taking 14.4% longer on average. The sum of forward times over all eight workers, including prefill and mixed batches, was 11.234 versus 11.248 seconds. These are overlapping worker times. The primary latency table uses separate, uninstrumented runs.

| Seed 73 diagnostic | Greedy | Prompt copy |
| --- | ---: | ---: |
| Post-prefill decode calls summed across requests | 7,168 | 5,237 |
| Post-prefill target positions computed | 7,168 | 8,790 |
| Candidates proposed / accepted | 0 / 0 | 3,553 / 1,931 |
| Pure decode worker forwards | 987 | 860 |
| Mean wall time per pure decode forward | 8.130 ms | 9.298 ms |
| Pure decode forwards with a row count supported by the existing CUDA graphs | 793 (80.3%) | 342 (39.8%) |
| Mean head rows per pure decode forward with 16 active requests | 16.00 | 29.92 |
| Mean wall time at those 16 active requests | 10.595 ms | 14.730 ms |

The verifier computes the language head and downloads all rows before selecting the committed logits on the host. The 1,622 extra positions imply **198.4 MiB** of additional logit transfers across the workload, from 32,064 FP32 values per row. The trace measures the combined forward cost. Separating the latency contributions of transfers, graph coverage and scheduling would require individual timings or ablations. Production's one optional refill into an initially partial batch applied to both modes.

## Correctness

The stock evaluator passed on one RTX 3090 for one request and for a separate 32-request sample at seed 42, job 101077. A direct comparison by input ID found identical lengths and token IDs across both modes and all 32 requests. Across 8,208,384 committed logits the maximum absolute difference was 0.00004578, the maximum normalized difference was 0.00001369 and the mean absolute difference was 0.00000362. Normalization divides by `1 + abs(control)`. The two indexed output SHA-256 digests were `f8cc53ccb4f205a51f0e82688977b1ef5d2ab204a0305b717264e43481c1e8b6` and `075ba1b8056390dcd3e9d1be1b38598d0865eb5dfa22e5b0de65e8f15e2d9a95`.

A separate synthetic sampling fixture, job 101084, forced full acceptance, disagreement on the first or second candidate, early EOS, repeated anchors and termination at the generation limit. Both arms ran the real model and generated identical committed token IDs and lengths on all 16 request executions. The fixture checked all 32 KV lengths after every forward and reused 25 prompt rows on the second wave. Maximum normalized difference across the committed logits was 0.00017318. The scored executables use the original greedy argmax. [Fixture](https://github.com/junjinyong/mc-project/blob/18d9bd0/docs/validation/prompt-copy-fixture.cu)

## Historical reproduction commands

From a fresh checkout containing this note, prepare the two implementations and build them on a compute node. The paired runner reads its binary paths from the environment. It records the node list, SHA-256 and evaluator output for each arm under `obj/validation/prompt-copy-runs/$SLURM_JOB_ID/`.

```bash
mkdir -p obj/validation
git worktree add --detach obj/validation/prompt-copy-baseline 3057fbc
git worktree add --detach obj/validation/prompt-copy-experiment 18d9bd0
for tree in obj/validation/prompt-copy-{baseline,experiment}; do
    squeue -p mc
    squeue --me -p mc
    srun -p mc -N1 -n1 -c6 -t 00:02:00 make -j6 -C "$tree"
done
export PROMPT_COPY_CONTROL="$PWD/obj/validation/prompt-copy-baseline/main"
export PROMPT_COPY_BINARY="$PWD/obj/validation/prompt-copy-experiment/main"
squeue -p mc
squeue --me -p mc
salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 00:02:00 \
    bash docs/validation/prompt-copy-pair.sh 42/greedy 42/copy
```

Reverse the two arguments for the opposite order and substitute each remaining seed. The `off` and `copy` modes run the experimental binary with `MC_PROMPT_COPY=0` and `2` respectively. Set `PROMPT_COPY_TRACE=1` for the diagnostic comparison. To reproduce the synthetic check, run `bash docs/validation/check-prompt-copy.sh` from the built experiment checkout inside a one-node allocation with one GPU and four CPUs. [Paired runner](validation/prompt-copy-pair.sh)
