# Nine inference experiments on RTX 3090

Start from `4adcac6`, caps 16/16, eight GPU workers, validation enabled, warm-up disabled. Compare the evaluator's uninstrumented weighted arrival-to-submit latency at 1,024 requests. Positive differences mean faster. Average repeats within each seed. The original five-seed mean was 144.765 ms with zero mismatches. Use seeds 42, 73 and 1352393831 for development.

## Hypotheses before implementation

| Experiment | Evidence and prediction | Discriminating observation |
| --- | --- | --- |
| 1. Prefix FIFO | The isolated prefix probe restored 14% of prefill rows and saved 4.8 ms on each of two seeds. Carry only exact leading KV from completed requests within this invocation. | Reject if output changes or if fewer prefill rows fail to reduce matched E2E. |
| 2. Q/O issue efficiency | Tensor activity was 29–31% on 241-row prefill even with full tiles. Distinguish outstanding memory dependencies from short accumulator chains, low warp supply and instruction overhead. | Compare eligible, issuing and resident warps, stalls, instruction mix and L1/L2/DRAM alongside an isolated change on matching shapes. |
| 3. FP32 Q/O | Two compensated TC products have a useful arithmetic ceiling close to FP32. A directly tiled FP32 projection can avoid input splitting, output reductions and extra launches, but increases weight bytes. | Compare kernel and complete projection times including packing, accuracy and unprofiled latency. |
| 4. Small experts | Underfilled 16-row tiles may waste traffic or expose latency for 1–4 requests. Their full-workload contribution and actual bandwidth determine the addressable time. | Profile those shapes before implementing, then compare useful throughput and E2E. |
| 5. Continuous admission | Eight busy workers leave urgent arrivals waiting through a batch. Allow a worker to admit arrivals at a decode boundary. | Measure time gained by new requests and added service for incumbents, including extra communication. |
| 6. Adaptive cap | Full batches have longer service, while a global cap of 12 raises wait. Use a smaller urgent batch only under selected observed queue conditions. | Compare the two weighted intervals and full E2E with continuous admission disabled. |
| 7. Expert bytes | Current gate/up reads essentially the weight and input footprint at 843 GB/s. A denser representation must pay for its decode cost. Previous common-value compression regressed. | Measure traffic, instruction overhead, time and output on the same shapes. |
| 8a. Fusion | Use Systems to select adjacent operations exposing a launch or an intermediate read/write. | Verify both eliminated traffic/launches and weighted E2E. |
| 8b. Attention | Seven short decode passes took 1.86 ms of attention in a full worker batch. Locate wasted work for actual cache lengths. | Measure exact outputs and whether a faster short path moves E2E. |
| 8c. GPU roles | Urgent service can be shortened by reserving dispatch capacity, but capacity lost during bursts can dominate. The exposed result return was 1.3–1.6 ms. Compare real roles and independent-worker dispatch. | Measure utilization, communication, urgent delay and total weighted latency. |
| 9. LRU | FIFO already hits on 99.2% of requests. LRU needs to recover longer prefixes, enough to offset replacement overhead. | Replay identical worker batches with completion barriers, then compare FIFO and LRU online. |

[Prefix and Q/O discovery](optimization-discovery.md) · [Worker timing](worker-profile.md) · [Expert traffic](expert-traffic.md) · [Baseline evaluation](latency-round-two.md)

## Prefix implementation and replacement policy

The production launcher enables 64 completed short prompts per worker with FIFO replacement. `MC_PREFIX_CACHE=off` and `lru` select controls in the same binary. Each invocation owns its own history. Copying the saved K/V rows in one grid retains the absolute positions and leaves the last row for the language head. Longer prompts, oversized packed forwards and the CPU path use the complete input.

| Control minus candidate, ms | Seed 42 | Seed 73 | Seed 1352393831 | Equal-seed mean |
| --- | ---: | ---: | ---: | ---: |
| Off minus FIFO | +6.898 | +5.443 | +5.616 | **+5.986** |
| FIFO minus LRU | +0.276 | +0.130 | −1.963 | **−0.519** |

Jobs 100722/100732, 100723/100735 and 100730/100738 ran both orders within each seed, with identical binary `e73cb7d9` and zero mismatches in all 18 evaluations. LRU changed direction between repeats. Job 100719 separately tested the FIFO-only implementation before the LRU option was added. Job 100726 and the first normal-launcher attempt 100744 lost their allocations before validation finished. The normal launcher repeat (100750) scored **140.597 ms** on seed 42 with 0/1,024 mismatches. [Evaluator ledger](validation/round-three/evaluator.tsv)

The independent replay used the public token IDs, arrival order, priorities and worker assignments from job 100716. Entries become visible only after the worker's previous batch completes. Touch the oldest matching entry in current replacement order if several entries tie. Both policies hit on 1,016 requests for all three seeds. FIFO/LRU restored 2,722/2,722, 2,730/2,714 and 2,801/2,743 out of 19,803 rows. Gross extra/lost by LRU was 43/43, 39/55 and 39/97. Cache maintenance did not produce a repeatable additional latency improvement. Retain FIFO. [Replay by priority and prefix length](validation/round-three/prefix-replay.txt) · [Replay implementation](validation/replay-round-three.py)

The fixture checked exact K/V content for empty and full matches, a different suffix, one matching token, an isolated matching suffix, FIFO/LRU eviction, a single-token prompt, the 32/33-token limit, fallback, forced early EOS and fresh history on three consecutive inference calls. The differential used the real model for all logits and a diagnostic sampling override for its EOS case only. Maximum normalized logit differences were 0.00001466 (FIFO) and 0.00001170 (LRU). The cached decoder, packed decoder and short/long window tests passed. Job 100727 ran both suites. The full evaluator used unmodified sampling.

Reproduce the policy contrast using the working sources from this milestone in `obj/validation/round-three/prefix`, built with `make -j6` on one compute node. Run `bash docs/validation/round-three-series.sh '42/off 42/fifo 42/lru' '42/lru 42/fifo 42/off'` from the login node, and similarly for the remaining development seeds. Run `bash docs/validation/round-three/check-prefix.sh` inside a single-node GPU allocation for the differential. Use the normal launcher from the login node with `./run.sh -v -n 1024 --seed 42 -o /dev/null`.
