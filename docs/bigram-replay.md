# Request-local bigram draft accuracy

On 256 distinct prompts from seed 42, a one-token bigram draft was correct on **359 of 560 proposals (64.1%)** in a sequential replay. The predictor looks for the most recent earlier occurrence of the current token in the same prompt and its confirmed continuation. It proposes the token that followed that occurrence and abstains if there is none. A most-frequent-successor policy with recency as the tie-breaker had identical aggregate counts.

Only one earlier model output remained on disk. Slurm job 100927 collected a sample using frozen `3057fbc`, one RTX 3090, caps 16/16, validation on and warm-up off. All 256 requests generated eight tokens and passed validation. The analysis matched each output to the prompt using its original input index. It scored guesses against the target model's generated tokens. Reference answers were used only by the stock validator.

| Positions scored | Opportunities | Proposals | Coverage | Correct | Correct per proposal | Correct per opportunity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Each token after prefill, 2–8 | 1,792 | 994 | 55.5% | 630 | 63.4% | 35.2% |
| Each position that can yield a bonus, 2–7 | 1,536 | 871 | 56.7% | 558 | 64.1% | 36.3% |
| Eligible positions reached in sequential replay | 1,225 | 560 | 45.7% | 359 | 64.1% | 29.3% |

Prefill supplies token 1. On a hit, the replay commits both the verified token and the following target token, subject to EOS and the generation limit. On a miss or an abstention it commits one target token. The final slot uses an ordinary decode step. **354 of the 359 successful proposals** matched a token pair that already appeared adjacent in the original prompt.

Across requests, the replay took **1,433 decode steps versus 1,792** in the original traces, a **20.0% reduction**. Of the 256 requests, 196 saved at least one step. The 1,433 comprise 873 ordinary steps and 560 two-position verifications. Assuming constant ordinary step time and negligible lookup cost on abstention, the break-even cost of a proposal including verification is `(1792 − 873) / 560 = 1.641` times an ordinary step. This counts request-level work. GPU batch composition, CUDA Graph coverage, logit transfers and queueing determine actual weighted latency. The verifier's runtime and its eight-GPU E2E are unmeasured. The specification asks students to clarify ambiguous changes to model or program logic. [Project, p. 29](2026MC-Fall-Project.pdf#page=29)

## Longer drafts

The same 256 saved outputs support a replay at every feasible width. Width is the maximum number of target positions in one pass, including the correction or bonus position. For a three-position pass the bigram proposes up to two tokens. Each candidate conditions on the already confirmed history and the guesses earlier in this block. Drafting stops on abstention, a proposed EOS or the remaining output budget. The target commits the matching prefix and its own next token, stopping at EOS. The count of target positions includes rows spent on rejected guesses.

| Maximum positions | Draft tokens | Passes across requests | Mean passes per request | Fewer passes vs. ordinary decode | Target positions processed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1,792 | 7.00 | 0.0% | 1,792 |
| 2 | 1 | 1,433 | 5.60 | 20.0% | 1,993 |
| 3 | 2 | 1,337 | 5.22 | 25.4% | 2,224 |
| 4 | 3 | 1,278 | 4.99 | 28.7% | 2,369 |
| 5 | 4 | 1,261 | 4.93 | 29.6% | 2,555 |
| 6 | 5 | 1,244 | 4.86 | 30.6% | 2,710 |
| 7 | 6 | 1,234 | 4.82 | 31.1% | 2,768 |

At cap 3, the predictor issued two guesses in 416 passes. The first matched in 259, and both matched in 172 (41.3% of the 416). Conditional on the first match, the second matched 66.4% of the time. At cap 4, the predictor issued three guesses in 296 passes. The first two matched in 129 and all three matched in 93 (31.4% of the 296). The conditional third-token match rate was 72.1%. Each denominator uses full-width proposals from that cap's own replay.

Moving from cap 2 to 3 saved 96 passes while adding 231 target positions. In a sum of per-request service costs, cap 3 breaks even if its average time per pass across the actual mix of widths grows by 7.18% (`1433 / 1337 − 1`). The corresponding allowance for cap 4 over cap 3 is 4.62%. From cap 4 all the way to cap 7, the remaining saving was 44 passes for 399 extra target positions. The data support timing caps 3 and 4 before prioritizing longer drafts. These are offline counts for seed 42. Batched GPU time and priority-weighted latency require an online measurement.

## What the draft reuses

The prefix cache restores the K/V of identical leading prompt tokens from a completed request on the same GPU. In matched eight-GPU runs at caps 16/16, FIFO reduced weighted E2E by **5.986 ms** relative to disabling the cache. Exact LRU reduced it by **5.466 ms** on the same runs. Seeds 42, 73 and 1352393831 each had two comparisons per policy with 1,024 requests and zero mismatches. FIFO is the production default. Among the 1,024 public inputs, no complete prompt equals or prefixes another. Even requests that share a prompt beginning have diverged by decode. A token span copied later in a request therefore needs fresh K/V and target logits at that position. [Cache measurements](latency-round-three.md#prefix-implementation-and-replacement-policy) · [Cache implementation](../src/model.cu)

The following controls use the same 256 outputs and the same verification and commit rules. Each draft sees only its own request. The prompt-span control finds the latest occurrence of the current token with a successor in the original prompt and copies up to two contiguous tokens. The generated-only control applies the bigram rule to tokens generated so far. It discards the prompt before looking for a successor.

| Candidate source, up to two guesses | Accepted guesses | Decode passes summed over requests | Target positions evaluated |
| --- | ---: | ---: | ---: |
| Ordinary decode | 0 | 1,792 | 1,792 |
| Bigram over prompt and generated history | 455 | 1,337 | 2,224 |
| Contiguous copy from the prompt | 455 | 1,337 | 2,219 |
| Bigram over generated history alone | 8 | 1,784 | 1,809 |

Prompt copying and the full bigram took the same number of passes on **246/256** individual requests. At one guess, the bigram got 359 proposals right. In 354 cases the adjacent pair already appeared in the original prompt. In the other five it had appeared in the confirmed history. For **215/359** hits, the three-token sequence ending with the accepted token was new to the request. The familiar pair worked after a different preceding token. Of 1,225 eligible positions reached in this replay, 853 had a target pair never previously seen in the request, beyond the reach of this predictor.

At two guesses, 169 of the 172 fully accepted two-token proposals occurred as contiguous three-token spans in the prompt, including the anchor token. Only two of the 172 spans were new to the history available when the block began. The replay supports prompt copying at new positions as the source of most saved passes. The full bigram trimmed **25.4%** of serial request-level passes while evaluating **24.1%** more target positions. The GPU must produce logits for verification and discard K/V beyond a rejection. [Target forward](../src/model.cu)

## Course ruling and online comparison

As of November 26, 2026, eligibility of the two-token prompt-copy experiment remains unconfirmed. Page 35 recommends batching multiple inputs and using KV caches. Page 29 prohibits changes to program logic and alternative algorithms that produce the same output, and directs ambiguous cases to the TA. The open question is whether verifying up to two provisional positions within one request in a single causal forward, then advancing by a variable count, is permitted. All committed tokens and full logits would come from the original model inside the timed run. No course-staff ruling on this case was available in the reviewed materials. [Project rules, p. 29](2026MC-Fall-Project.pdf#page=29) · [Optimization examples, p. 35](2026MC-Fall-Project.pdf#page=35)

If permitted, compare ordinary greedy decode with prompt copying as the sole change. Keep FIFO on in both arms, use 1,024 requests, two nodes with four GPUs each, caps 16/16, validation on and warm-up off. Compare the same seed on the same exclusive nodes in both run orders, recording weighted E2E and mismatches. The frozen FIFO control previously measured 136.633 ms on seed 42 with zero mismatches. The paired difference awaits an online trial. [Frozen control ledger](validation/round-three/frozen.tsv)

## Progress within a batch

Verification can use a different number of positions for each request. For example, two candidates for A and no candidate for B require four packed target rows. A can commit three output tokens while B commits one. The next pass uses each request's own committed KV position. Rows beyond a rejected candidate still cost work in the verification pass and must be discarded. The number of successful guesses becomes known only after verification.

At cap 3, 60 of the 256 sampled requests needed all seven decode passes. For a fixed group of 16 drawn uniformly without replacement, the probability of including at least one such request is `1 − C(196, 16) / C(256, 16) = 98.80%`. With independent progress, faster members can finish early even when the final member needs round seven.

To isolate the cost of leaving slots empty, consider one worker with 16 slots, all 256 requests past prefill and ready, and equal-duration decode rounds. Across 256 random permutations, fixed groups with individual progress took **111.80 rounds** on average. Filling each free slot at the next round from the head of the same queue took **86.99 rounds**. Ordinary decode took 112 rounds under either policy. Neither scheduler uses future hit counts to choose the next request. Real arrivals, mixed prefill, priority, MPI and the varying cost of processing more target rows remain outside this model. [Iteration-level scheduling in Orca](https://www.usenix.org/conference/osdi22/presentation/yu)

The production worker already packs variable-length inputs, tracks each request's KV position, and returns individual results at EOS or the eight-token limit. It dispatches ready requests by priority and then prompt length. Only batches that start below the cap can admit one refill after two forwards. Implementing speculative verification would also require logits at each verified position and a way to discard the rejected KV suffix. [Packed forward and output head](../src/model.cu) · [Per-request cache metadata](../src/layer.cu)

## Reproduce

Replay the retained 11,284-byte transcript on the login node. It contains the evaluator header, generated token IDs and input-index trailer. The collection pipe discarded FP32 logits as the unmodified evaluator wrote them. The transcript SHA-256 is `65a68bbb899c8b6b43658bf6c35b39765f93ffdc85cc3a00a3cce246b528d943`.

```sh
python3 docs/validation/bigram-replay.py obj/validation/bigram/seed42-hjaW0c/tokens.compact
python3 docs/validation/bigram-replay.py --width-sweep obj/validation/bigram/seed42-hjaW0c/tokens.compact
python3 docs/validation/bigram-replay.py --batch-slots 16 obj/validation/bigram/seed42-hjaW0c/tokens.compact
python3 docs/validation/bigram-replay.py --source-comparison obj/validation/bigram/seed42-hjaW0c/tokens.compact
```

The same script accepts a standard indexed evaluator output. To regenerate a 256-request sample on a fresh checkout, build the frozen implementation on a compute node, then use the launcher from the login node.

```sh
mkdir -p obj/validation/bigram
NODES=1 GPUS_PER_NODE=1 ./run.sh -n 256 -v --seed 42 -o obj/validation/bigram/sample.bin
python3 docs/validation/bigram-replay.py obj/validation/bigram/sample.bin
```
