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

## Reproduce

Replay the retained 11,284-byte transcript on the login node. It contains the evaluator header, generated token IDs and input-index trailer. The collection pipe discarded FP32 logits as the unmodified evaluator wrote them. The transcript SHA-256 is `65a68bbb899c8b6b43658bf6c35b39765f93ffdc85cc3a00a3cce246b528d943`.

```sh
python3 docs/validation/bigram-replay.py obj/validation/bigram/seed42-hjaW0c/tokens.compact
```

The same script accepts a standard indexed evaluator output. To regenerate a 256-request sample on a fresh checkout, build the frozen implementation on a compute node, then use the launcher from the login node.

```sh
mkdir -p obj/validation/bigram
NODES=1 GPUS_PER_NODE=1 ./run.sh -n 256 -v --seed 42 -o obj/validation/bigram/sample.bin
python3 docs/validation/bigram-replay.py obj/validation/bigram/sample.bin
```
