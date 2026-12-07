# Online CUDA Graph correctness investigation

On seed 1352393831, an official evaluation of the prepared-graph candidate (job 111383) and a separate evaluation of the lazy-graph release `52a4a54` (job 139248) returned token 306 in place of 450 at public input row 400, output position 0. Both ran on b1/b5. The cause of this error remains open.

## Live runs and matched replay

Seven instrumented prepared-graph evaluations and one lazy-graph evaluation each returned 0/1,024 mismatches. All used the failing seed, two nodes, eight GPUs, batch caps 16/16, FIFO prefix reuse and warm-up off.

- Workers recorded admissions, refills, prefix restores and per-layer expert pairs. Worker and rank-0 checks agreed on the first-logit row checksum, top two logits and generated-sequence hash for all 8,192 requests.
- Jobs 139244 and 139251 replayed two actual prepared-graph admission histories through the lazy release, preserving each worker's refill waves and prior FIFO entries. All 1,551,456 corresponding token/layer expert pairs agreed. All first-row checksums and generated sequences also agreed.
- For row 400, all eight online schedules restored one prefix token and computed the remaining 15 prompt tokens. Each corresponding prompt token and layer selected the same expert pair across schedules. Token 450 led 306 by about 0.0824 every time.
- Across independent schedules, 941–975 first-row checksums differed per comparison. Between two and five requests per comparison changed at least one prefill expert pair. The six affected inputs were rows 446, 536, 606, 646, 1009 and 1012. Every first difference occurred on a freshly computed suffix token. All six requests retained their first output token. [Earliest layer and token position per affected history](prefill-route-differences.tsv)

## Controlled numerical difference

Job 139257 replayed two observed worker histories sequentially on the same GPU with the same lazy-release binary. For public row 646, layer 0, prompt position 6, the two forwards packed 221 and 179 tokens. Both computed that position. The largest absolute change among its 16 raw router logits was 2.09e-7.

| Captured history | Expert 0 raw | Expert 15 raw | Rounded scores (0, 15) | Selected experts |
| --- | ---: | ---: | --- | --- |
| 139247, worker 6, forward 48 | 0.225499958 | 0.245799139 | 0.225, 0.246 | 11, 15 |
| 139242, worker 1, forward 46 | 0.225500032 | 0.245799214 | 0.226, 0.246 | 11, 0 |

The router rounds to a multiple of 0.001 and replaces an incumbent only when another score exceeds it by more than 0.02. Expert 0 crossed the 0.2255 rounding boundary. In the first replay, expert 15 displaced expert 0 as the second choice. In the second, the rounded gap fell to 0.020 and the strict comparator kept expert 0. This proves schedule-sensitive routing for row 646. Both schedules still produced its correct output. No trace captured the wrong token at row 400.

## Reproduction

Prepare isolated release and candidate sources under `obj/validation/dec7/trace/{base,graph}`, instrument each with [prepare.py](prepare.py), then run [build.sh](build.sh) in a Slurm allocation. [series.sh](series.sh) accepts `online:graph:SEED:1` and `replay:base:CAPTURE:1`. [history.py](history.py) reconstructs the routes of restored tokens through their original prefix producers. Indices are zero-based.

The representative retained original capture is `139242-online-graph-1`, with its matched release replay in `139244-replay-base-1`. Reproduce the raw-router comparison in a one-GPU Slurm allocation using the two retained original captures:

```sh
bash docs/validation/dec7-trace/router-scores.sh 139247-online-base-1 139242-online-graph-1 646 0 6
```

The reported input IDs select diagnostic records after inference. The serving path contains no input-specific exceptions. Instrumentation changes scheduling, so use uninstrumented evaluations for score comparisons.
