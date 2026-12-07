# Constructor capture at the release's existing graph widths

**Prediction recorded before implementation, December 8.** Release host trace 111431 (seed 42, 1,024 requests, eight GPUs, caps 16/16) contains 31 first uses of a graph across worker/width pairs and 1,088 subsequent uses at those same pairs. Compared to each worker's steady median for that width, the first uses added 106.39 ms of summed worker time, or 0.760 ms directly to priority-weighted E2E. Width 16 accounts for 0.606 ms. The host span from decoder-layer submission to the start of token-ID read contributes 0.813 ms by the same calculation. Actual routes and contexts vary, so these spans estimate removable work. Their difference reflects other parts of the forward. Queue relief is unmeasured. [Width breakdown](cold-exposure.tsv) · [Analysis](cold-exposure.py)

Move graph recording and instantiation to model construction for existing eligible widths (1, 2, 4, 8 and the configured cap up to 32). Retain the current single-row, layer-count and maximum-context checks, plus invocation-local FIFO, current hidden rows and freshly uploaded KV metadata. Constructor capture executes zero graph replays. Estimate roughly 0.5–1.0 ms direct E2E improvement over the combined projection candidate if the observed first-use difference recurs. Reject if graph/eager choices change, repeated invocations yield unequal logits, or uninstrumented E2E fails to improve in both orders. The official row-400 anomaly remains open.

## Candidate and controlled checks

The [patch](cold.patch) adds pre-recording to the [combined projection candidate](../dec7-prefill/combo.md). The original eligibility function and the complete production forward path are byte-identical to that candidate. A fresh patch application reproduced all 14 source/header/build/launcher files. The model borrows its prepared graph state for a matching cap. A changed cap or an already active borrower falls back to invocation-local lazy capture. Each invocation creates fresh request, prefix and transfer state.

| Identity | SHA-256 |
| --- | --- |
| Combined projection executable | `91fabba071420deeb366a51288d8b51f5ce0b5251fd1420a3962fdc4b76388b7` |
| Constructor-capture executable | `265b624e647ebb4b07e8c4f81d6d42ee6150c1505d0e5402f7a9fc7b48af5a88` |
| Source patch on the combined candidate | `568e1cee8954c1dbc7c3c69745e4f3ffa4a3cb61b656451ae00b970e2d7de6a2` |

Job 139294 on one RTX 3090 (b3) recorded five graphs with 2,560 kernel nodes and zero pre-inference launches. The [reentry fixture](cold-check.py) ran eight synthetic invocations on one model, poisoning graph hidden rows, metadata and scratch before each invocation. All 64 forwards made identical choices in the two arms (29 graph launches, 35 eager forwards). Cases included unsupported widths, an eligible width at context 64 reverting to eager at 65, EOS, cap 16 changing to 3 and back, and repeated calls after unrelated prompts. First-wave prefix restores were zero in every invocation. Both arms returned identical token sequences and per-request logit fingerprints for all 57 requests. The complete stream of 14,621,184 FP32 logits, including EOS padding, had SHA-256 `269cbb17ea3b5c284c1975c1dd9bb9150d59efa753eea87ee2f5c81d0ebd6190` in both arms.

To repeat, apply the patch to a fresh copy of the combined model at `obj/validation/dec7/combo-cold`, leaving its control at `obj/validation/dec7/combo`. Build both with `make` on a compute node. From the repository root, run the following inside a single-GPU Slurm allocation. The named pipes stream all raw logits into the digests without storing bulk output files.

```sh
d=obj/validation/dec7/combo-cold
python3 -B docs/validation/dec7-trace/cold-check.py "$d"
bash "$d/reentry.sh"
```

The normal evaluator on one GPU also passed with seed 42 and one measured request. Job 139303 reported 0/1 mismatches and the same maximum absolute logit error (0.000255585) with warm-up off and with the evaluator's three 1,024-request warm-ups enabled. The measured weighted E2E values were 45.699 and 42.890 ms respectively; these single-request checks establish correctness only. Job 139294 separately passed the original lazy combo at 0/64, then its allocation was cancelled during the constructor candidate's validation. That incomplete 64-request arm provides no validation result.
