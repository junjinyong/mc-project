# CUDA Graph construction and invocation boundaries

## Source and rules

The course permits CUDA Graphs, constructor-time preparation independent of request data, and exact reuse of KV computed within one timed workload. Warm-up inference results cannot enter an evaluated invocation. The isolated graph candidate constructs a graph for each width from 1 to the smaller of the configured cap and 16. It records all 32 decoder layers on a private nonblocking CUDA stream and instantiates the resulting kernel graph. Each MPI process binds its own local GPU before constructing weights and graph storage. Captured arguments point to model-lifetime weights, hidden storage, a row metadata buffer, and scratch. The constructor receives no tokens, cache contents or online schedule. Replays occur only inside a forward called from `generate_decode`.

Each invocation creates a new request/KV history and transfer state. The forward gathers fresh embeddings on the default stream, calculates all 32 layers' metadata from the new requests, and uploads that complete table before replaying on the default stream. Dynamic KV addresses are read from the freshly uploaded table. Eager execution handles longer contexts (over 64) and unsupported widths. A configured cap between 17 and 32 may lazily record its exact width on first use. The course driver sets the cap before construction and calls each rank's model sequentially, including when it enables three warm-up invocations.

## Reentry fixture

The one-GPU fixture calls the actual model entry point five times on one constructed instance in order A, B, C, A, B. Synthetic arrivals have distinct prompts, 3/16/5 requests, and 4–5/4–5/61–62 prompt tokens. Case C crosses the graph's 64-position limit during decode. A diagnostic hook forces the first slot to return EOS after two output positions. Before each invocation the graph arm overwrites persistent hidden, row metadata and all 64 MiB of scratch with `0xff`, `0xa5`, `0xff`, `0x5a` or `0xff` respectively. The checker requires no prefix restoration in the first wave, at least one graph replay per invocation, finite full-sized logits and zeroes in unused EOS rows. Temporary copies of model source contain the hooks. Timing from this fixture has no performance meaning.

Job 111305 compared the unmodified b38deb8 numerical kernels against the combined dense12, norm4 and graph preparation candidate. The constructor recorded 16 plans with 8,704 kernel nodes and zero replays before first invocation. The graph arm replayed 7/7/2/7/7 times, versus 6/1/1/6/1 for the release. Both builds returned identical per-request token fingerprints on all 43 requests, and exact full-logit fingerprints on repeated A/B calls within each build. The combined build's FP32 logit fingerprints differed from the release on all 43 requests. This comparison changes the layer norm reduction as well as the graph path.

Run from the repository root after building the two `goal-densenorm` and `goal-dn-graphs` snapshots under `obj/validation/round-four`. On an eligible Slurm allocation, execute the following command. It numerically compares every FP32 result against the same dense and norm kernels with the earlier graph policy, retains hash and scalar summaries, and removes the raw logit files.

```sh
sbatch -p mc -N1 -n1 --cpus-per-task=4 --gres=gpu:1 -t 00:02:00 \
  -o obj/validation/goal-kv/%j.log docs/validation/goal-kv/graph-reentry.sh
```
