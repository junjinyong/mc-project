# Host-only capture of online request histories

The release returned token 306 in place of 450 for public input 400 in official job 139248. Full route and logit instrumentation had yet to capture a wrong token, and the [553 controlled schedules](../dec7-shapes/README.md) returned 450. This diagnostic captures an online schedule in preallocated host memory, then writes it after inference at process exit. For every request it records the input tokens on rank 0 and on the worker, its initial or refill wave, its slot, the cached prefix length and source prompt, and the generated tokens on the worker and at submission.

Build 139286 linked the frozen release evaluator, layer, tensor and loader objects. Comparing the 80 64-bit SASS words in the model object's only CUDA kernel confirmed byte equality. The recorder adds no device operations or synchronization, reads no logits and changes no routing or mathematical operation. Host copies can still perturb the arrival schedule.

| Identity | SHA-256 |
| --- | --- |
| Release executable | `da77282c78d5c0c20597f63c2ed53eb5d7e6e23f7c753d2ddee4eef051c50566` |
| Host-only recorder | `4aa03175d7b6dff88fa1956de2a05e813f85071585b5be4754eaf6e185b7ecac` |
| Serialized SASS instruction and control words | `61ba859a152f2ea5dc2babc02d7771d5d69059d90d44ae025be440ea6e90ec0d` |

The [offline checker](check.py) joins all eight worker histories to rank-0 assignments, compares submissions with the worker output and the course reference, and verifies that each reused prefix came from an earlier batch on the same worker. On a divergent run it exports plans for the [existing detailed replay](../dec7-trace/run.sh).

## Observed histories

Job 139301 ran three fresh 1,024-request evaluations with seed 1352393831, eight GPUs on b5/b6, 16/16 caps, FIFO prefix caching and warm-up off. All 3,072 official outputs passed with zero mismatches. Worker outputs, rank-0 submissions and reference token sequences agreed for every request. The recorder's weighted latencies include the host observation work.

| Trial | Weighted E2E (ms) | Worker batches | Refill requests | Prefix restores | Row 400 phase and shape | Restored prefix source |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 104.268971 | 174 | 176 | 1,010 | Refill, 12 requests, 143 rows | 1 token from public row 891 |
| 2 | 102.841650 | 173 | 242 | 1,008 | Initial, 9 requests, 134 rows | 2 tokens from public row 630 |
| 3 | 103.879590 | 169 | 213 | 1,009 | Initial, 8 requests, 110 rows | 1 token from public row 602 |

Each actual history returned 450 for row 400. The corresponding source prompts were themselves computed in 20-, 166- and 30-row forwards. Trial 2's source had previously restored one token from row 602. The capture bound was three runs and replay was conditional on a mismatch, so the experiment ended at 00:14 KST with the earlier official divergence still unexplained. The retained host-only histories occupy about 1.3 MiB.

## Reproduction

```bash
squeue -p mc
squeue --me -p mc
mkdir -p obj/validation/dec7/host
sbatch -p mc -N1 -n1 -c3 -t 2:00 -o obj/validation/dec7/host/build-%j.out \
    docs/validation/dec7-host/build.sh
# After the isolated build completes, use available exclusive nodes.
sbatch -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 \
    -o obj/validation/dec7/host/%j.out docs/validation/dec7-host/run.sh 1352393831 3
```
