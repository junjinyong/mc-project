# Plain combined release, seed 42 host phases

The December 8 host trace measured **102.422 → 102.061 ms** of evaluator Weighted E2E in job 139347. The original `52a4a54` tracer ran first, then the plain combination of the narrow-row O reduction and shared prefill Q/K/V. Both arms used the same exclusive b5/b6 nodes, eight GPUs, 1,024 requests, caps 16/16, FIFO, warm-up off, and scored 0/1,024 mismatches. The uninstrumented ten-pair mean for these implementations was **102.531 → 100.360 ms**. Use the trace below to locate time within requests. [Official observations](../dec7-scores.tsv) · [All traced phase values](release-phases.tsv)

| Priority-weighted mean, ms | Assignment | Pure prefill | Mixed | Pure decode | Other | Traced E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, all | 20.224 | 18.877 | 6.288 | 51.701 | 5.332 | 102.422 |
| Combined, all | 20.702 | 18.324 | 7.024 | 50.436 | 5.575 | 102.061 |
| Change, all | +0.478 | −0.553 | +0.736 | −1.265 | +0.243 | −0.360 |
| Change, burst (656 requests) | +0.463 | −1.237 | +1.522 | −1.119 | +0.602 | +0.231 |
| Change, lull (368 requests) | +0.504 | +0.702 | −0.707 | −1.531 | −0.415 | −1.446 |

Burst E2E was 120.838 → 121.069 ms, lull 68.637 → 67.192 ms, and priority ≥5 requests 88.896 → 86.568 ms. Both cohorts spent less time in pure decode. In bursts, added mixed-forward and assignment time absorbed the joint pure-prefill and pure-decode saving. These are per-request wall-clock exposures in two independently scheduled, instrumented runs. The decomposition depends on which requests shared a forward. This single trace cannot assign the entire official gain to individual kernels.

## Reproduction

Use the [existing host instrumentation](../seed42-phases/prepare.py) with the verified plain-combo sources, the retained original trace binary from job 111431, and the [sequential comparison driver](../decode-first/compare.sh). Build job 139343 used six CPU cores on b3. The original and combined trace binary SHA-256 values were `4e236e54cbc0683b69de04cc0d34bf58f98e761eacab5851ec91a985bb8ca28a` and `2a894a7c2e1dded137e3c000b8b04528d08688842a8222eabcd3688b5648cce6`.

```bash
d="$PWD/obj/validation/dec7/phases-repro"
mkdir -p "$d/baseline" "$d/combo"
cp -pr obj/validation/dec7/combo/{Makefile,src,include} "$d/combo/"
python3 -B docs/validation/seed42-phases/prepare.py "$d/combo"
ln -s "$PWD/obj/validation/goal-cycle/trace-111431/candidate/main" "$d/baseline/main"
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 -t 1:00 make -C "$d/combo" -j6
export MC_COMPARE_BIN_ROOT="$d" MC_COMPARE_ROOT="$d/runs"
job=$(sbatch --parsable -p mc -N2 --ntasks-per-node=4 --gres=gpu:4 --exclusive -t 2:00 \
    -o "$d/%j.log" docs/validation/decode-first/compare.sh 42/baseline 42/combo)
# After this allocation finishes:
python3 -B docs/validation/goal-cycle/trace.py 42 "$d/runs/$job"
```

The [analysis](../goal-cycle/trace.py) weights each request by its evaluator priority within its arrival cohort. Assignment spans scheduled arrival to worker dispatch. Prefill, mixed and decode classify forwards according to the participating requests with fresh prompts. Other includes handoff, result submission and worker gaps. Both arms measured zero peer-only prefill exposure. The phase sum reconstructed from host timestamps agreed with evaluator E2E to within 0.001 ms.
