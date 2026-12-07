# Release first-token shape sweep

Job 139248 returned token 306 in place of 450 for public input row 400, step zero, on the release executable. Job 139275 used its frozen model objects on one RTX 3090 on b3. Every one of **553/553 schedules produced token 450**. Across the returned 32,064-element FP32 rows, 338 distinct fingerprints appeared. The winning margin over 306 ranged from 0.08238220 to 0.08239746. The original official error remains unexplained by the tested producer and consumer widths. [Earlier 77-case fixture](../goal-gpu/prefill-margin.md)

| Schedule family | Cases | Distinct first-logit fingerprints |
| --- | ---: | ---: |
| Cold target alone | 1 | 1 |
| All 256 producer × consumer tile-count pairs from 1 to 16 with one restored KV position | 256 | 163 |
| Consumer tile counts 1–38, varied producer widths and 0–3 restored positions | 152 | 92 |
| 0–15 restored positions across six prefill widths | 96 | 76 |
| 0–15 restored positions and three actual late-arrival decode contexts | 48 | 44 |

A tile contains up to 16 packed token rows. Consumer sizes spanned 13–601 actual rows and 332 distinct widths. Each schedule starts an empty FIFO, generates generic synthetic sibling prompts and runs the production one-rank scheduler. Prefix producers shared precisely the specified number of initial target tokens. The 48 mixed cases admitted the target through the ordinary refill after two worker forwards while one, four or eight sibling sequences continued from prompts of length one, 19 or 37, respectively. Every ongoing sibling reached its three-token limit. Only the first returned target logits entered the fingerprint and top-token checks.

The sweep used the unmodified model, layer, tensor and loader objects from release executable SHA-256 `da77282c78d5c0c20597f63c2ed53eb5d7e6e23f7c753d2ddee4eef051c50566`. Its linked [fixture](sweep.cpp) SHA-256 was `0ad275216c4152b1978d7f1f85be87f820703e3c3fa63f91e05aa18556c891ee`. The [driver](run.sh) accepts any public input row and uses the cold singleton's first token as the comparison reference. An observed divergence triggers an immediate same-case repeat and a prepared-graph comparison. This run completed the release sweep in one allocation with no trigger. The experiment constraints cover constructed sibling content and one MPI rank.

```bash
mkdir -p obj/validation/dec7/shapes
squeue -p mc
squeue --me -p mc
sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 -J mc-shapes \
    -o obj/validation/dec7/shapes/%j.log docs/validation/dec7-shapes/run.sh 400
```
