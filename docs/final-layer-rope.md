# Last-layer row selection and rotary lookup

On November 26, 2026, we tested two TA-permitted changes independently against the frozen model at `3057fbc`. Both use the existing FIFO prefix cache. The hypotheses were that full-row reads would stay coalesced when selecting the final layer's output rows, and that a shared rotary table would save repeated trigonometry. The decisive test for each was a repeatable improvement in the unprofiled eight-GPU weighted E2E.

## What the GPU measurements show

**Final layer.** Job 101350 profiled the current control with CUDA events on one GPU, seed 73, 256 requests, with zero mismatches. In a 298-row prefill for 16 requests, the final layer's post-attention residual, normalization and MoE took 0.439 ms. The following gather interval, including index handling, took 0.015 ms. For a mixed 23-row, seven-request batch these intervals took 0.246 and 0.015 ms. The earlier Nsight capture measured 2.5 µs in the gather kernel itself for 341 source rows and 16 outputs. [Earlier capture](inference-experiments.md#november-26-course-qa)

The candidate folds row selection into the existing residual and normalization kernel. Each block reads one selected row of 4,096 adjacent floats from each of the hidden and attention-update tensors. Adjacent lanes read adjacent columns. It writes a compact residual and normalized input for the MoE. The indices can jump between rows. The candidate keeps all attention and K/V work, and every pure decode row. [Candidate source](https://github.com/junjinyong/mc-project/commit/c772395)

On one RTX 3090 we timed the full final decoder layer through output selection, alternating dense and compact execution on identical synthetic hidden states and real layer-32 weights. The table gives the median after two warm-up rounds and ten measured rounds per arm. Every retained hidden value agreed within an absolute plus relative tolerance of 2e-5.

| Input rows | Output rows | Dense layer, ms | Compact layer, ms | Saved per forward, ms |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 7 | 0.3818 | 0.2972 | 0.0846 |
| 298 | 16 | 1.1178 | 0.8957 | 0.2221 |

**Rotary table.** The candidate builds a 2 MiB FP32 table on each GPU at construction. All layers share it. A block selects the absolute position and adjacent lanes read consecutive sine/cosine pairs. Each lookup still feeds the same query rotation and K/V writes. An isolated warm-cache benchmark used positions spread over 0–38 and timed 100 consecutive launches per sample. The medians over ten measured samples were 2.811 → 2.811 µs at one row, 2.764 → 2.775 µs at 16 rows, and 6.543 → 5.975 µs at 257 rows. [Candidate source](https://github.com/junjinyong/mc-project/commit/69aaa7c)

## Evaluator comparison

Each row averages two mirrored launch orders on the same seed. Within each triplet all three arms used the same two exclusive nodes, eight GPUs, 16/16 caps, FIFO, validation on and warm-up off. All timings are unprofiled, with 1,024 requests per run. Each arm had zero mismatches in 6,144 requests. [Per-run latency, order, job and binary SHA-256](validation/final-layer-rope.tsv)

| Seed | Control, ms | Final rows, ms | RoPE table, ms |
| --- | ---: | ---: | ---: |
| 42 | 134.693 | 139.143 | 139.126 |
| 73 | 133.701 | 132.046 | 133.762 |
| 1352393831 | 132.113 | 135.570 | 132.757 |
| Mean | 133.502 | 135.586 | 135.215 |

Row compaction changed mean weighted E2E by +2.084 ms and won 3 of six comparisons. The rotary table changed it by +1.712 ms and won 1 of six. The isolated layer saving is real, but it affects only the last layer on forwards with surplus rows. The across-run variation is larger than this saving. The production model was retained. The candidate revisions are tagged `archive/final-layer-rows` and `archive/rope-table-ab`.

## Reproduction

From the repository root, build each revision once on a Slurm compute node and register the snapshots with the existing matched-run launcher. Use fresh labels on a new checkout.

```bash
squeue -p mc
squeue --me -p mc
bench=docs/validation/benchmark.py
python3 "$bench" build fifo-check-base 950429f
python3 "$bench" build fifo-check-rows c772395
python3 "$bench" build fifo-check-rope 69aaa7c
r=obj/validation/round-three
mkdir -p "$r"
for label in fifo-check-base fifo-check-rows fifo-check-rope; do
    ln -s "$PWD/obj/benchmarks/builds/$label" "$r/$label"
done
salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
    bash docs/validation/round-three-run.sh 73/fifo-check-base 73/fifo-check-rows 73/fifo-check-rope
```

Repeat each seed in the orders in the ledger. The control at `950429f` has the same inference sources as `3057fbc`. CPU fixture comparisons passed for norm, MoE, packed decoder and cached decoder on both candidate builds. The full evaluator additionally exercised final-layer row selection in the online model.
