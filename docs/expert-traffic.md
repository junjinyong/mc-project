# Decode expert weight traffic

On frozen `4adcac6`, the **unprofiled Weighted E2E was 148.350 ms** for seed 73, 1,024 requests, two nodes × four RTX 3090s, caps 16/16, validation on, warm-up off and **0 mismatches** (job 100414). A second run in that allocation recorded expert routing on all eight ranks and scored 147.657 ms with 0 mismatches. Both used the original gate/up kernel. The [preceding Systems profile](worker-profile.md#inside-a-full-decode-batch) attributed 23.568 ms of a full batch's seven decode passes to this kernel family.

## Does gate/up reread much more than the active weights?

For one layer, let **W** be the bytes occupied by both FP16 matrices of each distinct active expert. One expert needs `2 × 448 × 4096 × 2 = 7,340,032 bytes` (7 MiB). Each row selects two distinct experts. With at most 16 rows, each expert fits in one 16-row tile, even if all rows select it. The split-K blocks partition the weight columns. Let **X** be the footprint of the packed input tiles, including padded rows and both FP16 activation components. Each tile occupies `16 × 4096 × 2 × 2 = 262,144 bytes`. W and X count unique data in the current representation. Cache residency can reduce physical DRAM reads.

Nsight Compute measured one complete decode forward in each of three full batches on one GPU. The router recorded the actual row counts for all 16 experts and the emitted tile count, indexed by model layer. The diagnostic read these counts after that same forward. A graph replays layers 0–31 on a single dependency chain, with one gate/up projection per layer. Joining the 32 counter records in execution order gives the per-launch comparison. All 96 launches took one counter pass with unlocked clocks and no cache flushing. Each 128-request evaluator run passed with zero mismatches. [Per-launch measurements](validation/expert-traffic-samples.tsv)

| Seed, full batch, decode step | Active experts per layer (min–max) | Active weight W (MB) | DRAM read R (MB) | R / W | R / (W + X) |
| --- | --- | ---: | ---: | ---: | ---: |
| 73, second, 1 (job 100401) | 6–13 | 2,290.090 | 2,360.636 | 1.0308 | 0.9953 |
| 42, fourth, 5 (job 100408) | 10–15 | 2,994.733 | 3,093.543 | 1.0330 | 0.9974 |
| 73, fifth, 7 (job 100408) | 9–16 | 3,060.793 | 3,161.595 | 1.0329 | 0.9973 |
| **96 launches** | **6–16** | **8,345.616** | **8,615.774** | **1.0324** | **0.9968** |

MB is decimal. The pooled ratio uses sums of bytes. Across individual launches R/W ranged from 1.0264 to 1.0363. Nsight measured 86.15–94.57% of sustained peak DRAM throughput and 274.435 MB of total DRAM writes. The combined read/write rate was 843.2 GB/s, calculated from total bytes and summed kernel durations.

The observed reads closely track a single pass over the active weights and packed inputs. There is little evidence here for material savings from eliminating repeated weight loads within a full-batch gate/up call. The counters cover all addresses in the kernel, so individual weight misses, activation reads and cache effects cannot be distinguished from this aggregate. A different representation or batch composition changes the footprint itself.

## Coverage in the eight-GPU workload

In job 100414, all eight ranks together recorded **987 decode forwards and 7,168 token rows**. The 343 forwards of 16 rows served **76.56% of those token rows**. Across their 10,976 layer calls, there were 12.00 active experts on average, with a range of 4–16. Only four calls used fewer than six experts. These are route counts from the full evaluation. The hardware-counter runs used their own routed requests.

| Live rows | Decode forwards | Mean active experts per layer | Unique gate/up weight MiB per token per layer |
| ---: | ---: | ---: | ---: |
| 1 | 357 | 2.00 | 14.00 |
| 2 | 105 | 3.69 | 12.91 |
| 4 | 42 | 6.07 | 10.63 |
| 8 | 14 | 9.50 | 8.31 |
| 16 | 343 | 12.00 | 5.25 |

The table shows selected sizes. Each active expert occupied exactly one tile at all observed sizes. Smaller batches shared each expert's weights across fewer tokens, increasing the weight footprint per token. Their actual DRAM traffic requires separate counter samples. The [batch-cap experiment](worker-profile.md#is-cap-16-too-large) measured the scheduling trade-off in weighted E2E.

**Next profile.** Dense projections accounted for 15.56 ms in prefill and 16.43 ms across seven decode passes in the earlier Systems capture. Identify the most expensive dense shapes by total GPU time in each phase, then measure their DRAM traffic and Tensor Core utilization. Preserve the current kernel and caps as the control.

## Reproduction

Use the retained uninstrumented executable, or build `4adcac6` using the [frozen build instructions](latency-round-two.md#reproduce). For job 100414 its SHA-256 was `a2bbc0888b568216a7bc193ea2b9f8f13f7df8cb37c18f528a35faa3eae76fb8`. Prepare an isolated copy from the repository root on the login node. Check both Slurm queues before each allocation.

```bash
work="$PWD/obj/validation/expert-traffic"
mkdir -p "$work/build"
git archive 4adcac6 Makefile src include | tar -x -C "$work/build"
patch --fuzz=0 -d "$work/build" -p1 < docs/validation/expert-traffic.patch
queue() { squeue -p mc && squeue --me -p mc; }
one() { queue && salloc -p mc -N1 -n1 -c4 --gres=gpu:1 -t 00:02:00 "$@"; }
queue && srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 00:02:00 make -C "$work/build" -j6
one bash docs/validation/profile-expert-traffic.sh counter 73 2 1
one bash -ec 'bash docs/validation/profile-expert-traffic.sh counter 42 4 5
              bash docs/validation/profile-expert-traffic.sh counter 73 5 7'
queue && salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 00:02:00 \
    bash docs/validation/profile-expert-traffic.sh survey 73 obj/benchmarks/builds/release-4adcac6/main
```

The helper prints each result directory. Pass the three counter directories to `python3 docs/validation/expert-traffic.py --samples DIR1 DIR2 DIR3 --survey SURVEY_DIR` on a compute node. Add `--table FILE` for the per-layer TSV. To regenerate a discarded CSV on a compute node, run `/usr/local/cuda/bin/ncu --import "$dir/gate-up.ncu-rep" --page raw --print-units base --csv > "$dir/counters.csv"`. The router counts and raw counters are sufficient to reproduce the ratios.
