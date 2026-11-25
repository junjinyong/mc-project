# Where requests spend their latency

Implementation `4adcac6`, November 25, 2026. Slurm job 100360 ran 1,024 requests on two nodes with four independent GPU workers each, caps 16/16, validation on and warm-up off. Uninstrumented **Weighted E2E was 147.385 ms on seed 42 and 152.941 ms on seed 73**. Each control and trace had **0/1,024 mismatches**, so grading and weighted E2E agreed. These are two new control runs. The [frozen five-seed mean](latency-round-two.md#frozen-five-seed-result) remains 144.765 ms.

## Request latency

Each column is a priority-weighted mean in milliseconds for a full instrumented run. The first seven rows are disjoint and add to its own evaluator total.

| Interval | Seed 42 | Seed 73 |
| --- | ---: | ---: |
| Scheduled arrival to public dequeue, inferred from evaluator total | 9.001 | 16.280 |
| Dequeue to assignment, observed in the ready queue | 23.923 | 19.256 |
| Assignment to entry into worker inference | 0.073 | 0.089 |
| Prefill forward | 33.185 | 33.834 |
| Decode forwards through this request's completion | 71.284 | 72.411 |
| Other worker time before completion, including request setup and assembling outputs | 4.481 | 5.082 |
| Worker completion callback to rank-0 submission | 1.297 | 1.557 |
| **Instrumented Weighted E2E** | **143.245** | **148.508** |

The evaluator keeps scheduled arrivals private. Subtracting the measured dequeue-to-submit interval from the evaluator mean recovers aggregate time before dequeue, including release lag. Individual arrival-to-dequeue times are unavailable. Submission timestamps are sampled immediately before calling the public submit API. Clock probes after the timed workload aligned peer clocks to rank 0. The maximum half round-trip of the selected probes was 1.38 µs on both runs. Trace buffers were thread-local in use and written after inference. Trace E2E was 4.14 and 4.43 ms below the corresponding controls, so treat small differences between runs as uncertain.

![Public queue samples above eight worker timelines for seed 73](profiling/worker-timeline-73.svg)

The dark queue line counts dequeued requests awaiting assignment. Dots also include the public pending count sampled by a dispatcher. Arrivals between polls are invisible until the next poll. Worker lanes extend from assignment to the last submission in the batch. Colored forward spans include host work, GPU execution and synchronous downloads. The full trace's weighted time inside the two download calls was 4.29/4.40 ms (42/73), already included in forward time. The calls can wait for preceding GPU work.

- The known ready queue was nonempty for 637.5/685.7 ms (42/73). All eight workers had outstanding batches for **98.36%/98.66%** of those intervals. This measures worker availability. Hardware utilization is measured separately below.
- Full 16-request batches served **768/784** requests in **48/49** of 143 batches. Their weighted assignment-to-submit time was **119.77/120.68 ms**. Batches of 1–4 served 135/99 requests and took 62.91/57.34 ms. Backlog and batch size both change during bursts.
- Average ready-queue wait after dequeue on seed 73 was **75.29 ms at priority 1**, **4.27 ms at priority 2** and **0.03 ms at each priority 5–10**. Before-dequeue delay is measured only in aggregate. On seed 42 priorities 1 and 2 waited 72.04 and 14.30 ms respectively.
- On seed 73, callback-to-submit took 1.93 ms for ranks 1–3 and 1.82 ms for ranks 4–7. On seed 42 it took 1.40 and 1.55 ms. These include the exposed output-return path. MPI receives are posted during inference, so their entire wait time would overstate the communication cost.

## Is cap 16 too large?

On seed 73, each alternative shared an eight-GPU allocation with a fresh cap-16 control. Every cell uses 1,024 requests with zero mismatches, the same frozen code, validation on and warm-up off. The two middle timing components add to the traced total. Compare unprofiled E2E within each job.

| Slurm job | Worker/prefill cap | Unprofiled E2E (ms) | Traced arrival to assignment (ms) | Traced assignment to submit (ms) | Traced E2E (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 100380 | 12/12 | 149.169 | 50.046 | 101.095 | 151.141 |
| 100380 | 16/16 | 149.027 | 35.528 | 112.207 | 147.735 |
| 100383 | 16/16 | 148.604 | 35.135 | 112.244 | 147.379 |
| 100383 | 20/20 | 155.821 | 34.159 | 124.062 | 158.221 |

Reducing the cap from 16 to 12 shortened service by 11.1 ms and added 14.5 ms before assignment in the traces. The unprofiled difference was 0.14 ms. Raising the cap from 16 to 20 removed only 1.0 ms before assignment while adding 11.8 ms of service. Its unprofiled run was 7.22 ms slower. Looking only at the local ready queue would overstate the benefit of cap 20 because more waiting shifted to the period before dequeue. These pairs support retaining 16/16 on the measured workload. Only seed 73 was used for this sensitivity test.

## Inside a full decode batch

Nsight Systems job 100372 traced rank 4's **second** full batch on seed 73 during an eight-GPU, 1,024-request run. The other seven ranks used the original executable. The capture contains 273 prefill rows and seven decode passes of 16 rows each, with seven graph replays and zero graph instantiations. It passed validation. Its 178.136 ms instrumented E2E reflects profiler overhead.

| Captured wall or device time (ms) | Prefill | Seven decode passes |
| --- | ---: | ---: |
| Forward wall | 34.468 | 81.810 |
| All GPU kernels | 32.967 | 71.015 |
| Expert gate/up projection | 5.602 | 23.568 |
| Expert down projection | 3.234 | 12.546 |
| Dense projection | 15.559 | 16.433 |
| Short attention | 0.617 | 1.859 |
| Device-to-host copies | 0.110 | 0.764 |

Expert projections consumed **36.114 ms**, or **50.9% of decode GPU kernel time** in this batch. Gate/up alone accounted for 33.2%. Nsight Compute job 100377 sampled one gate/up launch from the first decode pass of a second full batch on one GPU, seed 73, 128 requests, 0 mismatches. It used the same row count with a different set of routed inputs. Across seven counter passes with unlocked clocks and no cache flushing, the sample took **76.032 µs**, read **60.833 MB** and wrote **2.759 MB** of DRAM traffic, about **836 GB/s** combined. Nsight reported **91.8% DRAM throughput**, **22.6% SM throughput** and **14.7% tensor-pipe active cycles** relative to their respective sustained peaks.

The measurements support a bandwidth limit for this gate/up launch. The next kernel question is how the bytes read per layer change with the number of distinct active experts and routed tiles. Compare actual DRAM traffic with the minimum weight bytes required by those active experts on several layers and batches. If the gap is small, a change aimed only at eliminating redundant weight reads would have little room in those shapes.

## Reproduction

Run from the repository root. Use the diagnostic helpers from this profile with a copy of the frozen implementation. Check the partition and personal queues before each allocation. The examples use the original launcher topology and UCX settings. All builds and model runs execute on compute nodes. The evaluator validates the full output and discards its serialized file via `-o /dev/null`.

```bash
work="$PWD/obj/validation/worker-profile"
mkdir -p "$work"/{control,build,nsys-build}
for dir in control build nsys-build; do
    git archive 4adcac6 Makefile include src | tar -x -C "$work/$dir"
done
patch --fuzz=0 -d "$work/build" -p1 < docs/validation/worker-trace.patch
cp docs/validation/worker-trace.h "$work/build/include/"
python3 docs/validation/profile-forward.py "$work/nsys-build/src/model.cu" --full-batch 2
squeue -p mc
squeue --me -p mc
srun -p mc -N1 -n1 -c6 --gres=gpu:1 -t 00:02:00 bash -ec \
    'make -C "$1/control" -j6 && make -C "$1/build" -j6' _ "$work"
eight() {
    squeue -p mc
    squeue --me -p mc
    salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 00:02:00 "$@"
}
eight bash docs/validation/profile-workers.sh "$work/control/main" "$work/build/main" 73 42
eight bash docs/validation/profile-worker-rank.sh "$work/control/main" "$work/nsys-build"
```

The paired-run script saves logs and per-rank events under `$work/<job>/<worker cap>-<prefill cap>/<seed>`. Job 100360 predates the cap directory. Run `python3 docs/validation/worker-profile.py "$dir" --plot "$dir/timeline.svg"` on a selected seed directory. For Systems, use `python3 -m sqlite3 "$systems/replay.sqlite" "$(cat docs/validation/worker-kernels.sql)"` with Python 3.12, where `systems` is the selected job's `systems` directory. Regenerate the SQLite export with `nsys export --type sqlite -o "$systems/replay.sqlite" "$systems/replay.nsys-rep"`.

For the batch-cap sensitivity test, pair each alternative with 16 in the same allocation. Both caps change together. Each setting runs a fresh control and a fresh diagnostic process on seed 73.

```bash
cap_pair() {
    eight bash -ec '
        work=$1
        shift
        for cap in "$@"; do
            MC_BATCH_SIZE=$cap MC_PREFILL_BATCH=$cap bash docs/validation/profile-workers.sh \
                "$work/control/main" "$work/build/main" 73
        done' _ "$work" "$@"
}
cap_pair 12 16
cap_pair 16 20
```

To reproduce the single-kernel counter sample, use one Slurm compute-node MPI rank with one RTX 3090, caps 16/16 and the same `nsys-build/main`. Set `work` as above inside the allocation.

```bash
export MC_BATCH_SIZE=16 MC_PREFILL_BATCH=16
/usr/local/cuda/bin/ncu --profile-from-start off --nvtx --nvtx-include 'decode/' \
    --graph-profiling node --kernel-name-base demangled \
    --kernel-name 'regex:tensor_core_projection.*Projection.1>' --launch-count 1 \
    --clock-control none --cache-control none \
    --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
    -o "$work/gate-up" "$work/nsys-build/main" -v -n 128 --seed 73 -o /dev/null
```
