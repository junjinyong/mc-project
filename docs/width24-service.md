# Where width-24 decode throughput goes

On November 27, 2026 we paired the same 1,024 request IDs on seeds 42 and 73. The control was release `b38deb8`, with an initial cap and prefill cap of 16. The candidate dispatched 24 only when at least 64 arrived requests were ready, used grouped Q/K/V at 24 rows, and initially split prefill into 16 and 8. All arms used two exclusive nodes, eight RTX 3090s, FIFO prefix reuse, validation on and warm-up off. [Dispatch rule, kernels and prior GPU timings](expert-padding.md#pure-decode-at-widths-16-and-24)

## Where the time went

Each column below averages four paired worker traces. Within each run we weight by the evaluator's request priorities. The phase durations are in milliseconds and sum to the score before rounding. The companion ledger includes burst and background arrivals, the first 16 and last eight slots of widened batches, and the individual phases for every cohort. [Phase ledger](validation/width24/phases.tsv)

| Policy | Arrival to dispatch | Own pure prefill | Other prefill on this worker | Mixed forward | Pure decode | Remaining handoff, gaps and return | Weighted E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 23.35 | 20.49 | 0.00 | 5.75 | 57.90 | 5.79 | 113.29 |
| Conditional 24 | 20.18 | 19.21 | 5.37 | 6.41 | 62.00 | 6.97 | 120.15 |
| Difference (ms) | −3.17 | −1.28 | +5.37 | +0.66 | +4.10 | +1.18 | **+6.86** |

- On average **228 requests** entered 24-wide batches. The same IDs took **136.04 → 177.23 ms**. They waited 21.56 ms for the sibling prefill chunk, and their pure decode grew from 62.78 to 80.23 ms. Their time to dispatch barely moved, 37.68 → 37.33 ms. The first 16 slots lost 43.37 ms, the added eight lost 34.32 ms.
- The other **796 requests** improved from **105.72 to 101.27 ms**. Their time to dispatch fell from 18.58 to 14.59 ms. Group membership is determined in the candidate run and the same IDs are followed back to the control.
- Burst arrivals averaged **129.81 → 138.50 ms** and background arrivals **80.77 → 84.16 ms**. The single-GPU full-width profile measured 1,789 → 2,103 decode tokens/s, but each token step took 8.94 → 11.41 ms. Faster service of the queue in aggregate can therefore coexist with slower sequential generation for the requests actually widened. The earlier single-GPU sample used the release kernels at both widths.

### How long the queue stayed deep at width 16

Across the four release traces, 141–150 arrived requests were waiting for assignment at the peak. The queue held at least 64 for 171–231 ms of a 1.55 s run (11.0–14.9%). Its time average was 20.1–21.4 requests. Thus a wider batch could help at repeated peaks, while the measured dispatch-time saving was limited over the whole run. These traces describe the current release. Attributing the queue depth to earlier optimizations would require the same measurement on an earlier revision.

| Trace job | Seed | Peak unassigned | Time with at least 64 (ms) | Share of elapsed time |
| --- | ---: | ---: | ---: | ---: |
| 103993 | 42 | 150 | 206.60 | 13.33% |
| 103993 | 73 | 146 | 231.30 | 14.90% |
| 103994 | 42 | 149 | 170.79 | 11.01% |
| 103994 | 73 | 141 | 193.99 | 12.50% |

To reproduce, use the release traces and the aligned arrival-to-dispatch durations from `read_run` in the trace analyzer. Add one at each scheduled arrival and subtract one at its rank-0 dispatch. Sum the durations of intervals with at least 64 outstanding requests and divide by the evaluator's elapsed time. This counts all arrived, unassigned requests, including those the host has yet to dequeue. [Trace analyzer](validation/width24/service.py)

## Two changes tested

**Joint prefill.** We expected removing the sibling prefill wait to improve weighted E2E, unless the extra work in each request's own forward or changes in admission absorbed the gain. We allowed a fresh batch of exactly 24 to prefill together when its combined prompt rows fit the existing packed-forward limit. Larger inputs retain the split. A separate two-seed trace on job 104010 showed that sibling wait fell **6.23 → 0.00 ms** across all requests. Own prefill rose **20.06 → 22.85 ms**, time to dispatch **18.36 → 19.68 ms**, and mixed forwards **5.20 → 6.59 ms**. The traced score improved **119.48 → 118.37 ms**. Requests widened by the joined candidate still spent **80.10 ms** in pure decode. The measured mechanism and the uninstrumented scoring runs below use independent allocations. [Candidate patch](validation/width24/join-prefill.patch)

**Skip padded expert rows at width 24.** Prior Nsight Systems samples found gate/up and down together took 5.29 ms per 32-layer decode at width 24, compared with 4.45 ms at 16. The release masked padded activation reads, partial writes and SiLU work only at widths up to 16. We enabled the same path at exactly 24 rows on top of joint prefill. Job 104025 compared both paths on layer 15 with 48 routed slots distributed across twelve experts (four slots each) and across two experts (24 slots each, spanning two tiles). All 98,304 FP32 output values per shape matched byte for byte. The distributed output SHA-256 begins `ea207a1e`, and the concentrated output begins `0cd9463d`. This checks both sparse tiles and full tiles followed by partial tiles. [Candidate patch](validation/width24/real-row24.patch) · [Shape fixture](validation/expert-layout/shape.cu)

## Uninstrumented results and decision

Each cell below averages two runs with opposite order on the same seed. Jobs 104034 and 104036 used seed 42, jobs 104033 and 104042 used seed 73. Each allocation ran all three builds serially on the same exclusive nodes. Every build had **0/4,096 mismatches**, so weighted and grading E2E were identical.

| Seed | Release 16 (ms) | Conditional 24, joint prefill (ms) | Conditional 24, joint prefill and masked expert rows (ms) |
| --- | ---: | ---: | ---: |
| 42 | 112.056 | 117.168 | 115.589 |
| 73 | 113.806 | 118.262 | 119.157 |
| Mean | **112.931** | **117.715** | **117.373** |

- **Joint prefill recovered 2.237 ms** against split prefill on the same conditional 24 policy. Four paired comparisons at jobs 104006, 104008, 104016 (seed 42) and 104037 (seed 73) averaged **121.334 → 119.097 ms**, with three wins and one loss. Each arm had 0/4,096 mismatches. The final seed-73 run of 104016 lost its MPI daemon before validation, so we repeated both arms together in 104037. The incomplete pair contributes no timing.
- **Masking at 24 remained inconclusive.** In the three-arm table, the mask helped seed 42 by 1.579 ms on average and cost 0.895 ms on seed 73. The overall difference was 0.342 ms in favor of the mask. It won one of the four head-to-head runs in that table. The extra seed-73 pair in 104037 favored the mask by 0.697 ms. The full 24 candidate was slower than 16 in every three-arm comparison.
- Keep the release at 16/16 and retain both patches for width-24 experiments. The next discriminating measurement is the **joined candidate's full-width decoder step**. Match active rows and expert routing across kernel variants, and partition its extra time versus 16 among gate/up, down, Q/K/V, other layers and time outside the device graph. At roughly seven dependent decode steps, a 1 ms shorter step could save about 7 ms for a full-length request that stays wide. The overall weighted effect depends on which requests widen and how quickly workers return to the queue. Reconsider wider 32- and 40-row paths when a tuned 24 gains weighted E2E under backlog.

## Reproduction

1. Archive `Makefile`, `src` and `include` from `b38deb8` in separate directories under `obj/validation/round-four/`. Use `real-rows` for the release. For `q64-native24`, apply the backlog patch and then the grouped Q/K/V patch. For `q64-joined24`, also apply the joint prefill patch. For `q64-joined-mask24`, add the expert-row patch last. Build each with `make -j6` on a Slurm compute node. [Backlog patch](validation/expert-padding/backlog-cap.patch) · [Grouped Q/K/V patch](validation/expert-padding/grouped-qkv24.patch)
2. Check both Slurm queues. For uninstrumented scoring, run the following from the repository root, substituting the labels in each job's recorded order. Use up to three invocations per two-minute allocation. [Uninstrumented runs and executable hashes](validation/width24/scores.tsv)

   ```bash
   salloc -p mc -N2 --ntasks-per-node=4 --exclusive --gres=gpu:4 -t 2:00 \
       bash docs/validation/round-four/evaluate.sh 42/real-rows 42/q64-native24 42/q64-joined24
   ```

3. For request traces, copy the release and patched source trees to a separate snapshot root as `trace16`, `trace24` and `tracejoined`. Before building these copies, run `python3 docs/validation/seed42-phases/prepare.py SNAPSHOT` on each. Set `MC_COMPARE_BIN_ROOT` to their parent and `MC_COMPARE_ROOT` to a new trace output directory. Use the same Slurm allocation options and `bash docs/validation/decode-first/compare.sh 42/trace16 42/trace24`, reversing the order on the repeat. Jobs 103993 and 103994 covered the release/split comparisons. Job 104010 compared split and joined prefill.
4. Reconstruct the evaluator's arrival labels offline on a compute node. The scorer binary has no link to this helper. It reads no prompts, weights, or reference answers. Run the following with the two trace directories for a single seed. The analyzer matches request IDs and priorities, checks the time partition for each request, and checks the reconstructed weighted mean against the evaluator within 0.05 ms. It aligns rank 0's last submission with the evaluator's elapsed time. Worker clocks use the existing ping-pong calibration. [Offline labels](validation/width24/arrivals.cpp) · [Trace analyzer](validation/width24/service.py)

   ```bash
   w=obj/validation/width24-service
   mpic++ -std=c++17 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections \
       -Iinclude -Isrc -I/usr/local/cuda/include docs/validation/width24/arrivals.cpp -o "$w/arrivals"
   "$w/arrivals" 42 > "$w/seed-42.txt"
   python3 -B docs/validation/width24/service.py "$w/seed-42.txt" "$control_trace" "$candidate_trace" "$w/pair.tsv"
   ```
