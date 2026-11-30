# Admission, prefix locality, and idle local peers

The four release host traces in jobs 110347 and 110361 cover 1,024 validated requests per arm on seeds 42/73, eight GPUs, cap 16/16, warm-up off and FIFO. Time from wave receipt to the first forward was 2.75–2.91 ms per weighted request; host preparation in all forwards combined occupied another 0.22–0.28 ms. A retained rank-1 Nsight Systems capture (110330) separates the 512 per-wave KV allocation API calls from CPU intervals between adjacent requests. These observations motivated the [per-request layer slab](kv-allocation.md) and [worker output-tensor pool](logit-pool.md). [Systems breakdown](admission.tsv)

The FIFO replay matched the current worker assignments and original prompt lengths. Token IDs came from earlier same-seed timed worker traces. An unlimited history on one worker added only 0.07–0.15 restored rows per weighted request, and allowing any completed prompt across all workers would add 1.25–1.30 before transport costs. Within-wave reuse with no overhead would add 101–155 total token rows. Replaying all release times and wave sizes while ranking equal-priority ready requests by length after prospective worker-local reuse added 97–135 restored rows across the run. Priority-weighted wave size after reuse fell by 1.55–2.02 rows. In that replay, using the release priority/length/arrival key reproduced every assigned ID. The replay uses only previously visible prompts for scoring; it does not model a changed GPU completion time or MPI traffic. [Prefix replay](replay.tsv) · [Worker affinity replay](affinity.tsv)

We also checked whether two local GPUs could accelerate one worker without displacing requests on its peer. For each observed batch, treat each worker as reserved from the initial assignment to its final rank-0 submission. No same-node peer stayed available for the first half of an entire batch. For a more permissive check, permit a different idle local GPU at each forward and assume the host-wall forward can finish in exactly half the observed time with zero communication. Across the four traces just 0.15–0.21 forwards per weighted request found a peer free for that entire half. Their estimated direct savings were 0.53–0.78 ms overall, 1.48–2.11 ms for lull arrivals and 0.03–0.16 ms for burst arrivals. Several owners could count the same idle peer. Holding the observed timeline fixed also excludes changes in future availability, queueing, KV placement and rank-0 result ownership. The trace offers little support for a three-ms direct gain from opportunistic same-node tensor parallelism at this load. [Idle-partner ledger](idle-tp.tsv)

To reproduce, regenerate the SQLite export of Systems report 110330, then use the following commands from the repository root. The prefix replay reads the public prompt IDs logged in job 100716; no replay code is linked into the production implementation.

```bash
d=docs/validation/goal-kv
python3 -B "$d/admission-systems.py" EXPORTED_SQLITE docs/validation/burst-prefill/profile-42.tsv
python3 -B "$d/discover.py"
python3 -B "$d/affinity.py"
python3 -B "$d/idle-tp.py"
```
