# Pair expert tiles during large prefill

**Hypothesis before implementation, December 7.** In the release's seed-42 eight-GPU host trace (111431), forwards with at least 128 actual packed rows accounted for 0.6721 visits and 19.44 ms per priority-weighted request. Their weighted mean was 241.8 rows. The rank-1 Systems capture 110330 had four backlogged prefills of 227–287 real token rows. Per forward across 32 layers, expert gate/up occupied 6.034 ms and down 3.204 ms. These kernels use a 16-token tile for each active expert. Every token chooses two experts. Even if all 16 experts participate, 242 tokens require at least 31 expert tiles. The release assigns adjacent tiles of the same expert to different warps and loads and decodes the same weight fragments separately. L2 may already serve some repeated loads.

For forwards of 128 or more rows, give one warp a pair of neighboring row tiles belonging to the same expert. Reuse each decoded weight fragment in registers, retaining both compensated activation products, the original K accumulation groups, output addressing, and unmatched tiles. A 10–25% product saving on the sampled prefills would directly remove 0.62–1.55 weighted ms. Faster busy workers might save another 0–0.8 ms of assignment wait. Denser register use or an unfavorable tile distribution can erase the savings. Reject on changed output bits for fixed routes, slower representative shapes, or failure to improve official latency.

For comparison, a frozen-time replay of a hypothetical second refill at initial-wave completion found 47 of 70 late-wave tails on 111431 with a ready request and 270 distinct possible admissions. Advancing these admissions by at most the remaining two decode forwards would save 1.65 weighted ms. The old rows would absorb 0.228 weighted ms per added ms in the joint forward, so 7.2 ms of added prefill service would erase the direct benefit. This alternate scheduling idea was not selected.

[Release phases](../goal-cycle/release-phase-42.tsv) · [Backlogged prefill kernel observations](../burst-prefill/profile-42.tsv)

## Fixed route results

Job 139246 on b5 timed 20 full expert projections per observation on one RTX 3090. Each width ran control, candidate, candidate, control with real layer-15 weights, 12 equally used experts, identical slot order and activations. Each output compared byte-for-byte. The MoE, packed-decoder and cached-decoder CPU-oracle fixtures also passed all eight cases. The candidate executable SHA-256 was `60b60a8a16171d46bf317814e79ad488be3afa2dc6f8cc72bdf86aec0f86728f`.

| Packed rows | Live tiles | Matched tile pairs | Release mean (µs) | Candidate mean (µs) | Candidate − release (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 24 | 12 | 248.954 | 249.600 | +0.646 |
| 128 | 24 | 12 | 249.168 | 234.777 | −14.392 |
| 227 | 36 | 12 | 357.811 | 425.952 | +68.141 |
| 241 | 36 | 12 | 360.115 | 427.290 | +67.175 |
| 273 | 36 | 12 | 393.498 | 429.028 | +35.530 |
| 287 | 36 | 12 | 395.520 | 431.642 | +36.122 |

The 127-row control exercises the unchanged kernel. In the fully paired 128-row case, the candidate saved 5.8%. At 227–287 rows, one third of the tiles had no partner and grouped projections regressed 9–19%. The device binary allocates 94 registers per thread in both paired projection kernels, versus 56 for the original large-row kernels. Singleton tiles in the new combined launch also reserve those 94 registers. These figures support pressure on warp residency as one explanation. Warp stalls were not sampled.

The release trace had zero forwards at exactly 128 rows and 0.120 priority-weighted visits per request in the whole 128–192 band. Even if every visit in that band saved the full fixed-route 14.392 µs per layer across 32 layers, the estimated direct gain would be 0.055 ms. A blanket 128+ threshold regressed at every measured representative burst width. Rejected at the fixed-route screen, with no official eight-GPU E2E change measured and no change to the deployment.

## Reproduce

From the repository root on the login node, stage the release and isolated [candidate patch](prefill-experts.patch), then run the [one-GPU check](check.sh). The [trace analysis](exposure.py) reads the existing release trace and same-seed arrival labels.

```bash
dir=obj/validation/dec7/service
mkdir -p "$dir/replay-base" "$dir/candidate"
git archive 52a4a54 Makefile include src run.sh | tar -x -C "$dir/replay-base"
git archive 52a4a54 Makefile include src run.sh | tar -x -C "$dir/candidate"
patch --fuzz=0 -p1 -d "$dir/candidate" < docs/validation/dec7-service/prefill-experts.patch
squeue -p mc
squeue --me -p mc
BASE_SOURCE="$PWD/$dir/replay-base" sbatch -p mc -N1 -n1 -c6 --gres=gpu:1 -t 2:00 \
    -o "$dir/%j.log" docs/validation/dec7-service/check.sh
python3 -B docs/validation/dec7-service/exposure.py \
    obj/validation/goal-cycle/trace-111431/runs/111431/2-42-candidate
```
