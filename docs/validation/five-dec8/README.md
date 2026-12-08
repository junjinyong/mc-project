# Five CUDA experiments on the token-centric release

The control is inference revision `2d7eee6`, scorer label `f3-pack`. In release Systems job 142098, three width-16 full decode forwards spent 2.84–3.00 ms in expert gate/up, 1.60–1.70 ms in down, 0.239–0.246 ms in expert activation, 0.274–0.275 ms in routing plus 0.052 ms in building tiles, 0.092 ms in dense input packing, and 0.276–0.292 ms in grouped attention. Values sum 32 layers per forward. The associated [release trace](../follow3/recheck-graph.tsv) is on eight GPUs.

| Arm | Hypothesis and observable prediction |
| --- | --- |
| cache | Expert weights are streamed while activations and metadata are reused. Bypassing L1 for the packed weight payload should reduce complete expert projection time. |
| activate | Decode activates two real expert rows per token. Launching directly on the two routed slots should remove blocks launched for padding and shorten activation. |
| router | At most 16 token CTAs compute 16 expert scores each. Distribute each token over four CTAs and move selection into the following tile-building CTA. This should reduce total routing and tile time while preserving dot-product and tie order. |
| narrow | Narrow Q/K/V, O and vocabulary projections scatter scalar halves when packing. Reuse the native warp packing kernel with paired reads and vector stores, zeroing absent rows, to shorten packing. |
| value | Four query heads read the same cached values. Reuse the key shared-memory tile for values after the dot products to replace four global reads with one. Memory savings must cover two CTA barriers. |

Check each arm against CPU fixtures and score it against the frozen release on the same exclusive nodes with seeds 42 and 73, reversing candidate/control order. Use fixed-route or fixed-shape checks to interpret the screen. Verify promising candidates or a combination on five seeds in opposite orders, preserve all valid observations, and decide from unprofiled grading E2E and correctness. A local speedup can identify a mechanism but does not establish a deployment gain.

## Fixed comparisons

Compute jobs 142224 and 142227 passed the affected CPU reference groups for all five arms. Job 142239 compared fixed outputs in opposite orders on one GPU. All expert and dense buffers, attention-output hashes, and ordered router maps matched. The router fixture includes uniform scores (all experts tied) and seeded random scores. It checks every choice against its tile slot. [Fixtures and build flags](fixed.sh) · [Exact route check](router.cu) · [All fixed times](fixed.tsv)

At 16 tokens and twelve active experts, the complete expert projection chain took 160.128 µs on the release, 156.899 µs with live-slot activation and 159.508 µs with L1 bypass. The randomized router and tile builder fell from 12.956 to 10.816 µs. Narrow packing saved 0.144 µs in a complete Q/K/V projection and 0.037 µs in O at width 16. Shared values reduced 16-row, 39-position attention from 8.911 to 8.328 µs but increased 241-row, 32-position attention from 22.832 to 23.800 µs.

In Compute job 142254, visiting real slots reduced the activation launch from 131,712 to 72,960 executed warp instructions and from 7.392 to 5.088 µs. Explicit L1 bypass left the gate/up DRAM reads at 69.52 MB, and gate/up and down were both slower in that counter sample. The fixed full-chain gain for cache bypass is small and the sampled counters give little support for the proposed cache mechanism. [Counter collection](counters.sh) · [Raw metric values by kernel](counters.tsv)

## Two-seed scorer screen

Every arm and its control produced zero mismatches in 2,048 requests. Each row has its own paired controls. The last column is candidate minus control. [Scorer observations, order, node pairs and hashes](screen.tsv)

| Candidate | Control ms | Candidate ms | Change ms |
| --- | ---: | ---: | ---: |
| Expert weight L1 bypass | 100.094 | 98.089 | −2.005 |
| Live-slot activation | 99.979 | 97.690 | −2.289 |
| Split router | 98.564 | 98.782 | +0.218 |
| Narrow warp packing | 99.713 | 97.087 | −2.626 |
| Shared attention values | 100.675 | 100.828 | +0.153 |

## Confirmation design

Before completing the screen, select live-slot activation as the stand-alone finalist. Its lower instruction count and paired screen wins support the proposed mechanism. For the second finalist, combine activation, L1 bypass and narrow packing, which each won both screening pairs. Add staged attention values only if it wins both of its screening pairs without mismatches, because its fixed prefill timings are mixed. The split router increased the two-seed E2E mean, so it stays outside this combination.

Repeat on seeds 42, 73, 1352393831, 1491460648 and 1834304344 in opposite orders. Each allocation runs the control and both finalists. If an allocation ends early, keep completed same-allocation pairs and rerun the missing comparison. Compare the finalists directly on complete three-arm allocations. Favor the simpler stand-alone change if the additional changes give no repeatable advantage. Report the screen effects individually and the confirmed release effect against the control.

## Release decision

Adopt live-slot expert activation, streaming expert payload loads for narrow rows, and warp-native narrow dense packing. All ten confirmation allocations completed all three arms. The combined release was 1.085 ms faster than activation alone, won 7/10 direct comparisons, and benefited in both relative orders (1.349 and 0.822 ms mean savings). Its two five-seed weighted E2E means were 97.782 and 98.271 ms. Split routing and shared attention values stay out of the release. The two-seed effects above cannot be added or interpreted as isolated contributions to the combined result. [Confirmation observations](confirm.tsv)

| Ten-run result | Weighted E2E ms | Grading E2E ms | Mismatches / 10,240 |
| --- | ---: | ---: | ---: |
| Prior release | 101.754 | 101.853 | 1 |
| Live-slot activation alone | 99.112 | 99.112 | 0 |
| Three-change release | **98.027** | **98.027** | **0** |

The raw saving was 3.728 ms, including job 142310 where the unchanged control reached 123.101 ms. The median paired weighted saving was 1.261 ms. Omitting that job as a sensitivity check gives **99.382 → 98.041 ms**, a 1.342 ms saving over the other nine pairs. With the allocation containing the control's mismatch also omitted, the other eight pairs still saved 1.403 ms. All ten pairs are in the decision. In job 142311 the control returned token 306 instead of 450 on the first step of input 400, which has also occurred in older releases. Neither finalist mismatched during confirmation. The error's cause remains unresolved.

Job 142325 compiled the production target on b7. Its host instructions, normalized constants and all 54 named CUDA functions matched the frozen three-change binary. The production SHA-256 was `bf4112f653a6de77cc0fe8ffd1386c525f7b9622f58f2ca5f4b47a0ae79efef1`. The frozen scorer SHA-256 was `2074d4f7b7e25f9279fd074266f6fc5d770d4d06320dee93703909fdf30b3e9f`. Job 142326 ran `./run.sh -v -n 1024 --seed 42 -o /dev/null` on b1/b3, reaching **99.931 ms** with 0/1,024 mismatches.

The fresh release Systems capture in job 142327 validated all 1,024 requests. In three marked width-16 decode forwards, the activation stage fell from 0.239–0.246 to 0.113–0.114 ms per 32 layers, and narrow Q/K/V and O packing together fell from 0.092 to 0.074 ms. The graph windows were 6.867–7.017 ms on the release and 7.401–7.674 ms in the earlier trace. The online windows contain different routes, so the gate/up and down differences cannot be individually credited to cache policy. [Graph times](graphs.tsv) · [Extraction](graph.py)

## Reproduction

Export inference revision `2d7eee6` into a separate directory for each candidate. The fixture driver expects `obj/validation/five-dec8/{cache,activate,router,narrow,value}` and the matching control sources and objects at `obj/validation/follow3/pack`. Apply the corresponding patch to each clean export from the repository root, e.g. `git apply --directory=obj/validation/five-dec8/activate docs/validation/five-dec8/activate.patch`. The combined `three` scorer uses the [activation](activate.patch), [weight-load](cache.patch) and [narrow packing](narrow.patch) patches, applied in that order. [Router patch](router.patch) · [Value-sharing patch](value.patch)

After checking the partition and personal queues, build each snapshot with `make -C DIR -j6` on a compute node. Run `bash docs/validation/round-three/operator-checks.sh DIR moe cached_decoder packed_decoder` for the expert paths, adding `route` for the router, `linear argmax attention` for narrow packing and `cached_window attention` for shared values. In a one-GPU allocation run [fixed.sh](fixed.sh), then [fixed-results.py](fixed-results.py) on the resulting directory. [counters.sh](counters.sh) takes the fixed job ID.

Link each built snapshot under `obj/validation/round-four/five-ARM` and the control under `f3-pack`. On two exclusive four-GPU nodes run [evaluate.sh](../round-four/evaluate.sh) with the `SEED/LABEL` arguments for one job in the results tables, in the recorded order. Extract individual runs with `python3 docs/validation/follow3/results.py scores JOB...` and give the resulting TSV to [compare.py](compare.py).
