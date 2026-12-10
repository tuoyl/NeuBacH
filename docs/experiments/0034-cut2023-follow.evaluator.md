EVALUATOR REPORT 0034

## Verdict (verdict.json)
**REJECT.** No errors. One reason:
- `control moved: blank_forward.trees.shape_line by 0.0533, allowed 0.05`

The control that moved did so toward better (0.8860 -> 0.8327, better in 100% of resamples); the gate counts absolute movement.

Guarded metrics worse: 0 (the rules guard `blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`, `sealed_*`, `tests.failed`; none of these suites exist in this pair). The gate's "better" list has 41 metrics. Standards: 1 of 16 met (`tests.failed` = 0); the other 15 are "missing" because they refer to suites not in this config. No baseline standards count is in verdict.json.

## Pre-checks
- Card hash is `5a3c5c94360ddb85f6a20e6f`, matching line 33 of `harness/register.jsonl` (id 0034, 2026-12-04T16:15:17).
- Code hash of `src/*.py` is `9c564540d9fa3dfaaa0456eb`, same as at registration; the working tree was clean before the run.
- Candidate and baseline configs name identical tables, wide_band, reduced and `starts` per suite; only the model root and predictions differ (`E:/NeuBacH/m2_f23in4` vs `E:/NeuBacH/m2_f23in2`).
- The suites differ from `harness/baseline.json` (forward suites at the 2023 cut); the card's `change` field states this.
- Neither run directory existed beforehand.

## Target
| metric | baseline | candidate | change | asked | share_better | met |
|---|---|---|---|---|---|---|
| blank_forward.trees.bias_26-100 | -0.3183 | -0.0501 | 0.2683 better | 0.15 | 0.98 (asked 0.975) | yes |

## Controls
| metric | baseline | candidate | moved | within | ok |
|---|---|---|---|---|---|
| blank_forward.trees.sigma_26-100 | 0.76476 | 0.76630 | 0.0015 | 0.1 | yes |
| **blank_forward.trees.shape_line** | 0.88598 | 0.83272 | **0.0533** | 0.05 | **NO** |
| blank_forward.product.shape_line | 0.71333 | 0.68754 | 0.0258 | 0.05 | yes |
| blank_forward.product_level.sigma_27-35 | 1.0615 | 1.1003 | 0.0388 | 0.08 | yes (worse in 100% of resamples) |
| blank_forward.product_level.sigma_102-154 | 0.80358 | 0.82360 | 0.0200 | 0.08 | yes (worse in 96%) |
| blank_forward.product.sigma_26-100 | 0.73837 | 0.74132 | 0.0029 | 0.1 | yes |
| blank_forward.product.time_ratio | 1.98562 | 1.98561 | 3.3e-06 | 0.01 | yes |
| blank_forward.raw.earth_step_pred | -0.52696 | -0.47333 | 0.0536 | 0.3 | yes |
| crab_new_forward.trees.pair_chi2 | 81.771 | 80.133 | 1.639 | 5.0 | yes |
| crab_new_forward.product.pair_chi2 | 85.349 | 86.130 | 0.782 | 5.0 | yes |
| crab_new_forward.product.index_scatter | 0.004747 | 0.004594 | 0.000153 | 0.0004 | yes |

## Pre-registered reading of controls_note (from the two scorecard.json)
Bias in %, baseline -> candidate, with the change of |bias| in brackets.

**blank_forward (99 observations)**
| band | trees | product |
|---|---|---|
| 27-35 | +0.5950 -> +0.9431 (+0.3481) | +0.5250 -> +0.7549 (+0.2298) |
| 35-50 | -0.6071 -> -0.1747 (-0.4324) | -0.1078 -> +0.1880 (+0.0803) * |
| 50-64 | -0.6667 -> -0.4947 (-0.1720) | -0.7905 -> -0.6782 (-0.1123) |
| 64-73 | -0.3460 -> -0.3413 (-0.0048) * | -0.3959 -> -0.3695 (-0.0265) * |
| 73-102 | -1.0614 -> -0.6619 (-0.3995) | -0.6679 -> -0.3966 (-0.2712) |
| 102-154 | -0.8379 -> -0.4780 (-0.3598) | -0.5570 -> -0.3409 (-0.2161) |
| 154-258 | -1.3592 -> -1.0927 (-0.2666) | -0.6056 -> -0.5464 (-0.0592) |
| **mean \|bias\|** | 0.7819 -> 0.5980, **-0.1839** | 0.5214 -> 0.4678, **-0.0536** |

\* baseline |bias| < 0.5

- **Criterion (a)** (mean |bias| falls by at least 0.10 at both stages): trees -0.1839 passes; product -0.0536 fails. **(a) FAILS.**
- **Criterion (b)** (no band with baseline |bias| < 0.5 ends more than 0.3 further from zero): trees has one such band (64-73, -0.0048); product has two (35-50, +0.0803; 64-73, -0.0265). **(b) HOLDS.**
- The 27-35 band has baseline |bias| above 0.5, so (b) does not cover it; it moved further from zero at both stages (+0.3481 trees, +0.2298 product; worse in 100% of resamples).

**blank_forward product_level (information)**
- 27-35: +1.2309 -> +1.3709
- 35-50: +0.4305 -> +0.6577
- 50-64: -0.2168 -> -0.1806
- 64-73: -0.1268 -> -0.1409
- 73-102: -0.1140 -> +0.0865
- 102-154: +0.1925 -> +0.3120
- 154-258: -0.6056 -> -0.5464
- mean |bias| 0.4167 -> 0.4707 (+0.0540)

**blank_near (35 observations, information)**
| band | trees | product | product_level |
|---|---|---|---|
| 27-35 | +0.1815 -> +0.3991 | +0.2197 -> +0.3676 | +0.7160 -> +0.7941 |
| 35-50 | -0.4683 -> -0.1994 | -0.1156 -> +0.0711 | +0.2631 -> +0.3965 |
| 50-64 | -0.3992 -> -0.2776 | -0.5028 -> -0.4205 | -0.1011 -> -0.0773 |
| 64-73 | -0.4360 -> -0.4331 | -0.4603 -> -0.4447 | -0.2722 -> -0.2873 |
| 73-102 | -0.6341 -> -0.3720 | -0.4143 -> -0.2343 | -0.0257 -> +0.0996 |
| 102-154 | -0.5961 -> -0.3576 | -0.3823 -> -0.2358 | +0.1464 -> +0.2181 |
| 154-258 | -1.0084 -> -0.8389 | -0.2719 -> -0.2252 | -0.2719 -> -0.2252 |
| mean \|bias\| | 0.5320 -> 0.4111 (-0.1209) | 0.3381 -> 0.2856 (-0.0525) | 0.2566 -> 0.2997 (+0.0431) |

**blank_far (64 observations, information)**
| band | trees | product | product_level |
|---|---|---|---|
| 27-35 | +0.8647 -> +1.2986 | +0.7470 -> +1.0368 | +1.6066 -> +1.7921 |
| 35-50 | -0.6961 -> -0.1589 | -0.1022 -> +0.2720 | +0.5507 -> +0.8457 |
| 50-64 | -0.8336 -> -0.6302 | -0.9904 -> -0.8574 | -0.2975 -> -0.2526 |
| 64-73 | -0.2882 -> -0.2822 | -0.3500 -> -0.3158 | -0.0230 -> -0.0362 |
| 73-102 | -1.3303 -> -0.8448 | -0.8464 -> -0.5112 | -0.1763 -> +0.0772 |
| 102-154 | -0.9911 -> -0.5545 | -0.6809 -> -0.4156 | +0.2254 -> +0.3789 |
| 154-258 | -1.5849 -> -1.2562 | -0.8457 -> -0.7776 | -0.8457 -> -0.7776 |
| mean \|bias\| | 0.9413 -> 0.7179 (-0.2234) | 0.6518 -> 0.5980 (-0.0538) | 0.5322 -> 0.5943 (+0.0622) |

## Summary metrics in the three blank suites (baseline -> candidate)
| suite.stage | bias_26-100 | sigma_26-100 | shape_line | shape_tilt | chi2_dof |
|---|---|---|---|---|---|
| forward.trees | -0.3183 -> -0.0501 | 0.7648 -> 0.7663 | 0.8860 -> 0.8327 | 0.9942 -> 1.0001 | 1.4186 -> 1.4564 |
| forward.product | -0.2466 -> -0.0631 | 0.7384 -> 0.7413 | 0.7133 -> 0.6875 | 0.7045 -> 0.7044 | 1.6672 -> 1.7008 |
| forward.product_level | +0.3101 -> +0.4209 | 0.6148 -> 0.6356 | 0.6167 -> 0.6115 | 0.7069 -> 0.7059 | 1.6097 -> 1.6589 |
| near.trees | -0.2867 -> -0.1133 | 0.8383 -> 0.8561 | 0.5933 -> 0.6231 | 0.7922 -> 0.7960 | 1.0316 -> 1.0445 |
| near.product | -0.2219 -> -0.1007 | 0.5757 -> 0.5911 | 0.5090 -> 0.5094 | 0.6541 -> 0.6503 | 1.1303 -> 1.1296 |
| near.product_level | +0.1692 -> +0.2341 | 0.3302 -> 0.3387 | 0.4727 -> 0.4662 | 0.6608 -> 0.6562 | 0.9907 -> 0.9988 |
| far.trees | -0.3385 -> -0.0097 | 0.7280 -> 0.7164 | 0.9198 -> 0.8905 | 0.9761 -> 0.9747 | 1.6303 -> 1.6816 |
| far.product | -0.2641 -> -0.0362 | 0.8173 -> 0.8160 | 0.7690 -> 0.7561 | 0.6196 -> 0.6123 | 1.9608 -> 2.0132 |
| far.product_level | +0.4107 -> +0.5542 | 0.7119 -> 0.7268 | 0.6726 -> 0.6811 | 0.6230 -> 0.6142 | 1.9481 -> 2.0199 |

## Crab (crab_new_forward, 7 observations; baseline -> candidate)
| metric | trees | product |
|---|---|---|
| chi2_dof | 5.1026 -> 5.0154 (better in 100%) | 5.7535 -> 5.7320 |
| chi2_worst | 6.9264 -> 6.8495 (better in 100%) | 8.0146 -> 8.1196 |
| pair_chi2 | 81.771 -> 80.133 | 85.349 -> 86.130 |
| index | 2.1031 -> 2.1026 | 2.1061 -> 2.1057 |
| index_scatter | 0.002844 -> 0.002744 | 0.004747 -> 0.004594 |
| flux_scatter | 0.7723 -> 0.7550 (better in 100%) | 0.8335 -> 0.8204 |
| line_mean | -1.2378 -> -1.3794 | -1.3248 -> -1.3912 |
| line_scatter | 0.7083 -> 0.7167 | 0.5280 -> 0.5224 |
| lc_chi2_bin | 1.3955 -> 1.4098 | 1.5715 -> 1.5670 |
| lc_beyond_3 | 0.5502 -> 0.5502 | 0.8228 -> 0.8861 (worse in 100%) |
| time_ratio | - | 2.0097 -> 2.0097 |

`crab_new_forward.raw.earth_step_pred`: 1.922 -> 1.975.

## Metrics outside the card at share >= 0.99
Counted from the `metrics` block of verdict.json with no slack applied, so the count differs from the gate's own "better" list of 41.

**Better: 45.** The largest:
- blank_far.trees.bias_35-50: -0.696 -> -0.159
- blank_far.trees.bias_73-102: -1.330 -> -0.845
- blank_far.trees.bias_102-154: -0.991 -> -0.555
- blank_forward.trees.bias_35-50: -0.607 -> -0.175
- blank_forward.trees.bias_73-102: -1.061 -> -0.662
- blank_forward.trees.bias_102-154: -0.838 -> -0.478
- blank_far.product.bias_73-102: -0.846 -> -0.511
- blank_far.trees.bias_154-258: -1.585 -> -1.256
- blank_forward.product.bias_73-102: -0.668 -> -0.397
- blank_forward.product.bias_102-154: -0.557 -> -0.341
- blank_forward.trees.sigma_73-102: 0.7915 -> 0.7503
- blank_near.trees.lc_beyond_3: 0.825 -> 0.688
- blank_forward.product_level.lc_z_after: 0.774 -> 0.820
- crab_new_forward.trees.chi2_dof: 5.103 -> 5.015

**Worse: 42.** Three of these are `time_ratio` moves below 1e-5. The most important of the rest:
- bias_27-35:
  - blank_far.trees: +0.865 -> +1.299
  - blank_forward.trees: +0.595 -> +0.943
  - blank_far.product: +0.747 -> +1.037
  - blank_forward.product: +0.525 -> +0.755
  - blank_far.product_level: +1.607 -> +1.792
  - blank_forward.product_level: +1.231 -> +1.371
  - blank_near.product_level: +0.716 -> +0.794
- product_level bias_35-50:
  - far: +0.551 -> +0.846
  - forward: +0.431 -> +0.658
  - near: +0.263 -> +0.397
- product_level bias_26-100:
  - far: +0.411 -> +0.554
  - forward: +0.310 -> +0.421
  - near: +0.169 -> +0.234
- chi2_dof:
  - far.product_level: 1.948 -> 2.020
  - far.product: 1.961 -> 2.013
  - far.trees: 1.630 -> 1.682
  - forward.product_level: 1.610 -> 1.659
  - forward.trees: 1.419 -> 1.456
  - forward.product: 1.667 -> 1.701
- chi2_tail (%):
  - far.trees: 45.3 -> 53.1
  - forward.trees: 30.3 -> 35.4
  - far.product: 67.2 -> 70.3
  - far.product_level: 64.1 -> 67.2
  - forward.product: 46.5 -> 48.5
  - forward.product_level: 41.4 -> 43.4
- lc_z_good:
  - far.product_level: 1.370 -> 1.470
  - forward.product_level: 1.249 -> 1.329
- Others:
  - blank_near.product.lc_beyond_3: 0.357 -> 0.535
  - crab_new_forward.product.lc_beyond_3: 0.823 -> 0.886
  - blank_forward.product_level.sigma_26-100: 0.6148 -> 0.6356
  - blank_forward.product_level.sigma_35-50: 0.6868 -> 0.7158
  - blank_near.trees.sigma_27-35: 1.362 -> 1.395
  - blank_near.trees.sigma_26-100: 0.8383 -> 0.8561
  - blank_forward.product_level.lc_sigma_after: 0.837 -> 0.863

## Oddities while running
- Both scorecards ran without errors (exit 0): baseline 504 s, candidate 492 s, 290 metrics each, unit tests 167 passed in both. That is faster than the "about 15 min" stated.
- Observation counts are identical in both runs: blank_forward 99, blank_near 35, blank_far 64, crab_new_forward 7. The gate raised no "other observations" error.
- The card's mechanism text quotes its pre-registration fit scores for "near (55 observations)" and "far (37)", which is a different split from the scorecard suites (35 / 64).
- `blank_forward.product.bias_35-50` changes sign (-0.108 -> +0.188), as do the same band in near/far product and 73-102 at product_level.
- The gate appended its line to `docs/experiments/LEDGER.md`, which is now modified and uncommitted. Nothing else in the repo was changed.

## Files
- C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0034-cut2023-follow.json
- D:\NeuBacH\runs\0034-cut2023-reference\scorecard.json
- D:\NeuBacH\runs\0034-cut2023-follow\scorecard.json
- D:\NeuBacH\runs\0034-cut2023-follow\verdict.json
- D:\NeuBacH\runs\0034-cut2023-follow\scorecard.png
- C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md
- C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\ref.log
- C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\cand.log
