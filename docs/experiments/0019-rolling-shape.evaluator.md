## Evaluation of 0019-rolling-shape

**Verdict: ACCEPT** (gate against `D:/NeuBacH/runs/0012-csi-monitors`, `verdict.json` written 2026-12-03T17:32:21). Both scorecards ran, the ledger line was written, and the page was drawn; the comparison run was not judged.

**Pre-checks**
- The card is registered with its present content: SHA-256 prefix `a0241bb181be34b761d3f1b2`, id 0019, registered 2026-12-03T16:57:12. Its code hash `64459d546fe0caf6a747e102` equals the code hash in both new scorecards.
- The candidate config has the five forward suites, not the suites of `harness/baseline.json`. This is the forward protocol of `docs/harness.md` section 9, and the card names 0012 as the gate baseline.
- Against `docs/experiments/0012-csi-monitors.config.json`, table, wide_band, reduced, seconds and starts are identical per suite. Only the predictions differ, plus the `crab_forward` wide_band path (`crab_m2f22s` instead of `crab_m2f22w`).
- Model root is `D:/NeuBacH/m2_f22s`; 0012 uses `m2_f22w` and the baseline uses `y17_25r_e`.

**Reasons (verbatim):** `[]` (none). **Errors:** `[]`.

**Targets** (change = improvement)

| metric | asked | change | z | share better | met |
|---|---|---|---|---|---|
| blank_far.trees.chi2_dof | 1.0 | 2.355 (3.909 -> 1.554) | 16.8 | 1.000 | yes |
| blank_near.trees.chi2_dof | 0.1 | 0.352 (1.357 -> 1.005) | 6.2 | 1.000 | yes |
| blank_far.product.chi2_dof | 0.8 | 1.971 (3.458 -> 1.487) | 11.1 | 1.000 | yes |
| blank_far.product.bias_64-73 | 1.4 | 2.554 (-2.821 -> -0.267 %) | 18.8 | 1.000 | yes |

**Controls**

| metric | within | moved | values | ok |
|---|---|---|---|---|
| blank_near.product.sigma_26-100 | 0.08 | 0.0192 | 0.7092 -> 0.6900 % | yes |
| blank_near.product.lc_beyond_3 | 0.6 | 0.1133 | 1.359 -> 1.472 % | yes |
| crab_new_forward.trees.pair_chi2 | 60 | 39.35 | 112.9 -> 152.3 (worse in 79% of resamples) | yes |
| blank_forward.product.time_ratio | 0.03 | 0.00022 | 1.973 -> 1.973 | yes |

**Guarded metrics:** worse 0, better 86. The forward suites are not guarded by `rules.json`, so the empty "worse" list is by construction.

**Standards met:** 1 of 16, the same as 0012 (1 of 16). Only `tests.failed` applies; the other 15 are for suites these runs do not contain.

**Worse than 0012 in at least 97% of the resamples** (from the `metrics` rows of `verdict.json`; none guarded)

| metric | 0012 -> 0019 | share worse | z |
|---|---|---|---|
| blank_forward.trees.sigma_50-64 | 2.593 -> 2.642 % | 1.000 | 3.0 |
| blank_forward.trees.sigma_102-154 | 3.268 -> 3.395 % | 1.000 | 6.0 |
| blank_forward.trees.sigma_154-258 | 3.298 -> 3.373 % | 1.000 | 2.6 |
| blank_forward.product.sigma_50-64 | 1.363 -> 1.654 % | 0.993 | 1.2 |
| blank_forward.product.sigma_102-154 | 1.746 -> 2.224 % | 1.000 | 1.2 |
| blank_forward.product.sigma_154-258 | 1.941 -> 2.437 % | 0.987 | 1.1 |
| blank_forward.product_level.sigma_102-154 | 0.711 -> 0.900 % | 0.997 | 1.6 |
| blank_forward.product_level.sigma_154-258 | 1.941 -> 2.437 % | 0.987 | 1.1 |
| blank_near.trees.bias_27-35 | 0.337 -> 0.457 % | 0.973 | 2.4 |
| blank_near.trees.shape_tilt | 0.546 -> 0.675 % | 0.997 | 3.0 |
| blank_near.product.shape_tilt | 0.470 -> 0.537 % | 0.977 | 2.1 |
| blank_near.product_level.shape_tilt | 0.478 -> 0.544 % | 0.980 | 2.1 |
| blank_near.product.time_ratio (and product_level) | 2.003689 -> 2.003629 | 1.000 | 1.7 |
| blank_far.trees.sigma_50-64 | 3.031 -> 3.075 % | 0.990 | 2.7 |
| blank_far.trees.sigma_64-73 | 3.239 -> 3.575 % | 0.993 | 3.0 |
| blank_far.trees.sigma_73-102 | 3.372 -> 3.546 % | 0.997 | 3.5 |
| blank_far.trees.sigma_102-154 | 3.835 -> 3.989 % | 1.000 | 5.3 |
| blank_far.trees.sigma_154-258 | 3.782 -> 3.876 % | 0.993 | 3.1 |
| blank_far.product.sigma_102-154 | 2.005 -> 2.602 % | 1.000 | 1.2 |
| blank_far.product.sigma_154-258 | 2.171 -> 2.802 % | 0.973 | 1.1 |
| blank_far.product_level.sigma_102-154 | 0.811 -> 1.058 % | 1.000 | 1.7 |
| blank_far.product_level.sigma_154-258 | 2.171 -> 2.802 % | 0.973 | 1.1 |

The pattern is the per-observation scatter per band, mostly above 100 keV in all three uses, plus the tilt on the near quarters. The `time_ratio` row is a change of 6e-5.

Below the 97% threshold but worth seeing:
- blank_far.product.sigma_26-100: 1.740 -> 2.090 %, worse in 70% of resamples.
- blank_far.product.shape_line: 0.953 -> 1.077 %, worse in 94%.
- blank_far.product.shape_tilt: 0.943 -> 1.043 %, worse in 84%.

**Ten most important improvements** (my selection from 91 metrics better in at least 97.5% of resamples; share better is 1.000 for all ten)

| metric | 0012 -> 0019 | z |
|---|---|---|
| blank_far.trees.chi2_dof | 3.909 -> 1.554 | 16.8 |
| blank_far.product.chi2_dof | 3.458 -> 1.487 | 11.1 |
| blank_far.product.chi2_tail | 94.93 -> 14.49 % | 24.6 |
| blank_far.product.bias_64-73 | -2.821 -> -0.267 % | 18.8 |
| blank_far.product.bias_35-50 | -1.671 -> 0.179 % | 4.9 |
| blank_far.trees.lc_beyond_3 | 12.36 -> 9.68 % | 5.3 |
| blank_near.product.chi2_dof | 1.325 -> 0.968 | 4.5 |
| blank_forward.product.chi2_dof | 2.804 -> 1.328 | 12.1 |
| crab_new_forward.product.chi2_dof | 8.765 -> 4.959 (worst 13.43 -> 6.84) | 6.4 |
| crab_forward.product.chi2_dof | 7.620 -> 4.176 (3 observations; line_scatter 1.132 -> 0.238 %) | 2.1 |

**Five scorecards** (values from each `scorecard.json`)

| metric | 0008-forward-reference | 0019-trees-rolling | 0012-csi-monitors | 0018-rolling-forward | 0019-rolling-shape |
|---|---|---|---|---|---|
| blank_near.product.chi2_dof | 2.612 | 1.976 | 1.325 | 0.947 | 0.9679 |
| blank_near.product.sigma_26-100 | 0.7079 | 0.7729 | 0.7092 | 0.8551 | 0.6900 |
| blank_near.product.lc_beyond_3 | 1.324 | 2.307 | 1.359 | 2.303 | 1.472 |
| blank_far.trees.chi2_dof | 26.3 | 4.875 | 3.909 | 1.605 | 1.554 |
| blank_far.trees.sigma_26-100 | 4.825 | 4.381 | 3.318 | 2.930 | 3.279 |
| blank_far.product.chi2_dof | 15.37 | 10.38 | 3.458 | 1.532 | 1.487 |
| blank_far.product.sigma_26-100 | 3.757 | 3.333 | 1.740 | 1.858 | 2.090 |
| blank_far.product.bias_64-73 | -1.825 | -1.246 | -2.821 | 0.2081 | -0.2666 |
| blank_far.product.shape_tilt | 4.162 | 2.932 | 0.943 | 0.9775 | 1.043 |
| blank_far.product.shape_line | 2.165 | 2.100 | 0.9525 | 0.9521 | 1.077 |
| blank_far.product.lc_beyond_3 | 31.07 | 26.59 | 5.952 | 6.909 | 5.548 |
| blank_far.product.chi2_tail | 100 | 94.93 | 94.93 | 16.67 | 14.49 |
| crab_new_forward.trees.chi2_dof | 46.05 | 10.12 | 8.913 | 7.105 | 5.284 |
| crab_new_forward.trees.pair_chi2 | 1236 | 888.3 | 112.9 | 904.9 | 152.3 |
| crab_new_forward.product.chi2_dof | 8.815 | 7.300 | 8.765 | 5.088 | 4.959 |
| crab_new_forward.product.pair_chi2 | 507.8 | 363.1 | 116.9 | 115.7 | 140.0 |
| crab_new_forward.product.line_mean | -1.857 | -1.542 | -4.150 | -2.065 | -2.154 |
| crab_forward.product.chi2_dof | 6.668 | 6.517 | 7.620 | 4.142 | 4.176 |

**Oddities**
- No errors. Both scorecards exited 0 with 301 metrics, in 753 s and 752 s (0012 took 755 s, 0018 took 753 s). Unit tests: 153 passed, against 152 in 0018, consistent with the one test the card adds.
- Observation counts match 0012 and 0018 in every suite: blank_forward 196/199/199, blank_near 58/61/61, blank_far 138/138/138, crab_forward 3, crab_new_forward 9.
- Usable time in the comparison run is slightly lower than in the candidate: blank_forward product 1185 ks against 1188 ks, blank_far 828 ks against 830 ks.
- `blank_near.product.time_ratio` moved by 6e-5 in the worse direction in 100% of resamples. It is tiny, but usable time depends slightly on the predictions.
- `crab_forward.trees.index_scatter` is exactly 0.0 in the candidate (0.00337 in 0012), on 3 observations. The excess scatter is clipped at zero; it is not a measured improvement.
- `crab_forward` improvements have share 1.000 but z of only 1.3 to 3.3, because there are only 3 observations.
- `blank_far.product.sigma_26-100` is the worst of the three structured runs: 2.090 against 1.740 (0012) and 1.858 (0018). It is neither a target nor a control of the card, and the gate did not look at it.
- Provenance records 8 uncommitted files for `0019-rolling-shape` and 9 for `0019-trees-rolling`; the gate's ledger line was written between the two runs.

**Files**
- `D:/NeuBacH/runs/0019-rolling-shape/scorecard.json`, `verdict.json`, `scorecard.png`; `D:/NeuBacH/runs/0019-rolling-shape.log`
- `D:/NeuBacH/runs/0019-trees-rolling/scorecard.json`; `D:/NeuBacH/runs/0019-trees-rolling.log`
- `docs/experiments/LEDGER.md` (line 0019 appended by the gate)
