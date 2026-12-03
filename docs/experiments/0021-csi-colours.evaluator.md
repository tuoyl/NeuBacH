## 0021 csi-colours: REJECT

All numbers below are from `D:/NeuBacH/runs/0021-csi-colours/verdict.json` (judged against `D:/NeuBacH/runs/0012-csi-monitors`, `errors` empty).

### Pre-checks
- **Required files:** `D:/NeuBacH/m2_f22c/models_live/eras.json` and `D:/NeuBacH/m2_f22c/forward/test_predictions.parquet` both exist.
- **Registration:** the card's SHA-256 starts `088b0958ceeffaa17428a162`, which is the 0021 line in `harness/register.jsonl` (registered 20:35:31). The registered code hash `34f10636…` equals the code hash in the scorecard.
- **Configuration:** the suites are the forward ones, not those of `harness/baseline.json`; the card names 0012 as the gate baseline. Against the 0012 config, `table`, `wide_band`, `reduced`, `seconds` and `starts` are the same per suite, and only the predictions differ.
- **One path difference:** `crab_forward.wide_band` points to `crab_m2f22c/` instead of `crab_m2f22w/`, but the two files have the same SHA-256.
- **Model root:** `D:/NeuBacH/m2_f22c`, which is neither the baseline root `y17_25r_e` nor `m2_f22w`.

### Reasons (verbatim)
1. `target not met: blank_far.trees.sigma_26-100 better by 0.96 (asked 0.8) in 89.0% of the resamples (asked 97.5%)`
2. `target not met: blank_far.trees.chi2_dof better by 0.341 (asked 0.2) in 96.0% of the resamples (asked 97.5%)`
3. `target not met: blank_near.trees.chi2_dof better by -0.0816 (asked 0.05) in 0.0% of the resamples (asked 97.5%)`
4. `control moved: blank_near.product.sigma_26-100 by 0.0923, allowed 0.08`

### Targets
| metric | 0012 -> 0021 | change (asked) | share better | z | met |
|---|---|---|---|---|---|
| blank_far.trees.sigma_26-100 | 3.318 -> 2.358 % | +0.960 (0.8) | 89.0% | 1.26 | no |
| blank_far.trees.chi2_dof | 3.909 -> 3.569 | +0.341 (0.2) | 96.0% | 1.71 | no |
| blank_near.trees.chi2_dof | 1.357 -> 1.439 | -0.0816 (0.05) | 0.0% | -3.66 | no |

### Controls
| metric | 0012 -> 0021 | moved (allowed) | ok |
|---|---|---|---|
| blank_near.product.sigma_26-100 | 0.7092 -> 0.8016 % | 0.0923 (0.08) | no |
| blank_near.product.lc_beyond_3 | 1.359 -> 1.885 % | 0.526 (0.6) | yes |
| blank_forward.product.time_ratio | 1.973 -> 1.978 | 0.0045 (0.03) | yes |

### Guarded metrics and standards
- **Guarded:** none of the guarded suites exist in this configuration, so the gate's `worse` list is empty. `tests.failed` is 0.
- **Standards:** the candidate meets 1 of 16 (`tests.failed`); the other 15 are missing because those suites are absent. 0012 also meets 1 of 16.

### Worse than 0012 in at least 97% of resamples and beyond the slack (54 metrics, unguarded)
The slack is max(unit slack, 2% of baseline), as in `gate.py`. Share of resamples worse is in brackets. `blank_forward` is the union of near and far.

**blank_near.trees:** chi2_dof 1.357 -> 1.439 (100%); lc_sigma_good 1.070 -> 1.243 % (100%); lc_beyond_3 1.554 -> 2.944 % (100%); bias_73-102 -0.447 -> -0.583 % (99.7%); sigma_35-50 0.888 -> 0.987 % (97%)

**blank_near.product:** sigma_26-100 0.709 -> 0.802 % (99%); bias_26-100 -0.077 -> -0.308 % (97%); bias_35-50 -0.862 -> -1.094 % (100%); sigma_50-64 0.759 -> 0.857 % (98.3%); bias_64-73 -1.176 -> -1.244 % (99%); bias_73-102 -0.113 -> -0.392 % (98.7%); sigma_154-258 1.241 -> 1.375 % (98.7%); lc_sigma_good 0.890 -> 1.047 % (100%); lc_sigma_added 1.053 -> 1.186 % (100%); lc_sigma_after 0.611 -> 0.860 % (100%)

**blank_near.product_level:** sigma_26-100 0.353 -> 0.455 % (100%); sigma_27-35 0.629 -> 0.746 % (100%); sigma_50-64 0.383 -> 0.477 % (100%); bias_73-102 -0.563 -> -0.645 % (100%); bias_102-154 0.002 -> -0.274 % (99.7%); sigma_102-154 0.319 -> 0.396 % (99.3%); sigma_154-258 1.241 -> 1.375 % (98.7%); lc_sigma_good 0.548 -> 0.696 % (100%); lc_z_added 1.079 -> 1.195 (99.7%); lc_sigma_added 0.849 -> 0.993 % (100%); lc_sigma_after 0.519 -> 0.681 % (100%); lc_beyond_3 0.868 -> 1.244 % (98.3%)

**blank_far.product:** shape_tilt 0.943 -> 1.207 % (99.7%); lc_z_good 1.545 -> 2.192 (99%); lc_sigma_good 1.577 -> 2.689 % (99.3%); lc_beyond_3 5.952 -> 9.349 % (99.3%)

**blank_far.product_level:** sigma_27-35 1.347 -> 1.939 % (100%); bias_50-64 0.224 -> 0.545 % (100%); sigma_50-64 0.765 -> 1.179 % (99.7%); shape_tilt 0.929 -> 1.231 % (99.7%); lc_z_good 1.637 -> 2.262 (99.7%); lc_sigma_good 1.161 -> 2.038 % (99.7%)

**blank_forward.trees:** bias_26-100 -0.436 -> -0.792 % (98%)

**blank_forward.product:** shape_tilt 0.856 -> 1.055 % (98.3%); lc_z_good 1.389 -> 1.913 (98.7%); lc_sigma_good 1.446 -> 2.330 % (99.7%); lc_beyond_3 4.574 -> 7.114 % (99.7%)

**blank_forward.product_level:** sigma_27-35 1.244 -> 1.725 % (100%); bias_50-64 0.204 -> 0.418 % (100%); sigma_50-64 0.671 -> 1.036 % (99.7%); shape_tilt 0.841 -> 1.071 % (99.7%); lc_z_good 1.486 -> 1.984 (99.3%); lc_sigma_good 1.019 -> 1.751 % (100%)

**crab_forward (3 observations):** trees.chi2_dof 7.982 -> 9.510 (100%); trees.chi2_worst 14.37 -> 16.85 (100%)

**crab_new_forward (9 observations):** trees.chi2_dof 8.913 -> 10.68 (100%, z 10.2); trees.chi2_worst 14.06 -> 16.02 (100%); product.chi2_dof 8.765 -> 9.313 (100%); product.chi2_worst 13.43 -> 14.68 (100%)

### Better: twelve picked from the gate's `better` list of 27
| metric | 0012 -> 0021 | share better |
|---|---|---|
| blank_near.product.bias_154-258 | 1.168 -> 0.549 % | 100% (z 9.3) |
| blank_near.trees.bias_154-258 | 1.132 -> 0.590 % | 100% (z 8.3) |
| blank_far.product.bias_154-258 | 0.666 -> 0.138 % | 99.3% |
| blank_near.product.bias_102-154 | 0.644 -> 0.068 % | 99.7% |
| blank_forward.product_level.bias_102-154 | 0.212 -> 0.029 % | 100% |
| blank_near.product.bias_50-64 | 0.626 -> 0.429 % | 100% |
| blank_near.product.lc_z_after | 0.502 -> 0.759 | 100% |
| blank_far.product_level.bias_64-73 | -2.798 -> -2.494 % | 99.7% |
| blank_far.product_level.bias_73-102 | -0.896 -> -0.629 % | 99.7% |
| blank_far.product_level.bias_26-100 | -0.606 -> -0.392 % | 99.7% |
| blank_near.product.shape_line | 0.736 -> 0.673 % | 99.3% |
| crab_forward.trees.pair_chi2 (3 obs) | 250.3 -> 218.1 | 100% |

### Requested table, 0012 -> 0021
Brackets give the share of resamples worse (w) or better (b).

| metric | blank_near | blank_far |
|---|---|---|
| trees.bias_26-100 (%) | -0.117 -> -0.300 (w 94.7%) | -0.592 -> -1.031 (w 95.3%) |
| trees.sigma_26-100 (%) | 0.907 -> 0.984 (w 94%) | 3.318 -> 2.358 (b 89%) |
| trees.chi2_dof | 1.357 -> 1.439 (w 100%) | 3.909 -> 3.569 (b 96%) |
| product.sigma_26-100 (%) | 0.709 -> 0.802 (w 99%) | 1.740 -> 2.250 (w 80.7%) |
| product.chi2_dof | 1.325 -> 1.333 (w 59.7%) | 3.458 -> 3.410 (b 61%) |
| product.shape_tilt (%) | 0.470 -> 0.488 (w 74.3%) | 0.943 -> 1.207 (w 99.7%) |
| product.shape_line (%) | 0.736 -> 0.673 (b 99.3%) | 0.953 -> 0.897 (b 94%) |
| product.bias_64-73 (%) | -1.176 -> -1.244 (w 99%) | -2.821 -> -2.632 (b 88%) |
| product.lc_beyond_3 (%) | 1.359 -> 1.885 (w 94%) | 5.952 -> 9.349 (w 99.3%) |

| crab_new_forward | 0012 -> 0021 |
|---|---|
| trees.chi2_dof | 8.913 -> 10.68 (w 100%) |
| trees.pair_chi2 | 112.9 -> 112.7 (w 51.3%) |
| product.chi2_dof | 8.765 -> 9.313 (w 100%) |
| product.pair_chi2 | 116.9 -> 126.3 (w 79.7%) |
| product.line_mean (%) | -4.150 -> -4.836 (no resample share) |

### Oddities
- **Page is empty:** `scripts/harness/page.py` exited 0 and wrote `scorecard.png`, but the panels have no data. It appears to draw only the `blank`, `crab_tested` and `crab_after` suites, which this forward configuration does not have.
- **Scorecard faster than 0012:** 457 s against 755 s, with every suite about 40% faster. Nothing is missing: 301 metrics, no null values, and the same observation counts per suite and case.
- **Slightly more usable time:** product exposure is 1191 ks against 1188 ks on `blank_forward` and 833 ks against 830 ks on `blank_far`. `time_ratio` is higher in 100% of resamples but inside its control.
- **Unit tests:** 154 passed, 0 failed (0012 had 148).
- **Gate exit code 1:** this came with the REJECT verdict and no error text.
- **Unused file:** `D:/NeuBacH/crab_m2f22c/seconds.parquet` differs from `crab_frozen/seconds.parquet`, but the config uses the `crab_frozen` one, as 0012 does.
