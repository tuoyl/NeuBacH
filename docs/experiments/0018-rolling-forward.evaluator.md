## Evaluation of 0018-rolling-forward

**Verdict: ACCEPT** (`D:/NeuBacH/runs/0018-rolling-forward/verdict.json`, 2026-12-03T16:47:21). All numbers below are from that file.

**Reasons (verbatim):** none; `reasons` is `[]` and `errors` is `[]`.

### Pre-checks
- **Registration:** the card SHA-256 `70348db4993647133758e91d` with id 0018 is in `harness/register.jsonl` (registered 16:13:38; scorecard created 16:47:09).
- **Configuration:** it is identical to `docs/experiments/0012-csi-monitors.config.json` except for the name, the model root (`m2_f22n` instead of `m2_f22w`) and the two Crab prediction directories. It does not match `harness/baseline.json`, because this is a forward configuration; the card names 0012 as the gate baseline.
- **Model root:** `D:/NeuBacH/m2_f22n` differs from both `y17_25r_e` and `m2_f22w`.

### Targets
| metric | baseline -> candidate | change | required | share better | met |
|---|---|---|---|---|---|
| blank_far.trees.chi2_dof | 3.909 -> 1.605 | 2.304 | 1.0 | 1.00 | yes |
| blank_near.trees.chi2_dof | 1.357 -> 0.962 | 0.320 | 0.15 | 1.00 | yes |
| blank_far.product.chi2_dof | 3.458 -> 1.532 | 1.926 | 0.8 | 1.00 | yes |
| blank_far.product.bias_64-73 | -2.821 -> +0.208 % | 2.612 | 1.4 | 1.00 | yes |

### Control
| metric | allowed | moved | ok |
|---|---|---|---|
| blank_forward.product.time_ratio | 0.03 | 0.00047 (1.97323 -> 1.97276) | yes |

### Worse in at least 97% of the resamples
The gate's `worse` list is empty because no forward suite is guarded. These 23 are taken from `metrics` in `verdict.json`; all but two are in `blank_near`.

| metric | baseline -> candidate | share worse |
|---|---|---|
| blank_near.trees.sigma_26-100 | 0.907 -> 1.158 % | 1.00 |
| blank_near.trees.sigma_27-35 | 1.416 -> 1.698 % | 0.983 |
| blank_near.trees.sigma_35-50 | 0.888 -> 1.072 % | 0.98 |
| blank_near.trees.sigma_50-64 | 0.969 -> 1.308 % | 0.993 |
| blank_near.trees.sigma_73-102 | 0.879 -> 1.045 % | 1.00 |
| blank_near.trees.sigma_102-154 | 1.111 -> 1.411 % | 1.00 |
| blank_near.trees.sigma_154-258 | 1.612 -> 2.061 % | 0.997 |
| blank_near.trees.shape_tilt | 0.546 -> 0.635 % | 0.97 |
| blank_near.trees.lc_sigma_good | 1.070 -> 1.269 % | 1.00 |
| blank_near.trees.lc_beyond_3 | 1.554 -> 4.334 % | 1.00 |
| blank_near.product.sigma_26-100 | 0.709 -> 0.855 % | 1.00 |
| blank_near.product.sigma_27-35 | 1.054 -> 1.226 % | 0.993 |
| blank_near.product.sigma_50-64 | 0.759 -> 0.937 % | 0.99 |
| blank_near.product.sigma_73-102 | 0.713 -> 0.837 % | 0.997 |
| blank_near.product.sigma_102-154 | 0.907 -> 1.111 % | 0.997 |
| blank_near.product.sigma_154-258 | 1.241 -> 1.614 % | 1.00 |
| blank_near.product.lc_sigma_good | 0.890 -> 1.070 % | 1.00 |
| blank_near.product.lc_sigma_added | 1.053 -> 1.146 % | 0.997 |
| blank_near.product.lc_beyond_3 | 1.359 -> 2.303 % | 0.990 |
| blank_near.product_level.sigma_102-154 | 0.319 -> 0.395 % | 1.00 |
| blank_near.product_level.sigma_154-258 | 1.241 -> 1.614 % | 1.00 |
| blank_forward.product_level.bias_102-154 | 0.212 -> 0.373 % | 1.00 |
| blank_far.product_level.bias_102-154 | 0.316 -> 0.505 % | 1.00 |

Just below the 97% line:
- blank_far.product.bias_102-154: 0.250 -> 0.504 %, share 0.96.
- blank_near.product.lc_sigma_after: 0.611 -> 0.696 %, share 0.92.
- blank_forward and blank_far product_level.sigma_102-154: 0.711 -> 0.906 % and 0.811 -> 1.037 %, share 0.91 each.
- blank_forward.product_level.lc_z_after: 0.885 -> 0.768, share 0.90.

### Better: fifteen most important of the gate's 76
| metric | baseline -> candidate | share better |
|---|---|---|
| blank_far.trees.chi2_dof | 3.909 -> 1.605 | 1.00 |
| blank_far.product.chi2_dof | 3.458 -> 1.532 | 1.00 |
| blank_far.product_level.chi2_dof | 3.420 -> 1.481 | 1.00 |
| blank_far.product.chi2_tail | 94.93 -> 16.67 % | 1.00 |
| blank_far.product.bias_64-73 | -2.821 -> 0.208 % | 1.00 |
| blank_far.trees.bias_64-73 | -3.242 -> 0.248 % | 1.00 |
| blank_far.product.bias_35-50 | -1.671 -> 0.644 % | 0.997 |
| blank_forward.product.chi2_dof | 2.804 -> 1.353 | 1.00 |
| blank_forward.trees.chi2_dof | 3.154 -> 1.415 | 1.00 |
| blank_near.product.chi2_dof | 1.325 -> 0.947 | 1.00 |
| blank_near.trees.chi2_dof | 1.357 -> 0.962 | 1.00 |
| blank_near.product.sigma_64-73 | 0.708 -> 0.429 % | 1.00 |
| blank_near.product.bias_64-73 | -1.176 -> -0.151 % | 1.00 |
| crab_new_forward.product.chi2_dof | 8.765 -> 5.088 (worst 13.43 -> 6.84) | 1.00 |
| crab_forward.product.chi2_dof | 7.620 -> 4.142 (pair_chi2 320.9 -> 186.7, line_scatter 1.132 -> 0.218 %) | 1.00 |

- **Crab line mean** (unpaired, no shares): crab_forward.product -3.886 -> -2.026 %; crab_new_forward.product -4.150 -> -2.065 %.
- **Other "better" entries:** blank_far.trees.sigma_64-73 3.239 -> 2.721 % (0.987) and sigma_27-35 3.933 -> 3.297 % (0.983); the remaining entries are band biases moving towards zero in all three blank suites.

### Standards
Candidate meets 1 of 16; baseline 0012 also meets 1 of 16. Only `tests.failed = 0` is met; the other 15 are "missing" because they refer to suites (`blank`, `crab_tested`, `crab_after`) that a forward configuration does not contain.

### Oddities
- **Run itself:** no errors. It took 753 s against 755 s for 0012, with 152 tests passed and 301 metrics.
- **Observation counts:** identical to 0012 in every suite (blank_forward 196/199/199, near 58/61/61, far 138/138/138, Crab 3 and 9), with the same kiloseconds.
- **Unpaired selection fractions moved by about one observation in the far quarters:** blank_far.product.outside 4.35 -> 5.07 % (blank_forward 3.02 -> 3.52 %); blank_far.product.occulted 72.46 -> 71.74 %; blank_far.trees.flagged 78.99 -> 78.26 %. Since `time_ratio` moves with them (1.96038 -> 1.95970 on far), the control is not exactly zero, though far inside 0.03.
- **crab_new_forward.trees got worse on pairs, below the 97% line:** pair_chi2 112.9 -> 904.9 (share worse 0.70) and line_scatter 0.991 -> 2.613 % (share worse 0.69). Its chi2_dof improved 8.913 -> 7.105 (share better 0.82), and the product usage does not show the pair effect (pair_chi2 116.9 -> 115.7).
- **crab_forward.trees.index_scatter** is exactly 0.0 in the candidate (baseline 0.00337), on 3 observations.
- **Near-quarter losses are wider than the card anticipated.** The card named level scatter at the raw stage and expected nothing in the light curves. The table shows the scatter also worse in the default product and in the light-curve metrics (lc_sigma_good, lc_sigma_added, lc_beyond_3).
- **Provenance:** the scorecard records commit a3f66e8 with 3 uncommitted files and code hash `dbeef4e30e83a7df56853a43`, the same as at registration.

### Files
- `D:/NeuBacH/runs/0018-rolling-forward/scorecard.json`
- `D:/NeuBacH/runs/0018-rolling-forward/verdict.json`
- `D:/NeuBacH/runs/0018-rolling-forward/scorecard.png`
- `D:/NeuBacH/runs/0018-rolling-forward.log`
- `docs/experiments/LEDGER.md` (row 0018 appended by the gate)
