## Experiment 0017 (line-67-rigidity): verdict ACCEPT

All numbers below are from `D:/NeuBacH/runs/0017-line-67-rigidity/verdict.json`. The gate wrote the 0017 line to the ledger (accept). `--sealed` was not used.

### Pre-checks
- **Registration:** the card's SHA-256 starts `9a8d06c5ebe903a9374f0059` and matches line 16 of `harness/register.jsonl` (id 0017, registered 2026-12-03T14:48:28).
- **Calibration files:** `D:/NeuBacH/m2_hyb4/models_live/eras.json` (written 15:36) and `D:/NeuBacH/crab_m2hyb4/predictions.parquet` both exist.
- **Config against `harness/baseline.json`:** same suites, `starts`, table, wide_band, reduced and seconds. The model root differs (`D:/NeuBacH/m2_hyb4` against `D:/NeuBacH/y17_25r_e`), as do the predictions; the card names both as new data.
- **Crab wide_band:** the path differs (`crab_m2hyb4/wide_band.parquet` against `crab_r5/wide_band.parquet`), but the two files have the same SHA-256.

### Reasons (verbatim)
`reasons: []`, `errors: []`

### Targets
| metric | required | change | share_better | z | met |
|---|---|---|---|---|---|
| blank.trees.shape_line | 0.12 | 0.2503 (1.144 -> 0.8935 %) | 1.0 | 4.72 | yes |
| blank_new.trees.shape_line | 0.15 | 0.3275 (1.052 -> 0.7242 %) | 1.0 | 3.39 | yes |
| blank_new.product.sigma_64-73 | 0.08 | 0.2533 (1.127 -> 0.8736 %) | 1.0 | 2.41 | yes |

### Controls
| metric | within | moved | ok |
|---|---|---|---|
| blank.trees.sigma_73-102 | 0.005 | 0.0 | yes |
| blank_new.trees.sigma_73-102 | 0.005 | 0.0 | yes |
| blank.product.time_ratio | 0.03 | 1.08e-06 | yes |

### Guarded metrics listed as worse
None (`worse: []`).

The metric that rejected 0016, blank.product.sigma_64-73, goes 0.8811 -> 0.8563 % (share_worse 0.223), so it is neither worse nor listed as better.

### Metrics listed as better (18)
| metric | baseline -> candidate | share_better |
|---|---|---|
| blank.trees.sigma_64-73 | 1.318 -> 1.101 % | 1.0 |
| blank.trees.shape_line | 1.144 -> 0.8935 % | 1.0 |
| blank.product_level.lc_sigma_good | 0.7092 -> 0.6785 % | 1.0 |
| blank.product_level.lc_beyond_3 | 0.3498 -> 0.2729 % | 0.997 |
| blank_new.trees.bias_64-73 | 0.3821 -> 0.1148 % | 1.0 |
| blank_new.trees.sigma_64-73 | 1.386 -> 1.155 % | 0.983 |
| blank_new.trees.shape_line | 1.052 -> 0.7242 % | 1.0 |
| blank_new.trees.chi2_tail | 5.303 -> 4.293 % | 1.0 |
| blank_new.product.sigma_64-73 | 1.127 -> 0.8736 % | 1.0 |
| blank_new.product.shape_line | 0.9741 -> 0.6706 % | 1.0 |
| blank_new.product.chi2_tail | 6.452 -> 4.715 % | 0.993 |
| blank_new.product_level.sigma_26-100 | 0.7252 -> 0.6939 % | 1.0 |
| blank_new.product_level.sigma_64-73 | 1.119 -> 0.8097 % | 1.0 |
| blank_new.product_level.shape_line | 0.8726 -> 0.6166 % | 1.0 |
| blank_new.product_level.chi2_tail | 6.203 -> 4.218 % | 1.0 |
| blank_new.product_level.lc_sigma_good | 0.9365 -> 0.8919 % | 1.0 |
| blank_new.product_level.lc_sigma_after | 0.9335 -> 0.8949 % | 1.0 |
| crab_tested.trees.pair_chi2 | 117.7 -> 108.4 | 0.98 |

### Standards (absolute)
The candidate meets 12 of 16. The baseline also meets 12 of 16, with the same four failing; I counted the baseline by applying the bounds to the baseline values in `verdict.json`, since the gate only reports the candidate count.

| metric | bounds | baseline | candidate | candidate ok |
|---|---|---|---|---|
| tests.failed | [0, 0] | 0 | 0 | yes |
| blank.product.sigma_26-100 | <= 0.7 | 0.681 | 0.6835 | yes |
| blank.product.sigma_64-73 | <= 1.0 | 0.8811 | 0.8563 | yes |
| blank.product.bias_26-100 | [-0.2, 0.2] | -0.05396 | -0.04394 | yes |
| blank.product.chi2_dof | [0.85, 1.15] | 0.9714 | 0.9939 | yes |
| blank.product.lc_z_good | [0.85, 1.15] | 1.008 | 1.010 | yes |
| blank.product.lc_z_added | [0.85, 1.15] | 1.010 | 1.009 | yes |
| blank.product.lc_z_after | [0.85, 1.15] | 1.019 | 1.028 | yes |
| blank.product.inject_10.pull | [0.85, 1.15] | 1.034 | 1.042 | yes |
| blank.product.inject_10.bias | [-0.2, 0.2] | -0.01894 | -0.002878 | yes |
| blank.product.time_ratio | >= 2.0 | 2.129 | 2.129 | yes |
| crab_tested.product.chi2_dof | <= 1.2 | 1.287 | 1.278 | NO |
| crab_tested.product.index_scatter | <= 0.004 | 0.003264 | 0.00325 | yes |
| crab_tested.product.lc_chi2_bin | [0.85, 1.15] | 0.8207 | 0.8359 | NO |
| crab_after.product.chi2_dof | <= 1.5 | 2.130 | 2.165 | NO |
| crab_after.product.index_scatter | <= 0.004 | 0.00516 | 0.005062 | NO |

### Oddities
- **Run itself:** nothing unusual. It took 1353 s (baseline 1334 s), produced 224 metrics, and every suite has the same observation counts as the baseline (blank 289/297/297, blank_new 396/403/403, crab_tested 18, crab_after 9). Exit code 0.
- **Tests:** 152 passed with 72 warnings; the baseline run had 139 passed.
- **Files outside the card's `change` field:** `src/neubach/models/structured.py` and `tests/test_structured.py` are modified and uncommitted, and the card does not list them. I did not check whether they date from 0016 or earlier.
- **Metrics that moved the wrong way in at least 98% of resamples but are not in the gate's `worse` list:**

| metric | baseline -> candidate | share_worse | z |
|---|---|---|---|
| blank.product.chi2_tail | 4.377 -> 6.397 % | 1.000 | 2.0 |
| blank.trees.chi2_tail | 3.46 -> 4.152 % | 1.000 | 1.5 |
| blank.product_level.sigma_73-102 | 0.5916 -> 0.5938 % | 1.000 | 3.1 |
| blank.product.sigma_73-102 | 0.7509 -> 0.7528 % | 0.990 | 2.8 |
| blank_new.product_level.bias_26-100 | -0.06911 -> -0.09103 % | 0.997 | 3.3 |
| blank_new.product.bias_26-100 | -0.07877 -> -0.1006 % | 0.983 | 2.8 |
| crab_after.product.flux_scatter | 1.039 -> 1.059 % | 0.993 | 2.9 |
| crab_after.product.chi2_worst | 5.529 -> 5.889 | 0.980 | 2.3 |
| crab_tested.trees.flux_scatter | 0.6205 -> 0.6342 % | 0.980 | 2.2 |

  `verdict.json` does not say why each was left out (under the slack, or not guarded). The two chi2_tail rows on blank before 2020-06 are the largest moves, and they go the opposite way to the chi2_tail gains on blank_new.
- **Card expectation on the Crab:** the card expected the product's `line_scatter` and `pair_chi2` to be somewhat better; the gate lists neither as better. The only Crab metric listed as better is crab_tested.trees.pair_chi2. crab_after.product.chi2_dof goes 2.130 -> 2.165.

### Files
- `D:/NeuBacH/runs/0017-line-67-rigidity/scorecard.json`
- `D:/NeuBacH/runs/0017-line-67-rigidity/verdict.json`
- `D:/NeuBacH/runs/0017-line-67-rigidity/scorecard.png` (page against the baseline)
- `D:/NeuBacH/runs/0017-line-67-rigidity.log`
- `docs/experiments/LEDGER.md` (0017 line appended by the gate)
