## 0022 csi-scale: ACCEPT

All numbers are from `D:/NeuBacH/runs/0022-csi-scale/verdict.json`, judged against `D:/NeuBacH/runs/0012-csi-monitors`; `errors` is empty and the gate exited 0. The ledger line is written to `docs/experiments/LEDGER.md`. The page was skipped as instructed.

The accept rests on the `trees` stage only. At the `product` and `product_level` stages 37 unguarded metrics are worse than 0012 (listed below), and no forward suite is guarded.

### Pre-checks
- **Required files:** `D:/NeuBacH/m2_f22k/models_live/eras.json` and `D:/NeuBacH/m2_f22k/forward/test_predictions.parquet` both exist.
- **Registration:** the card's SHA-256 starts `146546be81323f82aa748140`, which is the 0022 line of `harness/register.jsonl` (21:11:23). The scorecard was created at 21:52:35.
- **Configuration:** the suites are the forward ones, not those of `harness/baseline.json`; the card names 0012 as the gate baseline. Against `docs/experiments/0012-csi-monitors.config.json`, `table`, `wide_band`, `reduced`, `seconds` and `starts` are the same per suite, and only the predictions differ.
- **One path difference:** `crab_forward.wide_band` points to `crab_m2f22k/` instead of `crab_m2f22w/`, but the two files have the same SHA-256.
- **Model root:** `D:/NeuBacH/m2_f22k`, which is neither `y17_25r_e` nor `m2_f22w`.

### Reasons (verbatim)
None: `reasons` is `[]`.

### Targets
| metric | 0012 -> 0022 | change (asked) | share better | z | met |
|---|---|---|---|---|---|
| blank_far.trees.sigma_26-100 | 3.318 -> 1.674 % | +1.644 (1.0) | 99.3% | 2.57 | yes |
| blank_far.trees.chi2_dof | 3.909 -> 3.414 | +0.496 (0.15) | 100% | 2.67 | yes |

### Controls
| metric | 0012 -> 0022 | moved (allowed) | ok |
|---|---|---|---|
| blank_near.product.sigma_26-100 | 0.7092 -> 0.7242 % | 0.0150 (0.08) | yes |
| blank_near.product.lc_beyond_3 | 1.359 -> 1.284 % | 0.0755 (0.6) | yes |
| blank_near.trees.lc_sigma_good | 1.070 -> 1.088 % | 0.0180 (0.08) | yes |
| crab_new_forward.trees.chi2_dof | 8.913 -> 9.750 | 0.837 (1.0) | yes |
| blank_forward.product.time_ratio | 1.9732 -> 1.9746 | 0.0013 (0.03) | yes |

The Crab control used 84% of its allowance, and it is worse in 100% of the resamples (z 5.0).

### Guarded metrics and standards
- **Guarded:** the gate's `worse` list is empty. Only `tests.failed` (0) is guarded here, because the guarded suites are not in a forward configuration.
- **Standards:** the candidate meets 1 of 16 (`tests.failed`); the other 15 are missing because those suites are absent. 0012 also meets 1 of 16.

### Worse than 0012 in at least 97% of resamples and beyond the slack (37 metrics, unguarded)
The slack is max(unit slack, 2% of baseline), as in `gate.py`. Share of resamples worse is in brackets. `blank_forward` is the union of near and far.

- **blank_near.trees:** chi2_dof 1.357 -> 1.466 (100%, z 6.6); chi2_tail 29.31 -> 34.48 % (100%)
- **blank_near.product:** shape_tilt 0.470 -> 0.553 % (100%)
- **blank_near.product_level:** sigma_26-100 0.353 -> 0.409 % (98.7%); sigma_27-35 0.629 -> 0.700 % (99.7%); bias_50-64 0.163 -> 0.222 % (98.7%); sigma_50-64 0.383 -> 0.452 % (99.7%); sigma_73-102 0.478 -> 0.552 % (99%); shape_tilt 0.478 -> 0.560 % (100%); lc_sigma_good 0.548 -> 0.590 % (99.3%); lc_sigma_added 0.849 -> 0.897 % (98.3%)
- **blank_far.product:** bias_50-64 0.172 -> 0.504 % (97%); shape_line 0.953 -> 1.188 % (98%); shape_tilt 0.943 -> 1.209 % (99.7%)
- **blank_far.product_level:** bias_27-35 0.496 -> 1.051 % (100%); sigma_27-35 1.347 -> 2.098 % (100%); sigma_35-50 1.485 -> 2.338 % (98.3%); bias_50-64 0.224 -> 0.788 % (100%, z 4.7); sigma_50-64 0.765 -> 1.062 % (100%); shape_tilt 0.929 -> 1.207 % (99.7%); lc_sigma_good 1.161 -> 1.795 % (99.7%)
- **blank_forward.trees:** chi2_tail 75.51 -> 77.04 % (100%)
- **blank_forward.product:** shape_tilt 0.856 -> 1.079 % (98.3%)
- **blank_forward.product_level:** sigma_26-100 0.854 -> 1.256 % (98%); bias_27-35 0.237 -> 0.657 % (100%); sigma_27-35 1.244 -> 1.864 % (99.7%); sigma_35-50 1.292 -> 1.984 % (97.7%); bias_50-64 0.204 -> 0.601 % (100%, z 5.0); sigma_50-64 0.671 -> 0.951 % (99.7%); shape_tilt 0.841 -> 1.072 % (98.7%); lc_sigma_good 1.019 -> 1.543 % (99.3%)
- **crab_forward (3 observations):** trees.chi2_dof 7.982 -> 8.942 (100%); trees.chi2_worst 14.37 -> 15.98 (100%); product.chi2_dof 7.620 -> 7.965 (97%); product.chi2_worst 13.02 -> 13.93 (97%)
- **crab_new_forward (9 observations):** trees.chi2_dof 8.913 -> 9.750 (100%, z 5.0); product.chi2_dof 8.765 -> 9.188 (100%)

A further 25 metrics are beyond the slack with a share of 90-97%. Almost all are blank_far / blank_forward `product` and `product_level`, for example: blank_far.product.lc_sigma_good 1.577 -> 2.186 % (95.3%); blank_far.product.lc_beyond_3 5.95 -> 9.19 % (91.7%); blank_far.product_level.sigma_26-100 1.000 -> 1.475 % (96.3%); blank_far.product_level.lc_sigma_after 1.205 -> 2.231 % (95.3%); blank_far.product_level.lc_z_good 1.637 -> 2.142 (95.7%)

### Better: twelve picked from the gate's `better` list of 62
| metric | 0012 -> 0022 | share better |
|---|---|---|
| blank_far.trees.sigma_26-100 | 3.318 -> 1.674 % | 99.3% |
| blank_far.trees.chi2_dof | 3.909 -> 3.414 | 100% |
| blank_far.trees.lc_beyond_3 | 12.36 -> 6.58 % | 100% |
| blank_far.trees.lc_z_good | 2.722 -> 1.672 | 98.3% |
| blank_far.trees.sigma_102-154 | 3.835 -> 1.689 % | 99.3% |
| blank_far.trees.shape_line | 1.018 -> 0.939 % | 99.7% |
| blank_forward.trees.sigma_26-100 | 2.828 -> 1.491 % | 100% |
| blank_forward.trees.shape_line | 1.099 -> 0.969 % | 100% (z 5.4) |
| blank_far.product.bias_64-73 | -2.821 -> -2.210 % | 100% |
| blank_far.product_level.bias_26-100 | -0.606 -> -0.000 % | 98.3% |
| blank_near.product.bias_102-154 | 0.644 -> 0.242 % | 100% (z 5.2) |
| crab_new_forward.trees.line_scatter | 0.991 -> 0.794 % | 97.7% |

### 0012 -> 0022, requested rows
Share of resamples worse is in brackets.

| metric | blank_near | blank_far |
|---|---|---|
| trees.bias_26-100 (%) | -0.117 -> -0.138 (66%) | -0.592 -> -0.615 (52%) |
| trees.sigma_26-100 (%) | 0.907 -> 0.851 (24%) | 3.318 -> 1.674 (0.7%) |
| trees.chi2_dof | 1.357 -> 1.466 (100%) | 3.909 -> 3.414 (0%) |
| trees.lc_sigma_good (%) | 1.070 -> 1.088 (56%) | 3.419 -> 2.131 (5%) |
| product.sigma_26-100 (%) | 0.709 -> 0.724 (59%) | 1.740 -> 1.827 (60%) |
| product.chi2_dof | 1.326 -> 1.350 (79%) | 3.458 -> 3.302 (13%) |
| product.shape_tilt (%) | 0.470 -> 0.553 (100%) | 0.943 -> 1.209 (99.7%) |
| product.shape_line (%) | 0.736 -> 0.689 (4%) | 0.953 -> 1.188 (98%) |
| product.bias_64-73 (%) | -1.176 -> -1.040 (0%) | -2.821 -> -2.210 (0%) |
| product.lc_sigma_good (%) | 0.890 -> 0.923 (60%) | 1.577 -> 2.186 (95.3%) |
| product.lc_beyond_3 (%) | 1.359 -> 1.284 (36%) | 5.952 -> 9.191 (91.7%) |

| crab_new_forward | 0012 -> 0022 | share worse |
|---|---|---|
| trees.chi2_dof | 8.913 -> 9.750 | 100% |
| trees.pair_chi2 | 112.9 -> 116.3 | 68% |
| product.chi2_dof | 8.765 -> 9.188 | 100% |
| product.pair_chi2 | 116.9 -> 115.9 | 47% |
| product.line_mean (%) | -4.150 -> -4.104 | information only, no share |

### Oddities
- **Gain does not reach the product on the far quarters:** on blank_far, `product.sigma_26-100` goes 1.740 -> 1.827 % (not beyond the slack), and `product` shape_tilt, shape_line and the light curves, plus most `product_level` sigmas, are worse.
- **Code hash:** the scorecard's code hash is `cdd88e58…`, while the one stored at registration is `34f10636…` (same as 0021). `src/neubach/models/structured.py` changed after registration, as the card's `change` field announces; 7 files are uncommitted.
- **Pre-card emulation:** the card's `mechanism` states that an emulation with the prototype was run before registration and quotes its results on the far quarters and the August 2024 campaign. `docs/harness.md` section 4 says nothing related to the experiment is run before registration. I did not assess this.
- **Run time:** 813 s, against 755 s for 0012 and 457 s for 0021; no errors, exit 0.
- **Tests:** 155 passed (0012: 148; 0021: 154).
- **Observation counts:** the same as 0012 in every suite (196/199/199, 58/61/61, 138/138/138, 3, 9). Usable time is 1189 ks against 1188 ks on blank_forward and 831 ks against 830 ks on blank_far.
- **`lc_z_after` counted as better:** `blank_near.product.lc_z_after` 0.502 -> 0.557 is in the `better` list because its target is 1; it is still far from 1.
- **`chi2_tail` / `chi2_worst`:** the four such entries in the worse list are among the metrics the rules exempt from guarding anyway.
