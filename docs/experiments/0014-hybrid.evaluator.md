## Experiment 0014 (hybrid): REJECT

All numbers are from `D:/NeuBacH/runs/0014-hybrid/verdict.json` (judged 2026-12-03T11:54:06 against `D:/NeuBacH/runs/0007-calibration-by-era`).

### Checks before the run
- **Registration:** the card's SHA-256 starts `ed25c9fc84ab30374c7c6bcd`, which matches line 13 of `harness/register.jsonl` (id 0014, registered 2026-12-03T10:42:24).
- **Configuration:** the model root is `D:/NeuBacH/m2_hyb`, against `D:/NeuBacH/y17_25r_e` for the baseline. Per suite, `table`, `wide_band`, `reduced`, `seconds`, `starts` and `injection` are the same as in `harness/baseline.json` for the blank suites.
- **Stated differences:** the prediction files differ (`m2_hyb/cross_live`, `crab_m2hyb`), as the card says.
- **Unstated difference:** the Crab `wide_band` path is `crab_m2hyb/wide_band.parquet` instead of `crab_r5/wide_band.parquet`. The card does not mention it, but the two files are byte-identical (same SHA-256, `c266bcc5...`).

### Verdict and reasons
- Verdict: **reject**
- `errors`: empty
- Reason, verbatim: "35 guarded metrics are worse: blank.trees.sigma_26-100, blank.trees.sigma_73-102, blank.trees.sigma_102-154, blank.trees.lc_sigma_good, blank.trees.lc_beyond_3 ..."

### Targets (both met)
| metric | required | change | z | share better | met |
|---|---|---|---|---|---|
| blank.trees.shape_line | 0.15 | 0.337 (1.144 -> 0.8062 %) | 4.4 | 1.00 | yes |
| blank_new.trees.shape_line | 0.12 | 0.327 (1.052 -> 0.7251 %) | 3.1 | 1.00 | yes |

### Controls (all within)
| metric | within | moved | ok |
|---|---|---|---|
| blank.trees.sigma_26-100 | 0.08 | 0.0527 | yes |
| blank_new.trees.sigma_26-100 | 0.08 | 0.0322 | yes |
| blank.product.time_ratio | 0.03 | 0.000016 | yes |

`blank.trees.sigma_26-100` passes as a control (moved 0.053 < 0.08) but is also on the guarded-worse list (1.004 -> 1.057 %, worse in 99% of the resamples).

### Guarded metrics worse (35)
Baseline -> candidate, with the share of resamples that are worse.

| metric | baseline -> candidate | share worse |
|---|---|---|
| blank.trees.sigma_26-100 | 1.004 -> 1.057 % | 99% |
| blank.trees.sigma_73-102 | 0.9997 -> 1.168 % | 100% |
| blank.trees.sigma_102-154 | 1.29 -> 1.383 % | 100% |
| blank.trees.lc_sigma_good | 1.127 -> 1.193 % | 99% |
| blank.trees.lc_beyond_3 | 1.598 -> 2.276 % | 100% |
| blank.product.sigma_26-100 | 0.681 -> 0.7362 % | 99% |
| blank.product.sigma_27-35 | 0.8477 -> 0.9493 % | 100% |
| blank.product.sigma_73-102 | 0.7509 -> 0.8414 % | 100% |
| blank.product.shape_tilt | 0.5704 -> 0.6855 % | 100% |
| blank.product.chi2_dof | 0.9714 -> 1.331 | 100% |
| blank.product.lc_sigma_good | 0.8512 -> 0.9481 % | 100% |
| blank.product.lc_sigma_added | 0.9191 -> 1.102 % | 100% |
| blank.product.lc_beyond_3 | 0.6717 -> 1.239 % | 100% |
| blank.product.inject_0.pull | 1.038 -> 1.265 | 100% |
| blank.product.inject_0.error | 1.506 -> 1.784 mCrab | 100% |
| blank.product.inject_10.pull | 1.034 -> 1.262 | 100% |
| blank.product.inject_10.error | 1.512 -> 1.789 mCrab | 100% |
| blank.product.inject_100.pull | 1.029 -> 1.245 | 100% |
| blank.product.inject_100.error | 1.565 -> 1.845 mCrab | 100% |
| blank.product_level.sigma_26-100 | 0.4644 -> 0.5766 % | 100% |
| blank.product_level.sigma_27-35 | 0.5825 -> 0.8538 % | 100% |
| blank.product_level.sigma_35-50 | 0.5961 -> 0.7546 % | 100% |
| blank.product_level.sigma_102-154 | 0.4336 -> 0.5309 % | 100% |
| blank.product_level.lc_sigma_good | 0.7092 -> 0.8034 % | 99% |
| blank.product_level.lc_sigma_added | 0.7708 -> 0.9891 % | 100% |
| blank.product_level.lc_sigma_after | 0.8822 -> 1.04 % | 99% |
| blank_new.trees.sigma_73-102 | 1.043 -> 1.315 % | 100% |
| blank_new.trees.sigma_102-154 | 1.409 -> 1.554 % | 99% |
| blank_new.product.sigma_73-102 | 0.8466 -> 0.9473 % | 99% |
| blank_new.product.chi2_dof | 1.052 -> 1.204 | 100% |
| blank_new.product.lc_sigma_after | 1.086 -> 1.235 % | 100% |
| blank_new.product_level.sigma_73-102 | 0.5957 -> 0.7579 % | 100% |
| blank_new.product_level.lc_sigma_added | 0.9415 -> 1.089 % | 99% |
| blank_new.product_level.lc_sigma_after | 0.9335 -> 1.146 % | 100% |
| crab_after.product.lc_beyond_3 | 0.04114 -> 0.2057 % | 100% |

### Metrics better (25)
| metric | baseline -> candidate |
|---|---|
| blank.trees.sigma_27-35 | 1.309 -> 1.234 % |
| blank.trees.sigma_64-73 | 1.318 -> 1.118 % |
| blank.trees.bias_154-258 | 0.3699 -> 0.1506 % |
| blank.trees.sigma_154-258 | 1.779 -> 1.619 % |
| blank.trees.shape_line | 1.144 -> 0.8062 % |
| blank_new.trees.sigma_27-35 | 1.559 -> 1.451 % |
| blank_new.trees.bias_50-64 | 0.2977 -> 0.1258 % |
| blank_new.trees.bias_64-73 | 0.3821 -> 0.06134 % |
| blank_new.trees.sigma_154-258 | 1.952 -> 1.811 % |
| blank_new.trees.shape_line | 1.052 -> 0.7251 % |
| blank_new.product.bias_35-50 | -0.2049 -> -0.1366 % |
| blank_new.product.sigma_154-258 | 1.25 -> 1.135 % |
| blank_new.product.shape_line | 0.9741 -> 0.6876 % |
| blank_new.product.lc_z_good | 1.158 -> 1.067 |
| blank_new.product.lc_z_added | 1.113 -> 1.027 |
| blank_new.product_level.sigma_154-258 | 1.25 -> 1.135 % |
| blank_new.product_level.shape_line | 0.8726 -> 0.6597 % |
| blank_new.product_level.lc_z_added | 1.172 -> 1.065 |
| crab_tested.trees.chi2_dof | 1.479 -> 1.228 |
| crab_tested.trees.chi2_worst | 2.289 -> 1.817 |
| crab_tested.trees.pair_chi2 | 117.7 -> 87.44 |
| crab_after.trees.chi2_dof | 2.443 -> 2.042 |
| crab_after.trees.chi2_worst | 5.41 -> 4.321 |
| crab_after.product.chi2_dof | 2.13 -> 1.495 |
| crab_after.product.chi2_worst | 5.529 -> 3.902 |

### Standards (absolute)
The candidate meets 9 of 16; the baseline meets 12 of 16. The baseline count comes from applying the same limits to the baseline values in this `verdict.json`, and agrees with the baseline's own `verdict.json`.

| standard | limits | baseline | candidate |
|---|---|---|---|
| tests.failed | [0, 0] | 0 ok | 0 ok |
| blank.product.sigma_26-100 | <= 0.7 | 0.681 ok | 0.7362 NOT |
| blank.product.sigma_64-73 | <= 1.0 | 0.8811 ok | 0.8578 ok |
| blank.product.bias_26-100 | [-0.2, 0.2] | -0.05396 ok | 0.03149 ok |
| blank.product.chi2_dof | [0.85, 1.15] | 0.9714 ok | 1.331 NOT |
| blank.product.lc_z_good | [0.85, 1.15] | 1.008 ok | 1.016 ok |
| blank.product.lc_z_added | [0.85, 1.15] | 1.01 ok | 1.004 ok |
| blank.product.lc_z_after | [0.85, 1.15] | 1.019 ok | 0.9591 ok |
| blank.product.inject_10.pull | [0.85, 1.15] | 1.034 ok | 1.262 NOT |
| blank.product.inject_10.bias | [-0.2, 0.2] | -0.01894 ok | 0.1498 ok |
| blank.product.time_ratio | >= 2.0 | 2.129 ok | 2.129 ok |
| crab_tested.product.chi2_dof | <= 1.2 | 1.287 NOT | 1.22 NOT |
| crab_tested.product.index_scatter | <= 0.004 | 0.003264 ok | 0.004254 NOT |
| crab_tested.product.lc_chi2_bin | [0.85, 1.15] | 0.8207 NOT | 0.8243 NOT |
| crab_after.product.chi2_dof | <= 1.5 | 2.13 NOT | 1.495 ok |
| crab_after.product.index_scatter | <= 0.004 | 0.00516 NOT | 0.005383 NOT |

Lost against the baseline: `blank.product.sigma_26-100`, `blank.product.chi2_dof`, `blank.product.inject_10.pull`, `crab_tested.product.index_scatter`. Gained: `crab_after.product.chi2_dof`.

### Oddities
- **No errors:** scorecard, gate and page all exited 0. The scorecard produced 224 metrics in 1334 s, in line with earlier runs (0013 took 1325 s); this is about 22 minutes, not the 10 the agent definition quotes.
- **Observation counts:** identical to the baseline in every suite (blank 289 / 297 / 297, blank_new 396 / 403 / 403, crab_tested 18, crab_after 9).
- **Usable time in blank_new:** the product and product_level usages show 2466 ks, against 2468 ks in the baseline log, with the same 403 observations. The other suites have identical exposure.
- **Unit tests:** 150 passed, against 149 in the 0013 log (the card adds one test); none failed.
- **Working tree:** the candidate was scored with uncommitted changes (`src/neubach/models/structured.py`, `tests/test_structured.py`, and the new `scripts/m2/hybrid.py` and `scripts/m2/hybrid_all.sh`).
- **Ledger:** the gate added the 0014 line to `docs/experiments/LEDGER.md` (line 30). I edited nothing else.
- **Bias not flagged:** `blank.trees.bias_26-100` moved 0.0612 -> 0.1806 % (z 3.1, worse in 97.3% of the resamples). That is below the 99% threshold, so it is not on the gate's worse list.
