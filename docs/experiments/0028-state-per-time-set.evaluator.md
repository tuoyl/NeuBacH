## Evaluation of 0028 (state per time set): gate verdict ACCEPT

All four steps ran without error. The gate accepts with no reasons and no errors: all 3 targets met, all 9 controls within their allowance, no guarded metric worse. Ten unguarded forward metrics are worse beyond tolerance in at least 97% of resamples (listed in section 4).

Things you should know before reading the numbers:
- **Missing control.** `docs/harness.md` (supplement "from 0028 on", item 2) asks for `crab_new_forward.trees.index_scatter` as a control; the card does not list it. It moved 0.00241 -> 0.00347 (share worse 0.923). The rules' tolerance for its unit is 0.02, so no change of this metric can ever count as worse.
- **Far product at 35-50 keV is +0.332%**, past the +0.3 line the card names.
- **Usable time changed slightly**, although the card expects none: one blank observation lost 65.6 s and two new-Crab observations changed their left-out seconds (details in section 6).

### 1. Pre-checks (all pass)

- **Card:** SHA-256 starts `6d70d2aba8bed59af3a3eb1e`, id 0028, in `harness/register.jsonl`, registered 2026-12-04T05:09:14.
- **Code:** the hash of `src/**/*.py` now is `cc39fb252737962bf262647d`, the same as at registration and as in the scorecards of 0027 and 0028.
- **Configuration:** identical to `docs/experiments/0027-csi-step-coherent.config.json` except the name and v4L -> x4L. It holds the forward suites, not those of `harness/baseline.json`, as the card says. Model root `E:/NeuBacH/m2_f22x4L` is not the baseline's `E:/NeuBacH/m2_f22v4L`.
- **Written after registration:**
  - fits copied 05:13:59-05:14:02; `state_sums.parquet` 05:15:18; `table.parquet` 05:15:28
  - `predictions_any_elevation.parquet` 05:17:30; `cross_live/test_predictions.parquet` 05:18:10
  - Crab predictions 05:18:48 and 05:19:18; calibrations 05:19-05:36
  - `forward/test_predictions.parquet` 05:38:14 (last)
- **Older dates:** only copied inputs, each byte-identical to its counterpart in v4L: `csi_step.npz` (04:23:26), `csi_gain.parquet`, `csi_peaks.parquet`, `wide_band.parquet`, `models_live/blind_*.txt`, and `seconds.parquet` / `wide_band.parquet` in `crab_m2f22x4L`.
- **Fits:** 16 directories, 48 files, all byte-identical (SHA-256) to those of `E:/NeuBacH/m2_f22v4L`; `csi_step.npz` too.
- **Inside the training period nothing changed.** Byte-identical to v4L:
  - `predictions_any_elevation.parquet`, `cross_live/test_predictions.parquet`, `table.parquet`, `aperture_crab.parquet`, `occult_fit.npz`
  - every json in `models_live` and `eras/*/models_live` (tie, occult, reference, eras, calibration_sample, exposure_loss, aperture, features)
  - `error_model_tied.npz`, `error_model_occult.npz`, `error_model_occult_tied.npz` (root and both eras), and all calibration logs
  - `crab_m2f22x4L/probe/*`
- **`error_model.npz`** (root, eras/before, eras/after) differs in bytes only: all numeric arrays are equal, and the difference is the path string in `note_source`. This is why the scorecard's models hash differs (0028 `a1f20be34e315104ccd7a3ab`, 0027 `04af17af05327e3124188515`).
- **What differs from v4L:** `forward/test_predictions.parquet`, the two Crab `predictions.parquet`, the three prediction logs; new are `state_sums.parquet` and `state_sums.log`; v4L's `csi_step.log` is absent in x4L.
- **What the logs say about the state:**

| Log | CsI step | Good-time state (464 obs measure it) | Added-time state (484 obs measure it) |
|---|---|---|---|
| `logs/forward_predict.log` | 5 of 199 (P0601293118..122, scales 0.707, 0.693, 0.716, 0.718, 0.688, as in v4L) | 194 of 199 corrected, factor at 26-100 keV 0.980 to 1.000 | 194 of 199, factor 0.994 to 1.000 |
| `logs/predict_crab.log` | 0 of 19 | 3 of 3, factor 0.980 to 1.000 | 3 of 3, factor 0.994 to 1.000 |
| `logs/predict_crab_new.log` | 0 of 10 | 9 of 9, factor 0.977 to 1.000 | 9 of 9, factor 0.992 to 1.000 |

- `logs/predict_cross.log` has no state line and equals v4L's after the path.
- `state_sums.log`: good time 509 observations, 1546977 s, observed/predicted at 26-100 keV 0.9975; added time 511 observations, 1668663 s, 0.9996; "0 s of the cache are not in the table".

### 2. Scorecard

- Run: `D:/NeuBacH/runs/0028-state-per-time-set` (did not exist before), exit code 0, 301 metrics in 754 s (0027: 741 s), created 05:53:47, full (quick = 1).
- Tests: 160 passed, 0 failed.
- Provenance: commit e320288, 0 uncommitted files.
- Observation counts equal 0027 in every suite and case, and all observation hashes are equal:

| Suite | trees | product | product_level |
|---|---|---|---|
| blank_forward | 196 | 199 | 199 |
| blank_near | 58 | 61 | 61 |
| blank_far | 138 | 138 | 138 |
| crab_forward | 3 | 3 | - |
| crab_new_forward | 9 | 9 | - |

### 3. Gate (from `verdict.json`)

- Verdict **accept**, errors [], reasons [], guarded metrics worse: none (the forward suites are not guarded).
- Ledger line appended to `docs/experiments/LEDGER.md` (uncommitted).
- "Better" list of the gate: 122 metrics.
- Standards: 1 of 16 (`tests.failed`); the other 15 are missing because the forward configuration has no `blank` / `crab_tested` / `crab_after` suites. The verdict of 0027 has the same 1 of 16.
- Page figure: `D:/NeuBacH/runs/0028-state-per-time-set/scorecard.png`.

**Targets** (0027 -> 0028, in %):

| Metric | Baseline -> candidate | Improvement (asked) | Share better | Met |
|---|---|---|---|---|
| `blank_far.trees.bias_64-73` | -3.743 -> -0.344 | 3.399 (2.0) | 1.000 | yes |
| `blank_far.trees.bias_26-100` | -1.030 -> -0.249 | 0.781 (0.5) | 1.000 | yes |
| `blank_far.product.bias_64-73` | -2.862 -> -0.210 | 2.653 (1.5) | 1.000 | yes |

**Controls** (all ok):

| Metric | Baseline -> candidate | Moved (allowed) | Share worse / better |
|---|---|---|---|
| `blank_far.product.bias_50-64` | -0.015 -> -0.151 | 0.136 (0.35) | 0.81 / 0.19 |
| `blank_far.product.sigma_26-100` | 1.0151 -> 1.0380 | 0.023 (0.15) | 0.737 / 0.263 |
| `crab_new_forward.product.pair_chi2` | 117.86 -> 115.77 | 2.08 (15) | 0.407 / 0.593 |
| `blank_near.trees.bias_26-100` | -0.065 -> +0.140 | 0.205 (0.3) | 0.523 / 0.477 |
| `blank_near.trees.sigma_26-100` | 0.8835 -> 0.8787 | 0.005 (0.06) | 0.457 / 0.543 |
| `blank_near.trees.shape_tilt` | 0.5319 -> 0.6134 | 0.082 (0.1) | 0.987 / 0.013 |
| `blank_far.trees.sigma_26-100` | 1.3225 -> 1.3105 | 0.012 (0.2) | 0.29 / 0.71 |
| `blank_far.trees.shape_line` | 1.0092 -> 0.9593 | 0.050 (0.1) | 0.32 / 0.68 |
| `blank_forward.product.time_ratio` | 1.9750 -> 1.9749 | 0.00011 (0.01) | 1.00 / 0 |

For `blank_near.trees.bias_26-100` the distance to zero grew by 0.075.

### 4. Worse beyond tolerance in at least 97% of resamples (`verdict.json`; none guarded)

Tolerance is 0.03 for "%" metrics, or 2% of the baseline if larger.

| Metric | Baseline -> candidate | Worse by | Share worse |
|---|---|---|---|
| `blank_forward.product.sigma_102-154` | 1.0020 -> 1.1077 | 0.106 | 1.000 |
| `blank_forward.product.sigma_154-258` | 1.2320 -> 1.2987 | 0.067 | 0.977 |
| `blank_forward.product_level.sigma_154-258` | 1.2320 -> 1.2987 | 0.067 | 0.977 |
| `blank_near.trees.shape_tilt` (a control, within its 0.1) | 0.5319 -> 0.6134 | 0.082 | 0.987 |
| `blank_near.product.bias_27-35` | +0.436 -> +0.624 | 0.188 | 1.000 |
| `blank_far.product.sigma_50-64` | 1.0178 -> 1.0795 | 0.062 | 0.987 |
| `blank_far.product.sigma_102-154` | 1.0172 -> 1.1815 | 0.164 | 1.000 |
| `blank_far.product.sigma_154-258` | 1.1698 -> 1.2770 | 0.107 | 0.987 |
| `blank_far.product_level.sigma_154-258` | 1.1698 -> 1.2770 | 0.107 | 0.987 |
| `blank_far.product.lc_sigma_added` | 1.2094 -> 1.2682 | 0.059 | 0.993 |

Just below 97%:
- `blank_far.trees.bias_102-154`: -0.178 -> -0.269 (0.967)
- `blank_forward.product_level.sigma_50-64`: 0.620 -> 0.701 (0.963)
- `blank_near.product.bias_26-100`: +0.034 -> +0.313 (0.957)
- `blank_far.product_level.sigma_50-64`: 0.692 -> 0.784 (0.943)
- `blank_near.product.bias_73-102`: +0.065 -> +0.281 (0.927)
- `blank_far.product_level.sigma_102-154`: 0.505 -> 0.731 (0.923)
- `blank_far.trees.bias_154-258`: -0.042 -> -0.394 (0.920)

Below the tolerance but worse in every resample: `time_ratio`, blank_forward 1.9750 -> 1.9749 and blank_far 1.9628 -> 1.9626.

### 5. Items the card asks for

**a. Scatter between campaign means, blank_far, 26-100 keV, in %** (computed from the per-observation records in `scorecard.json`)

- 29 campaigns (start more than 2 days after the previous start), 138 observations, the same grouping in all three runs.
- Campaign mean is the unweighted mean of per-observation residuals; sd of means uses n-1; "within" is the pooled sd about campaign means with 109 degrees of freedom.

| Case | Run | Successive differences / sqrt 2 | sd of campaign means | sd within campaigns | Mean of campaign means |
|---|---|---|---|---|---|
| trees | 0027 | 0.587 | 0.803 | 1.189 | -1.083 |
| trees | 0028 | 0.669 | 0.777 | 1.194 | -0.263 |
| trees | 0026 | 0.703 | 0.791 | 1.142 | -0.312 |
| product | 0027 | 0.428 | 0.498 | 1.010 | -0.603 |
| product | 0028 | 0.492 | 0.540 | 1.020 | +0.149 |
| product | 0026 | 0.476 | 0.526 | 0.974 | -0.066 |

With exposure-weighted campaign means (successive differences / sqrt 2, then sd of means):
- trees: 0027 0.645 / 0.749; 0028 0.728 / 0.734; 0026 0.768 / 0.766
- product: 0027 0.501 / 0.542; 0028 0.564 / 0.581; 0026 0.535 / 0.566

The 29 campaign means per run are in the script output (path at the end).

**b. blank_far biases, % (value +- se, metrics of `scorecard.json`)**

| Case | Band | 0027 | 0028 | 0026 |
|---|---|---|---|---|
| product | 27-35 | +0.550 +- 0.139 | +0.407 +- 0.145 | +0.091 +- 0.142 |
| product | 35-50 | -1.498 +- 0.132 | +0.332 +- 0.113 | +0.306 +- 0.102 |
| product | 50-64 | -0.015 +- 0.101 | -0.151 +- 0.102 | -0.527 +- 0.114 |
| product | 64-73 | -2.862 +- 0.135 | -0.210 +- 0.104 | -0.297 +- 0.104 |
| product | 73-102 | -0.870 +- 0.100 | +0.039 +- 0.095 | +0.037 +- 0.093 |
| product | 102-154 | +0.123 +- 0.100 | +0.063 +- 0.109 | -0.083 +- 0.116 |
| product | 26-100 | -0.641 +- 0.099 | +0.097 +- 0.098 | -0.110 +- 0.096 |
| trees | 27-35 | +0.474 +- 0.183 | -0.116 +- 0.177 | -0.232 +- 0.164 |
| trees | 35-50 | -2.678 +- 0.160 | -0.273 +- 0.149 | -0.374 +- 0.130 |
| trees | 50-64 | +0.328 +- 0.130 | -0.248 +- 0.132 | -0.302 +- 0.147 |
| trees | 64-73 | -3.743 +- 0.174 | -0.344 +- 0.156 | -0.389 +- 0.151 |
| trees | 73-102 | -1.719 +- 0.118 | -0.380 +- 0.110 | -0.459 +- 0.108 |
| trees | 102-154 | -0.178 +- 0.126 | -0.269 +- 0.127 | -0.386 +- 0.137 |
| trees | 26-100 | -1.030 +- 0.129 | -0.249 +- 0.128 | -0.330 +- 0.122 |

`blank_forward.product.bias_35-50` is -1.218 -> +0.302.

**c. Product case, `outside_training` or flags changing 0027 -> 0028** (per-observation records)

In blank_forward (199 observations) `outside_training` differs numerically in 143, by at most 0.248.

Crossing 0.5:

| Observation | Start | outside_training | Flags | Residual 26-100 keV, % | Residual 102-154 keV, % |
|---|---|---|---|---|---|
| P0701293036 | 2025-01-12 | 0.497 -> 0.745 (0026: 0.997) | 2 -> 3 | -2.61 -> -2.71 (0026: -3.75) | -3.96 -> -4.75 (0026: -6.50) |
| P0601293107 | 2024-07-25 | 0.363 -> 0.567 | 4 -> 5 | -2.81 -> -3.22 | -1.63 -> -2.43 |
| P0601293017 | 2023-11-07 | 0.694 -> 0.480 | 3 -> 2 | +0.47 -> -0.24 | +0.26 -> -0.59 |

Observations above 0.5:
- 0027: P0601293017, P0701293007, P0701293009
- 0028: P0601293107, P0701293007, P0701293009, P0701293036
- 0026: P0601293017, P0601293107, P0701293009, P0701293036

Info metrics: `blank_far.product.outside` 2.17% -> 2.90% (0026: 2.90%); `blank_forward.product.flagged` 68.34% -> 67.84%; `blank_near.product.flagged` 32.79% -> 31.15%; `blank_far.product.flagged` 84.06% unchanged.

Flags changing without a crossing:

| Observation | Flags | Residual 26-100 keV, % | Residual 102-154 keV, % |
|---|---|---|---|
| P0501293095 | 1 -> 0 | +0.77 -> +1.04 | +2.02 -> +1.69 |
| P0601293013 | 1 -> 2 | -0.42 -> +0.48 | +1.08 -> +0.56 |
| P0601293026 | 2 -> 1 | -1.62 -> -0.80 | -0.77 -> -1.23 |
| P0601293043 | 3 -> 2 | -0.29 -> +0.51 | +1.51 -> +1.16 |
| P0701293013 | 2 -> 1 | +0.82 -> +1.78 | +0.94 -> +1.66 |
| P0701293017 | 4 -> 3 | -1.07 -> -0.14 | -1.86 -> -1.17 |
| P0701293048 | 3 -> 2 | -0.94 -> +0.22 | +0.39 -> +1.13 |

Other points:
- The largest `outside_training` change without a crossing is P0701293026, 0.330 -> 0.164.
- Crab product: no flag changes and no crossing; the largest `outside_training` changes are P0702840004 0.099 -> 0.049 and P0702840013 0.045 -> 0.016.
- Trees case, blank: flags differ for the same seven observations as in the table above.

**d. P0601293118..122, residual at 26-100 keV, %** (per-observation records)

| Observation | Trees 0027 -> 0028 (0026) | Product 0027 -> 0028 (0026) |
|---|---|---|
| P0601293118 | -0.61 -> -0.14 (-0.85) | +0.09 -> +0.68 (-0.08) |
| P0601293119 | -1.39 -> -0.96 (-1.82) | -1.30 -> -0.65 (-1.46) |
| P0601293120 | +0.34 -> +0.81 (+0.10) | +0.32 -> +0.92 (+0.14) |
| P0601293121 | -0.45 -> +0.03 (-0.62) | -0.37 -> +0.26 (-0.46) |
| P0601293122 | -1.86 -> -1.44 (-1.99) | -1.23 -> -0.59 (-1.38) |
| Mean of the five | -0.79 -> -0.34 (-1.04) | -0.50 -> +0.13 (-0.65) |
| Mean of the other 28 far observations starting 2024-07-01 to 2024-10-31 | -0.76 -> -0.09 (-0.14) | -0.33 -> +0.27 (-0.01) |

**e. Crab** (value +- se from `scorecard.json`; shares from `verdict.json`, 0028 against 0027)

| Metric | 0027 | 0028 | 0026 | Share worse / better |
|---|---|---|---|---|
| `crab_new_forward.trees.pair_chi2` | 117.4 +- 20.8 | 100.5 +- 18.8 | 102.5 +- 22.9 | 0.14 / 0.86 |
| `crab_new_forward.product.pair_chi2` | 117.9 +- 22.7 | 115.8 +- 27.1 | 115.0 +- 26.6 | 0.41 / 0.59 |
| `crab_new_forward.trees.index_scatter` | 0.00241 +- 0.00074 | 0.00347 +- 0.00088 | 0.00328 +- 0.00092 | 0.923 / 0.077 |
| `crab_new_forward.product.index_scatter` | 0.00445 +- 0.00111 | 0.00366 +- 0.00073 | 0.00359 +- 0.00076 | 0.22 / 0.78 |
| `crab_forward.trees.pair_chi2` | 248.1 +- 100 | 94.9 +- 22.5 | 93.3 +- 28.4 | 0 / 1 |
| `crab_forward.product.pair_chi2` | 270.0 +- 88.3 | 172.7 +- 69.7 | 164.4 +- 64.5 | 0 / 1 |
| `crab_forward.trees.index_scatter` | 0.00095 +- 0.00064 | 0 +- 0 | 0 +- 0 | 0 / 1 |
| `crab_forward.product.index_scatter` | 0.00557 +- 0.00262 | 0.00259 +- 0.00140 | 0.00246 +- 0.00128 | 0 / 1 |

Also in the gate's better list: `chi2_dof` of crab_new_forward, trees 10.30 -> 6.92 and product 9.75 -> 6.07; of crab_forward product 8.18 -> 5.08.

**f. The two unguarded metrics that worsened in 0026**

| Metric | 0027 | 0028 | 0026 | Share worse (0028 vs 0027) |
|---|---|---|---|---|
| `blank_near.product.bias_27-35`, % | +0.436 +- 0.139 | +0.624 +- 0.134 | +0.470 +- 0.136 | 1.000 (worse by 0.188) |
| `blank_forward.product.lc_z_after` | 0.773 +- 0.042 | 0.808 +- 0.059 | 0.738 +- 0.051 | 0.15 (closer to 1 by 0.035) |

For reference, `lc_z_after` on blank_far is 0.843 -> 0.878 and on blank_near 0.544 -> 0.584.

### 6. Odd things seen

- **Usable time.** One blank observation changed its usable exposure in the product: P0601293117, 6924.3 -> 6858.7 s. This is the whole `time_ratio` change. In crab_new_forward product the left-out seconds changed for P0602122004 (373 -> 370) and P0702840013 (1119 -> 1117).
- **Commit during the build.** Commit e320288 (05:31:44) was made while the candidate root's calibrations were still being written (until 05:38); the code hash is unchanged.
- **Scorecard output.** I kept the scorecard's stdout in the scratch directory, not as `D:/NeuBacH/runs/0028-state-per-time-set.log` as earlier runs have.
- **Repo state.** The only repo change is the ledger line in `docs/experiments/LEDGER.md`; nothing was committed.

### Files

- `D:/NeuBacH/runs/0028-state-per-time-set/scorecard.json`
- `D:/NeuBacH/runs/0028-state-per-time-set/verdict.json`
- `D:/NeuBacH/runs/0028-state-per-time-set/scorecard.png`
- `D:/NeuBacH/runs/0028-state-per-time-set/boot.npz`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (one line added)
- Scratch scripts and scorecard stdout: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\eval28\precheck.py`, `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\eval28\report.py`, `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\eval28\extra.py`, `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\eval28\scorecard.out`
- Full output of `report.py`, including the 29 campaign means per run and all 122 "better" metrics: `C:\Users\youli\.claude\projects\C--Users-youli-Documents-Work-NeuBacH\b688a7f8-4eaa-4092-8b8e-536342a728c1\tool-results\bivhkjesq.txt`
