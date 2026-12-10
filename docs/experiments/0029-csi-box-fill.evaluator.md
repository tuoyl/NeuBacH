# Evaluation of 0029 (csi-box-fill): REJECT

The gate rejects 0029 for one reason: `control moved: blank_far.product.shape_tilt by 0.0444, allowed 0.02`. Both targets are met and the other ten controls hold. No error, no guarded metric worse. The ledger line is written.

## 1. Pre-checks

| Check | Result |
|---|---|
| Card hash | `ee844e8d88094dd97cc3dd48`, matches the 0029 line of `harness/register.jsonl` (2026-12-04T06:33:05) |
| Code hash of `src/*.py` now | `bc6bd36b7ed68e968f2d1cd7`, same as at registration |
| Written after registration | Yes: creation times of all three directories and their files are 06:33:12 or later (last file 06:59:20) |
| 16 fits | All 48 files (`model.pt`, `log.json`, `per_observation.parquet` × 16) byte-identical to `E:/NeuBacH/m2_f22w4L/fits` |
| Crab predictions | `crab_m2f22y4L/predictions.parquet` and `crab_new_m2f22y4L/predictions.parquet` byte-identical to the reference's; so are `seconds`, `wide_band` and `probe/*` |
| Config | Same tables per suite as the 0025 reference config; only the predictions and the Crab wide_band path point to the new root. Suites are the forward ones, not those of `harness/baseline.json`; the card names the 0025 reference as gate baseline |

- **Older modification times:** seven files carry modification times before the registration (`csi_peaks`, `csi_gain`, `wide_band`, `models_live/blind_lo.txt`, `blind_hi.txt`, the Crab `seconds` and `wide_band`). They were created after it and are byte-identical to the reference's, so they are copies.
- **`csi_fill.log`:** as expected. `reduced3`: 729 exposures, 7 with a silent box, always box 2. `reduced_crab` (168 exposures) and `reduced_crab_server` (86): 0. Table: 78012 s of 7 exposures.

| Exposure | Silent / all-on seconds | Rewritten (usable, good) |
|---|---|---|
| P0501293008 | 344 / 16990 | 472 (138, 137) |
| P0501293081 | 434 / 8854 | 562 (137, 136) |
| P0601293118 | 13673 / 13673 | 14696 (7752, 5224) |
| P0601293119 | 15887 / 15887 | 16526 (9660, 1400) |
| P0601293120 | 17097 / 17097 | 17421 (8663, 4035) |
| P0601293121 | 15914 / 15914 | 16427 (8242, 4069) |
| P0601293122 | 12961 / 12961 | 13729 (7695, 1319) |

Shares of the box: total 0.2915 and highest band 0.332 for the five; 0.2902 / 0.308 for P0501293008; 0.2924 / 0.316 for P0501293081.

- **Predict logs:**
  - forward: "38 inputs of 77540 s replaced (6 observations)", 199 of 199 observations.
  - cross: "138 s replaced (1 observations)", 312 of 501.
  - crab and crab_new: "0 s replaced (0 observations)".
  - Row and observation counts equal the reference's logs.
- **Predictions, row by row:**
  - forward: 6 of 199 observations differ, the other 193 are bit-identical. Rows differing: P0501293081 562 of 11552, then 13800 / 15812 / 16737 / 15413 / 12493 for P0601293118..122. Only the 39 `p_*` columns differ, by up to 0.18–0.25 relative.
  - cross (`predictions_any_elevation` and its copy `cross_live/test_predictions`): 1 of 312 differs, P0501293008, 138 of 16619 rows, up to 0.104 relative.
- **Other files:** `table.parquet`, `wide_band`, `csi_gain`, `csi_peaks`, `features.json`, `eras.json`, `reference.json`, `exposure_loss.json`, `calibration_sample.json` are identical. In the before era everything is identical except `aperture.json` and a text note in `error_model.npz`.
- **Calibrations are not last-digit changes.** They differ at the 1e-4 to a few 1e-3 level; relative differences on near-zero elements are much larger.

| File (main and/or `eras/after`) | Largest difference |
|---|---|
| `aperture.json` (all three copies) | 19 entries, 1.8e-4 (blank_sky scatter_kept 0.91495 -> 0.91479) |
| `aperture_crab.parquet` | column `z`, all 2773 rows, absolute 1.8e-6 |
| `tie.json` | 194 entries; 3.6e-3 main, 5.6e-3 after; e.g. spectrum_error/level/50-73 0.35882 -> 0.36006 (after) |
| `occult.json` | 85 entries; relative to the largest element of each array 2.6e-3 main, 4.3e-3 after; element-wise up to 1.2 on a near-zero element (0.195 after); offset up to 4.5e-4 / 8.3e-4 of the array maximum |
| `occult_fit.npz` | 1.1e-3 to 1.8e-3 element-wise |
| `error_model*.npz`: inflation | 1.1e-3 main, 1.3e-4 after; tied 6.8e-4; occult 5e-5; occult_tied 1.2e-4 |
| `error_model*.npz`: A | at most 1.2e-4 |
| `error_model*.npz`: C | at most 2.4e-3 of the array maximum (element-wise up to 0.22 on small elements) |
| `error_model*.npz`: rest | at most 3.1e-3 of the array maximum (element-wise up to 0.10) |

## 2–3. Scorecard and gate

- The scorecard ran 739 s, exit 0 (reference 781 s, 0027 741 s), 301 metrics, tests 161 passed and 0 failed.
- Observation counts equal the reference's in every suite and case: blank_forward 196/199/199, blank_near 58/61/61, blank_far 138/138/138, crab_forward 3/3, crab_new_forward 9/9.
- The gate exited 1, which is its code for reject. `page.py` was also run and wrote `scorecard.png`.

## 4. Verdict (verdict.json)

Errors: none. Reasons: the one above.

| Target | Reference -> 0029 | Better by (asked) | Share better | Met |
|---|---|---|---|---|
| blank_far.trees.sigma_26-100 | 3.313 -> 1.315 % | 1.997 (1.7) | 1.000 | yes |
| blank_far.product.sigma_26-100 | 1.736 -> 1.011 % | 0.7255 (0.4) | 0.993 | yes |

| Control | Reference -> 0029 | Moved / allowed | Share worse / better | OK |
|---|---|---|---|---|
| blank_far.trees.shape_tilt | 1.131 -> 1.121 % | 0.0094 / 0.04 | 0.21 / 0.79 | yes |
| blank_far.product.shape_tilt | 0.9651 -> 0.9206 % | 0.0444 / 0.02 | 0.037 / 0.963 | **no** |
| blank_far.trees.bias_26-100 | -0.5519 -> -1.061 % | 0.5092 / 0.75 | 1.00 / 0.00 | yes |
| blank_near.trees.bias_26-100 | -0.06516 -> -0.06807 % | 0.0029 / 0.02 | 0.74 / 0.26 | yes |
| blank_near.trees.sigma_26-100 | 0.8835 -> 0.8837 % | 0.00027 / 0.02 | 0.73 / 0.27 | yes |
| blank_near.trees.shape_tilt | 0.5319 -> 0.5321 % | 0.00017 / 0.02 | 1.00 / 0.00 | yes |
| crab_new_forward.trees.pair_chi2 | 117.4 -> 117.4 | 0 / 0.5 | none | yes |
| crab_new_forward.product.pair_chi2 | 117.9 -> 117.8 | 0.0142 / 2.0 | 0.12 / 0.88 | yes |
| crab_forward.product.pair_chi2 | 270.0 -> 269.9 | 0.178 / 3.0 | 0.27 / 0.73 | yes |
| crab_new_forward.trees.index_scatter | 0.002410 -> 0.002408 | 2.3e-6 / 2e-4 | 0.30 / 0.70 | yes |
| blank_forward.product.time_ratio | 1.975 -> 1.975 x | 1.1e-5 / 0.01 | 0.00 / 1.00 | yes |

- **Failed control:** it moved towards a lower value; the control is two-sided.
- **Guarded metrics:** none worse; this config has no guarded suite except `tests.failed`. The gate lists 81 metrics as better.
- **Standards met:** 1 of 16 (`tests.failed`). The other 15 belong to suites that are not in this config. 0027 also has 1 of 16, and the reference scorecard has the same suites and `tests.failed` = 0.

**Worse beyond tolerance in at least 97% of resamples: 24 of 301 metrics** (0027 had 29). All 24 are mean residuals (`bias_*`) in blank_forward and blank_far, and all 24 were also worse in 0027 against the same baseline. Values are reference / 0027 / 0029 in %, then `worse_by` and share worse for 0029.

| Suite.case | bias_26-100 | bias_35-50 | bias_64-73 | bias_73-102 |
|---|---|---|---|---|
| blank_far.trees | -0.552 / -1.030 / -1.061 (+0.509, 1.000) | -2.286 / -2.678 / -2.765 (+0.479, 1.000) | -3.288 / -3.743 / -3.754 (+0.466, 1.000) | -1.232 / -1.719 / -1.746 (+0.514, 1.000) |
| blank_far.product | -0.468 / -0.641 / -0.653 (+0.185, 0.993) | -1.314 / -1.498 / -1.554 (+0.240, 0.993) | -2.670 / -2.862 / -2.859 (+0.190, 0.993) | -0.679 / -0.870 / -0.877 (+0.198, 0.993) |
| blank_far.product_level | -0.389 / -0.467 / -0.490 (+0.102, 0.993) | -1.240 / -1.335 / -1.401 (+0.161, 0.993) | -2.631 / -2.779 / -2.782 (+0.150, 0.993) | -0.598 / -0.693 / -0.712 (+0.113, 0.993) |
| blank_forward.trees | -0.393 / -0.715 / -0.737 (+0.345, 0.997) | -1.947 / -2.211 / -2.271 (+0.324, 1.000) | -2.641 / -2.950 / -2.959 (+0.317, 1.000) | -0.925 / -1.256 / -1.275 (+0.350, 1.000) |
| blank_forward.product | -0.301 / -0.417 / -0.425 (+0.124, 0.993) | -1.096 / -1.218 / -1.256 (+0.161, 0.987) | -2.140 / -2.269 / -2.268 (+0.128, 0.993) | -0.434 / -0.562 / -0.568 (+0.134, 0.993) |
| blank_forward.product_level | -0.390 / -0.442 / -0.458 (+0.068, 0.987) | -1.182 / -1.246 / -1.290 (+0.107, 0.987) | -2.182 / -2.281 / -2.283 (+0.101, 0.987) | -0.520 / -0.584 / -0.596 (+0.076, 0.987) |

- Tolerances are 0.03 to 0.066. 19 of the 24 have share 0.99 or more; the five at 0.987 are blank_forward.product.bias_35-50 and the four blank_forward.product_level ones.
- Five metrics were worse in 0027 and are not in 0029:

| Metric | Reference / 0027 / 0029 | 0029 share worse |
|---|---|---|
| blank_forward.trees.shape_tilt | 1.020 / 1.121 / 1.016 | 0.38 |
| blank_far.trees.shape_tilt | 1.131 / 1.241 / 1.121 | 0.21 |
| blank_forward.product_level.shape_tilt | 0.859 / 0.895 / 0.831 | 0.03 |
| blank_far.product_level.shape_tilt | 0.950 / 0.990 / 0.918 | 0.04 |
| blank_forward.product_level.lc_z_after | 0.893 / 0.782 / 0.780 | 0.77 (still beyond tolerance by +0.113) |

## 5. Items the card asks for (per-observation records of the three scorecard.json)

### a. The five against their eight neighbours (blank_far)

Residual at 26-100 keV in %, then band minus 26-100 in points; each cell is reference / 0027 / 0029.

**trees**

| Obs | 26-100 | 27-35 | 35-50 | 50-64 | 64-73 | 73-102 | 102-154 |
|---|---|---|---|---|---|---|---|
| ..118 | +14.75 / -0.61 / -1.37 | +3.79 / +4.02 / +1.91 | -2.53 / +0.03 / -1.59 | -0.07 / -1.98 / +0.56 | -4.00 / -3.15 / -2.59 | +0.06 / -0.28 / -0.18 | +3.26 / -0.30 / +0.73 |
| ..119 | +15.46 / -1.39 / -1.23 | +4.30 / +4.52 / +2.31 | -2.70 / +0.07 / -1.74 | -0.62 / -2.60 / +0.10 | -3.34 / -2.29 / -1.76 | -0.59 / -1.10 / -0.93 | +3.46 / -0.80 / +0.46 |
| ..120 | +15.39 / +0.34 / -0.98 | +4.16 / +4.23 / +2.07 | -2.86 / -0.28 / -1.81 | +0.30 / -1.60 / +0.94 | -4.04 / -3.13 / -2.52 | -0.90 / -1.11 / -1.00 | +3.34 / -0.37 / +0.58 |
| ..121 | +14.35 / -0.45 / -1.91 | +3.43 / +3.54 / +1.41 | -2.92 / -0.41 / -1.91 | +0.61 / -1.33 / +1.17 | -3.67 / -2.78 / -2.17 | -0.36 / -0.53 / -0.44 | +4.33 / +0.61 / +1.53 |
| ..122 | +15.63 / -1.86 / -1.35 | +3.22 / +3.64 / +1.46 | -1.33 / +1.36 / -0.52 | -0.26 / -2.37 / +0.38 | -4.64 / -3.38 / -2.87 | +0.66 / -0.14 / +0.05 | +5.30 / +0.64 / +2.02 |
| five mean | +15.12 / -0.79 / -1.37 | +3.78 / +3.99 / +1.83 | -2.47 / +0.15 / -1.51 | -0.01 / -1.97 / +0.63 | -3.94 / -2.94 / -2.38 | -0.23 / -0.63 / -0.50 | +3.94 / -0.04 / +1.06 |
| five sd | 0.54 / 0.86 / 0.34 | 0.46 / 0.41 / 0.39 | 0.65 / 0.70 / 0.57 | 0.48 / 0.52 / 0.43 | 0.49 / 0.42 / 0.43 | 0.61 / 0.45 / 0.46 | 0.87 / 0.64 / 0.68 |
| neighbours mean (sd) | -2.67 (1.10) | +1.79 (0.69) | -1.81 (0.48) | +1.06 (0.65) | -2.07 (0.31) | -1.12 (0.20) | +0.06 (0.59) |

Neighbours' trees residuals are identical in the three runs. At 26-100: 114 -3.51, 115 -3.59, 116 -0.95, 006 -2.31, 007 -2.64, 008 -1.48, 009 -4.23, 010 -2.63.

**product**

| Obs | 26-100 | 27-35 | 35-50 | 50-64 | 64-73 | 73-102 | 102-154 |
|---|---|---|---|---|---|---|---|
| ..118 | +3.17 / +0.09 / -0.41 | +2.15 / +2.93 / +1.62 | +1.42 / +0.33 / -0.62 | -1.21 / -1.33 / +0.21 | -2.90 / -2.78 / -2.46 | -0.03 / -0.24 / -0.16 | -0.00 / +0.22 / +0.88 |
| ..119 | +1.47 / -1.30 / -1.27 | -0.01 / +2.64 / +1.21 | +1.91 / +0.77 / -0.35 | -0.88 / -2.19 / -0.49 | -0.72 / -1.34 / -0.97 | +0.47 / -0.24 / -0.08 | -0.93 / -0.90 / -0.14 |
| ..120 | +1.83 / +0.32 / -0.51 | +1.05 / +2.92 / +1.57 | +0.89 / -0.33 / -1.26 | -0.42 / -0.98 / +0.63 | -1.30 / -2.27 / -1.91 | -0.70 / -0.82 / -0.78 | -1.44 / -0.29 / +0.32 |
| ..121 | +1.29 / -0.37 / -1.33 | +0.54 / +2.49 / +1.17 | +0.49 / -0.37 / -1.41 | -0.57 / -1.02 / +0.66 | -0.13 / -1.89 / -1.57 | -0.31 / -0.29 / -0.28 | +0.40 / +0.84 / +1.45 |
| ..122 | +15.19 / -1.23 / -0.84 | +2.62 / +4.08 / +1.65 | -1.35 / +1.10 / -0.88 | -0.77 / -2.88 / +0.02 | -3.35 / -3.03 / -2.40 | +1.22 / -0.07 / +0.16 | +4.90 / +0.58 / +1.94 |
| five mean | +4.59 / -0.50 / -0.87 | +1.27 / +3.01 / +1.44 | +0.67 / +0.30 / -0.90 | -0.77 / -1.68 / +0.21 | -1.68 / -2.26 / -1.86 | +0.13 / -0.33 / -0.23 | +0.59 / +0.09 / +0.89 |
| five sd | 5.97 / 0.74 / 0.42 | 1.10 / 0.63 / 0.23 | 1.25 / 0.65 / 0.44 | 0.30 / 0.83 / 0.48 | 1.39 / 0.68 / 0.62 | 0.74 / 0.29 / 0.35 | 2.52 / 0.70 / 0.84 |
| neighbours mean (sd) | -1.16 (2.38) | +1.60 (0.39) | -0.79 (1.03) | +0.17 (0.79) | -1.90 (0.76) | -0.47 (0.22) | +0.32 (0.70) |

Neighbours' product residuals at 26-100: 114 -3.98, 115 -3.72, 116 -0.61, 006 -0.64, 007 -0.08, 008 -1.32, 009 +3.52, 010 -2.43. They are the same in the three runs to within 0.003 points.

### b. chi2 per observation of the five

Each cell is reference / 0027 / 0029, with the percentile among the other 133 far observations of 0029 in brackets.

| Obs | trees | product | product_level |
|---|---|---|---|
| ..118 | 917.3 / 306.7 / 213.4 [89.5] | 172.9 / 355.4 / 233.8 [87.2] | 195.2 / 333.9 / 219.4 [88.0] |
| ..119 | 609.9 / 174.3 / 84.2 [20.3] | 215.5 / 230.2 / 94.1 [27.8] | 203.0 / 220.8 / 104.0 [39.8] |
| ..120 | 856.0 / 261.4 / 188.3 [86.5] | 76.4 / 222.4 / 145.2 [67.7] | 73.9 / 210.4 / 138.8 [66.2] |
| ..121 | 835.2 / 252.5 / 190.9 [88.0] | 164.6 / 267.9 / 187.2 [82.0] | 141.6 / 257.1 / 189.5 [82.7] |
| ..122 | 629.9 / 220.7 / 125.4 [60.2] | 968.4 / 347.0 / 159.1 [69.2] | 1756.0 / 390.1 / 173.6 [77.4] |
| others of 0029: median / 90th / max | 112.1 / 219.8 / 372.2 | 116.5 / 243.2 / 445.5 | 114.9 / 228.0 / 432.6 |

- Product chi2 is lower than 0027 for each of the five.
- Against the reference, product chi2 is higher for 118, 120 and 121 and lower for 119 and 122.

### c. Flags and outside_training of the five

Each cell is reference / 0027 / 0029; product and product_level are identical.

| Obs | trees flags | product flags | product outside_training |
|---|---|---|---|
| ..118 | 2 / 1 / 1 | 4 / 2 / 2 | 1.0000 / 0.0036 / 0.0087 |
| ..119 | 3 / 2 / 2 | 4 / 2 / 2 | 1.0000 / 0.0015 / 0.0017 |
| ..120 | 2 / 1 / 1 | 4 / 2 / 2 | 1.0000 / 0.0023 / 0.0108 |
| ..121 | 3 / 2 / 2 | 3 / 1 / 1 | 1.0000 / 0.0013 / 0.0032 |
| ..122 | 2 / 2 / 2 | 4 / 4 / 4 | 0.0000 / 0.0000 / 0.0000 |

- trees outside_training is 0 everywhere.
- Product exposures of the five are 6477 / 7681 / 5937 / 6235 / 5895 s; the reference has 6475 and 7678 for 118 and 119.
- The other 133 of 0029 (product): median outside_training 0.0020, max 1.0; 111 have flags != 0.

### d. What differs between reference and 0029

- **Named observations:** five in blank_far, P0501293081 in blank_near, all six in blank_forward. Change of the 26-100 residual in points:

| Obs | trees | product | product_level |
|---|---|---|---|
| ..118 | -16.12 | -3.59 | -3.71 |
| ..119 | -16.69 | -2.74 | -1.09 |
| ..120 | -16.37 | -2.34 | -2.19 |
| ..121 | -16.25 | -2.62 | -1.69 |
| ..122 | -16.98 | -16.03 | -5.84 |
| P0501293081 | -0.202 | -0.152 | -0.042 |

- **Every other record also differs, in chi2 at least.**
  - trees: residuals of the others are exactly unchanged (0) in all bands; chi2 changes by up to 0.19% relative in near and 0.25% in far.
  - product: residuals change by up to 0.0013 points at 26-100 (median 0.0009) and 0.0031 in any band; chi2 by up to 0.30% in near and 0.38% in far.
  - product_level: up to 0.0011 points at 26-100 and 0.0024 in any band; chi2 by up to 0.35%.
  - Largest absolute chi2 change among the others: -0.97 (P0601293117).
  - Flags, exposure and outside_training of the others are unchanged.
- **Crab records:** all 3 + 9 differ in 7 fields (trees) or 11 fields (product). The largest relative change is chi2 by 0.12–0.31%; one occultation_64_73 changes by 0.9%. The predictions are byte-identical.
- **Metric values that changed:**

| Suite | Changed | Largest changes |
|---|---|---|
| blank_near | 73 of 86 | product_level.chi2_tail 27.87 -> 26.23 % (se 5.8); trees.lc_beyond_3 1.308 -> 1.226 % (se 0.54); biases by at most 0.003 points (trees.bias_26-100 -0.0652 -> -0.0681) |
| crab_forward | 17 of 21 | product.pair_chi2 270.04 -> 269.86; trees.index_scatter 0.000948 -> 0.000939; chi2_dof 10.067 -> 10.046 (trees), 8.176 -> 8.161 (product) |
| crab_new_forward | 17 of 21 | chi2_dof 10.299 -> 10.279 (trees), 9.754 -> 9.738 (product); index_scatter 0.0024101 -> 0.0024078 (trees), 0.004448 -> 0.004451 (product) |
| blank_forward | 79 of 86 | |
| blank_far | 78 of 86 | |

### e. The two exposures with a few silent minutes

- **P0501293008:** in no suite of the scorecard.
- **P0501293081** (blank_near, reference -> 0029, %; identical to the reference in 0027):

| Band | trees | product | product_level |
|---|---|---|---|
| 26-100 | -0.114 -> -0.317 | -0.155 -> -0.307 | -0.635 -> -0.677 |
| 27-35 | +0.352 -> +0.144 | +0.580 -> +0.408 | |
| 35-50 | -1.276 -> -1.471 | -0.973 -> -1.118 | |
| 50-64 | +1.388 -> +1.187 | +0.693 -> +0.540 | |
| 64-73 | -1.646 -> -1.837 | -2.051 -> -2.163 | |
| 73-102 | -0.909 -> -1.121 | -0.364 -> -0.520 | |
| 102-154 | +0.604 -> +0.376 | +0.459 -> +0.271 | |
| chi2 | 53.8 -> 54.6 | 48.5 -> 49.6 | 49.0 -> 49.2 |
| flags | 0 -> 0 | 1 -> 1 | 1 -> 1 |

### f. blank_far metrics, value (se) from scorecard.json

Each cell is reference / 0027 / 0029.

| Metric | trees | product |
|---|---|---|
| shape_tilt | 1.131 (0.101) / 1.241 (0.103) / 1.121 (0.100) | 0.965 (0.070) / 0.995 (0.071) / 0.921 (0.072) |
| shape_line | 1.015 (0.085) / 1.009 (0.084) / 1.001 (0.085) | 0.922 (0.078) / 0.905 (0.079) / 0.905 (0.079) |
| chi2_dof | 3.971 (0.282) / 3.482 (0.147) / 3.401 (0.143) | 3.746 (0.208) / 3.713 (0.159) / 3.595 (0.151) |
| bias_26-100 | -0.552 (0.269) / -1.030 (0.129) / -1.061 (0.128) | -0.468 (0.145) / -0.641 (0.099) / -0.653 (0.099) |
| sigma_26-100 | 3.313 (0.577) / 1.323 (0.216) / 1.315 (0.218) | 1.736 (0.500) / 1.015 (0.101) / 1.011 (0.101) |
| bias_27-35 | 0.925 (0.320) / 0.474 (0.183) / 0.370 (0.174) | 0.655 (0.176) / 0.550 (0.139) / 0.482 (0.135) |
| bias_35-50 | -2.286 (0.274) / -2.678 (0.160) / -2.765 (0.154) | -1.314 (0.178) / -1.498 (0.132) / -1.554 (0.130) |
| bias_50-64 | 0.893 (0.249) / 0.328 (0.130) / 0.391 (0.122) | 0.202 (0.126) / -0.015 (0.101) / 0.046 (0.090) |
| bias_64-73 | -3.288 (0.280) / -3.743 (0.174) / -3.754 (0.174) | -2.670 (0.172) / -2.862 (0.135) / -2.859 (0.136) |
| bias_73-102 | -1.232 (0.270) / -1.719 (0.118) / -1.746 (0.118) | -0.679 (0.154) / -0.870 (0.100) / -0.877 (0.100) |
| bias_102-154 | 0.409 (0.293) / -0.178 (0.126) / -0.171 (0.126) | 0.316 (0.162) / 0.123 (0.100) / 0.143 (0.099) |
| sigma_27-35 | 3.917 (0.638) / 1.888 (0.198) / 1.806 (0.207) | 2.081 (0.492) / 1.458 (0.101) / 1.410 (0.104) |
| sigma_35-50 | 3.297 (0.534) / 1.610 (0.210) / 1.558 (0.220) | 2.036 (0.402) / 1.378 (0.134) / 1.360 (0.136) |
| sigma_50-64 | 3.049 (0.517) / 1.438 (0.203) / 1.309 (0.204) | 1.525 (0.474) / 1.018 (0.098) / 0.908 (0.083) |
| sigma_64-73 | 3.235 (0.501) / 1.585 (0.216) / 1.580 (0.217) | 1.919 (0.391) / 1.337 (0.142) / 1.331 (0.143) |
| sigma_73-102 | 3.356 (0.601) / 1.234 (0.162) / 1.227 (0.164) | 1.864 (0.563) / 1.052 (0.101) / 1.051 (0.101) |
| sigma_102-154 | 3.828 (0.713) / 1.271 (0.129) / 1.260 (0.130) | 1.991 (0.723) / 1.017 (0.103) / 1.008 (0.103) |

## Odd things seen

- **Different code per scorecard:** the three scorecards were computed with different `src` hashes: reference `a65f31d662d837d81da4fc11` (155 tests), 0027 `cc39fb252737962bf262647d`, 0029 `bc6bd36b7ed68e968f2d1cd7` (161 tests). The gate does not check this and raised no error.
- **Fill seconds do not add up:** the "rewritten" seconds of the seven lines in `csi_fill.log` sum to 79833, while the table holds 78012 s. The forward log reports 77540 s replaced and 74817 prediction rows actually differ. I did not reconcile these counts.
- **Working tree:** `harness/budget.jsonl` was already modified before I started. My only repo change is the 0029 line appended to `docs/experiments/LEDGER.md` by the gate.

## Where the numbers come from

- Sections 2–4: `verdict.json` of 0029 and of 0027. The 97% list applies the gate's tolerance (`max(slack, 2% of |baseline|)`) with a 0.97 share to the `metrics` rows of both verdicts.
- Section 5a–e: computed from the per-observation records of the three `scorecard.json`.
- Section 5f: `scorecard.json` metrics.
- Section 1: file hashes, the logs, and a read-only comparison of the two roots.

## Files

- `D:/NeuBacH/runs/0029-csi-box-fill/` (`scorecard.json`, `boot.npz`, `verdict.json`, `scorecard.png`)
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (0029 line appended)
- Scratch, in `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval29/`:
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval29/cmp_pred.py`
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval29/cmp_cal.py`
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval29/report.py`
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval29/scorecard.log`
