## Experiment 0025: gate verdict ACCEPT (exit code 0)

Both scorecards ran in full, one after the other, with no errors. The accept rests only on the target, the five controls and the unit tests: none of the forward suites is guarded by `harness/rules.json`, so the "no guarded metric worse" condition tested nothing here.

### Pre-checks
- **Registration:** the card's SHA-256 starts `23747dfb98b7547ff69541a9`, and that hash with id 0025 is in `harness/register.jsonl` (registered 2026-12-04T01:21:39, code `a65f31d662d837d81da4fc11`). The candidate scorecard was created at 03:18:26, after registration.
- **Configs:** after substituting the root names, the two configs differ only in `name`. Tables, wide-band files, `starts` and the five suites are identical; only predictions, model root and Crab directories differ. Neither root is the baseline's (`D:/NeuBacH/y17_25r_e`).
- **Roots:** both hold `models_live/eras.json` and `forward/test_predictions.parquet`. `predict_cross.log`, `forward_predict.log`, `predict_crab.log` and `predict_crab_new.log` all say "mean of 4 fit(s)" in both roots.
- **Code hash:** `src/*.py` hashes to `a65f31d662d837d81da4fc11` now, the same as at registration and in the provenance of both scorecards. `git status` shows nothing changed under `src/`.

### The stop at the aperture fit and the resume
| Step | Reference `m2_f22w4L` | Candidate `m2_f22t4L` |
|---|---|---|
| Root created | 01:21:40 | 01:49:30 |
| Fits | 01:22–01:36 | 01:51–02:08 |
| `predict_cross` | 01:38 | 02:11 |
| `calibration_sample`, `tie_fit`, `occult_fit` | 01:41–01:44:28 | 02:15–02:17:44 |
| `aperture_fit.log`, `aperture.json`, `aperture_crab.parquet` | 02:29:16 | 02:42:52 |
| `tie_fit_product` | 02:30 | 02:43 |
| Era sets (before/after) | 02:30–02:36 | 02:44–02:50 |
| `eras.json` | 02:36:40 | 02:50:06 |
| `forward/test_predictions.parquet` | 02:37:48 | 02:51:38 |

- **Script changes:** `scripts/cross_year/aperture_fit.py` and `calibrate.sh` were modified at 02:23:51–52, after registration and after both roots had stopped. `scripts/m2/fit.py` was last modified at 01:14:14, before registration.
- **`aperture_fit.py` (one line):** the diagnostic table now goes to `models.parent / "aperture_crab.parquet"` instead of `models.parent.parent / "official" / "direct" / ...`. `aperture.json` is saved on the line before, so no calibration output is touched by the change.
- **`calibrate.sh`:** a `FROM_APERTURE` switch skips `calibration_sample`, `tie_fit` and `occult_fit`.
- **Consistent with that:** in both roots the top-level `error_model*.npz`, `occult.json` and `calibration_sample.json` date from before the stop; `aperture.json`, `tie.json` and everything under `eras/` date from after.
- **Timing:** the candidate root was started about 5 minutes after the reference had stopped, before the fix, so it stopped at the same place.

### Verdict (from `verdict.json`)
- **Verdict:** accept. Errors: none. Reasons: none (empty list).
- **Target:** `blank_far.trees.sigma_26-100` went 3.313% -> 1.342%, a change of +1.971 against 1.2 asked, better in 100% of the resamples (z 3.40). Met.
- **Guarded metrics worse:** none (`worse` is empty); see the note on guards below.
- **Standards:** the candidate meets 1 of 16 (`tests.failed` = 0). The other 15 are "missing" because they are keyed to `blank.*`, `crab_tested.*` and `crab_after.*`, which these scorecards do not contain. The reference also meets 1 of 16 (computed from its `scorecard.json` with the same rules).
- **Ledger:** the 0025 line was appended to `docs/experiments/LEDGER.md`. `page.py` was skipped as instructed.

| Control | Reference -> candidate | Moved | Allowed | Share worse | OK |
|---|---|---|---|---|---|
| `blank_near.trees.sigma_26-100` | 0.8835 -> 0.9105 % | 0.0270 | 0.06 | 99.0% | yes |
| `blank_near.trees.lc_sigma_good` | 1.048 -> 1.064 % | 0.0163 | 0.06 | 85.3% | yes |
| `crab_new_forward.trees.pair_chi2` | 117.4 -> 117.9 | 0.481 | 12.0 | 57.0% | yes |
| `blank_far.product.shape_tilt` | 0.9651 -> 0.9965 % | 0.0315 | 0.12 | 83.0% | yes |
| `blank_forward.product.time_ratio` | 1.975 -> 1.973 x | 0.0016 | 0.03 | 100% | yes |

### Requested rows, reference -> candidate (share of resamples in which the candidate is worse)

| Metric | blank_near | blank_far |
|---|---|---|
| `trees.bias_26-100` | -0.0652 -> -0.1309 % (79.7%) | -0.5519 -> -1.444 % (100%) |
| `trees.sigma_26-100` | 0.8835 -> 0.9105 % (99.0%) | 3.313 -> 1.342 % (0%) |
| `trees.chi2_dof` | 1.492 -> 1.523 (100%) | 3.971 -> 3.486 (0.7%) |
| `trees.lc_sigma_good` | 1.048 -> 1.064 % (85.3%) | 3.413 -> 1.532 % (0%) |
| `trees.shape_line` | 0.8608 -> 0.8354 % (0%) | 1.015 -> 1.001 % (33.7%) |
| `trees.shape_tilt` | 0.5319 -> 0.5216 % (12.7%) | 1.131 -> 1.176 % (77.0%) |
| `trees.bias_64-73` | -1.309 -> -1.319 % (77.3%) | -3.288 -> -3.897 % (100%) |
| `product.sigma_26-100` | 0.6829 -> 0.6897 % (62.7%) | 1.736 -> 1.187 % (31.0%) |
| `product.chi2_dof` | 1.491 -> 1.489 (46.7%) | 3.746 -> 3.535 (1.0%) |
| `product.shape_tilt` | 0.4718 -> 0.4779 % (74.0%) | 0.9651 -> 0.9965 % (83.0%) |
| `product.shape_line` | 0.7106 -> 0.7028 % (22.7%) | 0.9215 -> 0.9427 % (61.3%) |
| `product.bias_64-73` | -1.076 -> -1.076 % (44.3%) | -2.670 -> -2.819 % (91.7%) |
| `product.lc_sigma_good` | 0.8723 -> 0.8758 % (54.0%) | 1.606 -> 1.445 % (26.7%) |
| `product.lc_beyond_3` | 1.246 -> 1.321 % (68.9%) | 5.797 -> 6.856 % (87.0%) |
| `product_level.sigma_26-100` | 0.4224 -> 0.4100 % (7.3%) | 1.002 -> 0.9008 % (26.0%) |

| Metric | crab_forward (3 obs) | crab_new_forward (9 obs) |
|---|---|---|
| `trees.chi2_dof` | 10.07 -> 10.30 (100%) | 10.30 -> 10.70 (100%) |
| `trees.pair_chi2` | 248.1 -> 237.2 (0%) | 117.4 -> 117.9 (57.0%) |
| `product.chi2_dof` | 8.176 -> 7.382 (28.3%) | 9.754 -> 9.801 (68.7%) |
| `product.pair_chi2` | 270.0 -> 183.8 (0%) | 117.9 -> 114.2 (21.0%) |

### Worse than the reference in at least 97% of the resamples and beyond the slack
There are 30 such metrics, none guarded. The guards are `blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`, `sealed_*` and `tests.failed`; the forward suites match none of them. The share is 100% unless given.

- **blank_far, trees:**
  - `bias_26-100` -0.552 -> -1.444
  - `bias_35-50` -2.286 -> -3.197
  - `bias_64-73` -3.288 -> -3.897
  - `bias_73-102` -1.232 -> -2.162
- **blank_far, product:**
  - `bias_26-100` -0.468 -> -0.776
  - `bias_35-50` -1.314 -> -1.630 (99.3%)
  - `bias_73-102` -0.679 -> -1.057
- **blank_forward, trees:**
  - `bias_26-100` -0.393 -> -1.017
  - `bias_35-50` -1.947 -> -2.595
  - `bias_64-73` -2.641 -> -3.058
  - `bias_73-102` -0.925 -> -1.583
  - `chi2_tail` 76.02 -> 79.08
- **blank_forward, product:**
  - `bias_26-100` -0.301 -> -0.518
  - `bias_35-50` -1.096 -> -1.318
  - `bias_73-102` -0.434 -> -0.706
- **blank_near, trees:**
  - `bias_35-50` -1.254 -> -1.356
  - `bias_73-102` -0.283 -> -0.361 (99.7%)
  - `sigma_50-64` 0.952 -> 1.017
  - `sigma_102-154` 1.089 -> 1.126
  - `sigma_154-258` 1.587 -> 1.630
  - `chi2_dof` 1.492 -> 1.523
  - `chi2_tail` 32.76 -> 39.66
  - `lc_beyond_3` 1.308 -> 1.717 (97.3%)
- **blank_near, product and product_level:**
  - `product.bias_35-50` -0.662 -> -0.697 (99.0%)
  - `product.sigma_50-64` 0.732 -> 0.772 (99.0%)
  - `product.lc_z_after` 0.544 -> 0.520 (98.0%)
  - `product_level.lc_z_after` 0.590 -> 0.554
- **Crab, trees:**
  - `crab_forward.trees.chi2_dof` 10.07 -> 10.30
  - `crab_new_forward.trees.chi2_dof` 10.30 -> 10.70
  - `crab_new_forward.trees.chi2_worst` 15.27 -> 15.63

The control `blank_near.trees.sigma_26-100` (+0.027, worse in 99.0%) is just inside the 0.03 slack, so it is not in this list.

### Twelve most important improvements
The `better` list has 55 entries; these twelve are my selection, leaving out those that pass through the error model. All are better in at least 99.3% of the resamples.

1. `blank_far.trees.sigma_26-100` 3.313 -> 1.342 % (the target)
2. `blank_far.trees.lc_sigma_good` 3.413 -> 1.532 %
3. `blank_forward.trees.sigma_26-100` 2.822 -> 1.365 %
4. `blank_forward.trees.lc_sigma_good` 2.921 -> 1.543 %
5. `blank_far.trees.sigma_27-35` 3.917 -> 1.723 %
6. `blank_far.trees.sigma_102-154` 3.828 -> 1.396 %. The other far bands move alike: 35-50 3.297 -> 1.562, 50-64 3.049 -> 1.585, 64-73 3.235 -> 1.647, 73-102 3.356 -> 1.307, 154-258 3.785 -> 1.779.
7. `blank_far.trees.bias_50-64` 0.893 -> 0.104 %
8. `blank_far.product.bias_154-258` 0.619 -> 0.121 %
9. `blank_forward.product.bias_102-154` 0.422 -> 0.020 %
10. `crab_forward.product.pair_chi2` 270.0 -> 183.8 (3 observations)
11. `crab_forward.product.line_scatter` 1.026 -> 0.716 %
12. `crab_forward.trees.pair_chi2` 248.1 -> 237.2

The rest of the list:
- **Error-model metrics:**
  - `blank_far.trees.chi2_dof` 3.971 -> 3.486
  - `blank_far.product.chi2_dof` 3.746 -> 3.535
  - `blank_far.product_level.chi2_dof` 3.791 -> 3.383
  - `blank_forward.trees.chi2_dof` 3.237 -> 2.905
  - `blank_far.product.lc_z_after` 1.431 -> 0.916
  - `blank_forward.trees.lc_z_good` 2.326 -> 1.587
- **Small near-quarter bias gains at high energy:** for example `blank_near.trees.bias_154-258` 1.243 -> 1.076.
- **Not in the list:** `blank_far.product.sigma_26-100` (1.736 -> 1.187) is better in only 69% of the resamples.

### 0024 reference -> 0025 reference (values only, no gate)
All 301 metrics have the same n and the same observation hashes in both runs.

| Metric | blank_near | blank_far |
|---|---|---|
| `trees.bias_26-100` | -0.0683 -> -0.0652 | -0.5518 -> -0.5519 |
| `trees.sigma_26-100` | 0.8838 -> 0.8835 | 3.311 -> 3.313 |
| `trees.chi2_dof` | 1.428 -> 1.492 | 3.969 -> 3.971 |
| `trees.lc_sigma_good` | 1.049 -> 1.048 | 3.410 -> 3.413 |
| `trees.shape_line` | 0.8640 -> 0.8608 | 1.015 -> 1.015 |
| `trees.shape_tilt` | 0.5333 -> 0.5319 | 1.128 -> 1.131 |
| `trees.bias_64-73` | -1.338 -> -1.309 | -3.313 -> -3.288 |
| `product.sigma_26-100` | 0.6916 -> 0.6829 | 1.713 -> 1.736 |
| `product.chi2_dof` | 1.391 -> 1.491 | 3.648 -> 3.746 |
| `product.shape_tilt` | 0.4589 -> 0.4718 | 0.9449 -> 0.9651 |
| `product.shape_line` | 0.7266 -> 0.7106 | 0.9347 -> 0.9215 |
| `product.bias_64-73` | -1.225 -> -1.076 | -2.957 -> -2.670 |
| `product.lc_sigma_good` | 0.8779 -> 0.8723 | 1.552 -> 1.606 |
| `product.lc_beyond_3` | 1.246 -> 1.246 | 5.514 -> 5.797 |
| `product_level.sigma_26-100` | 0.3694 -> 0.4224 | 0.9549 -> 1.002 |

| Metric | crab_forward | crab_new_forward |
|---|---|---|
| `trees.chi2_dof` | 8.670 -> 10.07 | 9.439 -> 10.30 |
| `trees.pair_chi2` | 248.7 -> 248.1 | 117.5 -> 117.4 |
| `product.chi2_dof` | 7.931 -> 8.176 | 9.184 -> 9.754 |
| `product.pair_chi2` | 335.9 -> 270.0 | 129.1 -> 117.9 |

### Odd things seen
- **The raw-stage forward numbers of the two references agree to 3–4 digits** (for example far sigma 3.311 against 3.313), although the fits were kept differently. In the fit logs of seeds 1–3 the all-data fits of `D:/NeuBacH/m2_f22w4` (0024) and `E:/NeuBacH/m2_f22w4L` show the same validation value at every printed epoch, and 0024 kept epochs 109–112 of 120. The forward predictions are therefore almost the same model; what differs between the two references comes through the calibrations (fold fits), chi2/dof and the product stage. I did not find a `fit_all.log` for seed 0 in the 0024 root.
- **The CsI step acts on few observations:** every candidate fit log starts with "CsI scale per observation: before the cut sd 1.4%, range 1.00-1.29; after the cut 199 observations, beyond 10%: 5".
- **The far level shifts while its scatter drops:** `blank_far.trees.bias_26-100` goes -0.55 -> -1.44 % in 100% of the resamples, and the product bias -0.47 -> -0.78 %. Neither is a control of the card nor guarded.
- **Observation counts** are identical between the two 0025 runs and against 0024: `blank_forward` 196 (trees) / 199, `blank_near` 58 / 61, `blank_far` 138 / 138, `crab_forward` 3, `crab_new_forward` 9. Product exposure differs slightly on the same observations: `blank_forward` 1189 ks against 1188 ks, `blank_far` 831 against 830 ks.
- **Run times:** 781 s for the reference and 748 s for the candidate, against 537 s recorded for the 0024 reference, which had its root on D:. Unit tests: 155 passed in both (109 s and 92 s), `tests.failed` = 0.
- **Provenance** of both scorecards: commit 992ef0a, 10 uncommitted files, `quick` = 1, 300 resamples; models hash `be3f4ff8de68dd84f99d3696` (reference) and `e3971724d5882b488c2d60aa` (candidate).

### Files
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0025-fixed-length-csi-step.json`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (0025 line appended by the gate)
- `D:\NeuBacH\runs\0025-fixed-length-reference\scorecard.json`, log `D:\NeuBacH\runs\0025-fixed-length-reference.log`
- `D:\NeuBacH\runs\0025-fixed-length-csi-step\scorecard.json` and `verdict.json`, log `D:\NeuBacH\runs\0025-fixed-length-csi-step.log`
- `D:\NeuBacH\runs\0024-ensemble-reference\scorecard.json`
