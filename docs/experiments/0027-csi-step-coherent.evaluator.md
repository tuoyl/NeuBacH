## Experiment 0027 (csi-step-coherent): gate verdict ACCEPT

Both commands ran without error. The verdict is `accept`, with no errors and no reasons. Numbers below are from `D:/NeuBacH/runs/0027-csi-step-coherent/verdict.json` and the two `scorecard.json` files unless marked as a file check.

### 1. Pre-checks

**Registration and code hash**
- Card SHA-256 (first 24 hex) is `47f795965a2252283d8dccbe`, which matches the 0027 line of `harness/register.jsonl`. It was unchanged after the run.
- Registered 2026-12-04T04:23:02. The card file itself was last written at 04:11:35.
- Candidate data were all written after registration:
  - fit copies at 04:23:12-14;
  - `csi_step.npz` at 04:23:26;
  - `table.parquet` at 04:24:36;
  - cross-predictions at 04:26:46;
  - Crab predictions at 04:28:08 and 04:28:36;
  - calibrations from 04:28:52 to 04:45:48;
  - `forward/test_predictions.parquet` at 04:47:08.
- Files in the root older than registration are `csi_peaks.parquet`, `csi_gain.parquet`, `wide_band.parquet` (2026-12-02), `models_live/blind_lo.txt` and `blind_hi.txt` (2026-12-02), and the Crab `seconds.parquet` and `wide_band.parquet` (2026-11-23).
- Code hash of `src/*.py` is `cc39fb252737962bf262647d` at registration, before the scorecard, in the candidate scorecard and after the run.
- The baseline scorecard was computed with code `a65f31d662d837d81da4fc11` (commit 992ef0a); the candidate with commit 85da847 and 11 uncommitted files.
- Candidate scorecard was created at 05:04:30, after registration.

**Configuration**
- The candidate suites (`blank_forward`, `blank_near`, `blank_far`, `crab_forward`, `crab_new_forward`) are not those of `harness/baseline.json` (`blank`, `blank_new`, `crab_tested`, `crab_after`). The card names `D:/NeuBacH/runs/0025-fixed-length-reference` as the gate baseline.
- Against that run's configuration, suites, tables, wide-band files, `starts` and caldb are the same. Only the prediction paths differ, plus the `crab_forward` wide_band path, which is a byte-identical copy.
- Model root is `E:/NeuBacH/m2_f22v4L`; the baseline's is `E:/NeuBacH/m2_f22w4L`.

**The 16 fits**
- All 48 files (`model.pt`, `log.json`, `per_observation.parquet` in `all`, `all_s1..3`, `fold_0..2` and `fold_*_s1..3`) are byte-identical between the two roots (full SHA-256).

**Candidate root against reference root (full SHA-256 of every file)**
- Byte-identical:
  - `predictions_any_elevation.parquet`, `cross_live/test_predictions.parquet`, `table.parquet`, `wide_band.parquet`, `csi_gain.parquet`, `csi_peaks.parquet`, `aperture_crab.parquet`;
  - `occult_fit.npz`, `eras/before/occult_fit.npz`, `eras/after/occult_fit.npz`;
  - every file of `models_live`, `eras/before/models_live` and `eras/after/models_live` except the three `error_model.npz`;
  - all six files of `E:/NeuBacH/crab_m2f22v4L` against `crab_m2f22w4L`, including `predictions.parquet` and `probe/*`;
  - `E:/NeuBacH/crab_new_m2f22v4L/predictions.parquet` against `crab_new_m2f22w4L`.
- Not byte-identical:
  - the three `error_model.npz` files (`models_live`, `eras/before/models_live`, `eras/after/models_live`). In each, 9 of 10 arrays are identical; the tenth, `note_source`, is a string holding the root's path and is equal once the root name is replaced.
  - `forward/test_predictions.parquet` (see below).
  - Logs: `root.log`, `predict_cross.log`, `predict_crab.log`, `predict_crab_new.log`, `forward_predict.log` differ; the other 15 logs present in both roots are identical.
- Only in the candidate: `csi_step.npz`, `csi_step.log`.
- Only in the reference: the 16 `logs/fit_*.log`.

**Forward predictions (cell by cell; 3,441,980 rows, 199 observations, 139 columns)**
- 194 observations are identical in every column.
- Five observations differ, and only in the 39 `p_##` columns (74,255 rows). `blind_lo_pred`, `blind_hi_pred`, all counts, masks and housekeeping columns are identical.
- In the five, every row with a finite prediction differs; the remaining rows are NaN in both. Rows without a prediction number 527,899 in both files.

| Observation | Rows changed / total | Factor bins 0-20, all seconds | Factor bins 0-20, good time | Per-bin range, bins 0-20 | Per-bin range, bins 21-38 |
|---|---|---|---|---|---|
| P0601293118 | 13800 / 17378 | 1.1643 | 1.1545 | 1.1244..1.1977 | 1.1805..1.2109 |
| P0601293119 | 15812 / 17241 | 1.1856 | 1.1708 | 1.1402..1.2225 | 1.2019..1.2408 |
| P0601293120 | 16737 / 17239 | 1.1685 | 1.1500 | 1.1343..1.2025 | 1.1825..1.2200 |
| P0601293121 | 15413 / 17094 | 1.1706 | 1.1486 | 1.1348..1.2075 | 1.1846..1.2232 |
| P0601293122 | 12493 / 17281 | 1.1923 | 1.1782 | 1.1448..1.2310 | 1.2133..1.2511 |

**What the logs say the detector acts on**
- `forward_predict.log`: 5 of 199 observations, with scales 0.707 (P0601293118), 0.693 (…119), 0.716 (…120), 0.718 (…121), 0.688 (…122).
- `predict_cross.log`: 0 of 312. `predict_crab.log`: 0 of 19. `predict_crab_new.log`: 0 of 10.
- `csi_step.log`:
  - the expectation was fitted on 380,365 s before the cut;
  - on `cache_all_l` (700 observations, 501 before the cut) it acts on the same five and no other;
  - on `cache_crab` (19) and `cache_crab_new2` (10) it acts on none;
  - the largest all-nine-bands-one-side deviation among those not acted on is 0.066 (P0202041100) before the cut and 0.044 (P0501293039) after; the threshold is 0.1.

### 2. Verdict

`accept`; errors `[]`; reasons `[]`; guarded metrics worse: none. The guards in `harness/rules.json` do not cover the forward suites, so only the card's targets and controls were judged here.

**Targets**

| Metric | Baseline -> candidate | Better by | Asked | Share of resamples better | Met |
|---|---|---|---|---|---|
| `blank_far.trees.sigma_26-100` | 3.313 -> 1.323 % | 1.990 | 1.7 | 1.00 | yes |
| `blank_far.product.sigma_26-100` | 1.736 -> 1.015 % | 0.721 | 0.4 | 1.00 | yes |

**Controls**

| Metric | Baseline -> candidate | Moved | Allowed | Share of resamples | OK |
|---|---|---|---|---|---|
| `blank_far.trees.bias_26-100` | -0.5519 -> -1.0299 % | 0.478 | 0.72 | worse in 1.00 | yes |
| `blank_near.trees.bias_26-100` | -0.06516 -> -0.06516 % | 0.0 | 0.002 | no resample moves | yes |
| `blank_near.trees.sigma_26-100` | 0.88345 -> 0.88345 % | 0.0 | 0.002 | no resample moves | yes |
| `blank_near.trees.lc_sigma_good` | 1.04804 -> 1.04804 % | 0.0 | 0.002 | no resample moves | yes |
| `crab_new_forward.trees.pair_chi2` | 117.4149 -> 117.4149 | 0.0 | 0.2 | no resample moves | yes |
| `crab_forward.product.pair_chi2` | 270.0391 -> 270.0391 | 0.0 | 0.2 | no resample moves | yes |
| `blank_forward.product.time_ratio` | 1.974963 -> 1.974975 x | 1.13e-5 | 0.01 | better in 1.00 | yes |

**Standards**
- Candidate meets 1 of 16 (`tests.failed` = 0). The other 15 are metrics of suites `blank`, `crab_tested` and `crab_after`, which are in neither scorecard.
- Baseline, from the baseline values in `verdict.json`: also 1 of 16.

**Ledger**
- `docs/experiments/LEDGER.md` received the 0027 line: accept; `blank_far.trees.sigma_26-100` met (+1.99); `blank_far.product.sigma_26-100` met (+0.721).

### 3. The check the card asks for (per-observation records)

Observation lists and their order are the same in every suite and case. All fields were compared exactly as floats.

| Suite.case | Observations | Compared outside the five | Largest abs. residual difference (8 bands) | Observations that differ |
|---|---|---|---|---|
| `blank_far.trees` | 138 | 133 | 0.0 | none |
| `blank_far.product` | 138 | 133 | 0.0 | none |
| `blank_far.product_level` | 138 | 133 | 0.0 | none |
| `blank_near.trees` | 58 | 58 | 0.0 | none |
| `blank_near.product` | 61 | 61 | 0.0 | none |
| `blank_near.product_level` | 61 | 61 | 0.0 | none |
| `blank_forward.trees` | 196 | 191 | 0.0 | none |
| `blank_forward.product` | 199 | 194 | 0.0 | none |
| `blank_forward.product_level` | 199 | 194 | 0.0 | none |

- For the blank suites, the other record fields (exposure, good_time, chi2, flags, outside_training, start) are also equal for every observation outside the five.
- The Crab per-observation records have no `residual` field. I compared every field of each record instead (index, index_err, flux50, flux50_err, chi2, dof, lc_* and the rest).
  - `crab_forward.trees` (3), `crab_forward.product` (3), `crab_new_forward.trees` (9), `crab_new_forward.product` (9): largest absolute difference 0.0, no observation differs, and the case summaries are equal.
- At metric level, 0 of 86 `blank_near` metrics and 0 of 42 Crab metrics changed; 156 of 301 metrics changed overall, all in `blank_far` and `blank_forward`.

### 4. The five campaign observations, residual at 26-100 keV (%, baseline -> candidate)

The `blank_forward` records for these five are identical to the `blank_far` ones.

| Observation | trees | product | product_level |
|---|---|---|---|
| P0601293118 | +14.75 -> -0.61 | +3.17 -> +0.09 | +3.17 -> +0.07 |
| P0601293119 | +15.46 -> -1.39 | +1.47 -> -1.30 | +1.47 -> +0.59 |
| P0601293120 | +15.39 -> +0.34 | +1.83 -> +0.32 | +1.83 -> +0.48 |
| P0601293121 | +14.35 -> -0.45 | +1.29 -> -0.37 | +1.29 -> +0.55 |
| P0601293122 | +15.63 -> -1.86 | +15.19 -> -1.23 | +5.02 -> -0.11 |

Other record fields of the five that changed:
- **Flags:** trees 2,3,2,3,2 -> 1,2,1,2,2; product 4,4,4,3,4 -> 2,2,2,1,4.
- **Product exposure:** P0601293118 6475 -> 6477 s; P0601293119 7678 -> 7681 s; the other three unchanged.
- **Per-observation chi2, trees:** fell for all five (for example 917.3 -> 306.7 for …118).
- **Per-observation chi2, product:** rose for four and fell for one:
  - …118: 172.9 -> 355.4
  - …119: 215.5 -> 230.2
  - …120: 76.4 -> 222.4
  - …121: 164.6 -> 267.9
  - …122: 968.4 -> 347.0
- **Per-observation chi2, product_level:** same pattern (195.2 -> 333.9, 203.0 -> 220.8, 73.9 -> 210.4, 141.6 -> 257.1, 1756.0 -> 390.1).
- **Candidate residuals in the sub-bands (trees):** 27-35 keV +1.8 to +4.6 %; 50-64 keV -1.3 to -4.2 %; 64-73 keV -2.8 to -5.2 %.

### 5. Metrics worse than the baseline in at least 97% of resamples and beyond their slack

There are 29, none guarded.

| Metric | Baseline -> candidate | Worse by | Share worse |
|---|---|---|---|
| `blank_far.trees.bias_73-102` | -1.232 -> -1.719 % | 0.487 | 1.00 |
| `blank_far.trees.bias_26-100` (the control) | -0.552 -> -1.030 % | 0.478 | 1.00 |
| `blank_far.trees.bias_64-73` | -3.288 -> -3.743 % | 0.455 | 1.00 |
| `blank_far.trees.bias_35-50` | -2.286 -> -2.678 % | 0.392 | 1.00 |
| `blank_far.trees.shape_tilt` | 1.131 -> 1.241 % | 0.110 | 1.00 |
| `blank_forward.trees.bias_73-102` | -0.925 -> -1.256 % | 0.331 | 1.00 |
| `blank_forward.trees.bias_26-100` | -0.393 -> -0.715 % | 0.323 | 0.9967 |
| `blank_forward.trees.bias_64-73` | -2.641 -> -2.950 % | 0.309 | 1.00 |
| `blank_forward.trees.bias_35-50` | -1.947 -> -2.211 % | 0.265 | 1.00 |
| `blank_forward.trees.shape_tilt` | 1.020 -> 1.121 % | 0.101 | 1.00 |
| `blank_far.product.bias_64-73` | -2.670 -> -2.862 % | 0.193 | 1.00 |
| `blank_far.product.bias_73-102` | -0.679 -> -0.870 % | 0.191 | 1.00 |
| `blank_far.product.bias_35-50` | -1.314 -> -1.498 % | 0.184 | 1.00 |
| `blank_far.product.bias_26-100` | -0.468 -> -0.641 % | 0.173 | 1.00 |
| `blank_forward.product.bias_64-73` | -2.140 -> -2.269 % | 0.130 | 1.00 |
| `blank_forward.product.bias_73-102` | -0.434 -> -0.562 % | 0.128 | 1.00 |
| `blank_forward.product.bias_35-50` | -1.096 -> -1.218 % | 0.123 | 1.00 |
| `blank_forward.product.bias_26-100` | -0.301 -> -0.417 % | 0.116 | 1.00 |
| `blank_far.product_level.bias_64-73` | -2.631 -> -2.779 % | 0.148 | 1.00 |
| `blank_far.product_level.bias_35-50` | -1.240 -> -1.335 % | 0.095 | 1.00 |
| `blank_far.product_level.bias_73-102` | -0.598 -> -0.693 % | 0.094 | 1.00 |
| `blank_far.product_level.bias_26-100` | -0.389 -> -0.467 % | 0.079 | 1.00 |
| `blank_far.product_level.shape_tilt` | 0.950 -> 0.990 % | 0.040 | 1.00 |
| `blank_forward.product_level.bias_64-73` | -2.182 -> -2.281 % | 0.099 | 1.00 |
| `blank_forward.product_level.bias_35-50` | -1.182 -> -1.246 % | 0.063 | 1.00 |
| `blank_forward.product_level.bias_73-102` | -0.520 -> -0.584 % | 0.063 | 1.00 |
| `blank_forward.product_level.bias_26-100` | -0.390 -> -0.442 % | 0.052 | 1.00 |
| `blank_forward.product_level.shape_tilt` | 0.859 -> 0.895 % | 0.036 | 1.00 |
| `blank_forward.product_level.lc_z_after` | 0.893 -> 0.782 (target 1) | 0.111 | 0.994 |

- Beyond slack but below 97%: `blank_far.product_level.lc_z_after` 0.983 -> 0.843, share worse 0.81.
- `shape_tilt` of the default product also moved the same way in all resamples but inside its slack: `blank_far.product.shape_tilt` 0.965 -> 0.995 and `blank_forward.product.shape_tilt` 0.875 -> 0.905, each about 0.030 against a slack of 0.03.

### 6. Ten largest improvements (in the unit of the metric; share better 1.00 for all)

| Metric | Baseline -> candidate | Better by |
|---|---|---|
| `blank_far.trees.lc_beyond_3` | 12.71 -> 8.92 % | 3.79 |
| `blank_forward.trees.lc_beyond_3` | 9.33 -> 6.66 % | 2.67 |
| `blank_far.trees.sigma_102-154` | 3.828 -> 1.271 % | 2.56 |
| `blank_far.trees.sigma_154-258` | 3.785 -> 1.615 % | 2.17 |
| `blank_far.trees.sigma_73-102` | 3.356 -> 1.234 % | 2.12 |
| `blank_far.trees.sigma_27-35` | 3.917 -> 1.888 % | 2.03 |
| `blank_far.trees.sigma_26-100` | 3.313 -> 1.323 % | 1.99 |
| `blank_forward.trees.sigma_102-154` | 3.260 -> 1.273 % | 1.99 |
| `blank_far.trees.lc_sigma_good` | 3.413 -> 1.548 % | 1.87 |
| `blank_far.trees.sigma_35-50` | 3.297 -> 1.610 % | 1.69 |

The gate lists 80 metrics as better (beyond slack and in at least 97.5% of resamples). Among them:
- `blank_far.product.lc_sigma_after` 2.280 -> 1.069 %
- `blank_far.product.lc_sigma_added` 2.004 -> 1.209 %
- `blank_far.product.lc_z_after` 1.431 -> 0.843
- `blank_far.trees.chi2_dof` 3.971 -> 3.482
- `blank_far.product_level.sigma_26-100` 1.002 -> 0.800 %

`blank_far.product.chi2_dof` went 3.746 -> 3.713, with share better 0.54, so it is not in that list.

### 7. Odd things

- **Scripts changed after the candidate data were made.** `scripts/m2/predict.py` was 11,017 bytes (mtime 04:10:02) when I first listed it; it is now 12,554 bytes (mtime 04:48:14). That is after the last candidate prediction (04:47:08) and before the scorecard started (04:52:06). `scripts/m2/README.md` changed at 04:48:47. Neither is under `src/`, so neither is in the code hash, and the scorecard does not use them. The `predict.py` now on disk is not the file that produced the candidate predictions.
- **New files appeared at 04:49:38:** `docs/experiments/0028-state-per-time-set.json` and `.config.json`. They were not written by me.
- **`scripts/m2/state_sums.py`** (untracked) is dated 04:35:48, after registration, and is not named in the card's `change`.
- **Unit tests:** 160 passed, 0 failed in the candidate; 155 passed in the baseline. The card names two new tests.
- **Timing:** the candidate scorecard took 741 s against 781 s for the baseline, with the same per-suite timings to within 2 s.
- **Observation counts** are the same as the baseline in every suite and case. In both runs the `trees` case has fewer observations than `product` in `blank_forward` (196 against 199) and `blank_near` (58 against 61).
- **Log:** no errors or warnings in `D:/NeuBacH/runs/0027-csi-step-coherent.log`; the scorecard exited 0.
- **Nothing changed during the run.** All files of `E:/NeuBacH/m2_f22v4L`, `m2_f22w4L`, `crab_m2f22v4L`, `crab_m2f22w4L`, `crab_new_m2f22v4L` and `crab_new_m2f22w4L` have the same SHA-256 before and after. `gate verify` reports "unchanged" for both run directories.
- **My own waiting loop** (a background task) exited 1 on a missing scratch file; it was not one of the two commands.
- `page.py` was not run, as instructed. I wrote nothing outside the scratchpad except what the two commands wrote: the run directory, its log, `verdict.json` and the ledger line.

### Files

- `D:/NeuBacH/runs/0027-csi-step-coherent/scorecard.json`
- `D:/NeuBacH/runs/0027-csi-step-coherent/verdict.json`
- `D:/NeuBacH/runs/0027-csi-step-coherent/boot.npz`
- `D:/NeuBacH/runs/0027-csi-step-coherent.log`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (0027 line appended by the gate)
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0027-csi-step-coherent.json`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0027-csi-step-coherent.config.json`
- `D:/NeuBacH/runs/0025-fixed-length-reference/scorecard.json`
- Scratch scripts and the before/after hash lists: `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/`
