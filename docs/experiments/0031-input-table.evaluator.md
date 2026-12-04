EVALUATOR REPORT 0031

## Verdict of the gate

`verdict: ACCEPT` — `verdict.json` has `"verdict": "accept"`, `"errors": []`, `"reasons": []`. The gate gives no reasons and lists no guarded metric as worse (`worse`: 0, `better`: 116).

All commands exited 0. The ledger line for 0031 was written by the gate, so `docs/experiments/LEDGER.md` is now modified and uncommitted.

## Checks before the run

- **Registration:** the card's SHA-256 starts `56f0b4243abf9155075698df`, which matches line 30 of `harness/register.jsonl` (id 0031, registered 2026-12-04T11:39:21, code `6ae27f02b0ad97ac6c8b957f`). The candidate scorecard carries the same code hash, commit `5d87613`, 0 uncommitted files, created 13:05:40, after registration.
- **Configuration:** the candidate config has the same five suites and `starts` as `docs/experiments/0025-fixed-length-reference.config.json`. It differs only in model root (`E:/NeuBacH/m2_f22in1`, not `m2_f22w4L`), the prediction files, and the blank `wide_band` (`E:/NeuBacH/inputs_v1/wide_band.parquet`), as the card states.
- **Blank `table`:** it is still `D:/NeuBacH/y17_25r/table.parquet` in the candidate config, not `inputs_v1/table.parquet`. The card names only the wide_band change; I did not look into how the scorecard uses `table`.
- **Crab inputs:** `crab_m2f22in1/seconds.parquet` and `wide_band.parquet` are byte-identical (SHA-256) to those of `crab_m2f22w4L`.
- **Run directory:** `D:/NeuBacH/runs/0031-input-table` did not exist before the run.

## Targets (all met)

| Metric | Baseline | Candidate | Change | Required | Share better | Met |
|---|---|---|---|---|---|---|
| `blank_far.trees.sigma_26-100` | 3.3128 % | 0.9813 % | 2.3315 | 1.5 | 1.000 | yes |
| `blank_far.product.sigma_26-100` | 1.7361 % | 0.9128 % | 0.8233 | 0.4 | 1.000 | yes |
| `blank_far.trees.shape_tilt` | 1.1308 % | 0.9827 % | 0.1481 | 0.08 | 0.9967 | yes |

## Controls (all ok)

| Metric | Baseline | Candidate | Moved | Allowed |
|---|---|---|---|---|
| `blank_far.product.shape_tilt` | 0.9651 | 0.8484 | 0.1166 | 0.15 |
| `blank_far.trees.bias_26-100` | -0.5519 | -1.2360 | 0.6841 | 0.75 |
| `blank_far.product.bias_26-100` | -0.4681 | -0.7199 | 0.2518 | 0.3 |
| `blank_forward.product.time_ratio` | 1.97496 | 1.97874 | 0.00378 | 0.008 |
| `blank_near.trees.bias_26-100` | -0.0652 | -0.0931 | 0.0279 | 0.06 |
| `blank_near.trees.sigma_26-100` | 0.8835 | 0.8986 | 0.0152 | 0.03 |
| `blank_near.trees.shape_tilt` | 0.5319 | 0.5308 | 0.0011 | 0.02 |
| `blank_near.product.sigma_26-100` | 0.6829 | 0.6856 | 0.0027 | 0.03 |
| `crab_new_forward.trees.pair_chi2` | 117.415 | 117.337 | 0.0775 | 3.2 |
| `crab_new_forward.product.pair_chi2` | 117.859 | 112.222 | 5.637 | 8.0 |
| `crab_forward.product.pair_chi2` | 270.039 | 265.327 | 4.712 | 10.0 |
| `crab_forward.product.index_scatter` | 0.005567 | 0.005764 | 0.000197 | 0.0004 |
| `crab_new_forward.trees.index_scatter` | 0.002410 | 0.002442 | 0.0000316 | 0.00025 |

Every candidate value equals the value predicted in the card to the digits the card gives.

## Guarded metrics and standards

- **Worse:** none listed by the gate.
- **Better:** 116 listed. Examples:
  - `blank_forward.trees.sigma_26-100` 2.822 -> 1.077
  - `blank_forward.product.sigma_26-100` 1.504 -> 0.8975
  - `blank_forward.product_level.sigma_26-100` 0.8652 -> 0.621
  - `blank_forward.trees.chi2_dof` 3.237 -> 2.814
  - `blank_forward.product.chi2_dof` 3.055 -> 2.862
  - `blank_far.trees.chi2_dof` 3.971 -> 3.363
  - `blank_far.product.chi2_dof` 3.746 -> 3.470
  - `blank_forward.product.lc_beyond_3` 4.433 -> 3.287
  - `crab_new_forward.product.pair_chi2` 117.86 -> 112.22
  
  The full list is in `verdict.json` under `better`.
- **Standards:** the candidate meets 1 of 16 (`tests.failed` = 0). The other 15 are "missing" because they refer to the suites `blank`, `crab_tested` and `crab_after`, which this forward config does not have. `verdict.json` does not give a count for the baseline; it has the same suites.

## Metrics that worsened but are not in the gate's list

The forward suites are not on the protected list, so these do not enter the verdict. From the `metrics` block of `verdict.json`, these are worse in at least 99% of the resamples and beyond the slack:

| Metric | Baseline | Candidate | Share worse |
|---|---|---|---|
| `blank_far.trees.bias_26-100` (a control, within tolerance) | -0.552 | -1.236 | 1.000 |
| `blank_far.trees.bias_35-50` | -2.286 | -3.149 | 1.000 |
| `blank_far.trees.bias_64-73` | -3.288 | -3.830 | 0.993 |
| `blank_far.trees.bias_73-102` | -1.232 | -2.019 | 1.000 |
| `blank_far.product.bias_26-100` (a control, within tolerance) | -0.468 | -0.720 | 0.997 |
| `blank_far.product.bias_35-50` | -1.314 | -1.713 | 1.000 |
| `blank_far.product.bias_73-102` | -0.679 | -1.013 | 1.000 |
| `blank_far.product_level.bias_26-100` | -0.389 | -0.540 | 1.000 |
| `blank_far.product_level.bias_35-50` | -1.240 | -1.543 | 1.000 |
| `blank_far.product_level.bias_73-102` | -0.598 | -0.830 | 1.000 |
| `blank_forward.trees.bias_26-100` | -0.393 | -0.862 | 1.000 |
| `blank_forward.trees.bias_35-50` | -1.947 | -2.556 | 1.000 |
| `blank_forward.trees.bias_64-73` | -2.641 | -2.992 | 0.993 |
| `blank_forward.trees.bias_73-102` | -0.925 | -1.487 | 1.000 |
| `blank_forward.product.bias_26-100` | -0.301 | -0.476 | 0.993 |
| `blank_forward.product.bias_35-50` | -1.096 | -1.372 | 1.000 |
| `blank_forward.product.bias_73-102` | -0.434 | -0.674 | 1.000 |
| `blank_forward.product_level.bias_26-100` | -0.390 | -0.494 | 0.993 |
| `blank_forward.product_level.bias_35-50` | -1.182 | -1.393 | 1.000 |
| `blank_forward.product_level.bias_73-102` | -0.520 | -0.689 | 1.000 |
| `blank_forward.product_level.lc_z_after` | 0.893 | 0.740 | 0.997 |
| `blank_near.trees.bias_35-50` | -1.254 | -1.342 | 1.000 |
| `blank_near.trees.sigma_35-50` | 0.872 | 0.905 | 0.997 |
| `blank_near.trees.bias_73-102` | -0.283 | -0.373 | 1.000 |
| `blank_near.product.bias_35-50` | -0.662 | -0.693 | 1.000 |
| `blank_near.product.chi2_tail` | 32.79 | 34.43 | 1.000 |
| `blank_near.product_level.bias_73-102` | -0.363 | -0.403 | 1.000 |
| `crab_forward.product.line_scatter` | 1.026 | 1.064 | 1.000 |

The card lists only the 26-100 keV biases of the far quarters as controls. The per-band biases (35-50, 64-73, 73-102), the near-quarter rows and `crab_forward.product.line_scatter` are not in the card. `blank_far.product.bias_50-64` and `bias_35-50`, which `docs/harness.md` asks for since 0028 for residual-state experiments, are also not in the card.

## Confirmations from the logs (step 3)

**`E:/NeuBacH/inputs_v1/input_table.log`**
- 729 exposures were searched, 0 not found, 11 with a silent box or events delivered twice.
- CsI completed (seconds): P0501293008 344, P0501293081 434, P0601293118 14069, 119 16027, 120 17595, 121 15916, 122 12964.
- Events twice (seconds): P0601293107 6287, 108 1539, 109 3768, 117 5829; sum 17423.
- Each of the 11, read "as it was", is logged equal to the old table in all the seconds it holds.
- The 12 unaffected exposures checked (2017-11 to 2025-02, one or two per year) each show "0 s differ; flags as searched: True" over 198 columns.
- Table: 12441349 s, 97718 replaced; `csi_filled` 75518, `box_doubled` 17423, `box_dead` 1745, `box_odd` 77827, `box_fault` 3667. Rows file: 99552 s of 11 exposures. Wide_band: 17423 of 17423 doubled seconds replaced.
- No repaired exposure before 2023 other than the named ones: confirmed. The only repaired exposure starting before the cut (347155200) is P0501293008 (2022-11-04); P0501293081 is dated 2023-06-09.
- Cross-check on `inputs_v1/flags.parquet` (729 exposures): `csi_filled` or `box_doubled` is non-zero in exactly those 11 exposures and nowhere else.
- `box_fault` (flagged, not repaired) occurs in 134 exposures across 2018-2025: 2304 s before the cut and 1660 s after, 3964 s in the flags file against 3667 s in the table log. The largest are P010129313601 (1359 s), P010129313701 (364 s), P070129301001 (314 s) and P020204113401 (225 s).

**`E:/NeuBacH/m2_f22in1/logs/fit_all.log`** (identical first line in all 16 fit logs)
- "left out of the fit and of its scores: 17141 usable s of 98 observations (frozen 7946, box_fault 1271, box_doubled 7958)".
- Against the reference `m2_f22w4L/logs/fit_all.log`: train 2370184 -> 2369828 s (-356), validation 292448 -> 292432 s (-16), after the cut 1622100 -> 1605331 s (-16769). The sum is 17141, and the observation counts are the same (277 / 35 / 199). This matches the card's 356 s and 16 s.
- Fit options in `fits/all/log.json`: 120 epochs, `last` true, 29 monitors, `keep_flagged` false.

**`predict_crab.log` and `predict_crab_new.log`**
- Both say "the cache holds the inputs of the file in 0 of 0 s" and "52 inputs of 0 s replaced (0 observations)". No Crab second is replaced.
- The counts equal the reference: 1656719 of 2108988 s for 19 of 33 observations, and 1039719 s for 10 of 10.
- For comparison, `forward_predict.log` has 97246 s replaced in 10 observations, and `predict_cross.log` has 138 s in 1 observation.

## Irregularities

- **Log arithmetic:** the three categories in the fit log (7946 + 1271 + 7958 = 17175) exceed the stated total 17141 by 34 s. The log does not say whether categories overlap.
- **Card against final build:**
  - The card says the cache differs in "inputs 97334 s"; the build logs say 97718 s replaced.
  - The card says `box_fault` is in "28 observations" (192 s before the cut); the flags file has `box_fault` in 134 exposures overall. These may be different scopes (usable seconds before the cut against all seconds); I did not resolve it.
  - The silent-box seconds in `box_shares.log` (for example 13673 for P0601293118) differ from the completed seconds in `input_table.log` (14069).
- **Box shares location:** `box_shares.log` says the file was written to `E:\NeuBacH\inputs_v1_shares\box_shares.parquet`. The copy in `inputs_v1/` is byte-identical.
- **Scorecard time:** 885 s against 781 s for the baseline, with every blank suite about 20-25% slower. Usable time in the product suites is 1192 ks against 1189 ks (forward) and 834 ks against 831 ks (far).
- **Observation counts:** identical to the baseline in every suite (196/199/199, 58/61/61, 138/138/138, 3, 9); the observation-list hashes are equal for all metrics.
- **Unit tests:** 164 passed against 155 in the baseline; 0 failed in both.
- **Scorecard figure:** `scorecard.png` shows a modification time that `ls` prints with a year instead of a clock time, unlike the other files in the directory. Its content was not inspected.
- Nothing under `D:/NeuBacH/sealed` was touched; no code was changed.

## Files

- `D:/NeuBacH/runs/0031-input-table/scorecard.json`
- `D:/NeuBacH/runs/0031-input-table/verdict.json`
- `D:/NeuBacH/runs/0031-input-table/scorecard.png`
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/scorecard_0031.log` (scorecard console log; scratch, not in the run directory)
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (line 0031 added by the gate, uncommitted)
