EVALUATOR REPORT 0032

## 1. Verdict (verbatim, from `verdict.json`)

`verdict: REJECT`

Only reason:
`target not met: crab_new_forward.raw.earth_step_pred better by 0.718 (asked 0.4) in 87.7% of the resamples (asked 97.5%)`

- `errors`: empty. `worse` (guarded metrics that got worse): empty. `better`: 49 metrics.
- Unit tests: 167 passed, `tests.failed` = 0.
- The gate wrote the ledger line for 0032 (reject); `docs/experiments/LEDGER.md` is now modified and uncommitted.
- Standards met by the candidate: 1 of 16 (`tests.failed` only). The other 15 are "missing" because they refer to suites `blank`, `crab_tested` and `crab_after`, which this forward config does not have. `verdict.json` gives no count for the baseline.

## 2. Target

| metric | baseline | candidate | change | asked | share better | met |
|---|---|---|---|---|---|---|
| `crab_new_forward.raw.earth_step_pred` (%) | +1.4114 | +0.6938 | better by 0.7176 (paired se 0.4220, z 1.70) | 0.4, in 97.5% of resamples | 87.7% | NO |

The size was reached; the share of resamples was not.

## 3. Controls (all `ok: true`)

| metric | baseline | candidate | moved | allowed | share worse / better |
|---|---|---|---|---|---|
| `blank_forward.raw.earth_step_pred` (%) | -0.8111 | -0.8769 | 0.0658 | 0.3 | not paired (info metric) |
| `blank_far.trees.bias_26-100` (%) | -1.2360 | -1.0571 | 0.1789 | 0.25 | 0 / 1.000 |
| `blank_near.trees.bias_26-100` (%) | -0.0931 | -0.0268 | 0.0663 | 0.25 | 0.297 / 0.703 |
| `blank_far.trees.sigma_26-100` (%) | 0.9813 | 0.9562 | 0.0250 | 0.1 | 0.007 / 0.993 |
| `blank_near.trees.sigma_26-100` (%) | 0.8986 | 0.8860 | 0.0126 | 0.06 | 0.04 / 0.96 |
| `blank_far.trees.shape_tilt` | 0.9827 | 0.9779 | 0.0048 | 0.08 | 0.187 / 0.813 |
| `blank_far.product.sigma_26-100` (%) | 0.9128 | 0.8663 | 0.0466 | 0.1 | 0.027 / 0.973 |
| `blank_far.product.bias_26-100` (%) | -0.7199 | -0.6820 | 0.0379 | 0.25 | 0.047 / 0.953 |
| `blank_forward.product.time_ratio` (x) | 1.97874 | 1.97655 | 0.0022 | 0.01 | 1.000 / 0 |
| `crab_new_forward.trees.pair_chi2` | 117.337 | 117.220 | 0.118 | 5.0 | 0.46 / 0.54 |
| `crab_new_forward.product.pair_chi2` | 112.222 | 116.966 | 4.743 (worse; se 4.53) | 5.0 | 0.85 / 0.15 |
| `crab_new_forward.product.index_scatter` | 0.004521 | 0.004353 | 0.000168 | 0.0004 | 0.148 / 0.852 |

Two controls sit close to their limit or move one way in every resample: `crab_new_forward.product.pair_chi2` used 4.74 of 5.0, and `blank_far.trees.bias_26-100` used 0.179 of 0.25.

## 4. All `*.raw.earth_step_*` metrics (value +- bootstrap se, %, from the two `scorecard.json`)

| metric | n | baseline 0031-input-table-steps | candidate 0032 |
|---|---|---|---|
| `crab_new_forward.raw.earth_step_pred` | 9 | +1.411 +- 0.923 | +0.694 +- 0.916 |
| `crab_forward.raw.earth_step_pred` | 3 | +0.211 +- 1.279 | -0.402 +- 1.321 |
| `blank_forward.raw.earth_step_pred` | 177 | -0.811 +- 0.313 | -0.877 +- 0.313 |
| `blank_forward.raw.earth_step_obs` | 177 | +0.934 +- 0.445 | +0.934 +- 0.445 |
| `blank_forward.raw.earth_step_residual` | 177 | +1.745 +- 0.270 | +1.811 +- 0.276 |
| `blank_near.raw.earth_step_pred` | 52 | -0.679 +- 0.603 | -0.775 +- 0.595 |
| `blank_near.raw.earth_step_obs` | 52 | +1.794 +- 0.746 | +1.794 +- 0.746 |
| `blank_near.raw.earth_step_residual` | 52 | +2.473 +- 0.296 | +2.569 +- 0.311 |
| `blank_far.raw.earth_step_pred` | 125 | -0.866 +- 0.370 | -0.919 +- 0.368 |
| `blank_far.raw.earth_step_obs` | 125 | +0.577 +- 0.538 | +0.577 +- 0.538 |
| `blank_far.raw.earth_step_residual` | 125 | +1.443 +- 0.357 | +1.496 +- 0.363 |

`blank_near.raw.earth_step_residual` is among the metrics worse in at least 99% of resamples (share 0.990, z 2.06); the gate does not list it as worse.

## 5. Metrics not in the card with share >= 0.99 (from `verdict.json` `metrics`)

The gate's `worse` list is empty, so none of the "worse" rows below counts against the candidate under the rules. In the "better" rows, an asterisk marks a metric that is not in the gate's `better` list.

### Worse in at least 99% of the resamples (55 metrics)

**blank_forward**
- trees: `bias_27-35` 0.197 -> 0.404; `bias_50-64` 0.609 -> 0.677; `bias_154-258` 0.295 -> 0.541; `shape_line` 0.988 -> 1.039
- product: `bias_27-35` 0.379 -> 0.461; `bias_35-50` -1.372 -> -1.424; `bias_50-64` 0.250 -> 0.277; `bias_102-154` 0.208 -> 0.339; `bias_154-258` 0.620 -> 0.666; `shape_line` 0.886 -> 0.911; `chi2_dof` 2.862 -> 2.948; `lc_z_after` 0.747 -> 0.706
- product_level: `bias_26-100` -0.494 -> -0.526; `bias_35-50` -1.393 -> -1.504; `bias_64-73` -2.254 -> -2.293; `bias_102-154` 0.184 -> 0.229; `bias_154-258` 0.620 -> 0.666; `chi2_dof` 2.748 -> 2.825; `chi2_tail` 72.86 -> 74.37; `lc_z_after` 0.740 -> 0.708; `time_ratio` 1.9787 -> 1.9765

**blank_near**
- raw: `earth_step_residual` 2.473 -> 2.569
- trees: `bias_50-64` 1.033 -> 1.080; `sigma_64-73` 0.870 -> 0.885; `bias_102-154` 0.534 -> 0.651; `bias_154-258` 1.192 -> 1.304; `shape_line` 0.845 -> 0.869
- product: `bias_102-154` 0.569 -> 0.636; `lc_z_after` 0.545 -> 0.511; `time_ratio` 2.0038 -> 2.0028
- product_level: `bias_35-50` -1.095 -> -1.167; `sigma_64-73` 0.656 -> 0.677; `chi2_tail` 26.23 -> 27.87; `lc_z_after` 0.575 -> 0.538; `lc_beyond_3` 0.718 -> 0.794; `time_ratio` 2.0038 -> 2.0028

**blank_far**
- trees: `bias_50-64` 0.407 -> 0.486; `shape_line` 0.898 -> 0.933
- product: `bias_27-35` 0.370 -> 0.481; `bias_154-258` 0.419 -> 0.479; `chi2_dof` 3.470 -> 3.599; `chi2_tail` 94.20 -> 97.10; `lc_z_after` 0.810 -> 0.767; `time_ratio` 1.9682 -> 1.9655
- product_level: `bias_26-100` -0.540 -> -0.578; `bias_35-50` -1.543 -> -1.674; `bias_64-73` -2.760 -> -2.818; `bias_102-154` 0.277 -> 0.334; `bias_154-258` 0.419 -> 0.479; `chi2_dof` 3.336 -> 3.458; `chi2_tail` 93.48 -> 94.93; `time_ratio` 1.9682 -> 1.9655

**crab_forward** (3 observations)
- trees: `flux_scatter` 0.643 -> 0.680; `pair_chi2` 247.33 -> 251.74
- product: `pair_chi2` 265.33 -> 293.67 (worse by 28.3, z 1.74)

### Better in at least 99% of the resamples (59 metrics)

**blank_forward**
- trees: `bias_26-100` -0.862 -> -0.720; `sigma_26-100` 1.077 -> 1.034; `bias_35-50` -2.556 -> -2.372; `sigma_35-50` 1.417 -> 1.360; `bias_64-73` -2.993 -> -2.926; `sigma_64-73`* 1.627 -> 1.602; `bias_73-102` -1.487 -> -1.300; `sigma_73-102` 1.270 -> 1.213; `sigma_102-154` 1.236 -> 1.187; `sigma_154-258` 1.629 -> 1.575; `chi2_dof` 2.814 -> 2.743; `lc_z_good` 1.338 -> 1.259; `lc_sigma_good` 1.263 -> 1.226; `lc_beyond_3` 6.958 -> 4.946
- product: `bias_73-102` -0.674 -> -0.617; `sigma_73-102` 1.072 -> 1.018; `lc_z_good` 1.231 -> 1.159; `lc_sigma_good` 1.130 -> 1.077; `lc_sigma_added` 1.172 -> 1.141; `lc_beyond_3` 3.287 -> 2.489
- product_level: `bias_50-64` 0.236 -> 0.200; `lc_z_added`* 1.136 -> 1.121

**blank_near**
- trees: `bias_35-50` -1.343 -> -1.266; `sigma_50-64`* 0.957 -> 0.939; `bias_64-73` -1.266 -> -1.232; `bias_73-102` -0.373 -> -0.274; `chi2_dof`* 1.507 -> 1.489; `lc_sigma_good`* 1.049 -> 1.032
- product: `bias_64-73`* -1.033 -> -1.016; `chi2_tail` 34.43 -> 32.79
- product_level: `sigma_35-50` 0.777 -> 0.731

**blank_far**
- trees: `bias_35-50` -3.149 -> -2.913; `bias_64-73` -3.830 -> -3.748; `sigma_64-73`* 1.217 -> 1.196; `bias_73-102` -2.019 -> -1.790; `sigma_73-102` 1.084 -> 1.049; `bias_102-154` -0.432 -> -0.152; `sigma_102-154` 1.188 -> 1.157; `sigma_154-258` 1.491 -> 1.456; `chi2_dof` 3.363 -> 3.269; `lc_z_good` 1.469 -> 1.369; `lc_beyond_3` 9.266 -> 6.442
- product: `sigma_64-73` 1.142 -> 1.088; `bias_73-102` -1.013 -> -0.944; `sigma_73-102` 1.053 -> 0.984; `lc_z_good` 1.325 -> 1.236; `lc_sigma_good` 1.133 -> 1.063; `lc_z_added` 1.152 -> 1.080; `lc_sigma_added` 1.180 -> 1.137; `lc_beyond_3` 4.157 -> 3.051
- product_level: `bias_50-64` 0.262 -> 0.217

**crab_forward** (3 observations)
- trees: `chi2_dof` 9.733 -> 8.767; `chi2_worst` 17.38 -> 16.00; `index_scatter`* 0.000940 -> 0.000924
- product: `index_scatter`* 0.005764 -> 0.005219; `time_ratio`* 2.1235 -> 2.1236

**crab_new_forward** (9 observations)
- trees: `chi2_dof` 9.988 -> 9.002; `chi2_worst` 14.94 -> 13.96
- product: `time_ratio`* 2.0832 -> 2.0833

## 6. Read-only confirmations (step 3)

- **Monitors: confirmed.** All 16 logs in `E:/NeuBacH/m2_f22in2/fits/*/log.json` (`all`, `fold_0..2`, each with `_s1.._s3`) have 27 monitors, equal in content and order to the 29 of `E:/NeuBacH/m2_f22in1/fits/all/log.json` less `self_acd_s32` and `self_short_s256`.
- **Other options: confirmed.** Against the same-named fit of 0031, each fit differs only in `monitors` and `out` (`.../m2_f22in1/fits` -> `.../m2_f22in2/fits`). Common values: cache `E:/NeuBacH/inputs_v1/cache_all`, cut 347155200, epochs 120, last True, lr 0.002, lr_linear 0.03, width 128, batch 65536, no_states False, csi_scale False. Seeds are 0 to 3 by tag, and all 16 have `best_epoch` 119.
- **Computed after registration: confirmed.** The register line is dated 2026-12-04T13:45:06. Root subdirectories were created at 13:45:13, `table.parquet` at 13:45:22, the fit logs between 13:46:28 and 14:00:36, the Crab predictions at 14:03:28 and 14:03:54, and `forward/test_predictions.parquet` at 14:23:04. The candidate scorecard was created at 14:38:42.
- **Card registration: confirmed.** The card's SHA-256 starts `52a8a6fb61778fbecf619cfb`, which matches line 31 of `harness/register.jsonl` (id 0032).
- **Config: confirmed.** `docs/experiments/0032-source-blind-monitors.config.json` differs from `docs/experiments/0031-input-table.config.json` only in `name`, `model_root`, the five `predictions` paths, and `crab_forward.wide_band` (`E:/NeuBacH/crab_m2f22in1/wide_band.parquet` -> `E:/NeuBacH/crab_m2f22in2/wide_band.parquet`). That last one is a wide-band path rather than a prediction path, though it follows from the new Crab set directory. Tables, reduced data, seconds, `starts` and suite names are identical, and the model root is not the baseline's.

## 7. Irregularities and observations

- **No errors.** The scorecard exited 0 with 312 metrics in 904 s (baseline 917 s). It is a full run (`quick` = 1, 300 bootstraps, not sealed). The gate exited 1, which goes with the reject, and `page.py` exited 0.
- **Same observations as the baseline.** No metric differs in `n` or observation hash, and both runs have the same 312 metric keys.
- **Observation counts differ between usages within a suite, in both runs.** `blank_forward` has 196 (trees) against 199 (product), `blank_near` 58 against 61, and `blank_far` 138 against 138. The earth-step metrics use 177, 52 and 125 observations.
- **Provenance.** The candidate was scored at commit 3b1de58 and the baseline at b1d2c76; both have code hash `382f33b8fd4cc4f1062c699e` and 0 uncommitted files.
- **The fold fits exclude by a file on D:.** Their `exclude` is `D:/NeuBacH/y17_22r/predictions_any_elevation.parquet`, the same as in 0031.
- **Some files in the candidate directories are older than today.** `csi_gain.parquet`, `csi_peaks.parquet` and `wide_band.parquet` in the root are dated 2026-12-02, and `seconds.parquet` and `wide_band.parquet` in `E:/NeuBacH/crab_m2f22in2` are dated 2026-11-23. They are inputs, not predictions.
- **`time_ratio` fell slightly in every resample in all three blank suites.** For example `blank_forward.product.time_ratio` went 1.97874 -> 1.97655, within the control tolerance of 0.01.
- **`D:/NeuBacH/sealed` was not touched**, and no code was changed. The only repository change is the ledger line the gate wrote.

Files:
- `D:/NeuBacH/runs/0032-source-blind-monitors/scorecard.json`
- `D:/NeuBacH/runs/0032-source-blind-monitors/verdict.json`
- `D:/NeuBacH/runs/0032-source-blind-monitors/scorecard.png`
- `D:/NeuBacH/runs/0031-input-table-steps/scorecard.json`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md`
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/sc0032.log` (scorecard log)
