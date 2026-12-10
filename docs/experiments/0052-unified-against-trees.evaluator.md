## 0052 evaluated: REJECT, on exactly the three guarded metrics the card named; targets and controls met; run 0050 reproduced exactly

All numbers are from `C:\Users\youli\Documents\Work\NeuBacH\out\harness\0052\verdict.json` (a copy of the run's `verdict.json`) or the three `scorecard.json` files. No command failed.

### Checks before the run
- **Registration:** card SHA-256 `405cbb00102e0b60a7127fd4`, id `0052`, is line 50 of `harness/register.jsonl` (2026-12-10T07:19:25). The scorecard was created at 07:47:16, after it.
- **Configuration:** the candidate config equals the 0050 config apart from `name`. Model root is `E:/NeuBacH/m2_allm1`; the baseline's is `D:/NeuBacH/y17_25r_e`.
- **Tables per suite:** `table`, `reduced` and `seconds` are the same as `harness/baseline.json`. `predictions` and `wide_band` are the candidate's own in every suite (blank: `E:/NeuBacH/inputs_v1/wide_band.parquet` against `D:/NeuBacH/y17_25r/wide_band.parquet`). The card covers this only by saying the config is that of 0050.
- **`without`:** the reference config drops six observations in `blank`; the candidate config has no `without`. The observation counts still match and the lists pair, except `blank.raw` (below).

### Verdict
- **Verdict:** `reject`, errors `[]`.
- **Reason (the only one):** "3 guarded metrics are worse: blank.trees.bias_50-64, blank_new.product.lc_z_after, crab_after.product.lc_beyond_3".
- The gate exited with code 1, which is its code for a reject. The ledger line was appended to `docs/experiments/LEDGER.md`, the only tracked file changed.

**Targets (all met)**

| metric | asked | baseline | candidate | change | z | share_better |
|---|---|---|---|---|---|---|
| blank_new.product.sigma_26-100 | 0.12 | 0.92004 | 0.67245 | +0.24758 | 2.93 | 1.0 |
| blank.trees.sigma_26-100 | 0.07 | 1.0132 | 0.87233 | +0.14088 | 3.57 | 1.0 |
| blank.product.sigma_154-258 | 0.15 | 1.1413 | 0.84033 | +0.30094 | 4.26 | 1.0 |

**Controls (both ok)**

| metric | moved | allowed | ok |
|---|---|---|---|
| blank.product.time_ratio | 0.001574 | 0.01 | true |
| blank.product.chi2_dof | 0.016932 | 0.05 | true |

### Guarded metrics worse (3)

| metric | baseline | candidate | worse_by | se | z | share_worse |
|---|---|---|---|---|---|---|
| blank.trees.bias_50-64 (%) | -0.062398 | -0.33879 | 0.27639 | 0.058157 | 4.75 | 1.0 |
| blank_new.product.lc_z_after | 1.0073 | 0.83397 | 0.15876 | 0.048681 | 3.26 | 0.99333 |
| crab_after.product.lc_beyond_3 (%) | 0.041135 | 0.12341 | 0.082271 | 0.048736 | 1.69 | 1.0 |

These are the three the card predicted, and no other. Three rows lean worse without counting:
- blank.trees.bias_64-73: -0.1074 -> -0.2421, share_worse 0.957.
- blank_new.product_level.lc_z_after: 1.0299 -> 0.7971, share_worse 0.983.
- crab_after.product.chi2_worst: 5.529 -> 5.909, share_worse 0.973.

### Metrics better: 72
The card's pre-registration reading said 74. The scorecard values are identical; the difference is in the reading:
- **Not better in the verdict, better before:** blank_new.product.time_ratio, blank_new.product_level.time_ratio, crab_after.product.time_ratio, crab_tested.product.lc_beyond_3. Their changes are 0.0019, 0.0019, 6e-06 and 0.027, with shares of 0.99 to 1.0.
- **Better in the verdict, not before:** crab_after.trees.chi2_dof and crab_after.product.chi2_dof, both through the reading at the baseline's covariance.

Names:
- **blank.raw:** earth_step_residual
- **blank.trees:** sigma_26-100, sigma_50-64, sigma_64-73, sigma_73-102, sigma_102-154, sigma_154-258, shape_line, shape_tilt, lc_sigma_good, lc_beyond_3
- **blank.product:** sigma_50-64, sigma_64-73, sigma_102-154, sigma_154-258, shape_line, shape_tilt, inject_0.error, inject_10.error, inject_100.error
- **blank.product_level:** sigma_26-100, sigma_50-64, sigma_64-73, sigma_73-102, sigma_154-258, shape_line, shape_tilt, lc_sigma_good
- **blank_new.raw:** earth_step_residual
- **blank_new.trees:** sigma_26-100, sigma_27-35, sigma_35-50, sigma_50-64, sigma_64-73, sigma_73-102, sigma_102-154, sigma_154-258, shape_tilt, lc_sigma_good, lc_beyond_3
- **blank_new.product:** sigma_26-100, bias_27-35, sigma_27-35, bias_35-50, sigma_35-50, sigma_50-64, sigma_64-73, sigma_73-102, sigma_102-154, sigma_154-258, shape_line, shape_tilt, chi2_tail, lc_z_good, lc_sigma_good
- **blank_new.product_level:** sigma_26-100, sigma_27-35, sigma_35-50, sigma_50-64, sigma_64-73, sigma_154-258, shape_line, shape_tilt, chi2_tail, lc_sigma_good
- **crab_tested:** trees.chi2_dof, trees.pair_chi2, trees.line_scatter, product.pair_chi2, product.line_scatter
- **crab_after:** trees.chi2_dof, product.chi2_dof

Ten largest in z:

| metric | baseline | candidate | z |
|---|---|---|---|
| blank.product.inject_0.error (mCrab) | 1.5067 | 1.3106 | -25.4 |
| blank.product.inject_10.error (mCrab) | 1.5138 | 1.3187 | -25.1 |
| blank.product.inject_100.error (mCrab) | 1.5661 | 1.3871 | -21.0 |
| blank.product_level.sigma_64-73 | 0.88219 | 0.45167 | -7.52 |
| blank.trees.sigma_64-73 | 1.3055 | 0.63876 | -7.41 |
| blank.product.sigma_64-73 | 0.88585 | 0.50685 | -6.92 |
| blank.product_level.shape_line | 0.72135 | 0.45655 | -6.41 |
| blank.trees.sigma_50-64 | 1.2440 | 0.92850 | -6.09 |
| blank.product.sigma_50-64 | 0.89121 | 0.63055 | -5.87 |
| crab_after.product.chi2_dof | 2.1297 | 2.1768 plain, 1.7026 at the baseline's covariance | -5.41 |

One of the 72, `blank.raw.earth_step_residual` (1.2177 -> 0.6991, z -2.02), is an unpaired row on different observation lists (253 against 247); it counts as better on z alone, with no shares.

### Absolute standards
The candidate meets 12 of 16 (verdict). The baseline's scorecard values against the same limits also give 12 of 16. The same four fail on both sides:

| metric | limit | baseline | candidate |
|---|---|---|---|
| crab_tested.product.chi2_dof | <= 1.2 | 1.2868 | 1.2050 |
| crab_tested.product.lc_chi2_bin | 0.85 to 1.15 | 0.82073 | 0.84583 |
| crab_after.product.chi2_dof | <= 1.5 | 2.1297 | 2.1768 |
| crab_after.product.index_scatter | <= 0.004 | 0.0051596 | 0.0058621 |

The twelve met on both sides (baseline / candidate):
- tests.failed 0 / 0
- blank.product.sigma_26-100 0.68644 / 0.63741
- blank.product.sigma_64-73 0.88585 / 0.50685
- blank.product.bias_26-100 -0.056259 / -0.10319
- blank.product.chi2_dof 0.96418 / 0.98112
- blank.product.lc_z_good 1.0109 / 1.0047
- blank.product.lc_z_added 0.99974 / 1.0224
- blank.product.lc_z_after 0.99656 / 0.98247
- blank.product.inject_10.pull 1.0400 / 1.0737
- blank.product.inject_10.bias -0.0098832 / 0.017331
- blank.product.time_ratio 2.1338 / 2.1354
- crab_tested.product.index_scatter 0.0032639 / 0.0036333

### crab_*.*.chi2_dof
All four were read at the baseline's covariance. The note on each is "worse_by, z and the shares are those of the candidate's background at the baseline's covariance".

| metric | baseline | candidate (plain) | background_part | error_part | worse_by | se | z | share_worse | share_better |
|---|---|---|---|---|---|---|---|---|---|
| crab_tested.trees.chi2_dof | 1.4786 | 1.3135 | 0.99268 | 0.32078 | -0.47130 | 0.099628 | -4.73 | 0 | 1 |
| crab_tested.product.chi2_dof | 1.2868 | 1.2050 | 0.84217 | 0.36285 | -0.12898 | 0.11711 | -1.10 | 0.14 | 0.86 |
| crab_after.trees.chi2_dof | 2.4429 | 2.3215 | 2.0925 | 0.22902 | -0.35043 | 0.10608 | -3.30 | 0 | 1 |
| crab_after.product.chi2_dof | 2.1297 | 2.1768 | 1.7026 | 0.47417 | -0.42712 | 0.079002 | -5.41 | 0 | 1 |

`crab_after.product.chi2_dof` is higher than the baseline by 0.047 in its plain value and lower by 0.427 at the baseline's covariance. `crab_tested.product.chi2_dof` is not in the better list.

### Rows asked for

| metric | baseline | candidate | worse_by | se | share_worse | share_better |
|---|---|---|---|---|---|---|
| blank.product.bias_26-100 | -0.056259 | -0.10319 | +0.046928 | 0.041779 | 0.847 | 0.153 |
| blank_new.product.bias_26-100 | -0.078772 | -0.015471 | -0.063300 | 0.042378 | 0.167 | 0.833 |
| crab_tested.product.index_scatter | 0.0032639 | 0.0036333 | +0.00036934 | 0.00050637 | 0.826 | 0.174 |
| crab_after.product.index_scatter | 0.0051596 | 0.0058621 | +0.00070247 | 0.00085656 | 0.809 | 0.191 |
| blank.product.sigma_26-100 | 0.68644 | 0.63741 | -0.049034 | 0.037205 | 0.087 | 0.913 |
| blank_new.product.sigma_26-100 | 0.92004 | 0.67245 | -0.24758 | 0.084561 | 0 | 1 |
| blank.product.time_ratio | 2.1338 | 2.1354 | -0.001574 | 0.0026412 | 0.433 | 0.567 |
| blank.product.chi2_dof | 0.96418 | 0.98112 | -0.016932 | 0.017267 | 0.227 | 0.773 |

### Reproduction of run 0050
- All 232 metrics that both scorecards hold have identical values and identical se.
- Model hash (`8ae78090e2f76e36a9573764`) and all 12 input hashes are the same.
- The only difference in a shared metric is the `n` of `tests.failed`: 181 tests now, 178 in 0050.
- The new run alone has 12 metrics: `batch_26-100` and `batch_64-73` for each of blank.trees, blank.product, blank.product_level, blank_new.trees, blank_new.product and blank_new.product_level.
- The card says "18 metrics more (batch_*)"; the scorecard holds 12 more (244 against 232). The baseline lacks them and the gate skipped them.

### Other observations than the baseline's
- Only `blank.raw.earth_step_pred`, `blank.raw.earth_step_obs` and `blank.raw.earth_step_residual`: 253 observations in the candidate, 247 in the baseline. The card's `observations_change: true` covers this.
- Every other metric has the same observation list as the baseline: blank 283 / 291 / 291, blank_new 396 / 403 / 403, crab_tested 18 / 18, crab_after 9 / 9.
- No metric of the baseline is missing from the candidate.

### Scorecard log
- Nothing looks wrong: no errors, no missing observations, no calibration warnings on stdout or stderr.
- Tests: "181 passed, 72 warnings in 95.99s", 0 failed. 0050 had 178 passed and the baseline 177, each with the same 72 warnings.
- Duration: 244 metrics in 1621 s, against 1541 s for 0050 and 1340 s for the baseline run.
- Provenance: commit `705b19b`, 0 uncommitted files, code hash `1213a190a3d1a6d5bf4ba0c4`, the same as at registration.
- The gate's check of the baseline's model files and inputs raised no error.

### Files
- Run: `D:\NeuBacH\runs\0052-unified-against-trees` (`scorecard.json`, `boot.npz`, `verdict.json`)
- Verdict copy: `C:\Users\youli\Documents\Work\NeuBacH\out\harness\0052\verdict.json`
- Page figure: `D:\NeuBacH\runs\0052-unified-against-trees\scorecard.png`
- Scorecard log: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard-0052.log` (scratchpad, may be cleared)
- Ledger: `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (one line appended by the gate, not committed)
