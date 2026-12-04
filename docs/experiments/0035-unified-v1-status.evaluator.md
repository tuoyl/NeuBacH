EVALUATOR REPORT 0035

All numbers are from `D:/NeuBacH/runs/0035-unified-v1-status/verdict.json` and the two `scorecard.json` files (candidate, and baseline `D:/NeuBacH/runs/0007-calibration-by-era`). Format "baseline -> candidate"; sb = share_better, sw = share_worse.

## Pre-checks
- **Registration:** the card's SHA-256 (first 24 hex) is `a5bd08f561c58d7f7a0b1d3a`, which matches line 34 of `harness/register.jsonl` (id 0035, registered 2026-12-04T18:26:51).
- **Run directory:** it did not exist before the run.
- **Configuration against `harness/baseline.json`:**
  - The model root differs (`E:/NeuBacH/m2_allin2` against `D:/NeuBacH/y17_25r_e`).
  - `table`, `reduced`, `seconds` and `starts` are the same for all four suites.
  - `wide_band` of blank and blank_new is `E:/NeuBacH/inputs_v1/wide_band.parquet` instead of `D:/NeuBacH/y17_25r/wide_band.parquet`; the card states this ("the wide band of the input table").
  - Crab predictions and wide band come from the new Crab directory, as the card states.

## Verdict: reject
- **Errors:** none (`errors: []`).
- **Reason, verbatim (the only one):** "39 guarded metrics are worse: blank.trees.sigma_26-100, blank.trees.sigma_27-35, blank.trees.sigma_35-50, blank.trees.bias_50-64, blank.trees.sigma_73-102 ..."
- **Ledger:** the gate appended the 0035 line to `docs/experiments/LEDGER.md` (uncommitted). The gate process exited with code 1.

**Targets (both met)**

| metric | baseline | candidate | change | asked | share_better | z |
|---|---|---|---|---|---|---|
| blank.trees.shape_line | 1.144 | 0.9412 | 0.2025 | 0.2 | 0.99 | 2.44 |
| blank_new.trees.shape_line | 1.052 | 0.7121 | 0.3396 | 0.2 | 1.0 | 2.67 |

**Control (ok)**

| metric | baseline | candidate | moved | allowed | sb | sw |
|---|---|---|---|---|---|---|
| blank.product.time_ratio | 2.129 | 2.129 | 0.000193 | 0.03 | 0.273 | 0.727 |

## controls_note (1): guarded metrics worse = 39 (the card compares with 55 for 0013)

**blank.trees (7)**

| metric | baseline -> candidate | sw |
|---|---|---|
| sigma_26-100 | 1.004 -> 1.274 % | 1.0 |
| sigma_27-35 | 1.309 -> 1.477 % | 0.99 |
| sigma_35-50 | 1.017 -> 1.631 % | 1.0 |
| bias_50-64 | -0.03083 -> -0.3517 % | 1.0 |
| sigma_73-102 | 0.9997 -> 1.557 % | 1.0 |
| lc_sigma_good | 1.127 -> 1.572 % | 1.0 |
| lc_beyond_3 | 1.598 -> 7.198 % | 1.0 |

**blank.product (15)**

| metric | baseline -> candidate | sw |
|---|---|---|
| sigma_26-100 | 0.681 -> 1.031 % | 1.0 |
| sigma_27-35 | 0.8477 -> 1.278 % | 1.0 |
| sigma_35-50 | 0.7458 -> 1.305 % | 1.0 |
| sigma_64-73 | 0.8811 -> 1.047 % | 0.993 |
| sigma_73-102 | 0.7509 -> 1.188 % | 1.0 |
| shape_tilt | 0.5704 -> 0.6857 % | 1.0 |
| lc_sigma_good | 0.8512 -> 1.295 % | 1.0 |
| lc_sigma_added | 0.9191 -> 1.366 % | 1.0 |
| lc_beyond_3 | 0.6717 -> 3.835 % | 1.0 |
| inject_0.pull | 1.038 -> 1.363 | 1.0 |
| inject_0.error | 1.506 -> 1.73 mCrab | 1.0 |
| inject_10.pull | 1.034 -> 1.354 | 1.0 |
| inject_10.error | 1.512 -> 1.74 mCrab | 1.0 |
| inject_100.pull | 1.029 -> 1.307 | 1.0 |
| inject_100.error | 1.565 -> 1.84 mCrab | 1.0 |

**blank.product_level (9)**

| metric | baseline -> candidate | sw |
|---|---|---|
| sigma_26-100 | 0.4644 -> 0.7367 % | 1.0 |
| sigma_27-35 | 0.5825 -> 0.9689 % | 1.0 |
| sigma_35-50 | 0.5961 -> 1.033 % | 1.0 |
| sigma_73-102 | 0.5916 -> 0.8578 % | 1.0 |
| shape_tilt | 0.5655 -> 0.6864 % | 1.0 |
| lc_sigma_good | 0.7092 -> 1.002 % | 1.0 |
| lc_sigma_added | 0.7708 -> 1.206 % | 1.0 |
| lc_sigma_after | 0.8822 -> 1.069 % | 0.99 |
| lc_beyond_3 | 0.3498 -> 2.232 % | 1.0 |

**blank_new.trees: 0. blank_new.product: 0.**

**blank_new.product_level (3)**

| metric | baseline -> candidate | sw |
|---|---|---|
| bias_73-102 | -0.1051 -> -0.2034 % | 0.993 |
| lc_sigma_added | 0.9415 -> 1.18 % | 0.997 |
| lc_sigma_after | 0.9335 -> 1.122 % | 0.993 |

**crab_tested.trees (3)**

| metric | baseline -> candidate | sw |
|---|---|---|
| flux_scatter | 0.6205 -> 0.7471 % | 1.0 |
| lc_chi2_bin | 0.7457 -> 0.6146 | 0.997 |
| lc_beyond_3 | 0 -> 0.06207 % | 1.0 (z 1.05) |

**crab_tested.product (1)**

| metric | baseline -> candidate | sw |
|---|---|---|
| lc_chi2_bin | 0.8207 -> 0.6653 | 1.0 |

**crab_after.trees: 0.**

**crab_after.product (1)**

| metric | baseline -> candidate | sw |
|---|---|---|
| lc_beyond_3 | 0.04114 -> 0.2468 % | 1.0 |

**raw level:** none worse. The `*.raw.earth_step_*` metrics exist only in the candidate scorecard, so they are not compared.

## controls_note (2): absolute standards met = 9 of 16 (baseline: 12 of 16, from the `absolute` block of the baseline's own verdict.json)

| standard | range | candidate | baseline |
|---|---|---|---|
| tests.failed | [0, 0] | 0, ok | 0, ok |
| blank.product.sigma_26-100 | [-, 0.7] | 1.031, NOT | 0.681, ok |
| blank.product.sigma_64-73 | [-, 1.0] | 1.047, NOT | 0.8811, ok |
| blank.product.bias_26-100 | [-0.2, 0.2] | -0.05985, ok | -0.05396, ok |
| blank.product.chi2_dof | [0.85, 1.15] | 0.970, ok | 0.9714, ok |
| blank.product.lc_z_good | [0.85, 1.15] | 1.016, ok | 1.008, ok |
| blank.product.lc_z_added | [0.85, 1.15] | 1.006, ok | 1.010, ok |
| blank.product.lc_z_after | [0.85, 1.15] | 0.9553, ok | 1.019, ok |
| blank.product.inject_10.pull | [0.85, 1.15] | 1.354, NOT | 1.034, ok |
| blank.product.inject_10.bias | [-0.2, 0.2] | 0.06144, ok | -0.01894, ok |
| blank.product.time_ratio | [2.0, -] | 2.129, ok | 2.129, ok |
| crab_tested.product.chi2_dof | [-, 1.2] | 1.136, ok | 1.287, NOT |
| crab_tested.product.index_scatter | [-, 0.004] | 0.006454, NOT | 0.003264, ok |
| crab_tested.product.lc_chi2_bin | [0.85, 1.15] | 0.6653, NOT | 0.8207, NOT |
| crab_after.product.chi2_dof | [-, 1.5] | 1.957, NOT | 2.130, NOT |
| crab_after.product.index_scatter | [-, 0.004] | 0.007069, NOT | 0.00516, NOT |

Against the baseline the candidate loses four standards (blank.product.sigma_26-100, blank.product.sigma_64-73, blank.product.inject_10.pull, crab_tested.product.index_scatter) and gains one (crab_tested.product.chi2_dof).

## controls_note (3)

| metric | baseline | candidate | sb | sw | gate |
|---|---|---|---|---|---|
| blank.product.sigma_26-100 | 0.681 | 1.031 | 0.0 | 1.0 | worse |
| blank_new.product.sigma_26-100 | 0.920 | 0.8531 | 0.773 | 0.227 | neither |
| blank.product.chi2_dof | 0.9714 | 0.970 | 0.457 | 0.543 | neither |
| crab_tested.product.chi2_dof | 1.287 | 1.136 | 0.983 | 0.017 | better |

## Per-band tables (baseline -> candidate, in %; chi2_dof dimensionless)

**blank**

| metric | trees | product | product_level |
|---|---|---|---|
| bias_26-100 | 0.0612 -> -0.1308 | -0.0540 -> -0.0599 | -0.0756 -> -0.0381 |
| bias_27-35 | 0.1136 -> -0.2079 | -0.0028 -> -0.0569 | -0.0340 -> -0.0278 |
| bias_35-50 | 0.1750 -> 0.1476 | 0.0064 -> -0.0065 | -0.0151 -> 0.0176 |
| bias_50-64 | -0.0308 -> -0.3517 | -0.1230 -> -0.1382 | -0.1473 -> -0.1204 |
| bias_64-73 | -0.0379 -> -0.1096 | -0.1411 -> -0.0377 | -0.1421 -> -0.0264 |
| bias_73-102 | 0.0856 -> 0.0766 | -0.0223 -> -0.0150 | -0.0405 -> 0.0064 |
| bias_102-154 | 0.2174 -> -0.1526 | 0.1123 -> -0.0158 | 0.0775 -> 0.0081 |
| bias_154-258 | 0.3699 -> 0.0027 | 0.1654 -> 0.0079 | 0.1654 -> 0.0079 |
| sigma_26-100 | 1.004 -> 1.274 | 0.681 -> 1.031 | 0.4644 -> 0.7367 |
| sigma_27-35 | 1.309 -> 1.477 | 0.8477 -> 1.278 | 0.5825 -> 0.9689 |
| sigma_35-50 | 1.017 -> 1.631 | 0.7458 -> 1.305 | 0.5961 -> 1.033 |
| sigma_50-64 | 1.237 -> 1.058 | 0.8847 -> 0.8869 | 0.6456 -> 0.6327 |
| sigma_64-73 | 1.318 -> 1.444 | 0.8811 -> 1.047 | 0.8775 -> 0.938 |
| sigma_73-102 | 0.9997 -> 1.557 | 0.7509 -> 1.188 | 0.5916 -> 0.8578 |
| sigma_102-154 | 1.290 -> 1.205 | 0.9169 -> 0.9302 | 0.4336 -> 0.4485 |
| sigma_154-258 | 1.779 -> 1.542 | 1.133 -> 1.083 | 1.133 -> 1.083 |
| shape_line | 1.144 -> 0.9412 | 0.8008 -> 0.696 | 0.7202 -> 0.6061 |
| shape_tilt | 0.7652 -> 0.6804 | 0.5704 -> 0.6857 | 0.5655 -> 0.6864 |
| chi2_dof | 0.9633 -> 0.961 | 0.9714 -> 0.970 | 0.9551 -> 0.9347 |
| chi2_tail | 3.46 -> 2.422 | 4.377 -> 4.04 | 5.051 -> 5.051 |

**blank_new**

| metric | trees | product | product_level |
|---|---|---|---|
| bias_26-100 | 0.1241 -> 0.0466 | -0.0788 -> -0.0803 | -0.0691 -> -0.1338 |
| bias_27-35 | -0.0502 -> 0.0755 | -0.1975 -> -0.1102 | -0.1854 -> -0.1765 |
| bias_35-50 | 0.0111 -> -0.1998 | -0.2049 -> -0.2102 | -0.1969 -> -0.2648 |
| bias_50-64 | 0.2977 -> 0.1924 | 0.0533 -> 0.0277 | 0.0646 -> -0.0248 |
| bias_64-73 | 0.3821 -> 0.1492 | 0.0861 -> -0.0085 | 0.0892 -> -0.0380 |
| bias_73-102 | 0.0087 -> -0.1191 | -0.1155 -> -0.1496 | -0.1051 -> -0.2034 |
| bias_102-154 | -0.0563 -> 0.0222 | -0.0860 -> -0.0397 | -0.0699 -> -0.1086 |
| bias_154-258 | 0.1066 -> -0.0673 | 0.0278 -> 0.0032 | 0.0278 -> 0.0032 |
| sigma_26-100 | 1.198 -> 0.943 | 0.920 -> 0.8531 | 0.7252 -> 0.6479 |
| sigma_27-35 | 1.559 -> 1.320 | 1.225 -> 1.170 | 0.9805 -> 0.9665 |
| sigma_35-50 | 1.180 -> 1.085 | 0.9852 -> 0.9957 | 0.8466 -> 0.8433 |
| sigma_50-64 | 1.313 -> 0.9771 | 0.9739 -> 0.8395 | 0.7443 -> 0.5999 |
| sigma_64-73 | 1.386 -> 0.776 | 1.127 -> 0.6878 | 1.119 -> 0.6166 |
| sigma_73-102 | 1.043 -> 0.9378 | 0.8466 -> 0.9098 | 0.5957 -> 0.7108 |
| sigma_102-154 | 1.409 -> 1.149 | 1.080 -> 0.9676 | 0.5457 -> 0.6259 |
| sigma_154-258 | 1.952 -> 1.564 | 1.250 -> 1.116 | 1.250 -> 1.116 |
| shape_line | 1.052 -> 0.7121 | 0.9741 -> 0.6386 | 0.8726 -> 0.5748 |
| shape_tilt | 0.884 -> 0.7501 | 0.7384 -> 0.6486 | 0.7274 -> 0.6465 |
| chi2_dof | 1.106 -> 0.9597 | 1.052 -> 0.9547 | 1.016 -> 0.9198 |
| chi2_tail | 5.303 -> 2.525 | 6.452 -> 3.474 | 6.203 -> 3.474 |

**Crab**

| metric | crab_tested.trees | crab_tested.product | crab_after.trees | crab_after.product |
|---|---|---|---|---|
| pair_chi2 | 117.7 -> 93.8 (sb 0.95) | 126.4 -> 132.3 (sw 0.67) | 147.7 -> 85.01 (sb 0.993) | 160.3 -> 120.1 (sb 0.91) |
| chi2_dof | 1.479 -> 1.224 (sb 1.0) | 1.287 -> 1.136 (sb 0.983) | 2.443 -> 2.143 (sb 1.0) | 2.130 -> 1.957 (sb 1.0) |
| index_scatter | 0.004035 -> 0.005482 (sw 0.970) | 0.003264 -> 0.006454 (sw 0.997) | 0.007331 -> 0.007781 (sw 0.638) | 0.00516 -> 0.007069 (sw 0.966) |
| flux_scatter (%) | 0.6205 -> 0.7471 | 0.6378 -> 0.7533 (sw 0.983) | 1.028 -> 1.063 (sw 0.95) | 1.039 -> 1.126 (sw 0.873) |
| lc_chi2_bin | 0.7457 -> 0.6146 | 0.8207 -> 0.6653 | 0.7607 -> 0.7597 | 0.8951 -> 0.8921 |
| lc_beyond_3 (%) | 0 -> 0.06207 | 0.0807 -> 0.1346 | 0 -> 0 | 0.0411 -> 0.2468 |

crab_tested.product.index_scatter (sw 0.997) and crab_tested.product.flux_scatter are not in the gate's "worse" list, although the former now fails its absolute standard.

## Guarded metrics better (share_better >= 0.975): 29 in the gate's `better` list

Ten largest by absolute change (units are mixed, so the order is by raw size):

| # | metric | baseline -> candidate | change | sb |
|---|---|---|---|---|
| 1 | crab_after.trees.pair_chi2 | 147.7 -> 85.01 | -62.67 | 0.993 |
| 2 | blank_new.product.chi2_tail | 6.452 -> 3.474 % | -2.978 | 0.990 |
| 3 | blank_new.trees.chi2_tail | 5.303 -> 2.525 % | -2.778 | 0.993 |
| 4 | blank_new.product_level.chi2_tail | 6.203 -> 3.474 % | -2.730 | 0.987 |
| 5 | blank_new.trees.sigma_64-73 | 1.386 -> 0.776 % | -0.610 | 1.0 |
| 6 | blank_new.product_level.sigma_64-73 | 1.119 -> 0.6166 % | -0.502 | 1.0 |
| 7 | crab_tested.trees.chi2_worst | 2.289 -> 1.823 | -0.467 | 1.0 |
| 8 | blank_new.product.sigma_64-73 | 1.127 -> 0.6878 % | -0.439 | 1.0 |
| 9 | blank_new.trees.sigma_154-258 | 1.952 -> 1.564 % | -0.388 | 0.987 |
| 10 | blank.trees.bias_154-258 | 0.3699 -> 0.0027 % | -0.367 | 0.977 |

The other 19:

| metric | baseline -> candidate | sb |
|---|---|---|
| blank_new.trees.shape_line | 1.052 -> 0.7121 | 1.0 |
| blank_new.trees.sigma_50-64 | 1.313 -> 0.9771 | 0.993 |
| blank_new.product.shape_line | 0.9741 -> 0.6386 | 1.0 |
| crab_after.trees.chi2_dof | 2.443 -> 2.143 | 1.0 |
| blank_new.product_level.shape_line | 0.8726 -> 0.5748 | 1.0 |
| blank_new.trees.sigma_102-154 | 1.409 -> 1.149 | 0.987 |
| blank_new.trees.sigma_26-100 | 1.198 -> 0.943 | 0.99 |
| crab_tested.trees.chi2_dof | 1.479 -> 1.224 | 1.0 |
| blank_new.trees.sigma_27-35 | 1.559 -> 1.320 | 0.99 |
| blank.trees.sigma_154-258 | 1.779 -> 1.542 | 1.0 |
| blank_new.trees.bias_64-73 | 0.3821 -> 0.1492 | 1.0 |
| blank.trees.shape_line | 1.144 -> 0.9412 | 0.99 |
| blank.trees.sigma_50-64 | 1.237 -> 1.058 | 1.0 |
| crab_after.product.chi2_dof | 2.130 -> 1.957 | 1.0 |
| crab_tested.product.chi2_dof | 1.287 -> 1.136 | 0.983 |
| blank_new.trees.shape_tilt | 0.884 -> 0.7501 | 1.0 |
| blank.product_level.shape_line | 0.7202 -> 0.6061 | 0.993 |
| blank.product.shape_line | 0.8008 -> 0.696 | 0.977 |
| blank_new.product.shape_tilt | 0.7384 -> 0.6486 | 0.98 |

Five of the 29 (the three `chi2_tail` and `crab_tested.trees.chi2_worst`, plus `blank_new.trees.chi2_tail`) are on the `not_guarded` list of `harness/rules.json`; without them the count is 24. One more metric has sb >= 0.975 but is not in the gate's `better` list: crab_after.product.time_ratio.

## Page figure
`D:\NeuBacH\runs\0035-unified-v1-status\scorecard.png` (`page.py` exited 0).

## Oddities while running
- **No errors.** The scorecard exited 0 with 232 metrics, `quick` = 1, 300 resamples.
- **Run time:** 1532 s against 1334 s for the baseline scorecard (19:46 to 20:11 wall clock).
- **Observation counts:** identical to the baseline for every shared metric (same `n` and same observation hash). The counts are blank trees 289, product and product_level 297; blank_new trees 396, product and product_level 403; crab_tested 18; crab_after 9.
- **Extra metrics:** the candidate has 8 that the baseline lacks, so they are not judged: `blank.raw.earth_step_obs/pred/residual`, `blank_new.raw.earth_step_obs/pred/residual`, `crab_tested.raw.earth_step_pred`, `crab_after.raw.earth_step_pred`.
- **Unit tests:** 167 passed, 0 failed (the baseline scorecard records n = 139 for `tests.failed`; the suite has grown since).
- **Provenance:** candidate commit 9136dea, 0 uncommitted files, code hash `9c564540d9fa3dfaaa0456eb`, the same as the code hash in the register line. Baseline: commit 5b7c395, code hash `c6acb6bebf435587abf1b82f`.
- **Working tree:** the only change is the ledger line the gate wrote (`M docs/experiments/LEDGER.md`); nothing else was edited and nothing was committed.

## Files
- `D:\NeuBacH\runs\0035-unified-v1-status\verdict.json`
- `D:\NeuBacH\runs\0035-unified-v1-status\scorecard.json`
- `D:\NeuBacH\runs\0035-unified-v1-status\scorecard.png`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (line 0035 added by the gate)
- Scorecard log: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard_0035.log`
