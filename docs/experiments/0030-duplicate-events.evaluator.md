## Experiment 0030 (duplicate events): gate verdict ACCEPT

Verdict from `D:/NeuBacH/runs/0030-duplicate-events/verdict.json` (2026-12-04T08:44:50): **accept**, errors `[]`, reasons `[]`, gate exit 0. Both targets met, all 12 controls within allowance, no guarded metric worse, unit tests 0 failed. Every value the card predicted is reproduced to the digits it quotes. One card claim is not literally true: three calibration files are not byte-identical (a path string only, see 1).

Sources below: "V" = `verdict.json`, "C" = candidate `scorecard.json`, "B" = `D:/NeuBacH/runs/0025-fixed-length-reference/scorecard.json`.

### 1. Pre-checks (read-only)

- **Card hash**: `09463a80573cf1d88769f3cc`, equal to the register line of 0030 (07:54:52).
- **Code hash** of `src/*.py` now: `991f8df177f1539fa7777a10`, equal to the registered one and to the one stored in C.
- **Config**: same suites, `starts`, `table`, `seconds` and `reduced` as the config stored in B. It differs only in the model root, the three predictions files, and the blank-suite `wide_band` (`single/wide_band.parquet`, as the card says). The root is `m2_f22z4L`, not the baseline's `m2_f22w4L`.
- **Written after registration**: all generated files date from 07:55:10 to 08:23:28. Seven files carry older times and are byte-identical copies of the reference's:
  - `crab_m2f22z4L/seconds.parquet`, `crab_m2f22z4L/wide_band.parquet` (2026-11-23)
  - `csi_gain.parquet`, `csi_peaks.parquet`, `wide_band.parquet`, `models_live/blind_hi.txt`, `models_live/blind_lo.txt` (2026-12-02)
- **Fits**: all 48 files of the 16 fits are byte-identical to `E:/NeuBacH/m2_f22w4L/fits`.
- **Byte-identical to the reference, confirmed**:
  - `predictions_any_elevation.parquet`, `cross_live/test_predictions.parquet`, both Crab `predictions.parquet`, the Crab `probe/*`
  - `table.parquet`, `occult_fit.npz`, `eras/*/occult_fit.npz`, `aperture_crab.parquet`
  - every file of `models_live` and `eras/{before,after}/models_live` except the three below
- **Not byte-identical**: `models_live/error_model.npz`, `eras/before/models_live/error_model.npz`, `eras/after/models_live/error_model.npz`.
  - The only difference is the string `note_source`, which holds the root path (`...m2_f22z4L\cross_live\...` against `...m2_f22w4L\...`).
  - All numeric arrays (`A`, `mean`, `C`, `rest`, `rest_mean`, `inflation`, `note_spectra`, `note_blocks`) are exactly equal.
  - This is why the `models` hash in the provenance differs (C `5a863e3c...`, B `be3f4ff8...`).
- **Logs** differ only in root paths and the added `rows:` line. The reference's 16 `fit_*.log` are absent, since no fits were made.
- **`single_rows.log`**:

| Exposure | Doubled s | In good time | One / two / three boxes (s) | Science counts x |
|---|---|---|---|---|
| P060129310701 | 6287 | 455 | 3547 / 2740 / 0 | 0.656 |
| P060129310801 | 1534 | 160 | 1534 / 0 / 0 | 0.737 |
| P060129310901 | 3768 | 600 | 3768 / 0 / 0 | 0.738 |
| P060129311701 | 5829 | 2073 | 18 / 2232 / 3579 | 0.532 |

  - `reduced3`: 729 exposures, 4 doubled. `reduced_crab`: 168 exposures, 0. `reduced_crab_server`: 86 exposures, 0.
  - `rows.parquet` holds 24036 s of 4 exposures, 17418 of them doubled; `wide_band`: 17418 of 17418 replaced.
- **Predict logs**: cross "0 s replaced (0 observations)", crab 0, crab_new 0, forward "24036 s replaced (4 observations)".
- **No exposure before the cut**: the differing rows lie at times 396529076 to 398221354, all after 347155200.
- **`forward/test_predictions.parquet` row by row** (3441980 rows, same columns and order): 19270 rows differ, all in the four observations.

| Observation | Rows differing | Of rows |
|---|---|---|
| P0601293107 | 7055 | 17363 |
| P0601293108 | 1663 | 17380 |
| P0601293109 | 4151 | 17717 |
| P0601293117 | 6401 | 16908 |

  - Columns that differ: `s_00..38` (up to 17416 rows), `p_00..38` (17924), `self_csi` and `wide_lo` (17418 each), `blind_lo_pred` (19262), `blind_hi_pred` (19267).
  - Only in P0601293117: `blind_lo` (3578), `blind_hi` (3579), `sb_00..38` (688 to 2603).
  - Columns that never differ: `time, exp_id, obsid, live, live_blind, blind_on, all_on, mask_good, mask_wide, ang_dist, elv, cor, t_saa, tn_saa, pm, veto`.
  - Predictions change in more rows than the 17418 doubled seconds (506 more for `p_`, about 1850 more for the blind predictions), all inside the four observations.
- **`single/wide_band.parquet` against the root's `wide_band.parquet`** (which equals `D:/NeuBacH/y17_25r/wide_band.parquet`, the baseline's input): exactly 17418 rows differ, in the four exposures, in `w_*` only.

### 2-3. Scorecard and gate

- Scorecard: exit 0, 301 metrics in 786 s (B: 781 s), `quick` 1, 300 resamples.
- Observation counts as B: blank_forward 196/199/199, blank_near 58/61/61, blank_far 138/138/138, crab 3 and 9. Lists and order are identical in every suite and case; no observation-hash difference.
- Tests: 162 passed, 0 failed (B: 155 passed).
- Page drawn: `D:/NeuBacH/runs/0030-duplicate-events/scorecard.png`.
- The gate appended the 0030 line to `docs/experiments/LEDGER.md` (uncommitted; I committed nothing).

### 4a. Targets and controls (V; se from C and B)

Share is the share of resamples that change.

| Metric | Card prediction | Reference -> candidate | Change | Share | Result |
|---|---|---|---|---|---|
| target `blank_far.trees.shape_tilt` (by 0.08) | 1.1308 -> 0.9952 (1.000) | 1.13081 -> 0.995171 | better by 0.1356 (paired z 1.67) | better 1.000 | met |
| target `blank_far.trees.sigma_26-100` (by 0.05) | 3.3128 -> 3.2083 (1.000) | 3.31278 -> 3.20830 | better by 0.1045 (paired z 1.11) | better 1.000 | met |
| control `blank_far.product.shape_tilt` (0.09) | 0.9651 -> 0.9093 (0.864) | 0.965056 -> 0.909333 | moved 0.0557 | better 0.892 | ok |
| control `blank_far.product.sigma_26-100` (0.08) | 1.7361 -> 1.6959 (0.985) | 1.73610 -> 1.69592 | moved 0.0402 | better 0.990 | ok |
| control `blank_far.trees.bias_26-100` (0.20) | -0.5519 -> -0.6807 | -0.55187 -> -0.680689 | moved 0.1288, away from zero | worse 0.980 | ok |
| control `blank_far.product.bias_26-100` (0.08) | -0.4681 -> -0.5089 | -0.468094 -> -0.508897 | moved 0.0408 | worse 0.693 | ok |
| control `blank_forward.product.time_ratio` (0.008) | 1.97497 -> 1.97888 | 1.974963 -> 1.978875 | moved 0.00391 | better 1.000 | ok |
| control `blank_near.trees.bias_26-100` (0.001) | unchanged | -0.0651644 -> -0.0651644 | 0.0 | - | ok |
| control `blank_near.trees.sigma_26-100` (0.001) | unchanged | 0.883452 -> 0.883452 | 0.0 | - | ok |
| control `blank_near.trees.shape_tilt` (0.001) | unchanged | 0.531911 -> 0.531911 | 0.0 | - | ok |
| control `crab_new_forward.trees.pair_chi2` (0.05) | unchanged | 117.415 -> 117.415 | 0.0 | - | ok |
| control `crab_new_forward.product.pair_chi2` (0.05) | unchanged | 117.859 -> 117.859 | 0.0 | - | ok |
| control `crab_forward.product.pair_chi2` (0.05) | unchanged | 270.039 -> 270.039 | 0.0 | - | ok |
| control `crab_new_forward.trees.index_scatter` (1e-5) | unchanged | 0.00241009 -> 0.00241009 | 0.0 | - | ok |

- Both targets pass on the share rule; their paired z (1.67 and 1.11) is below 2.
- Standards (V `absolute`): the candidate meets 1 of 16 (`tests.failed`). The baseline also meets 1 of 16 (recomputed from B with the same limits). The other 15 name suites (`blank`, `crab_tested`, `crab_after`) that these forward scorecards do not hold.

### 4b. Worse and better

- V `worse` (guarded): none. The only guarded metric in this comparison is `tests.failed`; the forward suites are not in the guards.
- **Worse beyond tolerance in at least 97% of the resamples** (V `metrics`; all are mean residuals moving away from zero, none guarded):

| Metric | Reference -> candidate | Worse by | Share worse |
|---|---|---|---|
| `blank_far.trees.bias_26-100` | -0.5519 -> -0.6807 | 0.129 | 0.980 |
| `blank_far.trees.bias_35-50` | -2.2857 -> -2.4373 | 0.152 | 1.000 |
| `blank_far.trees.bias_64-73` | -3.2879 -> -3.4610 | 0.173 | 1.000 |
| `blank_far.trees.bias_73-102` | -1.2320 -> -1.3240 | 0.092 | 1.000 |
| `blank_forward.trees.bias_26-100` | -0.3926 -> -0.4786 | 0.086 | 0.976 |
| `blank_forward.trees.bias_35-50` | -1.9468 -> -2.0475 | 0.101 | 1.000 |
| `blank_forward.trees.bias_64-73` | -2.6415 -> -2.7563 | 0.115 | 1.000 |
| `blank_forward.trees.bias_73-102` | -0.9251 -> -0.9863 | 0.061 | 1.000 |

  - Within tolerance but worse in 100%: `blank_far.product.lc_sigma_after` 2.2800 -> 2.2814 and `blank_forward.product.lc_sigma_after` 1.9615 -> 1.9627.
- **Better**: V `better` lists 27, all in blank_far and blank_forward, with share better at least 0.979:
  - blank_far.trees:
    - `sigma_26-100` 3.313 -> 3.208
    - `bias_27-35` 0.925 -> 0.781
    - `sigma_27-35` 3.917 -> 3.789
    - `sigma_35-50` 3.297 -> 3.152
    - `bias_50-64` 0.893 -> 0.800
    - `shape_tilt` 1.131 -> 0.995
    - `lc_z_good` 2.703 -> 2.613
    - `lc_sigma_good` 3.413 -> 3.287
    - `lc_beyond_3` 12.71 -> 12.12
  - blank_far.product:
    - `sigma_26-100` 1.736 -> 1.696
    - `lc_z_good` 1.563 -> 1.498
    - `lc_beyond_3` 5.797 -> 5.490
  - blank_far.product_level: `lc_z_added` 1.346 -> 1.316
  - blank_forward.trees:
    - `sigma_26-100` 2.822 -> 2.740
    - `bias_27-35` 0.743 -> 0.646
    - `sigma_27-35` 3.383 -> 3.273
    - `sigma_35-50` 2.834 -> 2.726
    - `bias_50-64` 0.933 -> 0.870
    - `sigma_50-64` 2.605 -> 2.541
    - `bias_102-154` 0.489 -> 0.456
    - `bias_154-258` 0.779 -> 0.748
    - `shape_tilt` 1.020 -> 0.908
    - `lc_z_good` 2.326 -> 2.253
    - `lc_sigma_good` 2.921 -> 2.819
    - `lc_beyond_3` 9.329 -> 8.917
  - blank_forward.product:
    - `sigma_26-100` 1.504 -> 1.473
    - `lc_beyond_3` 4.433 -> 4.221
  - Beyond tolerance with share between 0.97 and 0.975, so not in V's list: `blank_far.trees.sigma_50-64` 3.049 -> 2.970 (0.973) and `blank_far.product.sigma_64-73` 1.919 -> 1.825 (0.973).

### 4c. The four observations (C and B, suite blank_far)

Residuals in %, reference -> candidate. Flag names are from the `*_he_check.json` of the two run directories.

| Obs, case | 26-100 | 64-73 | 102-154 | chi2 | Flags | outside_training | Exposure (s) |
|---|---|---|---|---|---|---|---|
| 107 trees | +7.21 -> -0.12 | +3.86 -> -3.83 | +5.62 -> +1.48 | 179.9 -> 90.6 | 4 -> 2 | 0 -> 0 | 696 -> 696 |
| 107 product | -2.81 -> -0.17 | -4.36 -> -2.43 | -1.63 -> +0.75 | 95.3 -> 85.6 | 4 -> 2 | 0.3628 -> 0.0014 | 2258 -> 3295 |
| 107 product_level | -1.17 -> -0.34 | -3.58 -> -2.50 | +0.65 -> +0.52 | 101.4 -> 80.5 | 4 -> 2 | 0.3628 -> 0.0014 | 2258 -> 3295 |
| 108 trees | +1.81 -> +1.10 | -3.80 -> -4.49 | +2.32 -> +1.94 | 132.6 -> 141.5 | 1 -> 1 | 0 -> 0 | 3134 -> 3134 |
| 108 product | +0.92 -> +0.87 | -2.84 -> -2.91 | +1.24 -> +1.22 | 117.0 -> 118.3 | 1 -> 1 | 0.0013 -> 0.0013 | 7197 -> 7501 |
| 108 product_level | +0.55 -> +0.49 | -3.02 -> -3.09 | +0.74 -> +0.70 | 117.2 -> 118.3 | 1 -> 1 | 0.0013 -> 0.0013 | 7197 -> 7501 |
| 109 trees | +2.38 -> +0.12 | -2.67 -> -4.90 | +1.56 -> +0.27 | 155.4 -> 176.9 | 2 -> 2 | 0 -> 0 | 3792 -> 3792 |
| 109 product | -1.04 -> +0.02 | -4.24 -> -3.36 | -0.58 -> +0.21 | 132.7 -> 127.7 | 2 -> 1 | 0.0131 -> 0.0013 | 5064 -> 6078 |
| 109 product_level | -0.15 -> +0.30 | -3.82 -> -3.22 | +0.65 -> +0.60 | 136.7 -> 125.7 | 2 -> 1 | 0.0131 -> 0.0013 | 5064 -> 6078 |
| 117 trees | +4.36 -> -2.04 | +4.81 -> -5.04 | +1.11 -> -0.80 | 373.1 -> 196.6 | 1 -> 2 | 0 -> 0 | 4510 -> 4510 |
| 117 product | +3.56 -> -2.18 | +4.17 -> -4.75 | +1.09 -> -0.35 | 356.9 -> 222.4 | 2 -> 3 | 0 -> 0 | 6924 -> 6924 |
| 117 product_level | +3.35 -> -1.38 | +4.07 -> -4.37 | +0.80 -> +0.78 | 392.4 -> 216.1 | 2 -> 3 | 0 -> 0 | 6924 -> 6924 |

- `good_time` is unchanged everywhere (1914, 3134, 3792, 4510 s).
- **Against the card's expectations**: all reproduced.
  - Raw 26-100 (+7.21 -> -0.12, +1.81 -> +1.10, +2.38 -> +0.12, +4.36 -> -2.04).
  - Product 26-100 (-2.81 -> -0.17, +0.92 -> +0.87, -1.04 -> +0.02, +3.57 -> -2.18; the reference reads +3.56 in B).
  - Product chi2 (95.3 -> 85.6, 117.0 -> 118.3, 132.7 -> 127.7, 356.9 -> 222.4).
  - Product exposure (2258 -> 3295, 7197 -> 7501, 5064 -> 6078, 6924 -> 6924).
  - The per-observation tilt the card quotes is not a field of `scorecard.json`, so it is not checked.
- **Flags, as the card says**:
  - 107 loses "blind detector off its prediction" and "science detectors off their prediction while the Earth hides the target" in all three cases.
  - 109 loses the blind flag in product and product_level; trees keeps it.
  - 117 gains "blind detector off its prediction" in all three cases.
  - 108 is unchanged.

### 4d. Other observations

- blank_near (58/61/61 records), crab_forward (3) and crab_new_forward (9): every per-observation record is exactly equal to B's. All 86 + 21 + 21 metrics have identical values (difference 0.0).
- blank_far and blank_forward: exactly four records differ in each of trees, product and product_level, namely the four observations. The other 134 (far) and 192 or 195 (forward) records are exactly equal.
- 148 of 301 metric values changed, 74 in blank_far and 74 in blank_forward.

### 4e. blank_far shape, sigma and bias (V; own se of B -> C in brackets), in %

**trees**

| Metric | Reference -> candidate | Share better |
|---|---|---|
| shape_tilt | 1.131 (0.101) -> 0.995 (0.070) | 1.000 |
| shape_line | 1.015 (0.085) -> 0.946 (0.068) | 0.875 |
| sigma 26-100 | 3.313 (0.577) -> 3.208 (0.612) | 1.000 |
| sigma 27-35 | 3.917 (0.638) -> 3.789 (0.670) | 1.000 |
| sigma 35-50 | 3.297 (0.534) -> 3.152 (0.572) | 1.000 |
| sigma 50-64 | 3.049 (0.517) -> 2.970 (0.540) | 0.973 |
| sigma 64-73 | 3.235 (0.501) -> 3.103 (0.534) | 0.902 |
| sigma 73-102 | 3.356 (0.601) -> 3.301 (0.624) | 0.976 |
| sigma 102-154 | 3.828 (0.713) -> 3.802 (0.726) | 0.909 |
| sigma 154-258 | 3.785 (0.645) -> 3.747 (0.659) | 0.882 |

| Metric | Reference -> candidate | Share |
|---|---|---|
| bias 26-100 | -0.552 (0.269) -> -0.681 (0.256) | worse 0.980 |
| bias 27-35 | +0.925 (0.320) -> +0.781 (0.302) | better 1.000 |
| bias 35-50 | -2.286 (0.274) -> -2.437 (0.250) | worse 1.000 |
| bias 50-64 | +0.893 (0.249) -> +0.800 (0.247) | better 1.000 |
| bias 64-73 | -3.288 (0.280) -> -3.461 (0.251) | worse 1.000 |
| bias 73-102 | -1.232 (0.270) -> -1.324 (0.264) | worse 1.000 |
| bias 102-154 | +0.409 (0.293) -> +0.361 (0.292) | better 0.905 |
| bias 154-258 | +0.551 (0.297) -> +0.504 (0.296) | better 0.953 |

**product**

| Metric | Reference -> candidate | Share better |
|---|---|---|
| shape_tilt | 0.965 (0.070) -> 0.909 (0.055) | 0.892 |
| shape_line | 0.922 (0.078) -> 0.854 (0.056) | 0.689 |
| sigma 26-100 | 1.736 (0.500) -> 1.696 (0.518) | 0.990 |
| sigma 27-35 | 2.081 (0.492) -> 2.018 (0.513) | 0.936 |
| sigma 35-50 | 2.036 (0.402) -> 2.004 (0.413) | 0.818 |
| sigma 50-64 | 1.525 (0.474) -> 1.496 (0.488) | 0.976 |
| sigma 64-73 | 1.919 (0.391) -> 1.825 (0.412) | 0.973 |
| sigma 73-102 | 1.8638 (0.563) -> 1.8637 (0.563) | 0.507 |
| sigma 102-154 | 1.991 (0.723) -> 1.982 (0.727) | 0.983 |
| sigma 154-258 | 2.169 (0.777) -> 2.146 (0.787) | 0.895 |

| Metric | Reference -> candidate | Share |
|---|---|---|
| bias 26-100 | -0.468 (0.145) -> -0.509 (0.143) | worse 0.693 |
| bias 27-35 | +0.655 (0.176) -> +0.615 (0.173) | better 0.682 |
| bias 35-50 | -1.314 (0.178) -> -1.360 (0.174) | worse 0.689 |
| bias 50-64 | +0.202 (0.126) -> +0.173 (0.127) | better 0.682 |
| bias 64-73 | -2.670 (0.172) -> -2.749 (0.158) | worse 0.726 |
| bias 73-102 | -0.679 (0.154) -> -0.700 (0.156) | worse 0.686 |
| bias 102-154 | +0.3156 (0.162) -> +0.3149 (0.163) | 0.500 |
| bias 154-258 | +0.619 (0.169) -> +0.624 (0.170) | worse 0.574 |

- Card's "expected, not judged" values are reproduced: trees `shape_line` 1.0146 -> 0.9456 (found 1.01461 -> 0.945622), product `shape_line` 0.9215 -> 0.8543 (found 0.921539 -> 0.854330).
- Mean residuals moved by -0.047 to -0.173 in trees (card: -0.05 to -0.17) and by +0.005 to -0.079 in product (card: 0 to -0.08; 154-258 keV is +0.0046).

### 4f. Odd or worth knowing

1. The card's "every calibration file byte-identical" fails literally for the three `error_model.npz` (path string only, numbers equal).
2. The targets are met with paired z of 1.67 and 1.11; acceptance rests on the share rule. Only resamples that change count (296 of 300, judging from 0.97973 = 290/296).
3. Three trees-stage mean residuals of blank_far (35-50, 64-73, 73-102 keV), and the same three of blank_forward, move away from zero beyond tolerance in 100% of the resamples. The gate does not count them because the forward suites are unguarded; the card announces this movement.
4. In the trees stage, chi2 rises for two of the four observations: 108 from 132.6 to 141.5 and 109 from 155.4 to 176.9. All four trees-stage 64-73 keV residuals end between -3.8% and -5.0% (the blank_far mean is -3.46%).
5. P0601293117 ends at -2.04% (trees) and -2.18% (product) at 26-100 keV, with chi2 196.6 and 222.4 and a new blind-detector flag, as the card stated beforehand.
6. P0601293107 in trees has exposure 696 s of 1914 s good time in both runs; its kept flag reads "shield rate of the telemetry is a repeated value in 1244 s: left out".
7. Git HEAD moved during my run from `a4c1da2` to `1d59a10` (a commit by someone else about the skeptic review of 0029). `src` is untouched and the code hash equals the registered one; C records commit `1d59a10` with 0 uncommitted files.
8. Tests: 162 against the baseline's 155; `tests.failed` is 0 in both.
9. The reference `time_ratio` is 1.974963 in B; the card prints 1.97497 (last digit only).
10. Scorecard duration was normal (786 s against 781 s); no errors or warnings in its output.

### Files

- Run: `D:/NeuBacH/runs/0030-duplicate-events/` (`scorecard.json`, `boot.npz`, `verdict.json`, `scorecard.png`)
- Ledger line appended, uncommitted: `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md`
- Scratch, all in `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval30/`:
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval30/scorecard.log` (the scorecard's output; I did not write a `.log` next to the run)
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval30/gate.log`
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval30/report.txt` (full extract of V, C and B; every number above)
  - `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval30/forward_diff.json` and `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval30/wide_diff.json` (row-by-row comparisons)
  - the `*.sha` lists in the same directory (SHA-256 of every file of both roots and the Crab directories)

Nothing under `src/`, `scripts/`, `docs/` (except the gate's ledger line) or `harness/` was edited. Nothing was rerun, and `D:/NeuBacH/sealed` was not touched.
