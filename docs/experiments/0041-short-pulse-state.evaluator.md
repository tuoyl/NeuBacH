EVALUATOR REPORT 0041

Verdict: **REJECT** (card 0041 against `D:/NeuBacH/runs/0040-monitor-activation`; written to the ledger). The gate's errors list is empty.

## Pre-checks
- **Registration:** OK. The card's SHA-256 starts `7bb9054acac362d7d2e90a22`, which matches line 39 of `harness/register.jsonl` (id 0041, registered 2026-12-07T10:53:39, code `119fbc4d7b44be414de6a548`). The scorecard's code hash is the same.
- **Configuration:** the model root is `E:/NeuBacH/m2_allf1` (0040 used `E:/NeuBacH/m2_alle1`; `harness/baseline.json` has `D:/NeuBacH/y17_25r_e`). Suites, `starts`, `table`, `reduced` and Crab `seconds` match `harness/baseline.json`.
- **One difference from `harness/baseline.json`:** the blank `wide_band` is `E:/NeuBacH/inputs_v1/wide_band.parquet`, where the baseline has `D:/NeuBacH/y17_25r/wide_band.parquet`. The card does not name this file. I did not compare it with the 0040 config.
- **Run directory:** it did not exist before the run.

## Reasons (all three, from verdict.json)
1. 1 guarded metrics are worse: `crab_tested.product.chi2_dof`
2. target not met: `blank.product.inject_10.pull` better by 0.0604 (asked 0.03)
3. target not met: `blank.trees.sigma_27-35` better by 0.129 (asked 0.06)

## Targets
Both changes exceed the amount asked, but both are marked not met. The verdict has `paired: false` and `share_better: null` for both, because the blank observation lists differ from 0040.

| Metric | 0040 | 0041 | Change | Asked | z | Met |
|---|---|---|---|---|---|---|
| `blank.product.inject_10.pull` | 1.2425 | 1.1821 | 0.0604 better | 0.03 | 0.60 | no |
| `blank.trees.sigma_27-35` | 1.4769 | 1.3479 | 0.1290 better | 0.06 | 1.06 | no |

## Controls
All six are within their allowance.

| Metric | 0040 | 0041 | Moved | Allowed |
|---|---|---|---|---|
| `blank_new.trees.sigma_26-100` | 0.87708 | 0.87708 | 0.0 | 0.005 |
| `blank_new.product.sigma_26-100` | 0.71967 | 0.71967 | 0.0 | 0.01 |
| `crab_after.product.chi2_dof` | 2.07557 | 2.07557 | 0.0 | 0.01 |
| `crab_tested.product.chi2_dof` | 1.19260 | 1.21848 | 0.02588 | 0.03 |
| `crab_tested.raw.earth_step_pred` | -1.21132 | -1.21132 | 0.0 | 0.01 |
| `blank.product.time_ratio` | 2.12886 | 2.13361 | 0.00475 | 0.03 |

`crab_tested.product.chi2_dof` passes as a control but is the guarded metric the gate counts as worse.

## Worse and better against 0040 (full lists)
**Worse (guarded), 1:**
- `crab_tested.product.chi2_dof` 1.1926 -> 1.2185; paired, worse in 100% of the resamples, +3.75 sigma.

**Better, 4 (all unpaired):**
- `blank.product.inject_0.error` 1.6051 -> 1.5525 mCrab (-3.29 sigma)
- `blank.product.inject_10.error` 1.6165 -> 1.5632 mCrab (-3.30 sigma)
- `blank.product.inject_100.error` 1.7074 -> 1.6532 mCrab (-3.33 sigma)
- `blank.product_level.sigma_27-35` 0.8904 -> 0.7149 % (-2.35 sigma)

## Absolute standards
The candidate meets 9 of 16. 0040 met 10 of 16 by its own `verdict.json`. The one lost is `crab_tested.product.chi2_dof`, which crosses the 1.2 limit.

| Standard | 0041 | Range | Met | 0040 |
|---|---|---|---|---|
| `tests.failed` | 0 | [0, 0] | yes | 0 |
| `blank.product.sigma_26-100` | 0.7500 | [-, 0.7] | no | 0.7750 |
| `blank.product.sigma_64-73` | 0.5957 | [-, 1.0] | yes | 0.5986 |
| `blank.product.bias_26-100` | -0.0665 | [-0.2, 0.2] | yes | -0.0811 |
| `blank.product.chi2_dof` | 0.9761 | [0.85, 1.15] | yes | 0.9611 |
| `blank.product.lc_z_good` | 0.9800 | [0.85, 1.15] | yes | 0.9986 |
| `blank.product.lc_z_added` | 0.9457 | [0.85, 1.15] | yes | 0.9652 |
| `blank.product.lc_z_after` | 0.9007 | [0.85, 1.15] | yes | 0.9300 |
| `blank.product.inject_10.pull` | 1.1821 | [0.85, 1.15] | no | 1.2425 |
| `blank.product.inject_10.bias` | 0.1128 | [-0.2, 0.2] | yes | 0.0636 |
| `blank.product.time_ratio` | 2.1336 | [2.0, -] | yes | 2.1289 |
| `crab_tested.product.chi2_dof` | 1.2185 | [-, 1.2] | no | 1.1926 |
| `crab_tested.product.index_scatter` | 0.004693 | [-, 0.004] | no | 0.004378 |
| `crab_tested.product.lc_chi2_bin` | 0.7221 | [0.85, 1.15] | no | 0.7317 |
| `crab_after.product.chi2_dof` | 2.0756 | [-, 1.5] | no | 2.0756 |
| `crab_after.product.index_scatter` | 0.005692 | [-, 0.004] | no | 0.005692 |

## Readings of the card's controls_note

### (a) blank.* level scatter (%, 0040 -> 0041)
The card's cleaning row predicts: 26-100 keV -0.054, 27-35 keV -0.134, 35-50 keV -0.069, 73-102 keV -0.064, 64-73 keV -0.008, and 50-64 and 102-258 keV unchanged within 0.003.

| Band (keV) | trees | product | product_level |
|---|---|---|---|
| 26-100 | 1.0183 -> 0.9674 (-0.051) | 0.7750 -> 0.7500 (-0.025) | 0.5595 -> 0.5016 (-0.058) |
| 27-35 | 1.4769 -> 1.3479 (-0.129) | 1.0964 -> 0.9933 (-0.103) | 0.8904 -> 0.7149 (-0.176) |
| 35-50 | 1.2082 -> 1.1432 (-0.065) | 0.9261 -> 0.8907 (-0.035) | 0.7342 -> 0.6815 (-0.053) |
| 50-64 | 0.9661 -> 0.9650 (-0.001) | 0.7245 -> 0.7307 (+0.006) | 0.5313 -> 0.5330 (+0.002) |
| 64-73 | 0.6833 -> 0.6757 (-0.008) | 0.5986 -> 0.5957 (-0.003) | 0.5418 -> 0.5340 (-0.008) |
| 73-102 | 1.0743 -> 1.0099 (-0.064) | 0.8754 -> 0.8490 (-0.026) | 0.5958 -> 0.5442 (-0.052) |
| 102-154 | 1.1502 -> 1.1436 (-0.007) | 0.8649 -> 0.8626 (-0.002) | 0.4272 -> 0.4096 (-0.018) |
| 154-258 | 1.5224 -> 1.5237 (+0.001) | 1.0274 -> 1.0364 (+0.009) | 1.0274 -> 1.0364 (+0.009) |

Against the fixed reading:
- **One cell exceeds the row plus 0.03:** `blank.product_level.sigma_27-35` moved -0.176, against -0.134 - 0.03 = -0.164.
- **Small increases where the row says unchanged:** product and product_level 154-258 keV (+0.009), product 50-64 keV (+0.006), product_level 50-64 keV (+0.002), trees 154-258 keV (+0.001). All are under 0.03.
- All other cells are within the row plus 0.03 and in the row's direction.

### (b) blank_new.*
All 89 numeric metrics are identical in the two runs: none is nonzero, the largest move is 0.0.

### (c) Crab chi2_dof and pair_chi2
- `crab_tested.product.chi2_dof` 1.1926 -> 1.2185, a move of 0.0259, which is under the 0.03 of reading (c).
- `crab_tested.product.pair_chi2` 74.257 -> 74.153.
- Unchanged: `crab_tested.trees.chi2_dof` 1.2941, `crab_tested.trees.pair_chi2` 70.575, `crab_after.trees.chi2_dof` 2.2826, `crab_after.product.chi2_dof` 2.0756, `crab_after.trees.pair_chi2` 94.077, `crab_after.product.pair_chi2` 106.349.
- The other metrics outside `blank.*` that moved are all in `crab_tested.product`:
  - `index` 2.10430 -> 2.10367
  - `index_scatter` 0.004378 -> 0.004693
  - `flux_scatter` 0.6953 -> 0.7044
  - `line_scatter` 0.5407 -> 0.5422
  - `line_mean` -1.8566 -> -1.8515
  - `lc_chi2_bin` 0.7317 -> 0.7221

### (d) Observations per suite
The suite blank loses 6 observations in every usage; the card's reading (d) allows at most 2. No other suite changes.

| Suite | Usage | 0040 | 0041 |
|---|---|---|---|
| blank | trees | 289 | 283 |
| blank | product | 297 | 291 |
| blank | product_level | 297 | 291 |
| blank | raw | 253 | 253 |
| blank_new | trees | 396 | 396 |
| blank_new | product / product_level | 403 | 403 |
| blank_new | raw | 347 | 347 |
| crab_tested | trees / product | 18 | 18 |
| crab_tested | raw | 15 | 15 |
| crab_after | all | 9 | 9 |

- **Missing from blank (same six in trees, product and product_level):** P0101293064, P0101293065, P0101293066, P0101293067, P0101293068, P0202041079. None was added.
- The observation hashes of blank_new, crab_tested and crab_after are identical in the two runs.

### (e) Record reading against `D:/NeuBacH/runs/0007-calibration-by-era` (no card, no ledger)
Verdict: **CANNOT JUDGE**.
- **Error:** "evaluated on other observations than the baseline: blank.product, blank.product.inject_0, blank.product.inject_10, blank.product.inject_100 ..."
- **Reasons:** "9 guarded metrics are worse: ..." and "no experiment card: nothing was registered to be expected".
- **Counts:** 9 worse, 48 better, standards 9 of 16.

**Worse (9), 0007 -> 0041:**
- `blank.trees.bias_50-64` -0.0308 -> -0.3057 %
- `blank.product.inject_0.error` 1.5056 -> 1.5525 mCrab
- `blank.product.inject_10.error` 1.5120 -> 1.5632 mCrab
- `blank.product.inject_100.error` 1.5645 -> 1.6532 mCrab
- `blank.product_level.sigma_27-35` 0.5825 -> 0.7149 %
- `crab_tested.trees.flux_scatter` 0.6205 -> 0.7088 %
- `crab_tested.trees.lc_beyond_3` 0 -> 0.0621 %
- `crab_tested.product.lc_chi2_bin` 0.8207 -> 0.7221
- `crab_after.product.lc_beyond_3` 0.0411 -> 0.2057 %

**Better (48), 0007 -> 0041:**

| Suite.usage | Metric | 0007 | 0041 |
|---|---|---|---|
| blank.trees | sigma_50-64 | 1.2373 | 0.9650 |
| blank.trees | sigma_64-73 | 1.3182 | 0.6757 |
| blank.trees | sigma_154-258 | 1.7795 | 1.5237 |
| blank.trees | shape_line | 1.1437 | 0.7354 |
| blank.trees | shape_tilt | 0.7652 | 0.6282 |
| blank.product | sigma_50-64 | 0.8847 | 0.7307 |
| blank.product | sigma_64-73 | 0.8811 | 0.5957 |
| blank.product | shape_line | 0.8008 | 0.5855 |
| blank.product_level | sigma_50-64 | 0.6456 | 0.5330 |
| blank.product_level | sigma_64-73 | 0.8775 | 0.5340 |
| blank.product_level | shape_line | 0.7202 | 0.4643 |
| blank_new.trees | sigma_26-100 | 1.1981 | 0.8771 |
| blank_new.trees | sigma_27-35 | 1.5586 | 1.1987 |
| blank_new.trees | sigma_50-64 | 1.3126 | 0.9453 |
| blank_new.trees | sigma_64-73 | 1.3860 | 0.7507 |
| blank_new.trees | sigma_102-154 | 1.4087 | 1.1030 |
| blank_new.trees | sigma_154-258 | 1.9520 | 1.4804 |
| blank_new.trees | shape_line | 1.0517 | 0.7884 |
| blank_new.trees | shape_tilt | 0.8840 | 0.6890 |
| blank_new.trees | lc_sigma_good | 1.3498 | 1.0776 |
| blank_new.trees | lc_beyond_3 | 2.6507 | 1.2787 |
| blank_new.product | sigma_26-100 | 0.9200 | 0.7197 |
| blank_new.product | bias_27-35 | -0.1975 | -0.0757 |
| blank_new.product | sigma_27-35 | 1.2245 | 0.9752 |
| blank_new.product | sigma_35-50 | 0.9852 | 0.8176 |
| blank_new.product | sigma_50-64 | 0.9739 | 0.7559 |
| blank_new.product | sigma_64-73 | 1.1269 | 0.5990 |
| blank_new.product | sigma_102-154 | 1.0803 | 0.8614 |
| blank_new.product | sigma_154-258 | 1.2498 | 1.0106 |
| blank_new.product | shape_line | 0.9741 | 0.6384 |
| blank_new.product | shape_tilt | 0.7384 | 0.5880 |
| blank_new.product | chi2_tail | 6.4516 | 2.2333 |
| blank_new.product | lc_sigma_good | 1.1493 | 0.9014 |
| blank_new.product_level | sigma_26-100 | 0.7252 | 0.5088 |
| blank_new.product_level | sigma_27-35 | 0.9805 | 0.7730 |
| blank_new.product_level | sigma_35-50 | 0.8466 | 0.6857 |
| blank_new.product_level | sigma_50-64 | 0.7443 | 0.5209 |
| blank_new.product_level | sigma_64-73 | 1.1186 | 0.5300 |
| blank_new.product_level | sigma_154-258 | 1.2498 | 1.0106 |
| blank_new.product_level | shape_line | 0.8726 | 0.5891 |
| blank_new.product_level | shape_tilt | 0.7274 | 0.5820 |
| blank_new.product_level | chi2_tail | 6.2035 | 3.2258 |
| blank_new.product_level | lc_z_added | 1.1717 | 0.9945 |
| crab_tested.trees | chi2_dof | 1.4786 | 1.2941 |
| crab_tested.trees | pair_chi2 | 117.677 | 70.575 |
| crab_tested.trees | line_scatter | 1.3752 | 0.6943 |
| crab_tested.product | pair_chi2 | 126.375 | 74.153 |
| crab_tested.product | line_scatter | 1.3440 | 0.5422 |

## Odd things seen while running
- **Reading (d) is exceeded:** six blank observations are gone entirely, not at most two.
- **Both targets fail on the unpaired comparison,** not on the size of the change; the gate printed "target not met ... better by 0.0604 (asked 0.03)".
- **The gate exits with code 1 on REJECT.** I treated that as the verdict, not as a command failure. The record reading also returned non-zero.
- **Scorecard run:** 232 metrics in 1550 s (0040: 1560 s), exit 0, no errors in the log. Unit tests: 173 passed, 0 failed (0040's scorecard had 169).
- **`quick` is 1 in both scorecards** (0041 and 0040); `boot` is 300. The gate did not treat either as a quick run.
- **Provenance:** commit `024988a`, 1 uncommitted file.
- **Files the commands wrote:** `docs/experiments/LEDGER.md` now has the 0041 line, from the card judgement only; the record reading wrote no ledger line. `harness/register.jsonl` was already modified before I started.

## Files
- Run directory: `D:/NeuBacH/runs/0041-short-pulse-state` (`scorecard.json`, `verdict.json`, `scorecard.png`, `boot.npz`)
- Card verdict backup: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\0041\verdict_card_vs_0040.json`
- Record verdict against 0007: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\0041\verdict_record_vs_0007.json` (sha256 `130785e8...`)
- Scorecard log: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard_0041.log`
- `verdict.json` in the run directory was restored from the backup and is byte-identical to it (`cmp` passes, sha256 `9639989481df82e9...` on both). It is the card's verdict against 0040.
- The page figure was drawn against 0040 before the record reading.
- The scratchpad is temporary; copy the two verdict files somewhere durable if they should be kept.
