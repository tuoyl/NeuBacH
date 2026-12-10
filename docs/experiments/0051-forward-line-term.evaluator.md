## 0051-forward-line-term: gate verdict ACCEPT

All numbers below are from `verdict.json` (copied) or the two `scorecard.json` files. No code, card or existing run directory was changed.

### Pre-run checks
- **Registration:** OK. The card's SHA-256 (first 24 hex) is `6d38f628a388ff0289413543`, in `harness/register.jsonl` with id 0051, registered 2026-12-10T06:33:22 (code hash `1213a190a3d1a6d5bf4ba0c4`). The candidate scorecard was created 06:51:54, after registration.
- **Configuration:** the candidate config differs from the config stored in the reference run's scorecard only in the three prediction files (five suite entries, now under `E:/NeuBacH/m2_f22l/...`). Tables, wide_band, reduced, seconds, starts and caldb are identical.
- **Model root:** `E:/NeuBacH/m2_f22h`, the same as the reference run 0046-b. The card states this ("no fit, no calibration: the model root of the scorecard stays E:/NeuBacH/m2_f22h"). It is not the root of `harness/baseline.json` (`D:/NeuBacH/y17_25r_e`).
- **Suites:** these are the forward suites, not those of `harness/baseline.json`; the card says it is a forward test. All blank suites use `D:/NeuBacH/y17_25r/table.parquet`, as the baseline does.

### Run
- **Scorecard:** exit 0, 330 metrics in 885 s (reference: 899 s). That is about 15 minutes, not the 20-25 announced, but the same as the reference.
- **Gate:** exit 0, no errors, no reasons. The ledger line was appended to `docs/experiments/LEDGER.md` (now the only modified file in git).
- **Page:** exit 0.

### Verdict
**accept**, at 2026-12-10T06:52:09; `errors` and `reasons` are both empty.

Rules in the verdict: share_worse 0.99, share_better 0.975, slack 0.03 for %, 0.02 otherwise, 2 % relative; `at_baseline_covariance`: `crab_*.*.chi2_dof`.

### Targets (both met, paired)
| metric | baseline | candidate | change | asked | share_better | z | se |
|---|---|---|---|---|---|---|---|
| blank_far.product.bias_64-73 | -1.7938 | -0.1135 | +1.6803 | 1.3 | 1.0 | 16.9 | 0.0994 |
| blank_far.trees.bias_64-73 | -2.7737 | -0.13544 | +2.6382 | 2.0 | 1.0 | 21.3 | 0.1241 |

### Controls (all ok)
| metric | baseline | candidate | moved | allowed | direction | share_worse / share_better |
|---|---|---|---|---|---|---|
| blank_far.product.bias_50-64 | -0.17856 | -0.18635 | 0.00779 | 0.03 | worse | 0.99 / 0.01 |
| blank_far.product.bias_35-50 | -0.13356 | -0.15498 | 0.02142 | 0.04 | worse | 0.943 / 0.057 |
| blank_far.product.bias_73-102 | 0.62085 | 0.61192 | 0.00892 | 0.03 | better | 0 / 1 |
| blank_far.product.outside | 0.72464 | 0.72464 | 0 | 0.01 | none | - |
| blank_near.product.sigma_64-73 | 0.49553 | 0.45658 | 0.03894 | 0.05 | better | 0.097 / 0.903 |
| blank_near.product.batch_64-73 | 0.33577 | 0.31508 | 0.02069 | 0.04 | better | 0.217 / 0.783 |
| blank_near.trees.bias_26-100 | 0.063752 | 0.11904 | 0.05529 | 0.07 | worse | 0.647 / 0.353 |
| blank_far.product.sigma_26-100 | 0.86703 | 0.8332 | 0.03383 | 0.05 | better | 0.047 / 0.953 |
| crab_new_forward.trees.index_scatter | 0.0029306 | 0.0030062 | 7.57e-05 | 0.0007 | worse | 0.566 / 0.434 |

### Worse (guarded): 0
The only guarded row in this verdict is `tests.failed`. The guards in `harness/rules.json` are `blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`, `sealed_*` and `tests.failed`, so no forward suite is guarded and the empty list says nothing about them. For the card's reading (e), these are the verdict rows that moved for the worse.

Beyond the slack (none guarded):
- **blank_near.trees.bias_26-100:** 0.063752 -> 0.11904 %, worse_by 0.0553 (slack 0.03), share_worse 0.647, z +1.08. This is the control above.
- **blank_near.trees.lc_beyond_3:** 3.6825 -> 3.928 %, worse_by 0.2455 (slack 0.0737), share_worse 1.0, z +0.96. Beyond the slack and worse in all resamples that moved; it would count as worse if the suite were guarded.
- **blank_near.product_level.batch_64-73:** 0.24853 -> 0.29791 %, worse_by 0.0494 (slack 0.03), share_worse 0.87, z +1.78.

Within the slack but worse in at least 99 % of the resamples:

| metric | baseline | candidate | worse_by |
|---|---|---|---|
| blank_far.product.bias_50-64 | -0.17856 | -0.18635 | 0.0078 |
| blank_far.product.sigma_50-64 | 0.81565 | 0.82217 | 0.0065 |
| blank_far.product.sigma_73-102 | 0.87999 | 0.8959 | 0.0159 |
| blank_far.product.sigma_102-154 | 0.91437 | 0.92704 | 0.0127 |
| blank_far.product_level.bias_35-50 | -0.2723 | -0.29314 | 0.0208 |
| blank_far.product_level.bias_50-64 | -0.34091 | -0.34806 | 0.0072 |
| blank_far.product_level.sigma_73-102 | 0.71429 | 0.72949 | 0.0152 |
| blank_far.product_level.sigma_102-154 | 0.57629 | 0.59056 | 0.0143 |
| blank_near.product_level.sigma_35-50 | 0.68752 | 0.68971 | 0.0022 |
| blank_forward.product.sigma_50-64 | 0.79745 | 0.80227 | 0.0048 |
| blank_forward.product.sigma_73-102 | 0.86494 | 0.8752 | 0.0103 |
| blank_forward.product_level.bias_27-35 | -0.19355 | -0.20494 | 0.0114 |
| blank_forward.product_level.bias_35-50 | -0.30403 | -0.3187 | 0.0147 |
| blank_forward.product_level.bias_50-64 | -0.32026 | -0.32549 | 0.0052 |
| blank_forward.product_level.sigma_73-102 | 0.68765 | 0.69781 | 0.0102 |
| blank_forward.product_level.sigma_102-154 | 0.58298 | 0.59142 | 0.0084 |

### Better: 75 metrics (baseline -> candidate, share_better)

**blank_far.trees**
- batch_64-73 0.54945 -> 0.50201 (0.983)
- bias_26-100 -0.48663 -> -0.075162 (0.993)
- bias_64-73 -2.7737 -> -0.13544 (1)
- sigma_64-73 1.5345 -> 0.79895 (1)
- shape_line 1.5101 -> 0.65642 (1)
- chi2_dof 3.5057 -> 2.4742 (1)
- chi2_tail 95.652 -> 81.884 (1)
- lc_z_good 1.3271 -> 1.2372 (1)
- lc_beyond_3 5.5115 -> 3.9614 (0.980)

**blank_far.product**
- batch_64-73 0.63113 -> 0.37663 (0.997)
- bias_64-73 -1.7938 -> -0.1135 (1)
- sigma_64-73 1.2349 -> 0.61395 (1)
- shape_line 1.192 -> 0.55847 (1)
- chi2_dof 2.8489 -> 2.0216 (1)
- chi2_tail 78.261 -> 60.87 (1)
- lc_sigma_good 1.0532 -> 1.0141 (0.983)
- lc_beyond_3 2.2006 -> 1.4884 (0.987)

**blank_far.product_level**
- batch_64-73 0.66068 -> 0.37307 (1)
- bias_26-100 -0.39891 -> -0.15733 (1)
- sigma_26-100 0.77865 -> 0.72457 (1)
- bias_64-73 -1.8777 -> -0.19809 (1)
- sigma_64-73 1.2399 -> 0.57172 (1)
- shape_line 1.1333 -> 0.47699 (1)
- chi2_dof 2.7367 -> 1.8749 (1)
- chi2_tail 76.087 -> 52.899 (1)
- lc_z_good 1.5196 -> 1.3782 (1)
- lc_sigma_good 0.95201 -> 0.88972 (1)
- lc_z_added 1.2652 -> 1.1797 (1)
- lc_sigma_added 1.1242 -> 1.0931 (0.987)
- lc_beyond_3 2.2006 -> 1.084 (1)

**blank_near**
- trees.bias_64-73 -0.39473 -> -0.03831 (0.983)
- product.bias_64-73 -0.27903 -> -0.066244 (0.993)
- product.chi2_tail 22.951 -> 18.033 (1)
- product_level.bias_26-100 -0.22501 -> -0.19498 (1)
- product_level.bias_64-73 -0.43433 -> -0.22181 (1)
- product_level.chi2_tail 14.754 -> 13.115 (0.995)

**blank_forward.trees**
- sigma_26-100 1.2351 -> 1.1895 (0.99)
- bias_64-73 -1.9958 -> -0.10318 (1)
- sigma_64-73 1.748 -> 0.76822 (1)
- shape_line 1.7989 -> 0.71456 (1)
- chi2_dof 2.8635 -> 2.1294 (1)
- chi2_tail 72.449 -> 62.755 (1)
- lc_z_good 1.2792 -> 1.2136 (0.993)

**blank_forward.product**
- batch_64-73 0.56856 -> 0.37661 (1)
- sigma_26-100 0.8278 -> 0.79637 (0.977)
- bias_64-73 -1.2892 -> -0.097603 (1)
- sigma_64-73 1.2693 -> 0.5682 (1)
- shape_line 1.3052 -> 0.57961 (1)
- chi2_dof 2.3761 -> 1.7957 (1)
- chi2_tail 61.307 -> 47.739 (1)
- lc_sigma_good 1.0242 -> 0.98119 (0.993)

**blank_forward.product_level**
- batch_64-73 0.57107 -> 0.35955 (1)
- bias_26-100 -0.34085 -> -0.16992 (1)
- sigma_26-100 0.70083 -> 0.65722 (0.99)
- bias_64-73 -1.3966 -> -0.20607 (1)
- sigma_64-73 1.2545 -> 0.52227 (1)
- shape_line 1.2636 -> 0.48977 (1)
- chi2_dof 2.2824 -> 1.6771 (1)
- chi2_tail 57.286 -> 40.704 (1)
- lc_z_good 1.4196 -> 1.3122 (1)
- lc_sigma_good 0.87652 -> 0.82094 (1)
- lc_z_added 1.189 -> 1.1237 (1)
- lc_beyond_3 1.7114 -> 0.92928 (1)

**crab_forward** (3 observations)
- trees.pair_chi2 301.47 -> 87.745 (1; se 127.6)
- trees.line_scatter 2.1679 -> 0.44488 (1)
- product.chi2_dof 5.8237 -> 4.7009 (1)
- product.chi2_worst 10.183 -> 7.2297 (1)
- product.pair_chi2 171.36 -> 92.984 (1; se 48.06)
- product.line_scatter 0.88298 -> 0.2722 (1)

**crab_new_forward** (9 observations)
- trees.chi2_dof 10.487 -> 8.3552 (1)
- trees.chi2_worst 17.87 -> 11.921 (1)
- trees.pair_chi2 108.36 -> 68.478 (0.997)
- trees.line_scatter 1.2146 -> 0.60148 (0.997)
- product.chi2_dof 6.661 -> 5.8756 (1)
- product.chi2_worst 11.344 -> 8.8834 (1)

### The metrics you named
| metric | baseline | candidate | worse_by | se | share_worse | share_better |
|---|---|---|---|---|---|---|
| blank_near.product.bias_64-73 | -0.27903 | -0.066244 | -0.21278 | 0.0485 | 0.0067 | 0.9933 |
| blank_near.product.sigma_64-73 | 0.49553 | 0.45658 | -0.03894 | 0.0291 | 0.0967 | 0.9033 |
| blank_near.product.batch_64-73 | 0.33577 | 0.31508 | -0.02069 | 0.0268 | 0.2167 | 0.7833 |
| blank_far.product.batch_64-73 | 0.63113 | 0.37663 | -0.25451 | 0.0963 | 0.0033 | 0.9967 |
| blank_far.trees.bias_26-100 | -0.48663 | -0.075162 | -0.41147 | 0.0764 | 0.0067 | 0.9933 |
| blank_near.trees.bias_26-100 | 0.063752 | 0.11904 | +0.05529 | 0.0513 | 0.6467 | 0.3533 |
| blank_far.product.bias_26-100 | -0.25129 | -0.0098255 | -0.24147 | 0.0837 | 0.04 | 0.96 |
| crab_new_forward.trees.line_mean | -4.2681 | -1.5703 | none | none | none | none |
| crab_forward.trees.line_mean | -3.9522 | -1.75 | none | none | none | none |
| crab_new_forward.product.line_mean | -2.259 | -1.386 | none | none | none | none |
| crab_new_forward.product.pair_chi2 | 107.93 | 97.542 | -10.384 | 12.82 | 0.2533 | 0.7467 |
| crab_forward.product.pair_chi2 | 171.36 | 92.984 | -78.378 | 48.06 | 0 | 1 |
| crab_new_forward.trees.index_scatter | 0.0029306 | 0.0030062 | +7.57e-05 | 0.00047 | 0.5664 | 0.4336 |
| crab_forward.trees.index_scatter | 0.0036116 | 0.0014367 | -0.0021748 | 0.00109 | 0 | 1 |
| blank_far.product.outside | 0.72464 | 0.72464 | none | none | none | none |

- The `line_mean` rows and `outside` are info rows: unpaired, with no worse_by, se or shares in the verdict.
- `blank_far.product.bias_26-100` is not in the verdict's "better" list: its share_better of 0.96 is below 0.975.
- For reference, `crab_forward.product.line_mean` is -2.242 -> -1.4797 (also an info row).

**outside_training, blank_far.product:** no observation crosses 0.5. Both scorecards hold the same 138 observations in the same order.
- The one observation above 0.5 is P0701293009 in both, but its value fell from 0.9092 to 0.5314 and now sits just above the switch.
- 100 of 138 observations changed their value, 9 by more than 0.05.
- The next largest changes are P0701293007 (0.3485 -> 0.0874), P0701293042 (0.2420 -> 0.0284) and P0701293026 (0.1800 -> 0.0283).
- In blank_near the largest is P0501293095 (0.2221 -> 0.2847); nothing there is above 0.5.

### crab_*.*.chi2_dof (all four read at the baseline's covariance)
Each row carries the note "worse_by, z and the shares are those of the candidate's background at the baseline's covariance".

| metric | baseline | candidate | background_part | error_part | worse_by | se | share_better |
|---|---|---|---|---|---|---|---|
| crab_forward.trees.chi2_dof | 9.7989 | 7.1828 | 7.1828 | 0 | -2.6161 | 1.8117 | 0.97 |
| crab_forward.product.chi2_dof | 5.8237 | 4.7009 | 4.7009 | -1.50e-06 | -1.1228 | 0.7727 | 1 |
| crab_new_forward.trees.chi2_dof | 10.487 | 8.3552 | 8.3552 | 0 | -2.1315 | 0.6244 | 1 |
| crab_new_forward.product.chi2_dof | 6.661 | 5.8756 | 5.8756 | -2.72e-06 | -0.7854 | 0.2543 | 1 |

`crab_forward.trees.chi2_dof` is not in the "better" list (share_better 0.97 is below 0.975).

### Standards
The candidate meets 1 of 16 (`tests.failed` = 0), and so does the reference. The other 15 are metrics of the suites `blank`, `crab_tested` and `crab_after`, which neither forward scorecard contains (value "missing"), so the count says nothing here.

### Scorecard log and oddities
- No warnings about calibration and no errors.
- **Tests:** 181 passed, 0 failed, 72 warnings (the reference run: 181 passed, 72 warnings).
- **Observation counts** are identical to the reference in every case and order; no metric was evaluated on other observations.

| suite | trees | product | product_level |
|---|---|---|---|
| blank_forward | 196 | 199 | 199 |
| blank_near | 58 | 61 | 61 |
| blank_far | 138 | 138 | 138 |
| crab_forward | 3 | 3 | - |
| crab_new_forward | 9 | 9 | - |

- **Provenance:** both runs have the same code hash `1213a190a3d1a6d5bf4ba0c4` and model hash `89d2e104080f3c23cdac4a84`. The candidate was made at commit `83d578e` with 0 uncommitted files; the reference at `ebf74ac` with 9 uncommitted files.
- **Other unpaired rows that changed:**
  - `raw.earth_step_pred`: blank_forward 0.00090 -> 0.00142, blank_near 0.33387 -> 0.33393, blank_far -0.13761 -> -0.13691.
  - Crab `index`: crab_new_forward.trees 2.1070 -> 2.1048, crab_forward.trees 2.1071 -> 2.1049, crab_new_forward.product 2.1044 -> 2.1038, crab_forward.product 2.1042 -> 2.1035.
- The predictions and the model root are on `E:/NeuBacH`, not `D:/NeuBacH` (the same holds for the reference run).

### Files
- `D:/NeuBacH/runs/0051-forward-line-term/scorecard.png` (the one-page figure)
- `D:/NeuBacH/runs/0051-forward-line-term/scorecard.json`
- `D:/NeuBacH/runs/0051-forward-line-term/verdict.json`
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0051/verdict.json` (the copy; same SHA-256 as the run's)
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0051/scorecard.log`
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0051/gate.log`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (0051 line appended by the gate, uncommitted)
