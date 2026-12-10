# Evaluation of 0024 ensemble-csi-step

**Verdict: reject** (`verdict.json`, 2026-12-04T01:10:27; no errors; ledger line written). The target was met, but two controls moved beyond their allowance.

Reasons, verbatim:
- `control moved: blank_near.trees.chi2_dof by 0.069, allowed 0.05`
- `control moved: crab_new_forward.trees.chi2_dof by 0.689, allowed 0.3`

## Pre-run checks
- **Registration:** the card's SHA-256 starts `d679476f69a8d789ba35031c`, which is line 23 of `harness/register.jsonl` (id 0024, 2026-12-03T23:26:31). The hash was unchanged after the runs.
- **Code:** the registered code hash `a65f31d662d837d81da4fc11` equals the code hash in both 0024 scorecards.
- **Tables:** candidate and reference configs name the same table, blank wide_band, reduced directory and seconds files per suite. They differ only in predictions and in the path of the `crab_forward` wide_band, whose two files are byte-identical.
- **Suites:** these are the forward suites, not those of `harness/baseline.json`; the card names its reference run and config.
- **Model roots:** `D:/NeuBacH/m2_f22t4` (candidate), `D:/NeuBacH/m2_f22w4` (reference), `D:/NeuBacH/y17_25r_e` (baseline) are all different.
- **Seeds:** the prediction logs of both roots say "mean of 4 fit(s)" for cross, forward, crab and crab_new.

## Target (reference -> candidate)
| metric | asked | change | values | share better | met |
|---|---|---|---|---|---|
| blank_far.trees.sigma_26-100 | 1.2 | 1.974 (z 3.41) | 3.311 -> 1.336 % | 100% | yes |

## Controls
| metric | allowed | moved | values | share worse | ok |
|---|---|---|---|---|---|
| blank_near.trees.chi2_dof | 0.05 | 0.069 | 1.428 -> 1.497 | 100% (z +10.1) | **no** |
| blank_near.product.sigma_26-100 | 0.05 | 0.013 | 0.6916 -> 0.7045 % | 80.3% | yes |
| blank_near.product.lc_beyond_3 | 0.4 | 0.039 | 1.246 -> 1.284 % | 71.2% | yes |
| crab_new_forward.trees.chi2_dof | 0.3 | 0.689 | 9.439 -> 10.13 | 100% (z +14.7) | **no** |
| blank_far.product.shape_tilt | 0.12 | 0.013 | 0.9449 -> 0.9578 % | 66.0% | yes |
| blank_forward.product.time_ratio | 0.03 | 0.0015 | 1.974 -> 1.972 x | 100% | yes |

- **Guarded metrics:** `worse` is empty, because the forward suites are not guarded; `better` has 79 entries.
- **Standards:** the candidate meets 1 of 16 (`tests.failed` = 0). The other 15 are "missing" because a forward config has no `blank`, `crab_tested` or `crab_after` suite.

## Worse than the reference in at least 97% of resamples and beyond the slack
There are 41 such metrics (my own listing from the `metrics` block of `verdict.json`). Share worse is 100% unless given.

**Mean level, more negative**

| band | far trees | far product | far product_level | forward trees | forward product | forward product_level |
|---|---|---|---|---|---|---|
| 26-100 | -0.552 -> -1.375 | -0.630 -> -1.022 | -0.517 -> -0.604 (99.3%) | -0.394 -> -0.953 | -0.437 -> -0.703 | – |
| 35-50 | -2.303 -> -3.149 | -1.556 -> -2.030 | -1.450 -> -1.642 | -1.964 -> -2.548 | -1.292 -> -1.617 | -1.349 -> -1.462 |
| 64-73 | -3.313 -> -3.839 | -2.957 -> -3.220 | – | -2.668 -> -3.006 | -2.382 -> -2.554 | – |
| 73-102 | -1.286 -> -2.123 | -0.915 -> -1.385 | -0.799 -> -0.957 | -0.978 -> -1.549 | -0.630 -> -0.956 | -0.686 -> -0.778 |

Values in %; "–" means not on the list.

**Near quarters**

| metric | values | share worse |
|---|---|---|
| trees.chi2_dof | 1.428 -> 1.497 | 100% |
| trees.chi2_tail | 32.76 -> 36.21 % | 100% |
| trees.sigma_50-64 | 0.953 -> 1.020 % | 100% |
| trees.sigma_102-154 | 1.089 -> 1.135 % | 100% |
| trees.sigma_154-258 | 1.587 -> 1.639 % | 100% |
| trees.bias_35-50 | -1.270 -> -1.310 % | 98.7% |
| product.chi2_dof | 1.391 -> 1.419 | 100% |
| product.chi2_tail | 24.59 -> 29.51 % | 100% |
| product.sigma_50-64 | 0.767 -> 0.817 % | 100% |
| product.lc_z_after | 0.524 -> 0.496 | 99.3% |
| product_level.bias_50-64 | 0.176 -> 0.225 % | 100% |
| product_level.lc_z_after | 0.586 -> 0.548 | 100% |

**Crab**

| metric | values |
|---|---|
| crab_new_forward.trees.chi2_dof | 9.439 -> 10.13 |
| crab_new_forward.trees.chi2_worst | 14.04 -> 14.85 |
| crab_new_forward.product.chi2_dof | 9.184 -> 9.586 |
| crab_new_forward.product.chi2_worst | 13.63 -> 13.96 |
| crab_forward.trees.chi2_dof | 8.670 -> 9.182 |
| crab_forward.trees.chi2_worst | 15.48 -> 16.19 |

**Other**
- blank_forward.product.chi2_tail: 73.87 -> 75.88 %.
- blank_forward.product_level.lc_z_after: 0.895 -> 0.731 (99.7%).

## Ten most important improvements
All are in the `better` list; ranked by size against the slack.

| # | metric | values | share better |
|---|---|---|---|
| 1 | blank_far.trees.sigma_26-100 | 3.311 -> 1.336 % | 100% |
| 2 | blank_far.trees.sigma_102-154 | 3.821 -> 1.397 % | 99.3% |
| 3 | blank_far.trees.sigma_27-35 | 3.918 -> 1.717 % | 100% |
| 4 | blank_far.trees.lc_sigma_good | 3.410 -> 1.523 % | 100% |
| 5 | blank_far.trees.lc_z_good | 2.778 -> 1.792 | 97.7% |
| 6 | blank_far.product.lc_sigma_added | 1.987 -> 1.161 % | 99.3% |
| 7 | blank_far.product.sigma_27-35 | 2.045 -> 1.290 % | 99.7% |
| 8 | blank_far.product.lc_z_after | 1.424 -> 0.855 | 100% |
| 9 | blank_far.product_level.sigma_26-100 | 0.955 -> 0.668 % | 100% |
| 10 | blank_far.trees.chi2_dof | 3.969 -> 3.621 | 98.0% |

- Not in the list: blank_far.product.sigma_26-100 1.713 -> 0.957 % has share better 97.3%, under the 97.5% asked.
- blank_far.product.chi2_dof (3.648 -> 3.589) is better in only 67.7% of resamples.
- blank_far.product.lc_beyond_3 (5.514 -> 6.460 %) is worse in 89.0% of resamples.

## Four runs, from their scorecard.json
| metric | 0012 (1 seed) | 0024 reference (4 seeds) | 0023 (1 seed, CsI step) | 0024 candidate (4 seeds, CsI step) |
|---|---|---|---|---|
| blank_near.trees.bias_26-100 % | -0.1165 | -0.0683 | -0.1559 | -0.0769 |
| blank_near.trees.sigma_26-100 % | 0.9068 | 0.8838 | 0.9355 | 0.9125 |
| blank_near.trees.chi2_dof | 1.357 | 1.428 | 1.390 | 1.497 |
| blank_near.trees.lc_sigma_good % | 1.070 | 1.049 | 1.085 | 1.064 |
| blank_near.product.sigma_26-100 % | 0.7092 | 0.6916 | 0.7098 | 0.7045 |
| blank_near.product.chi2_dof | 1.325 | 1.391 | 1.338 | 1.419 |
| blank_near.product.shape_tilt % | 0.4700 | 0.4589 | 0.4783 | 0.4645 |
| blank_near.product.shape_line % | 0.7362 | 0.7266 | 0.7353 | 0.7199 |
| blank_near.product.bias_64-73 % | -1.176 | -1.225 | -1.219 | -1.211 |
| blank_near.product.lc_beyond_3 % | 1.359 | 1.246 | 1.398 | 1.284 |
| blank_far.trees.bias_26-100 % | -0.5921 | -0.5518 | -1.438 | -1.375 |
| blank_far.trees.sigma_26-100 % | 3.318 | 3.311 | 1.344 | 1.336 |
| blank_far.trees.chi2_dof | 3.909 | 3.969 | 3.486 | 3.621 |
| blank_far.trees.lc_sigma_good % | 3.419 | 3.410 | 1.575 | 1.523 |
| blank_far.product.sigma_26-100 % | 1.740 | 1.713 | 1.064 | 0.9571 |
| blank_far.product.chi2_dof | 3.458 | 3.648 | 3.481 | 3.589 |
| blank_far.product.shape_tilt % | 0.9430 | 0.9449 | 0.9807 | 0.9578 |
| blank_far.product.shape_line % | 0.9525 | 0.9347 | 0.9842 | 0.9498 |
| blank_far.product.bias_64-73 % | -2.821 | -2.957 | -3.183 | -3.220 |
| blank_far.product.lc_beyond_3 % | 5.952 | 5.514 | 6.975 | 6.460 |
| crab_new_forward.trees.chi2_dof | 8.913 | 9.439 | 9.222 | 10.13 |
| crab_new_forward.trees.pair_chi2 | 112.9 | 117.5 | 113.2 | 117.7 |
| crab_new_forward.product.chi2_dof | 8.765 | 9.184 | 9.494 | 9.586 |
| crab_new_forward.product.pair_chi2 | 116.9 | 129.1 | 118.0 | 128.2 |

All four scorecards have the same observation counts and observation hashes per suite: near 58/61, far 138, forward 196/199, Crab 3 and 9. Each has 301 metrics, quick = 1 and 155 tests passed.

## Oddities
1. **Averaging did not lower chi2/dof.** In both pairs the four-seed run has a higher chi2/dof than its single-seed version in every row of the table (for example near trees 1.357 -> 1.428, crab_new trees 8.913 -> 9.439). The card expected "a little better". Sigma and light-curve rows are slightly better with four seeds.
2. **The Crab control moved more than in 0023, not less.** It moved 0.689 here against 0.309 in 0023, and is worse in 100% of resamples. The card expected it within the control once both sides were averages.
3. **The all-era error model of the four-seed roots is much wider than that of the single-seed roots** (from `logs/calibration_sample*.log` of the roots, not from a scorecard):

   | root | covariance, all eras | median 1 sigma per bin | covariance, "after" era |
   |---|---|---|---|
   | m2_f22w (1 seed) | x2.09 | 2.34% | x1.06 |
   | m2_f22w4 (4 seeds) | x6.05 | 3.70% | x1.24 |
   | m2_f22t (1 seed, step) | x2.41 | 3.06% | x1.06 |
   | m2_f22t4 (4 seeds, step) | x8.08 | 5.06% | x1.18 |

   The "after" era is the one the forward observations start in. I did not look into the cause of the all-era widening.
4. **Three fold-1 seed fits may not be reusable as evidence of independent fits per root.** The last log lines of `fit_fold_1_s1`, `_s2`, `_s3` are identical between `m2_f22w4` and `m2_f22t4` (chi2 medians 299, 558, 622). The seed-0 fold_1 lines of `m2_f22w` and `m2_f22t` are also identical to each other (606). The other folds and the `all` fits differ between the roots.
5. **Two fold-1 seeds are far from the third.** Seeds 2 and 3 of fold 1 have a median chi2 of 558 and 622 against 299 for seed 1; this affects cross-predictions and calibrations only.
6. **Scorecard durations differ:** 537 s for the reference and 739 s for the candidate, run back to back; 0012 took 755 s and 0023 took 820 s. No errors in either log.
7. **Product exposure differs slightly:** `blank_forward.product` is 1188 ks in the reference and 1187 ks in the candidate. This is the time_ratio control, 1.974 -> 1.972, worse in 100% of resamples and within the allowance.
8. **Gate exit code:** `gate judge` exited with code 1 after writing `verdict.json` and the ledger line; this is the reject, not a failure.
9. **Process:** the page was skipped as instructed. `--sealed` was not used and nothing under `D:/NeuBacH/sealed` was touched.
