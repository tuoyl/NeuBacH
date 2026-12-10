## Evaluation of 0043 (occulted seconds in the fit): REJECT

All commands ran without error. Nothing was committed. Numbers below come from the two verdict files only.

### Checks before the run
- **Registration:** the card hash is `e67b19452cf301418457b308`, id 0043, found in line 41 of `harness/register.jsonl` (2026-12-07T15:20:10).
- **Configuration:** it matches `docs/experiments/0042-saa-timers.config.json` in every suite (table, wide_band, reduced, seconds, starts), with only the root and prediction directories replaced. The model root `E:/NeuBacH/m2_allh1` differs from both the reference (`m2_allg1`) and the baseline of the trees (`y17_25r_e`).
- **Against `harness/baseline.json`:** table, reduced and seconds are the same; wide_band and predictions differ, as for the reference.

### Card verdict against `D:/NeuBacH/runs/0042-saa-timers`
The verdict is **reject**, with no errors. The reasons, verbatim:
1. `13 guarded metrics are worse: blank.trees.bias_64-73, blank.trees.chi2_dof, blank.trees.lc_z_good, blank.product.chi2_dof, blank.product.lc_z_good ...`
2. `target not met: blank.raw.earth_step_residual better by 0.212 (asked 0.5) in 96.3% of the resamples (asked 97.5%)`
3. `control moved: blank_new.product.sigma_26-100 by 0.0479, allowed 0.04`

**Targets** (three of four met):

| Metric | Reference | Candidate | Change (asked) | Share better | Met |
|---|---|---|---|---|---|
| blank.product.sigma_26-100 | 0.7444 | 0.6571 % | 0.0874 (0.04) | 99.7 % | yes |
| blank.product.sigma_154-258 | 0.9636 | 0.8404 % | 0.1232 (0.08) | 100 % | yes |
| blank_new.product.sigma_154-258 | 1.010 | 0.8939 % | 0.1163 (0.08) | 98.0 % | yes |
| blank.raw.earth_step_residual | 0.9115 | 0.6991 % | 0.2124 (0.5) | 96.3 % | **no** |

**Controls** (four of five held):

| Metric | Reference | Candidate | Moved (allowed) | Ok |
|---|---|---|---|---|
| blank.product.time_ratio | 2.135 | 2.135 | 0.0002 (0.02) | yes |
| blank.product.bias_26-100 | -0.0482 | -0.1076 % | 0.0594 (0.1) | yes |
| blank_new.product.sigma_26-100 | 0.7205 | 0.6726 % | 0.0479 (0.04) | **no** |
| crab_tested.product.pair_chi2 | 75.81 | 74.44 | 1.37 (12) | yes |
| crab_after.product.pair_chi2 | 106.3 | 101.9 | 4.42 (15) | yes |

- The one control that moved went towards better: it is better in 99.7 % of the resamples and is itself in the "better" list.
- blank.product.bias_26-100 stayed within its limit but was worse in 94.3 % of the resamples.

**Guarded metrics worse (13)**, reference -> candidate, share of resamples worse:

| Metric | Reference | Candidate | Share worse |
|---|---|---|---|
| blank.trees.bias_64-73 | -0.2029 | -0.2421 % | 99.3 % |
| blank.trees.chi2_dof | 0.9552 | 0.7832 | 100 % |
| blank.trees.lc_z_good | 0.9751 | 0.3470 | 100 % |
| blank.product.chi2_dof | 0.9681 | 0.9199 | 100 % |
| blank.product.lc_z_good | 0.9876 | 0.8677 | 100 % |
| blank.product.lc_z_added | 0.9649 | 0.8593 | 100 % |
| blank.product_level.lc_z_good | 0.9543 | 0.8610 | 100 % |
| blank.product_level.lc_z_added | 0.9514 | 0.8508 | 100 % |
| blank_new.trees.bias_26-100 | 0.1158 | 0.1515 % | 99 % |
| blank_new.trees.bias_27-35 | 0.1502 | 0.2136 % | 99 % |
| blank_new.trees.shape_line | 0.7882 | 0.8790 % | 100 % |
| crab_tested.trees.lc_chi2_bin | 0.6944 | 0.2953 | 100 % |
| crab_after.product.chi2_dof | 2.076 | 2.156 | 100 % |

Eight of the 13 are error-truth ratios that fell below 1 (chi2_dof, lc_z_*, lc_chi2_bin), which means the stated errors are larger than the scatter. Two stand out: blank.trees.lc_z_good at 0.347 and crab_tested.trees.lc_chi2_bin at 0.295.

**Guarded metrics better (51)**, reference -> candidate:
- **blank.trees:**
  - sigma_26-100 0.9242 -> 0.8723
  - sigma_27-35 1.288 -> 1.232
  - sigma_35-50 1.103 -> 1.010
  - sigma_73-102 0.9649 -> 0.8799
  - sigma_102-154 1.060 -> 0.9984
  - lc_sigma_good 1.161 -> 1.058
  - lc_beyond_3 1.968 -> 1.018
- **blank.product:**
  - sigma_26-100 0.7444 -> 0.6571
  - sigma_27-35 0.9899 -> 0.9011
  - sigma_35-50 0.8775 -> 0.7890
  - sigma_50-64 0.7339 -> 0.6385
  - sigma_64-73 0.5731 -> 0.5123
  - sigma_73-102 0.8397 -> 0.7185
  - sigma_102-154 0.8161 -> 0.7309
  - sigma_154-258 0.9636 -> 0.8404
  - shape_tilt 0.5404 -> 0.4181
  - lc_sigma_good 0.9594 -> 0.8289
  - inject_0.error 1.542 -> 1.381 mCrab
  - inject_10.error 1.552 -> 1.389 mCrab
  - inject_100.error 1.642 -> 1.454 mCrab
- **blank.product_level:**
  - sigma_26-100 0.4942 -> 0.4117
  - sigma_27-35 0.7123 -> 0.5884
  - sigma_35-50 0.6606 -> 0.5430
  - sigma_64-73 0.5060 -> 0.4587
  - sigma_73-102 0.5529 -> 0.4659
  - sigma_154-258 0.9636 -> 0.8404
  - shape_tilt 0.5404 -> 0.4142
  - lc_sigma_good 0.6892 -> 0.6380
- **blank_new.raw and blank_new.trees:**
  - raw.earth_step_residual 1.062 -> 0.7699
  - trees.lc_sigma_good 1.078 -> 0.9862
- **blank_new.product:**
  - sigma_26-100 0.7205 -> 0.6726
  - sigma_27-35 0.9760 -> 0.9070
  - bias_35-50 -0.1692 -> -0.1047
  - sigma_50-64 0.7570 -> 0.6945
  - sigma_73-102 0.7700 -> 0.7125
  - sigma_154-258 1.010 -> 0.8939
  - shape_tilt 0.5879 -> 0.5459
  - chi2_dof 0.9412 -> 0.9727
  - lc_sigma_good 0.9018 -> 0.8247
- **blank_new.product_level:**
  - sigma_27-35 0.7726 -> 0.6929
  - bias_35-50 -0.2271 -> -0.1484
  - sigma_64-73 0.5300 -> 0.4888
  - sigma_154-258 1.010 -> 0.8939
  - shape_tilt 0.5819 -> 0.5454
  - chi2_dof 0.8988 -> 0.9280
  - lc_sigma_good 0.7379 -> 0.6594
- **Crab:**
  - crab_tested.trees.chi2_dof 1.297 -> 1.059
  - crab_tested.trees.pair_chi2 70.58 -> 64.82
  - crab_tested.trees.lc_beyond_3 0.0621 -> 0
  - crab_after.product.line_scatter 0.4131 -> 0.3271
  - crab_after.product.lc_beyond_3 0.2057 -> 0.1234

**Standards:** the candidate meets 12 of 16. The reference meets 10 of 16; that count is mine, from the reference values in the same verdict file against the same limits, since the gate prints only the candidate's.

Not met by the candidate:

| Standard | Candidate | Limit | Reference |
|---|---|---|---|
| blank.product.lc_z_after | 0.8048 | 0.85-1.15 | 0.8971 (met) |
| crab_tested.product.lc_chi2_bin | 0.7787 | 0.85-1.15 | 0.7370 |
| crab_after.product.chi2_dof | 2.156 | <= 1.5 | 2.076 |
| crab_after.product.index_scatter | 0.005836 | <= 0.004 | 0.005685 |

Not met by the reference: the last three above, plus three the candidate now meets.

| Standard | Reference | Candidate | Limit |
|---|---|---|---|
| blank.product.sigma_26-100 | 0.7444 | 0.6571 | <= 0.7 |
| crab_tested.product.chi2_dof | 1.239 | 1.164 | <= 1.2 |
| crab_tested.product.index_scatter | 0.004578 | 0.003571 | <= 0.004 |

The candidate newly fails blank.product.lc_z_after. Two others it still meets are close to the lower limit of 0.85: blank.product.lc_z_good at 0.8677 and lc_z_added at 0.8593.

**Pairing:** the suites were paired. 205 of 232 metrics are paired, and the only unpaired metric that is not informational is `tests.failed`. All targets, controls and guarded metrics are paired, and there is no "other observations" error.

### Values asked for (reference 0042 -> candidate 0043)

| Metric | Reference | Candidate | Note |
|---|---|---|---|
| blank.product.inject_10.pull | 1.126 | 1.097 | better in 75 % of the resamples; in the standard |
| blank.product.inject_10.error | 1.552 | 1.389 mCrab | |
| blank.product.sigma_27-35 | 0.9899 | 0.9011 % | fell by 0.089 |
| blank.product.sigma_35-50 | 0.8775 | 0.7890 % | fell by 0.089 |
| blank.trees.sigma_26-100 | 0.9242 | 0.8723 % | better in 99.7 % |
| blank_new.trees.sigma_26-100 | 0.8769 | 0.8713 % | better in 64.7 %; essentially unchanged |
| blank.raw.earth_step_pred | 0.519 | 0.7314 % | observed step 1.4305 |
| blank_new.raw.earth_step_pred | -0.2234 | 0.0688 % | |
| crab_tested.raw.earth_step_pred | -1.208 | -0.0668 % | |
| crab_after.raw.earth_step_pred | -0.6082 | 0.3027 % | |
| blank.product.outside | 0.3436 | 0.3436 % | |
| blank_new.product.outside | 0.4963 | 0.2481 % | |
| crab_tested.product.chi2_dof | 1.239 | 1.164 | better in 96.3 % |
| crab_after.product.chi2_dof | 2.076 | 2.156 | worse in 100 %; guarded worse |
| crab_tested.product.line_mean | -1.859 | -1.764 % | |

Against the readings fixed in the card's `controls_note`:
- **(a) raw output:** blank.trees.sigma_26-100 fell before 2020-06 but not after.
- **(b) Crab step:** the candidate's blank values are 0.731 and 0.069. crab_tested (-0.067) is 0.80 from the first and 0.14 from the second; crab_after (0.303) is 0.43 and 0.23 away. So crab_tested is not within 0.6 of blank.raw.earth_step_pred.
- **(c) outside:** the share did not rise in either period.
- **(e) Crab chi2/dof:** crab_after.product.chi2_dof rose by 0.080, which is above the 0.03 at which the card asks for the three-way report of 0040.
- **(f) 27-50 keV:** both bands fell by 0.089, inside the expected 0.03-0.10.

### Record reading against `D:/NeuBacH/runs/0007-calibration-by-era` (no card, no ledger)
- **Verdict:** cannot judge (gate exit 2).
- **Error:** `evaluated on other observations than the baseline: blank.product, blank.product.inject_0, blank.product.inject_10, blank.product.inject_100 ...`
- **Reasons:** `12 guarded metrics are worse: blank.trees.bias_50-64, blank.trees.chi2_dof, blank.trees.lc_z_good, blank.product.lc_z_good, blank.product.lc_z_added ...` and `no experiment card: nothing was registered to be expected`.
- **Counts:** 12 worse, 66 better. Only 113 of 224 metrics are paired, so the rest are compared unpaired.
- **The 12 worse:**
  - blank.trees.bias_50-64
  - blank.trees.chi2_dof
  - blank.trees.lc_z_good
  - blank.product.lc_z_good
  - blank.product.lc_z_added
  - blank.product.lc_z_after
  - blank.product_level.lc_z_good
  - blank.product_level.lc_z_added
  - blank.product_level.lc_z_after
  - blank_new.product.lc_z_after
  - crab_tested.trees.lc_chi2_bin
  - crab_after.product.lc_beyond_3
- **Standards:** the candidate meets 12 of 16; 0007 meets 13 of 16 (again my count from its values in the file). 0007 fails:
  - crab_tested.product.chi2_dof, 1.287
  - crab_tested.product.lc_chi2_bin, 0.8207
  - crab_after.product.chi2_dof, 2.130
- **blank.product.sigma_26-100:** candidate 0.6571 against 0.681 for 0007.

The card verdict was restored into the run directory and `cmp` confirms it is identical to the saved copy.

### Oddities while running
- **Duration:** the scorecard took 1570 s (16:52:57 to 17:19:12), inside the stated 25-30 minutes. It produced 232 metrics; the tests gave 177 passed, 72 warnings.
- **Observation counts from the log:** blank.trees 283, blank.product and product_level 291, blank_new.trees 396, blank_new.product and product_level 403, crab_tested 18, crab_after 9. The pairing with 0042 confirms the same lists.
- **Ledger:** the gate appended the 0043 row to `docs/experiments/LEDGER.md`. That file and `harness/register.jsonl` are modified and uncommitted.
- **Stray process:** one of my helper commands (a read-only look at the 0042 scorecard through a mis-written `python -` heredoc) did not return within 120 s and was moved to the background. It wrote nothing, but it may still be alive as an idle python process.

### Files
- `D:/NeuBacH/runs/0043-occulted-in-fit/scorecard.json`
- `D:/NeuBacH/runs/0043-occulted-in-fit/verdict.json` (the card verdict, restored)
- `D:/NeuBacH/runs/0043-occulted-in-fit/scorecard.png` (the page, against 0042)
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0043/verdict_card.json`
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0043/verdict_record_vs_0007.json`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (row 0043 appended by the gate)
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/scorecard_0043.log` (scorecard log)
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/record.log` (output of the record reading)
