EVALUATOR REPORT 0040

All numbers below are from `verdict.json` (card reading and the two record readings) or from the `scorecard.json` of runs 0040, 0035, 0039, 0007. No scorecard was run, the gate was not run with `--ledger`, no file in the repo was changed.

## What I did
- Backup of the card's verdict made before anything else, SHA-256 `74f083c3...dc89ae`, 105456 bytes.
- `gate judge --help` offers only `--card`, `--rules`, `--ledger`: there is no option to write the verdict elsewhere, and the gate does overwrite `verdict.json` in the run directory.
- Ran the two record readings (no `--card`, no `--ledger`), copied each resulting verdict out, then restored the card's verdict from my backup. The restored file has the same SHA-256 `74f083c3...dc89ae` and 105456 bytes: byte-identical. Its modification time is now today's restore time, not 08:22.
- `docs/experiments/LEDGER.md` and `harness/register.jsonl` have the same checksums before and after the record readings (no second ledger line).
- Both record runs exit with code 1; this is the gate's "reject" exit, not an error (`errors: []` in all three verdicts).

Copies:
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\verdict_card_0035.json` (card verdict, backup)
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\verdict_record_0039-chain-state.json`
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\verdict_record_0007-calibration-by-era.json`
- gate console output: `gate_0039-chain-state.out`, `gate_0007-calibration-by-era.out` in the same directory

The scratchpad is session-specific and can be cleared; copy the two record verdicts somewhere durable if they are to be kept.

Registration: card SHA-256 starts `265873af8ccc0acf35fdac45`, which matches line 38 of `harness/register.jsonl` (id 0040, 2026-12-07T06:30:01). Candidate model root `E:/NeuBacH/m2_alle1`; baseline `D:/NeuBacH/y17_25r_e`; 0039 `E:/NeuBacH/m2_allc1`. I did not compare the tables per suite of the config with `harness/baseline.json` beyond the first suite (not asked in this hand-over).

## 1. Verdict of the card (0040 against 0035): REJECT

Reasons, as written by the gate:
1. "6 guarded metrics are worse: blank_new.trees.bias_64-73, blank_new.trees.shape_line, blank_new.product_level.lc_z_after, crab_tested.trees.chi2_dof, crab_after.trees.chi2_dof ..."
2. "control moved: blank_new.trees.shape_line by 0.0763, allowed 0.05"

Targets (both met):
| metric | 0035 | 0040 | change | asked | met |
|---|---|---|---|---|---|
| blank.trees.sigma_26-100 | 1.274 | 1.018 | 0.2557 (z 5.42) | 0.2 | yes |
| blank_new.trees.sigma_26-100 | 0.943 | 0.8771 | 0.06587 (z 3.47) | 0.03 | yes |

Controls (four hold, one fails):
| metric | 0035 | 0040 | moved | allowed | ok |
|---|---|---|---|---|---|
| blank.product.time_ratio | 2.129 | 2.129 | 4.5e-06 | 0.03 | yes |
| crab_tested.raw.earth_step_pred | -0.7707 | -1.211 | 0.4407 | 0.5 | yes |
| crab_after.raw.earth_step_pred | -0.2395 | -0.6082 | 0.3687 | 0.5 | yes |
| blank.product.bias_26-100 | -0.05985 | -0.08115 | 0.02129 | 0.1 | yes |
| blank_new.trees.shape_line | 0.7121 | 0.7884 | 0.07625 | 0.05 | NO |

(For reference, 0039 has: crab_tested earth_step_pred -0.8559, crab_after -0.5446, blank_new.trees.shape_line 0.7176.)

## 2. Worse against 0035: 6 (old -> new)
- blank_new.trees.bias_64-73: 0.1492 -> 0.3032 % (z 6.35)
- blank_new.trees.shape_line: 0.7121 -> 0.7884 % (z 3.20)
- blank_new.product_level.lc_z_after: 0.884 -> 0.8282 (z 1.93, worse in 99 % of resamples)
- crab_tested.trees.chi2_dof: 1.224 -> 1.294 (z 3.41)
- crab_after.trees.chi2_dof: 2.143 -> 2.283 (z 4.73)
- crab_after.product.chi2_dof: 1.957 -> 2.076 (z 2.58)

## 3. Better against 0035: 86 (old -> new)
blank, raw and trees:
- raw.earth_step_residual 1.083 -> 0.9443
- trees.sigma_26-100 1.274 -> 1.018; sigma_35-50 1.631 -> 1.208; sigma_50-64 1.058 -> 0.9661; sigma_64-73 1.444 -> 0.6833; sigma_73-102 1.557 -> 1.074
- trees.shape_line 0.9412 -> 0.8325; lc_sigma_good 1.572 -> 1.239; lc_beyond_3 7.198 -> 2.663

blank.product:
- sigma_26-100 1.031 -> 0.775; 27-35 1.278 -> 1.096; 35-50 1.305 -> 0.9261; 50-64 0.8869 -> 0.7245; 64-73 1.047 -> 0.5986; 73-102 1.188 -> 0.8754; 102-154 0.9302 -> 0.8649
- lc_sigma_good 1.295 -> 0.9616; lc_sigma_added 1.366 -> 1.08; lc_sigma_after 1.168 -> 0.9579; lc_beyond_3 3.835 -> 1.239
- inject_0.pull 1.363 -> 1.245; inject_0.error 1.73 -> 1.605 mCrab; inject_10.pull 1.354 -> 1.242; inject_10.error 1.74 -> 1.617; inject_100.pull 1.307 -> 1.22; inject_100.error 1.84 -> 1.707

blank.product_level:
- sigma_26-100 0.7367 -> 0.5595; 35-50 1.033 -> 0.7342; 50-64 0.6327 -> 0.5313; 64-73 0.938 -> 0.5418; 73-102 0.8578 -> 0.5958
- shape_line 0.6061 -> 0.5346; lc_sigma_good 1.002 -> 0.7342; lc_sigma_added 1.206 -> 0.9592; lc_sigma_after 1.069 -> 0.8665; lc_beyond_3 2.232 -> 0.7067

blank_new, raw and trees:
- raw.earth_step_residual 1.157 -> 1.062
- trees.sigma_26-100 0.943 -> 0.8771; 27-35 1.32 -> 1.199; 35-50 1.085 -> 0.9814; 73-102 0.9378 -> 0.8724; 154-258 1.564 -> 1.48
- trees.bias_35-50 -0.1998 -> -0.1563; shape_tilt 0.7501 -> 0.689; lc_sigma_good 1.185 -> 1.078; lc_beyond_3 1.959 -> 1.279

blank_new.product:
- sigma_26-100 0.8531 -> 0.7197; 27-35 1.17 -> 0.9752; 35-50 0.9957 -> 0.8176; 50-64 0.8395 -> 0.7559; 64-73 0.6878 -> 0.599; 73-102 0.9098 -> 0.7689; 102-154 0.9676 -> 0.8614; 154-258 1.116 -> 1.011
- bias_73-102 -0.1496 -> -0.08991; shape_tilt 0.6486 -> 0.588
- lc_sigma_good 1.067 -> 0.9014; lc_sigma_added 1.295 -> 1.106; lc_sigma_after 1.235 -> 1.122; lc_beyond_3 2.291 -> 1.34

blank_new.product_level:
- bias_26-100 -0.1338 -> -0.08859; bias_73-102 -0.2034 -> -0.1479; bias_102-154 -0.1086 -> -0.06709
- sigma_26-100 0.6479 -> 0.5088; 27-35 0.9665 -> 0.773; 35-50 0.8433 -> 0.6857; 50-64 0.5999 -> 0.5209; 64-73 0.6166 -> 0.53; 73-102 0.7108 -> 0.5347; 102-154 0.6259 -> 0.4812; 154-258 1.116 -> 1.011
- shape_tilt 0.6465 -> 0.582; lc_sigma_good 0.8509 -> 0.738; lc_sigma_added 1.18 -> 0.987; lc_sigma_after 1.122 -> 0.9775; lc_beyond_3 1.745 -> 0.9834

Crab:
- crab_tested.trees: pair_chi2 93.8 -> 70.58; line_scatter 1.226 -> 0.6943; lc_chi2_bin 0.6146 -> 0.6695
- crab_tested.product: flux_scatter 0.7533 -> 0.6953; pair_chi2 132.3 -> 74.26; line_scatter 1.239 -> 0.5407; lc_chi2_bin 0.6653 -> 0.7317
- crab_after.product: flux_scatter 1.126 -> 1.057; pair_chi2 120.1 -> 106.3; lc_beyond_3 0.2468 -> 0.2057

## 4. Readings of the controls_note (0035 | 0039 | 0040)
Stated against the limits the card fixed; only what scorecards hold.

- (a) blank.product.sigma_26-100: 1.031 | 0.9298 | 0.775, fall 0.2564 against 0035 (asked at least 0.12): holds. blank_new.product.sigma_26-100: 0.8531 | 0.8531 | 0.7197, change -0.1334 (limit +0.02): holds.
- (b) blank.trees.sigma_64-73: 1.444 | 0.7546 | 0.6833, 0.7608 below 0035 (asked at least 0.5): holds. blank_new.trees.sigma_64-73: 0.776 | 0.7243 | 0.7507, change -0.0253 (limit +0.08): holds.
- (c) shape_line, limit +0.05 each:
  - blank.trees 0.9412 | 0.8814 | 0.8325 (-0.1087): holds
  - blank.product 0.696 | 0.6751 | 0.6422 (-0.0538): holds
  - blank_new.trees 0.7121 | 0.7176 | 0.7884 (+0.0763): FAILS
  - blank_new.product 0.6386 | 0.668 | 0.6384 (-0.0002): holds
- (d) blank.trees.sigma_154-258: 1.542 | 1.562 | 1.522 (-0.0197); blank_new.trees.sigma_154-258: 1.564 | 1.574 | 1.48 (-0.0833): both hold.
- (e) Biases per band, trees and product, blank and blank_new: no bias with |bias| < 0.3 in 0035 ends more than 0.2 further from zero: holds. Largest move away from zero: blank_new.trees.bias_64-73 0.1492 | 0.2869 | 0.3032 (+0.154); next blank.trees.bias_64-73 -0.1096 | -0.2615 | -0.2241 (+0.1145 in magnitude). blank.trees.bias_50-64 (-0.3517 -> -0.3334) is outside the rule, being above 0.3 in 0035.
- (f) crab_tested.product:
  - pair_chi2 132.3 | 94.58 | 74.26 (limit +5): holds
  - index_scatter 0.006454 | 0.006039 | 0.004378 (limit +0.0005): holds
  - flux_scatter 0.7533 | 0.7671 | 0.6953 (limit +0.1): holds
  - chi2_dof as scored: crab_tested.product 1.136 | 1.26 | 1.193 (+0.0564 against 0035); crab_after.product 1.957 | 2.045 | 2.076 (+0.1186 against 0035).
  - The second and third ways of reading chi2_dof (errors of 0035 on the new background; response scaled by the dip) need the scratch scripts `e39/swap.py` and `e40/crabcorr.py`. They are not in any scorecard or verdict and I did not run them, so whether (f) counts against the candidate is NOT decided by this report.
- (g) blank.product.inject_10.pull: 1.354 | 1.343 | 1.242 (-0.1112, limit +0.03): holds.
- (h) see section 6: against 0007, 24 guarded metrics worse (card quotes 39 for 0035 and 32 for 0039), standards met 10 of 16.

## 5. Absolute standards of `harness/rules.json`
Met: 0040 10 of 16; 0035 9 of 16; 0039 9 of 16 (0007: 12 of 16). The 0040 count is from the verdict; the others I counted from their scorecards with the same ranges.

| standard | range | 0040 | 0035 | 0039 |
|---|---|---|---|---|
| tests.failed | [0, 0] | 0 ok | 0 ok | 0 ok |
| blank.product.sigma_26-100 | <= 0.7 | 0.775 NOT | 1.031 NOT | 0.9298 NOT |
| blank.product.sigma_64-73 | <= 1.0 | 0.5986 ok | 1.047 NOT | 0.6449 ok |
| blank.product.bias_26-100 | [-0.2, 0.2] | -0.08115 ok | -0.05985 ok | -0.08643 ok |
| blank.product.chi2_dof | [0.85, 1.15] | 0.9611 ok | 0.97 ok | 0.9778 ok |
| blank.product.lc_z_good | [0.85, 1.15] | 0.9986 ok | 1.016 ok | 1.023 ok |
| blank.product.lc_z_added | [0.85, 1.15] | 0.9652 ok | 1.006 ok | 1.017 ok |
| blank.product.lc_z_after | [0.85, 1.15] | 0.93 ok | 0.9553 ok | 0.9753 ok |
| blank.product.inject_10.pull | [0.85, 1.15] | 1.242 NOT | 1.354 NOT | 1.343 NOT |
| blank.product.inject_10.bias | [-0.2, 0.2] | 0.06359 ok | 0.06144 ok | 0.1121 ok |
| blank.product.time_ratio | >= 2.0 | 2.129 ok | 2.129 ok | 2.129 ok |
| crab_tested.product.chi2_dof | <= 1.2 | 1.193 ok | 1.136 ok | 1.26 NOT |
| crab_tested.product.index_scatter | <= 0.004 | 0.004378 NOT | 0.006454 NOT | 0.006039 NOT |
| crab_tested.product.lc_chi2_bin | [0.85, 1.15] | 0.7317 NOT | 0.6653 NOT | 0.7235 NOT |
| crab_after.product.chi2_dof | <= 1.5 | 2.076 NOT | 1.957 NOT | 2.045 NOT |
| crab_after.product.index_scatter | <= 0.004 | 0.005692 NOT | 0.007069 NOT | 0.007039 NOT |

## 6. Record readings (no card, no ledger; both "reject", second reason in each is "no experiment card: nothing was registered to be expected")

### 0040 against 0039: 1 worse, 80 better, standards 10 of 16
Worse:
- blank_new.trees.shape_line 0.7176 -> 0.7884 (z 3.94)

Better:
- blank.trees: sigma_26-100 1.122 -> 1.018; 35-50 1.469 -> 1.208; 64-73 0.7546 -> 0.6833; 73-102 1.28 -> 1.074; lc_sigma_good 1.395 -> 1.239; lc_beyond_3 4.277 -> 2.663
- blank.product: sigma_26-100 0.9298 -> 0.775; 27-35 1.241 -> 1.096; 35-50 1.167 -> 0.9261; 50-64 0.841 -> 0.7245; 73-102 1.051 -> 0.8754; 102-154 0.945 -> 0.8649; 154-258 1.136 -> 1.027; lc_sigma_good 1.152 -> 0.9616; lc_sigma_added 1.319 -> 1.08; lc_sigma_after 1.136 -> 0.9579; lc_beyond_3 2.855 -> 1.239; inject_0.pull 1.351 -> 1.245; inject_0.error 1.655 -> 1.605; inject_10.pull 1.343 -> 1.242; inject_10.error 1.669 -> 1.617; inject_100.error 1.773 -> 1.707
- blank.product_level: sigma_26-100 0.6671 -> 0.5595; 35-50 0.9295 -> 0.7342; 73-102 0.7435 -> 0.5958; 154-258 1.136 -> 1.027; lc_sigma_good 0.8902 -> 0.7342; lc_sigma_added 1.18 -> 0.9592; lc_sigma_after 1.058 -> 0.8665; lc_beyond_3 1.91 -> 0.7067
- blank_new.trees: sigma_26-100 0.9492 -> 0.8771; 27-35 1.333 -> 1.199; 35-50 1.077 -> 0.9814; 50-64 0.987 -> 0.9453; 73-102 0.9263 -> 0.8724; 102-154 1.162 -> 1.103; 154-258 1.574 -> 1.48; bias_35-50 -0.2064 -> -0.1563; shape_tilt 0.7475 -> 0.689; lc_sigma_good 1.185 -> 1.078; lc_beyond_3 1.936 -> 1.279
- blank_new.product: sigma_26-100 0.8531 -> 0.7197; 27-35 1.203 -> 0.9752; 35-50 0.9714 -> 0.8176; 50-64 0.8368 -> 0.7559; 73-102 0.8872 -> 0.7689; 102-154 0.9698 -> 0.8614; 154-258 1.118 -> 1.011; shape_tilt 0.6293 -> 0.588; chi2_tail 3.97 -> 2.233; lc_sigma_good 1.065 -> 0.9014; lc_sigma_added 1.292 -> 1.106; lc_sigma_after 1.191 -> 1.122; lc_beyond_3 2.302 -> 1.34
- blank_new.product_level: bias_26-100 -0.1301 -> -0.08859; bias_73-102 -0.1954 -> -0.1479; bias_102-154 -0.1152 -> -0.06709; sigma_26-100 0.6462 -> 0.5088; 27-35 0.994 -> 0.773; 35-50 0.8294 -> 0.6857; 50-64 0.608 -> 0.5209; 73-102 0.6664 -> 0.5347; 154-258 1.118 -> 1.011; shape_tilt 0.6265 -> 0.582; lc_sigma_good 0.8569 -> 0.738; lc_sigma_added 1.177 -> 0.987; lc_sigma_after 1.049 -> 0.9775; lc_beyond_3 1.783 -> 0.9834
- crab_tested.trees: chi2_worst 2.071 -> 2.017; flux_scatter 0.7966 -> 0.7088
- crab_tested.product: chi2_dof 1.26 -> 1.193; chi2_worst 1.973 -> 1.725; flux_scatter 0.7671 -> 0.6953; pair_chi2 94.58 -> 74.26; lc_beyond_3 0.2153 -> 0.05382
- crab_after.trees: chi2_dof 2.452 -> 2.283; chi2_worst 5.756 -> 5.043
- crab_after.product: flux_scatter 1.099 -> 1.057; line_scatter 0.5226 -> 0.4129; lc_beyond_3 0.2879 -> 0.2057

### 0040 against 0007 (baseline trees): 24 worse, 47 better, standards 10 of 16 (0007 itself: 12 of 16)
Worse:
- blank.trees: sigma_35-50 1.017 -> 1.208; bias_50-64 -0.03083 -> -0.3334; lc_beyond_3 1.598 -> 2.663
- blank.product: sigma_27-35 0.8477 -> 1.096; sigma_35-50 0.7458 -> 0.9261; sigma_73-102 0.7509 -> 0.8754; shape_tilt 0.5704 -> 0.6726; lc_sigma_good 0.8512 -> 0.9616; lc_sigma_added 0.9191 -> 1.08; lc_beyond_3 0.6717 -> 1.239
- blank.product injections: inject_0.pull 1.038 -> 1.245; inject_0.error 1.506 -> 1.605 mCrab; inject_10.pull 1.034 -> 1.242; inject_10.error 1.512 -> 1.617; inject_100.pull 1.029 -> 1.22; inject_100.error 1.565 -> 1.707
- blank.product_level: sigma_27-35 0.5825 -> 0.8904; sigma_35-50 0.5961 -> 0.7342; shape_tilt 0.5655 -> 0.6704; lc_sigma_added 0.7708 -> 0.9592
- Crab: crab_tested.trees.flux_scatter 0.6205 -> 0.7088; crab_tested.trees.lc_beyond_3 0 -> 0.06207; crab_tested.product.lc_chi2_bin 0.8207 -> 0.7317; crab_after.product.lc_beyond_3 0.04114 -> 0.2057

Better:
- blank.trees: sigma_50-64 1.237 -> 0.9661; 64-73 1.318 -> 0.6833; 154-258 1.779 -> 1.522; shape_line 1.144 -> 0.8325
- blank.product: sigma_50-64 0.8847 -> 0.7245; 64-73 0.8811 -> 0.5986; shape_line 0.8008 -> 0.6422
- blank.product_level: sigma_50-64 0.6456 -> 0.5313; 64-73 0.8775 -> 0.5418; shape_line 0.7202 -> 0.5346
- blank_new.trees: sigma_26-100 1.198 -> 0.8771; 27-35 1.559 -> 1.199; 50-64 1.313 -> 0.9453; 64-73 1.386 -> 0.7507; 102-154 1.409 -> 1.103; 154-258 1.952 -> 1.48; shape_line 1.052 -> 0.7884; shape_tilt 0.884 -> 0.689; lc_sigma_good 1.35 -> 1.078; lc_beyond_3 2.651 -> 1.279
- blank_new.product: sigma_26-100 0.92 -> 0.7197; 27-35 1.225 -> 0.9752; 35-50 0.9852 -> 0.8176; 50-64 0.9739 -> 0.7559; 64-73 1.127 -> 0.599; 102-154 1.08 -> 0.8614; 154-258 1.25 -> 1.011; bias_27-35 -0.1975 -> -0.07571; shape_line 0.9741 -> 0.6384; shape_tilt 0.7384 -> 0.588; chi2_tail 6.452 -> 2.233; lc_sigma_good 1.149 -> 0.9014
- blank_new.product_level: sigma_26-100 0.7252 -> 0.5088; 27-35 0.9805 -> 0.773; 35-50 0.8466 -> 0.6857; 50-64 0.7443 -> 0.5209; 64-73 1.119 -> 0.53; 154-258 1.25 -> 1.011; shape_line 0.8726 -> 0.5891; shape_tilt 0.7274 -> 0.582; chi2_tail 6.203 -> 3.226; lc_z_added 1.172 -> 0.9945
- crab_tested.trees: chi2_dof 1.479 -> 1.294; pair_chi2 117.7 -> 70.58; line_scatter 1.375 -> 0.6943
- crab_tested.product: pair_chi2 126.4 -> 74.26; line_scatter 1.344 -> 0.5407

## 7. Things seen while working
- Observation counts are the same in all four scorecards (blank 289 trees / 297 product; blank_new 396 / 403; crab_tested 18; crab_after 9). Scorecard time 1560 s for 0040, against 1532 s (0035), 1579 s (0039), 1334 s (0007): nothing unusual.
- Unit tests in the 0040 scorecard: 169 passed, 0 failed (0035: 167, 0039: 168, 0007: 139).
- The scorecard field `quick` is 1 in 0040, and equally 1 in 0035, 0039 and 0007 (with `boot` 300 in all). I did not look up what the field means; since the accepted baselines carry the same value I take it as not the `--quick` mode, but that is unchecked.
- The 0040 scorecard records 3 uncommitted files at commit 43c2fe9.
- The "better" lists of the two record readings contain `chi2_tail` and `chi2_worst` entries, which `rules.json` lists as not guarded; the counts 80 and 47 include them (4 and 2 entries). The card reading's 86 contains none.
- The 0007 scorecard has 224 metrics against 232 in the others, so 8 metrics are not compared in that reading.
- `page.py` was not run by me (not in this hand-over); `scorecard.png` from 08:21 exists in the run directory.

Relevant paths:
- `D:\NeuBacH\runs\0040-monitor-activation\verdict.json` (card verdict, restored, byte-identical)
- `D:\NeuBacH\runs\0040-monitor-activation\scorecard.json`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0040-monitor-activation.json`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (line 56, written by the earlier evaluator, unchanged)
