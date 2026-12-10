## 0023 csi-step: REJECT

All numbers below are from `D:/NeuBacH/runs/0023-csi-step/verdict.json` (baseline `D:/NeuBacH/runs/0012-csi-monitors`). The page was skipped as asked.

**Checks before the run**
- Card registered with its present content: sha256 `f1bfadb4096fb49017384c39`, id 0023, registered 21:57:58. The code hash at registration (`a65f31d662d837d81da4fc11`) equals the one in the scorecard.
- Both required files exist: `D:/NeuBacH/m2_f22t/models_live/eras.json` (23:03) and `D:/NeuBacH/m2_f22t/forward/test_predictions.parquet` (23:04).
- The config names the same tables per suite as the 0012 config. Its suites are the forward ones, not those of `harness/baseline.json`; the card names 0012 as the baseline.
- Model root `m2_f22t` differs from `m2_f22w` (0012) and `y17_25r_e` (baseline.json).

**Reasons (verbatim)**
- `control moved: crab_new_forward.trees.chi2_dof by 0.309, allowed 0.3`

Errors: none. Guarded metrics worse: none (the forward suites are not guarded). Tests: 155 passed, 0 failed.

**Target**

| metric | 0012 -> 0023 | change | asked | share better | met |
|---|---|---|---|---|---|
| blank_far.trees.sigma_26-100 | 3.318 -> 1.344 % | 1.974 | 1.2 | 100% (z 3.39) | yes |

**Controls**

| metric | 0012 -> 0023 | moved | allowed | ok | worse in |
|---|---|---|---|---|---|
| blank_near.trees.chi2_dof | 1.357 -> 1.390 | 0.0325 | 0.05 | yes | 100% |
| blank_near.product.sigma_26-100 | 0.7092 -> 0.7098 % | 0.0006 | 0.05 | yes | 46% |
| blank_near.product.lc_beyond_3 | 1.359 -> 1.398 % | 0.039 | 0.4 | yes | 70% |
| crab_new_forward.trees.chi2_dof | 8.913 -> 9.222 | 0.309 | 0.3 | **NO** | 100% |
| blank_far.product.shape_tilt | 0.9430 -> 0.9807 % | 0.038 | 0.12 | yes | 81% |
| blank_forward.product.time_ratio | 1.9732 -> 1.9724 x | 0.0009 | 0.03 | yes | 94% |

**Standards:** the candidate meets 1 of 16, and 0012 also meets 1 of 16. Only `tests.failed` counts; the other 15 refer to suites that are not in this forward configuration ("missing").

**Worse than 0012 in at least 97% of the resamples and beyond the slack**

There are 43 such metrics. I computed them from the `metrics` block of `verdict.json` with the slack of the rules (unit slack or 2% of the baseline, whichever is larger). The share is 100% unless given in brackets.

| suite.usage | metric: 0012 -> 0023 |
|---|---|
| blank_forward.trees | bias_26-100 -0.436 -> -1.021 %; bias_35-50 -2.023 -> -2.601; bias_64-73 -2.613 -> -3.021; bias_73-102 -1.056 -> -1.720 |
| blank_forward.product | bias_26-100 -0.462 -> -0.757 %; bias_35-50 -1.400 -> -1.726; bias_64-73 -2.274 -> -2.531; bias_73-102 -0.671 -> -1.079; chi2_tail 73.87 -> 75.88 % |
| blank_forward.product_level | bias_35-50 -1.509 -> -1.614 %; bias_64-73 -2.323 -> -2.472; bias_73-102 -0.786 -> -0.948; lc_z_after 0.885 -> 0.732 (97.0%) |
| blank_near.trees | bias_35-50 -1.320 -> -1.386 % (99.7%); sigma_50-64 0.969 -> 1.060 %; bias_73-102 -0.447 -> -0.522; sigma_154-258 1.612 -> 1.660 (98.7%); chi2_dof 1.357 -> 1.390; chi2_tail 29.31 -> 32.76 % |
| blank_near.product | sigma_50-64 0.759 -> 0.820 %; bias_64-73 -1.176 -> -1.219; chi2_tail 26.23 -> 27.87 % |
| blank_far.trees | bias_26-100 -0.592 -> -1.438 %; bias_35-50 -2.367 -> -3.190; bias_64-73 -3.242 -> -3.845; bias_73-102 -1.347 -> -2.288; bias_102-154 +0.239 -> -0.944 (97.3%) |
| blank_far.product | bias_26-100 -0.654 -> -1.075 %; bias_35-50 -1.671 -> -2.143; bias_64-73 -2.821 -> -3.183; bias_73-102 -0.945 -> -1.507; chi2_tail 94.93 -> 97.10 % |
| blank_far.product_level | bias_26-100 -0.606 -> -0.704 % (99.0%); bias_35-50 -1.626 -> -1.802; bias_64-73 -2.798 -> -3.011; bias_73-102 -0.896 -> -1.127; chi2_tail 89.86 -> 92.75 % |
| crab_forward | trees.chi2_dof 7.982 -> 8.199; product.chi2_dof 7.620 -> 8.079; product.chi2_worst 13.02 -> 13.65 |
| crab_new_forward | trees.chi2_dof 8.913 -> 9.222; product.chi2_dof 8.765 -> 9.494; product.chi2_worst 13.43 -> 14.28 |

`chi2_tail` and `chi2_worst` are in the rules' `not_guarded` list.

**Twelve most important improvements**

The gate lists 52 better metrics; these are the twelve I picked.

| metric | 0012 -> 0023 | share better |
|---|---|---|
| blank_far.trees.sigma_26-100 | 3.318 -> 1.344 % | 100% |
| blank_forward.trees.sigma_26-100 | 2.828 -> 1.367 % | 100% |
| blank_far.trees.lc_sigma_good | 3.419 -> 1.575 % | 100% |
| blank_forward.trees.lc_sigma_good | 2.927 -> 1.570 % | 99.7% |
| blank_forward.trees.lc_z_good | 2.344 -> 1.611 | 98.3% |
| blank_far.trees.chi2_dof | 3.909 -> 3.486 | 100% |
| blank_forward.trees.chi2_dof | 3.154 -> 2.865 | 100% |
| blank_far.trees.sigma_64-73 | 3.239 -> 1.639 % | 99.3% |
| blank_far.trees.sigma_102-154 | 3.835 -> 1.418 % | 99.3% |
| blank_far.product_level.sigma_26-100 | 0.9999 -> 0.7352 % | 98.3% |
| blank_far.product_level.lc_sigma_good | 1.161 -> 1.007 % | 98.0% |
| blank_far.product.lc_z_after | 1.401 -> 0.856 | 100% |

`blank_far.product.sigma_26-100`, which the card says is to be reported, went 1.740 -> 1.064 %. It is worse in 16% of the resamples, so the gate does not count it as better.

**Table 0012 -> 0023** (in brackets: share of resamples in which 0023 is worse)

| metric | blank_near | blank_far |
|---|---|---|
| trees.bias_26-100 (%) | -0.117 -> -0.156 (86%) | -0.592 -> -1.438 (100%) |
| trees.sigma_26-100 (%) | 0.907 -> 0.936 (95%) | 3.318 -> 1.344 (0%) |
| trees.chi2_dof | 1.357 -> 1.390 (100%) | 3.909 -> 3.486 (0%) |
| trees.lc_sigma_good (%) | 1.070 -> 1.085 (81%) | 3.419 -> 1.575 (0%) |
| product.sigma_26-100 (%) | 0.709 -> 0.710 (46%) | 1.740 -> 1.064 (16%) |
| product.chi2_dof | 1.325 -> 1.338 (91%) | 3.458 -> 3.481 (61%) |
| product.shape_tilt (%) | 0.470 -> 0.478 (73%) | 0.943 -> 0.981 (81%) |
| product.shape_line (%) | 0.736 -> 0.735 (49%) | 0.953 -> 0.984 (69%) |
| product.bias_64-73 (%) | -1.176 -> -1.219 (100%) | -2.821 -> -3.183 (100%) |
| product.lc_sigma_good (%) | 0.890 -> 0.893 (53%) | 1.577 -> 1.318 (11%) |
| product.lc_beyond_3 (%) | 1.359 -> 1.398 (70%) | 5.952 -> 6.975 (90%) |
| product_level.sigma_26-100 (%) | 0.353 -> 0.342 (16%) | 1.000 -> 0.735 (2%) |

| crab_new_forward | 0012 -> 0023 |
|---|---|
| trees.chi2_dof | 8.913 -> 9.222 (100%) |
| trees.pair_chi2 | 112.9 -> 113.2 (55%) |
| product.chi2_dof | 8.765 -> 9.494 (100%) |
| product.pair_chi2 | 116.9 -> 118.0 (62%) |

**Oddities**
- **Emulation equals the candidate fit:** the numbers in the card's `mechanism` match `D:/NeuBacH/m2_f22t/logs/fit_all.log` to every printed digit: scatter 1.01 / 1.14 / 1.31 %, chi2 with the level free 92 / 200 / 434, inside an observation 0.47 / 0.64 / 0.65 %, far level -1.80 %. The prototype directory `D:/NeuBacH/m2_forward/fits2/n3` is dated 21:56, the card was registered at 21:57:58, and the candidate fits ran 21:59-22:03. I report this as seen and did not look further.
- **Margin of the failed control:** it failed by 0.009 (0.309 against 0.3).
- **A passing control that is still worse:** `blank_near.trees.chi2_dof` stayed within its allowance but is worse in 100% of the resamples and beyond the slack (0.027).
- **Scorecard run:** exit 0, 301 metrics in 820 s (0012: 755 s, 0022: 813 s). Observation counts and exposures are identical to 0012 in every suite: forward 196 / 199 / 199, near 58 / 61 / 61, far 138, Crab 3 and 9. Tests were 155 passed against 148 in 0012 (155 in 0022).
- **Two sets of times in `m2_f22t`:** this matches the interruption you described. Fits and predictions are 21:58-22:05; every calibration file in `models_live` and `eras/{before,after}/models_live` is 22:46-23:03, so none is left from the first pass. The file set and sizes match `m2_f22w`. `logs/root.log` is empty (59 bytes in `m2_f22w`).
- **Gate exit code:** `gate judge` exits with code 1 on a reject; it raised no error, and wrote `verdict.json` and the ledger line.
- **My own slip:** a stray `python -` (system Python 3.14, idle on stdin, touched no data) ran beside the scorecard for about three minutes before I killed it. The scorecard process was not affected.
- **Log format:** `D:/NeuBacH/runs/0023-csi-step.log` carries a start time, `exit 0` and an end time around the usual scorecard output, which earlier logs do not all have.
