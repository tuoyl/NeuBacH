SEALED RUN 3 - evaluator report. All seven steps ran; none failed, none was skipped. The gate verdict is REJECT (not "cannot judge"), so steps 5 and 6 were run.

Before starting I checked that the user's confirmation of this run is recorded in the last entry of `docs/decisions.md` and at the end of `docs/experiments/sealed-0003-plan.md`.

Reading rules kept: nothing under `D:/NeuBacH/sealed` was listed or opened (the two config paths were only passed to the scorecard); no sealed `scorecard.json` was opened; `page.py` was not run; of the scorecard logs only the last line was read, of `gate.log` only the first three lines; results were read only through `sealed_read.py`, after the verdict.

## Step 1
- `out/harness/sealed-0003` already existed, holding `counts.json` and `recipe.out` from earlier steps; I did not open either.
- `D:/NeuBacH/runs/sealed-0003-trees` and `D:/NeuBacH/runs/sealed-0003-unified` did not exist.

## Steps 2 and 3 - scorecards
| Run | Exit code | Last log line | Wall time |
|---|---|---|---|
| T (trees) | 0 | `191 metrics in 267 s` | 13:01:31 to 13:06:03 |
| U0 (unified) | 0 | `191 metrics in 269 s` | 13:06:13 to 13:10:46 |

## Step 4 - gate, U0 against T
Gate exit code 1. The verdict was copied at once to `out/harness/sealed-0003/verdict_unified_vs_trees.json`. First three lines of `gate.log`:
```
verdict: REJECT
  8 guarded metrics are worse: sealed_forward.trees.bias_102-154, sealed_forward.trees.bias_154-258, sealed_forward.product.bias_102-154, sealed_forward.product.bias_154-258, sealed_forward.product_level.bias_50-64 ...
  no experiment card: nothing was registered to be expected
```

## Step 5 - complete content of pair.txt
Rows read `baseline (T) -> candidate (U0)`.
```
verdict: reject | errors: []
  reason: 8 guarded metrics are worse: sealed_forward.trees.bias_102-154, sealed_forward.trees.bias_154-258, sealed_forward.product.bias_102-154, sealed_forward.product.bias_154-258, sealed_forward.product_level.bias_50-64 ...
  reason: no experiment card: nothing was registered to be expected
worse (8):
  sealed_forward.trees.bias_102-154                       -0.3699 -> -1.62  (worse by 1.25, paired error 0.2041, share worse 1.0)
  sealed_forward.trees.bias_154-258                       0.5319 -> -2.065  (worse by 1.53, paired error 0.3511, share worse 1.0)
  sealed_forward.product.bias_102-154                     -0.3296 -> -1.257  (worse by 0.927, paired error 0.1607, share worse 1.0)
  sealed_forward.product.bias_154-258                     0.06575 -> -0.9687  (worse by 0.903, paired error 0.1702, share worse 1.0)
  sealed_forward.product_level.bias_50-64                 0.06017 -> 0.4476  (worse by 0.387, paired error 0.09, share worse 1.0)
  sealed_forward.product_level.bias_154-258               0.06575 -> -0.9687  (worse by 0.903, paired error 0.1702, share worse 1.0)
  sealed_interleaved.trees.sigma_35-50                    0.8701 -> 1.515  (worse by 0.645, paired error 0.1826, share worse 1.0)
  sealed_interleaved.trees.sigma_73-102                   0.7206 -> 1.34  (worse by 0.619, paired error 0.212, share worse 0.9966666666666667)
better (49):
  sealed_forward.trees.bias_26-100                        -0.7232 -> -0.3087  (worse by -0.414, paired error 0.1459, share worse 0.0)
  sealed_forward.trees.sigma_27-35                        1.361 -> 1.035  (worse by -0.326, paired error 0.1613, share worse 0.02)
  sealed_forward.trees.bias_35-50                         -1.091 -> 0.3504  (worse by -0.741, paired error 0.231, share worse 0.0)
  sealed_forward.trees.bias_64-73                         -4.205 -> -0.4903  (worse by -3.71, paired error 0.1193, share worse 0.0)
  sealed_forward.trees.sigma_64-73                        1.449 -> 1.244  (worse by -0.205, paired error 0.0941, share worse 0.02)
  sealed_forward.trees.bias_73-102                        -1.499 -> -0.8683  (worse by -0.631, paired error 0.1598, share worse 0.0)
  sealed_forward.trees.sigma_102-154                      1.469 -> 0.9326  (worse by -0.537, paired error 0.162, share worse 0.0033333333333333335)
  sealed_forward.trees.sigma_154-258                      1.814 -> 1.149  (worse by -0.664, paired error 0.1826, share worse 0.0)
  sealed_forward.trees.shape_line                         1.611 -> 1.012  (worse by -0.598, paired error 0.126, share worse 0.0)
  sealed_forward.trees.shape_tilt                         1.22 -> 0.5586  (worse by -0.662, paired error 0.1425, share worse 0.0)
  sealed_forward.trees.chi2_dof                           2.024 -> 1.342  (worse by -0.682, paired error 0.08, share worse 0.0)
  sealed_forward.trees.chi2_tail                          75 -> 25  (worse by -50, paired error 8.7515, share worse 0.0)
  sealed_forward.product.batch_26-100                     0.7883 -> 0.4182  (worse by -0.37, paired error 0.1263, share worse 0.0)
  sealed_forward.product.batch_64-73                      1.071 -> 0.6068  (worse by -0.465, paired error 0.2118, share worse 0.006666666666666667)
  sealed_forward.product.bias_26-100                      -0.6267 -> -0.3196  (worse by -0.307, paired error 0.1279, share worse 0.0033333333333333335)
  sealed_forward.product.sigma_26-100                     0.943 -> 0.6638  (worse by -0.279, paired error 0.1129, share worse 0.01)
  sealed_forward.product.sigma_27-35                      1.358 -> 0.8011  (worse by -0.557, paired error 0.1676, share worse 0.0)
  sealed_forward.product.bias_35-50                       -0.7945 -> 0.2696  (worse by -0.525, paired error 0.1871, share worse 0.0)
  sealed_forward.product.sigma_35-50                      1.166 -> 0.7711  (worse by -0.395, paired error 0.1498, share worse 0.006666666666666667)
  sealed_forward.product.bias_64-73                       -3.168 -> -0.284  (worse by -2.88, paired error 0.1843, share worse 0.0)
  sealed_forward.product.sigma_64-73                      1.843 -> 1.03  (worse by -0.813, paired error 0.1607, share worse 0.0)
  sealed_forward.product.bias_73-102                      -1.145 -> -0.7693  (worse by -0.376, paired error 0.1378, share worse 0.0)
  sealed_forward.product.sigma_154-258                    1.27 -> 1.001  (worse by -0.269, paired error 0.1275, share worse 0.023333333333333334)
  sealed_forward.product.shape_line                       1.535 -> 0.7666  (worse by -0.769, paired error 0.1417, share worse 0.0)
  sealed_forward.product.shape_tilt                       1.295 -> 0.5836  (worse by -0.711, paired error 0.1456, share worse 0.0)
  sealed_forward.product.chi2_dof                         1.96 -> 1.368  (worse by -0.591, paired error 0.0822, share worse 0.0)
  sealed_forward.product.chi2_tail                        68.85 -> 19.67  (worse by -49.2, paired error 7.2678, share worse 0.0)
  sealed_forward.product_level.batch_64-73                1.032 -> 0.5593  (worse by -0.473, paired error 0.2452, share worse 0.016666666666666666)
  sealed_forward.product_level.bias_26-100                -0.6186 -> 0.2959  (worse by -0.323, paired error 0.1247, share worse 0.0033333333333333335)
  sealed_forward.product_level.sigma_26-100               0.9053 -> 0.6079  (worse by -0.297, paired error 0.1033, share worse 0.006666666666666667)
  sealed_forward.product_level.sigma_27-35                1.386 -> 0.8313  (worse by -0.554, paired error 0.1597, share worse 0.0)
  sealed_forward.product_level.sigma_35-50                1.19 -> 0.8443  (worse by -0.346, paired error 0.1533, share worse 0.016666666666666666)
  sealed_forward.product_level.bias_64-73                 -3.166 -> 0.068  (worse by -3.1, paired error 0.2501, share worse 0.0)
  sealed_forward.product_level.sigma_64-73                1.879 -> 0.9567  (worse by -0.922, paired error 0.1683, share worse 0.0)
  sealed_forward.product_level.bias_73-102                -1.135 -> -0.1494  (worse by -0.986, paired error 0.1265, share worse 0.0)
  sealed_forward.product_level.sigma_154-258              1.27 -> 1.001  (worse by -0.269, paired error 0.1275, share worse 0.023333333333333334)
  sealed_forward.product_level.shape_line                 1.408 -> 0.8517  (worse by -0.557, paired error 0.1326, share worse 0.0)
  sealed_forward.product_level.shape_tilt                 1.276 -> 0.5804  (worse by -0.696, paired error 0.1482, share worse 0.0)
  sealed_forward.product_level.chi2_dof                   1.954 -> 1.3  (worse by -0.654, paired error 0.08, share worse 0.0)
  sealed_forward.product_level.chi2_tail                  70.49 -> 14.75  (worse by -55.7, paired error 7.1356, share worse 0.0)
  sealed_forward.product_level.lc_sigma_good              1.191 -> 0.9246  (worse by -0.266, paired error 0.1074, share worse 0.01)
  sealed_forward.product_level.lc_z_added                 1.517 -> 1.163  (worse by -0.354, paired error 0.1107, share worse 0.0033333333333333335)
  sealed_forward.product_level.lc_beyond_3                3.352 -> 1.881  (worse by -1.47, paired error 0.6684, share worse 0.013333333333333334)
  sealed_interleaved.product.sigma_27-35                  1.587 -> 1.111  (worse by -0.476, paired error 0.2167, share worse 0.013333333333333334)
  sealed_interleaved.product.sigma_50-64                  1.055 -> 0.7401  (worse by -0.315, paired error 0.1311, share worse 0.016666666666666666)
  sealed_interleaved.product.sigma_154-258                1.582 -> 0.9329  (worse by -0.649, paired error 0.3023, share worse 0.016666666666666666)
  sealed_interleaved.product.shape_line                   0.9752 -> 0.6776  (worse by -0.298, paired error 0.1167, share worse 0.01)
  sealed_interleaved.product_level.sigma_64-73            0.8473 -> 0.5766  (worse by -0.271, paired error 0.1355, share worse 0.02)
  sealed_interleaved.product_level.sigma_154-258          1.582 -> 0.9329  (worse by -0.649, paired error 0.3023, share worse 0.016666666666666666)
main rows:
  sealed_forward.product.sigma_26-100           0.943 -> 0.6638  worse by -0.279 +/- 0.113; smallest worsening that would be flagged 0.263; flagged: False
  sealed_forward.product.chi2_dof               1.96 -> 1.368  worse by -0.591 +/- 0.0822; smallest worsening that would be flagged 0.191; flagged: False
  sealed_forward.product.sigma_64-73            1.843 -> 1.03  worse by -0.813 +/- 0.161; smallest worsening that would be flagged 0.374; flagged: False
  sealed_interleaved.product.sigma_26-100       1.019 -> 0.8036  worse by -0.215 +/- 0.142; smallest worsening that would be flagged 0.33; flagged: False
  sealed_interleaved.product.chi2_dof           1.067 -> 1.098  worse by 0.0312 +/- 0.0758; smallest worsening that would be flagged 0.177; flagged: False
  sealed_interleaved.product.sigma_64-73        0.8475 -> 0.6936  worse by -0.154 +/- 0.134; smallest worsening that would be flagged 0.313; flagged: False
```

## Step 6 - default product rows (`*.product.*`), in full

### U0 against T (`card_U0_vs_T.txt`; first column U0, second column T)
```
runs: D:/NeuBacH/runs/sealed-0003-unified D:/NeuBacH/runs/sealed-0003-trees
sealed_forward.product.batch_26-100                     0.4182 +/- 0.099 (n 61)        0.7883 +/- 0.1 (n 61)
sealed_forward.product.batch_64-73                      0.6068 +/- 0.093 (n 61)        1.071 +/- 0.19 (n 61)
sealed_forward.product.bias_26-100                      -0.3196 +/- 0.087 (n 61)       -0.6267 +/- 0.1 (n 61)
sealed_forward.product.sigma_26-100                     0.6638 +/- 0.069 (n 61)        0.943 +/- 0.1 (n 61)
sealed_forward.product.bias_27-35                       -0.5313 +/- 0.11 (n 61)        0.3987 +/- 0.17 (n 61)
sealed_forward.product.sigma_27-35                      0.8011 +/- 0.098 (n 61)        1.358 +/- 0.14 (n 61)
sealed_forward.product.bias_35-50                       0.2696 +/- 0.11 (n 61)         -0.7945 +/- 0.13 (n 61)
sealed_forward.product.sigma_35-50                      0.7711 +/- 0.069 (n 61)        1.166 +/- 0.13 (n 61)
sealed_forward.product.bias_50-64                       -0.1833 +/- 0.095 (n 61)       0.04998 +/- 0.1 (n 61)
sealed_forward.product.sigma_50-64                      0.8299 +/- 0.085 (n 61)        0.903 +/- 0.13 (n 61)
sealed_forward.product.bias_64-73                       -0.284 +/- 0.13 (n 61)         -3.168 +/- 0.2 (n 61)
sealed_forward.product.sigma_64-73                      1.03 +/- 0.093 (n 61)          1.843 +/- 0.15 (n 61)
sealed_forward.product.bias_73-102                      -0.7693 +/- 0.1 (n 61)         -1.145 +/- 0.12 (n 61)
sealed_forward.product.sigma_73-102                     0.697 +/- 0.068 (n 61)         0.8473 +/- 0.098 (n 61)
sealed_forward.product.bias_102-154                     -1.257 +/- 0.1 (n 61)          -0.3296 +/- 0.15 (n 61)
sealed_forward.product.sigma_102-154                    0.7937 +/- 0.095 (n 61)        1.043 +/- 0.092 (n 61)
sealed_forward.product.bias_154-258                     -0.9687 +/- 0.13 (n 61)        0.06575 +/- 0.16 (n 61)
sealed_forward.product.sigma_154-258                    1.001 +/- 0.095 (n 61)         1.27 +/- 0.11 (n 61)
sealed_forward.product.shape_line                       0.7666 +/- 0.056 (n 61)        1.535 +/- 0.15 (n 61)
sealed_forward.product.shape_tilt                       0.5836 +/- 0.059 (n 61)        1.295 +/- 0.13 (n 61)
sealed_forward.product.chi2_dof                         1.368 +/- 0.045 (n 61)         1.96 +/- 0.077 (n 61)
sealed_forward.product.chi2_tail                        19.67 +/- 5.1 (n 61)           68.85 +/- 6.1 (n 61)
sealed_forward.product.lc_z_good                        1.187 +/- 0.08 (n 61)          1.236 +/- 0.057 (n 61)
sealed_forward.product.lc_sigma_good                    0.9987 +/- 0.095 (n 61)        1.152 +/- 0.059 (n 61)
sealed_forward.product.lc_z_added                       1.081 +/- 0.088 (n 61)         1.296 +/- 0.064 (n 61)
sealed_forward.product.lc_sigma_added                   1.168 +/- 0.11 (n 61)          1.164 +/- 0.083 (n 61)
sealed_forward.product.lc_z_after                       0.7752 +/- 0.061 (n 61)        1.173 +/- 0.13 (n 61)
sealed_forward.product.lc_sigma_after                   0.9821 +/- 0.11 (n 61)         1.063 +/- 0.15 (n 61)
sealed_forward.product.lc_beyond_3                      2.044 +/- 0.57 (n 61)          3.434 +/- 1.1 (n 61)
sealed_forward.product.time_ratio                       1.917 +/- 0.1 (n 61)           1.917 +/- 0.1 (n 61)
sealed_forward.product.occulted                         68.85 +/- 5.6 (n 61)           68.85 +/- 5.6 (n 61)
sealed_forward.product.outside                          0 (n 61)                       0 (n 61)
sealed_forward.product.flagged                          44.26 +/- 6.2 (n 61)           42.62 +/- 6.1 (n 61)
sealed_interleaved.product.batch_26-100                 0.6397 +/- 0.11 (n 30)         0.6464 +/- 0.16 (n 30)
sealed_interleaved.product.batch_64-73                  0.5722 +/- 0.12 (n 30)         0.3528 +/- 0.14 (n 30)
sealed_interleaved.product.bias_26-100                  -0.1558 +/- 0.16 (n 30)        -0.08641 +/- 0.24 (n 30)
sealed_interleaved.product.sigma_26-100                 0.8036 +/- 0.082 (n 30)        1.019 +/- 0.16 (n 30)
sealed_interleaved.product.bias_27-35                   -0.2604 +/- 0.23 (n 30)        0.1137 +/- 0.37 (n 30)
sealed_interleaved.product.sigma_27-35                  1.111 +/- 0.11 (n 30)          1.587 +/- 0.22 (n 30)
sealed_interleaved.product.bias_35-50                   -0.07967 +/- 0.2 (n 30)        0.04691 +/- 0.22 (n 30)
sealed_interleaved.product.sigma_35-50                  1.018 +/- 0.086 (n 30)         1.025 +/- 0.13 (n 30)
sealed_interleaved.product.bias_50-64                   -0.1103 +/- 0.15 (n 30)        -0.2258 +/- 0.27 (n 30)
sealed_interleaved.product.sigma_50-64                  0.7401 +/- 0.088 (n 30)        1.055 +/- 0.16 (n 30)
sealed_interleaved.product.bias_64-73                   -0.09789 +/- 0.13 (n 30)       -0.2091 +/- 0.15 (n 30)
sealed_interleaved.product.sigma_64-73                  0.6936 +/- 0.075 (n 30)        0.8475 +/- 0.11 (n 30)
sealed_interleaved.product.bias_73-102                  -0.1726 +/- 0.17 (n 30)        -0.2192 +/- 0.19 (n 30)
sealed_interleaved.product.sigma_73-102                 0.8207 +/- 0.088 (n 30)        0.8544 +/- 0.13 (n 30)
sealed_interleaved.product.bias_102-154                 -0.1563 +/- 0.2 (n 30)         -0.04752 +/- 0.29 (n 30)
sealed_interleaved.product.sigma_102-154                1.155 +/- 0.17 (n 30)          1.235 +/- 0.19 (n 30)
sealed_interleaved.product.bias_154-258                 -0.1679 +/- 0.18 (n 30)        -0.108 +/- 0.4 (n 30)
sealed_interleaved.product.sigma_154-258                0.9329 +/- 0.13 (n 30)         1.582 +/- 0.26 (n 30)
sealed_interleaved.product.shape_line                   0.6776 +/- 0.1 (n 30)          0.9752 +/- 0.12 (n 30)
sealed_interleaved.product.shape_tilt                   0.6541 +/- 0.11 (n 30)         0.6957 +/- 0.093 (n 30)
sealed_interleaved.product.chi2_dof                     1.098 +/- 0.083 (n 30)         1.067 +/- 0.056 (n 30)
sealed_interleaved.product.chi2_tail                    13.33 +/- 6.4 (n 30)           3.333 +/- 3.3 (n 30)
sealed_interleaved.product.lc_z_good                    1.247 +/- 0.093 (n 30)         1.079 +/- 0.1 (n 30)
sealed_interleaved.product.lc_sigma_good                1.043 +/- 0.098 (n 30)         1.03 +/- 0.13 (n 30)
sealed_interleaved.product.lc_z_added                   1.117 +/- 0.076 (n 30)         1.383 +/- 0.19 (n 30)
sealed_interleaved.product.lc_sigma_added               1.268 +/- 0.096 (n 30)         1.433 +/- 0.2 (n 30)
sealed_interleaved.product.lc_z_after                   0.8758 +/- 0.1 (n 30)          1.06 +/- 0.18 (n 30)
sealed_interleaved.product.lc_sigma_after               1.219 +/- 0.2 (n 30)           1.226 +/- 0.27 (n 30)
sealed_interleaved.product.lc_beyond_3                  2.747 +/- 0.72 (n 30)          3.925 +/- 1.9 (n 30)
sealed_interleaved.product.time_ratio                   1.925 +/- 0.14 (n 30)          1.924 +/- 0.14 (n 30)
sealed_interleaved.product.occulted                     70 +/- 7.7 (n 30)              70 +/- 7.7 (n 30)
sealed_interleaved.product.outside                      3.333 +/- 3.4 (n 30)           0 (n 30)
sealed_interleaved.product.flagged                      60 +/- 9.1 (n 30)              46.67 +/- 9.1 (n 30)
```

### T against sealed run 1 (`card_T_vs_run1.txt`; first column T, second column run 1)
```
runs: D:/NeuBacH/runs/sealed-0003-trees D:/NeuBacH/runs/sealed-0001-baseline
sealed_forward.product.batch_26-100                     0.7883 +/- 0.1 (n 61)          -
sealed_forward.product.batch_64-73                      1.071 +/- 0.19 (n 61)          -
sealed_forward.product.bias_26-100                      -0.6267 +/- 0.1 (n 61)         -0.652 +/- 0.1 (n 61)
sealed_forward.product.sigma_26-100                     0.943 +/- 0.1 (n 61)           0.9538 +/- 0.11 (n 61)
sealed_forward.product.bias_27-35                       0.3987 +/- 0.17 (n 61)         0.3741 +/- 0.18 (n 61)
sealed_forward.product.sigma_27-35                      1.358 +/- 0.14 (n 61)          1.378 +/- 0.14 (n 61)
sealed_forward.product.bias_35-50                       -0.7945 +/- 0.13 (n 61)        -0.8201 +/- 0.13 (n 61)
sealed_forward.product.sigma_35-50                      1.166 +/- 0.13 (n 61)          1.176 +/- 0.13 (n 61)
sealed_forward.product.bias_50-64                       0.04998 +/- 0.1 (n 61)         0.02983 +/- 0.098 (n 61)
sealed_forward.product.sigma_50-64                      0.903 +/- 0.13 (n 61)          0.895 +/- 0.13 (n 61)
sealed_forward.product.bias_64-73                       -3.168 +/- 0.2 (n 61)          -3.197 +/- 0.2 (n 61)
sealed_forward.product.sigma_64-73                      1.843 +/- 0.15 (n 61)          1.864 +/- 0.16 (n 61)
sealed_forward.product.bias_73-102                      -1.145 +/- 0.12 (n 61)         -1.176 +/- 0.12 (n 61)
sealed_forward.product.sigma_73-102                     0.8473 +/- 0.098 (n 61)        0.8426 +/- 0.1 (n 61)
sealed_forward.product.bias_102-154                     -0.3296 +/- 0.15 (n 61)        -0.3463 +/- 0.14 (n 61)
sealed_forward.product.sigma_102-154                    1.043 +/- 0.092 (n 61)         1.036 +/- 0.093 (n 61)
sealed_forward.product.bias_154-258                     0.06575 +/- 0.16 (n 61)        0.06246 +/- 0.16 (n 61)
sealed_forward.product.sigma_154-258                    1.27 +/- 0.11 (n 61)           1.267 +/- 0.11 (n 61)
sealed_forward.product.shape_line                       1.535 +/- 0.15 (n 61)          1.553 +/- 0.15 (n 61)
sealed_forward.product.shape_tilt                       1.295 +/- 0.13 (n 61)          1.299 +/- 0.13 (n 61)
sealed_forward.product.chi2_dof                         1.96 +/- 0.077 (n 61)          1.965 +/- 0.077 (n 61)
sealed_forward.product.chi2_tail                        68.85 +/- 6.1 (n 61)           68.85 +/- 6.1 (n 61)
sealed_forward.product.lc_z_good                        1.236 +/- 0.057 (n 61)         1.483 +/- 0.21 (n 61)
sealed_forward.product.lc_sigma_good                    1.152 +/- 0.059 (n 61)         1.406 +/- 0.22 (n 61)
sealed_forward.product.lc_z_added                       1.296 +/- 0.064 (n 61)         1.3 +/- 0.063 (n 61)
sealed_forward.product.lc_sigma_added                   1.164 +/- 0.083 (n 61)         1.18 +/- 0.082 (n 61)
sealed_forward.product.lc_z_after                       1.173 +/- 0.13 (n 61)          1.183 +/- 0.13 (n 61)
sealed_forward.product.lc_sigma_after                   1.063 +/- 0.15 (n 61)          1.078 +/- 0.15 (n 61)
sealed_forward.product.lc_beyond_3                      3.434 +/- 1.1 (n 61)           3.59 +/- 1.1 (n 61)
sealed_forward.product.time_ratio                       1.917 +/- 0.1 (n 61)           1.918 +/- 0.1 (n 61)
sealed_forward.product.occulted                         68.85 +/- 5.6 (n 61)           68.85 +/- 5.6 (n 61)
sealed_forward.product.outside                          0 (n 61)                       0 (n 61)
sealed_forward.product.flagged                          42.62 +/- 6.1 (n 61)           34.43 +/- 5.9 (n 61)
sealed_interleaved.product.batch_26-100                 0.6464 +/- 0.16 (n 30)         -
sealed_interleaved.product.batch_64-73                  0.3528 +/- 0.14 (n 30)         -
sealed_interleaved.product.bias_26-100                  -0.08641 +/- 0.24 (n 30)       -0.09233 +/- 0.24 (n 30)
sealed_interleaved.product.sigma_26-100                 1.019 +/- 0.16 (n 30)          1.026 +/- 0.16 (n 30)
sealed_interleaved.product.bias_27-35                   0.1137 +/- 0.37 (n 30)         0.1266 +/- 0.37 (n 30)
sealed_interleaved.product.sigma_27-35                  1.587 +/- 0.22 (n 30)          1.599 +/- 0.23 (n 30)
sealed_interleaved.product.bias_35-50                   0.04691 +/- 0.22 (n 30)        0.03598 +/- 0.22 (n 30)
sealed_interleaved.product.sigma_35-50                  1.025 +/- 0.13 (n 30)          1.041 +/- 0.14 (n 30)
sealed_interleaved.product.bias_50-64                   -0.2258 +/- 0.27 (n 30)        -0.2321 +/- 0.27 (n 30)
sealed_interleaved.product.sigma_50-64                  1.055 +/- 0.16 (n 30)          1.054 +/- 0.16 (n 30)
sealed_interleaved.product.bias_64-73                   -0.2091 +/- 0.15 (n 30)        -0.2402 +/- 0.15 (n 30)
sealed_interleaved.product.sigma_64-73                  0.8475 +/- 0.11 (n 30)         0.839 +/- 0.12 (n 30)
sealed_interleaved.product.bias_73-102                  -0.2192 +/- 0.19 (n 30)        -0.23 +/- 0.19 (n 30)
sealed_interleaved.product.sigma_73-102                 0.8544 +/- 0.13 (n 30)         0.8594 +/- 0.13 (n 30)
sealed_interleaved.product.bias_102-154                 -0.04752 +/- 0.29 (n 30)       -0.04549 +/- 0.29 (n 30)
sealed_interleaved.product.sigma_102-154                1.235 +/- 0.19 (n 30)          1.235 +/- 0.19 (n 30)
sealed_interleaved.product.bias_154-258                 -0.108 +/- 0.4 (n 30)          -0.1057 +/- 0.4 (n 30)
sealed_interleaved.product.sigma_154-258                1.582 +/- 0.26 (n 30)          1.584 +/- 0.26 (n 30)
sealed_interleaved.product.shape_line                   0.9752 +/- 0.12 (n 30)         0.9601 +/- 0.12 (n 30)
sealed_interleaved.product.shape_tilt                   0.6957 +/- 0.093 (n 30)        0.6954 +/- 0.093 (n 30)
sealed_interleaved.product.chi2_dof                     1.067 +/- 0.056 (n 30)         1.066 +/- 0.056 (n 30)
sealed_interleaved.product.chi2_tail                    3.333 +/- 3.3 (n 30)           3.333 +/- 3.3 (n 30)
sealed_interleaved.product.lc_z_good                    1.079 +/- 0.1 (n 30)           1.083 +/- 0.11 (n 30)
sealed_interleaved.product.lc_sigma_good                1.03 +/- 0.13 (n 30)           1.036 +/- 0.13 (n 30)
sealed_interleaved.product.lc_z_added                   1.383 +/- 0.19 (n 30)          1.393 +/- 0.2 (n 30)
sealed_interleaved.product.lc_sigma_added               1.433 +/- 0.2 (n 30)           1.446 +/- 0.2 (n 30)
sealed_interleaved.product.lc_z_after                   1.06 +/- 0.18 (n 30)           1.052 +/- 0.19 (n 30)
sealed_interleaved.product.lc_sigma_after               1.226 +/- 0.27 (n 30)          1.221 +/- 0.28 (n 30)
sealed_interleaved.product.lc_beyond_3                  3.925 +/- 1.9 (n 30)           3.997 +/- 2 (n 30)
sealed_interleaved.product.time_ratio                   1.924 +/- 0.14 (n 30)          1.925 +/- 0.14 (n 30)
sealed_interleaved.product.occulted                     70 +/- 7.7 (n 30)              70 +/- 7.7 (n 30)
sealed_interleaved.product.outside                      0 (n 30)                       0 (n 30)
sealed_interleaved.product.flagged                      46.67 +/- 9.1 (n 30)           36.67 +/- 8.7 (n 30)
```

## Step 7
- **`git rev-parse HEAD`:** `1fc314b1408d3b40964eb0d2e8efb363c5f44fe8`
- **`git status --short -- src scripts`:** empty, before the first scorecard and after the last step.
- **Extra check (addendum 5, item 7):** `git diff --stat e4f9d8c HEAD -- src scripts/m2 scripts/cross_year` is empty.
- **Last two lines of `harness/sealed_log.jsonl`:**
```
{"when": "2026-12-10T13:06:02", "suites": ["sealed_forward", "sealed_interleaved"], "name": "sealed run 3, T: the baseline trees (0007; trees of D:/NeuBacH/y17_25r, calibrations by era) on the sealed blank sky, inputs rebuilt by scripts/m2/recipes/new_observations.sh (gain trend with the development peaks)", "run": "D:\\NeuBacH\\runs\\sealed-0003-trees", "code": "5f86bfc366cc1f3d16c141f5", "models": "494dc73a3fd9511e63465cc1"}
{"when": "2026-12-10T13:10:45", "suites": ["sealed_forward", "sealed_interleaved"], "name": "sealed run 3, U0: the reference of the unified model (0050, fits all of E:/NeuBacH/m2_allm1, four seeds, no line term) on the sealed blank sky, inputs rebuilt by scripts/m2/recipes/new_observations.sh (gain trend with the development peaks)", "run": "D:\\NeuBacH\\runs\\sealed-0003-unified", "code": "5f86bfc366cc1f3d16c141f5", "models": "8ae78090e2f76e36a9573764"}
```

## Things seen while running (no interpretation)
- **Speed:** each scorecard took about 4.5 minutes (267 s and 269 s), below the 10 to 30 minutes announced.
- **Observation counts:** `sealed_forward` has n 61 and `sealed_interleaved` n 30, in T, in U0 and in run 1 alike. How many observations the pairing `without` excluded per suite is not printed by any command I ran.
- **Missing rows in run 1:** `batch_26-100` and `batch_64-73` show "-" (those metrics were added later).
- **Working tree:** it was clean before the first scorecard. At the end `git status --short` shows `M harness/sealed_log.jsonl` (the two lines the scorecards wrote) and `M docs/reviews/2026-12-10-mentor-6.md`. I did not touch the review file; it was changed by something else during the run.
- **Ledger:** the gate was run without `--card` and without `--ledger`, as instructed, so `docs/experiments/LEDGER.md` has no entry from this run.
- **Standards met:** not reported. `sealed_read.py` does not print that count, and I did not open `verdict.json` directly.
- **Evaluator steps not applicable:** the card registration check and the candidate-configuration check were not done, because there is no card and the configurations live under the sealed directory.
- **No commits** were made.

## Files
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\pair.txt
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\pair.json
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\verdict_unified_vs_trees.json
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\card_U0_vs_T.txt
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\card_T_vs_run1.txt
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\gate.log
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\card_trees.log
- C:\Users\youli\Documents\Work\NeuBacH\out\harness\sealed-0003\card_unified.log
- D:\NeuBacH\runs\sealed-0003-trees
- D:\NeuBacH\runs\sealed-0003-unified
