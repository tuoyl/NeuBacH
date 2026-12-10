EVALUATOR REPORT 0033

## Verdict (verbatim from the gate)

`verdict: ACCEPT` — in `verdict.json`: `"verdict": "accept"`, `"errors": []`, `"reasons": []` (when 2026-12-04T15:53:16). Gate better: 79, gate worse: 0. The ledger line was written: target `blank_far.trees.bias_26-100 met (+0.702)`.

Standards: the candidate meets 1 of 16 (`tests.failed` only). The other 15 are "missing": they are defined on suites `blank`, `crab_tested`, `crab_after`, which this forward config does not have. `verdict.json` gives no count for the baseline; its scorecard has the same suites, so the same 15 are missing there (the 0032 verdict against the same baseline also gave 1 of 16).

## Target (verdict.json)

| metric | baseline | candidate | change | asked | share better | z | met |
|---|---|---|---|---|---|---|---|
| blank_far.trees.bias_26-100 | -1.236 | -0.5341 | 0.7018 | 0.3 | 1.0 | 30.77 | yes |

## Controls (verdict.json)

| metric | baseline | candidate | moved | allowed | ok |
|---|---|---|---|---|---|
| blank_far.trees.sigma_26-100 | 0.9813 | 0.9073 | 0.0740 | 0.1 | yes |
| blank_far.trees.shape_tilt | 0.9827 | 0.9922 | 0.0095 | 0.08 | yes |
| blank_far.product.sigma_26-100 | 0.9128 | 0.8491 | 0.0638 | 0.1 | yes |
| blank_far.product.bias_26-100 | -0.7199 | -0.2911 | 0.4288 | 0.5 | yes |
| blank_near.trees.bias_26-100 | -0.09306 | 0.1463 | 0.2394 | 0.35 | yes |
| blank_near.trees.sigma_26-100 | 0.8986 | 0.8956 | 0.0030 | 0.06 | yes |
| blank_forward.product.time_ratio | 1.979 | 1.979 | 0.000023 | 0.01 | yes |
| blank_forward.raw.earth_step_pred | -0.8111 | -0.8446 | 0.0335 | 0.3 | yes |
| crab_new_forward.trees.pair_chi2 | 117.3 | 117.0 | 0.296 | 5.0 | yes |
| crab_new_forward.product.pair_chi2 | 112.2 | 115.7 | 3.480 | 5.0 | yes |
| crab_new_forward.product.index_scatter | 0.004521 | 0.004379 | 0.000142 | 0.0004 | yes |

Two controls used most of their allowance: `blank_far.product.bias_26-100` (0.429 of 0.5) and `crab_new_forward.product.pair_chi2` (3.48 of 5.0).

## Bias and sigma per band, % (baseline -> candidate)

**blank_near**

| band | trees bias | trees sigma | product bias | product sigma |
|---|---|---|---|---|
| 26-100 | -0.09306 -> 0.1463 | 0.8986 -> 0.8956 | 0.01569 -> 0.1775 | 0.6856 -> 0.6776 |
| 27-35 | 0.3376 -> 0.5805 | 1.374 -> 1.387 | 0.3964 -> 0.5536 | 0.9791 -> 0.9823 |
| 35-50 | -1.342 -> -0.9431 | 0.9051 -> 0.8733 | -0.6927 -> -0.4372 | 0.8922 -> 0.8525 |
| 50-64 | 1.033 -> 1.182 | 0.9574 -> 0.9675 | 0.6149 -> 0.7265 | 0.7360 -> 0.7463 |
| 64-73 | -1.266 -> -1.186 | 0.8704 -> 0.8447 | -1.032 -> -0.9687 | 0.6947 -> 0.6729 |
| 73-102 | -0.3732 -> 0.01916 | 0.8979 -> 0.8743 | 0.01584 -> 0.2779 | 0.7386 -> 0.7131 |
| 102-154 | 0.5343 -> 0.8692 | 1.096 -> 1.098 | 0.5687 -> 0.7795 | 0.9098 -> 0.9130 |
| 154-258 | 1.192 -> 1.428 | 1.583 -> 1.591 | 1.019 -> 1.122 | 1.298 -> 1.320 |

**blank_far**

| band | trees bias | trees sigma | product bias | product sigma |
|---|---|---|---|---|
| 26-100 | -1.236 -> -0.5341 | 0.9813 -> 0.9073 | -0.7199 -> -0.2911 | 0.9128 -> 0.8491 |
| 27-35 | 0.1267 -> 0.8936 | 1.472 -> 1.491 | 0.3702 -> 0.8138 | 1.280 -> 1.295 |
| 35-50 | -3.149 -> -2.014 | 1.246 -> 1.032 | -1.713 -> -1.021 | 1.311 -> 1.115 |
| 50-64 | 0.4072 -> 0.8348 | 1.071 -> 1.086 | 0.07217 -> 0.3524 | 0.8270 -> 0.8744 |
| 64-73 | -3.830 -> -3.537 | 1.217 -> 1.125 | -2.849 -> -2.678 | 1.142 -> 1.037 |
| 73-102 | -2.019 -> -0.9656 | 1.084 -> 0.9009 | -1.013 -> -0.3516 | 1.053 -> 0.9332 |
| 102-154 | -0.4324 -> 0.4484 | 1.188 -> 1.139 | 0.03059 -> 0.5530 | 0.9896 -> 1.034 |
| 154-258 | -0.1449 -> 0.4973 | 1.491 -> 1.436 | 0.4191 -> 0.6762 | 1.093 -> 1.142 |

**blank_forward**

| band | trees bias | trees sigma | product bias | product sigma |
|---|---|---|---|---|
| 26-100 | -0.8622 -> -0.3109 | 1.077 -> 0.9426 | -0.4755 -> -0.1351 | 0.8975 -> 0.8161 |
| 27-35 | 0.1971 -> 0.7888 | 1.441 -> 1.473 | 0.3790 -> 0.7257 | 1.195 -> 1.224 |
| 35-50 | -2.556 -> -1.661 | 1.417 -> 1.091 | -1.372 -> -0.8253 | 1.266 -> 1.060 |
| 50-64 | 0.6088 -> 0.9470 | 1.069 -> 1.057 | 0.2497 -> 0.4749 | 0.8245 -> 0.8446 |
| 64-73 | -2.992 -> -2.768 | 1.627 -> 1.501 | -2.246 -> -2.110 | 1.325 -> 1.230 |
| 73-102 | -1.487 -> -0.6460 | 1.270 -> 0.9887 | -0.6743 -> -0.1438 | 1.072 -> 0.9124 |
| 102-154 | -0.1186 -> 0.5855 | 1.236 -> 1.137 | 0.2084 -> 0.6280 | 0.9876 -> 0.9980 |
| 154-258 | 0.2946 -> 0.8043 | 1.629 -> 1.534 | 0.6197 -> 0.8256 | 1.181 -> 1.208 |

## Crab metrics (verdict.json; baseline -> candidate; sw / sb = share of resamples worse / better)

**crab_forward (3 observations)**

| metric | trees | product |
|---|---|---|
| chi2_dof | 9.733 -> 9.707 (sb 0.843) | 7.757 -> 8.025 (sw 0.717) |
| chi2_worst | 17.38 -> 17.43 (sw 0.717) | 13.50 -> 14.36 (sw 0.717) |
| flux_scatter % | 0.6431 -> 0.5693 (sb 0.744) | 0.6667 -> 0.6558 (sb 0.744) |
| index | 2.104 -> 2.104 | 2.108 -> 2.108 |
| index_scatter | 0.0009396 -> 0.0009999 (sw 0.493) | 0.005764 -> 0.005614 (sb 1.0) |
| lc_beyond_3 % | 0 -> 0 | 0.1299 -> 0.1299 |
| lc_chi2_bin | 0.9925 -> 0.9926 | 1.110 -> 1.109 |
| line_mean % | -4.199 -> -4.251 | -2.957 -> -3.066 |
| line_scatter % | 1.642 -> 1.649 (sw 1.0) | 1.064 -> 1.150 (sw 1.0) |
| pair_chi2 | 247.3 -> 245.8 (sb 0.732) | 265.3 -> 311.0 (sw 0.744, z 1.45) |
| time_ratio | - | 2.123 -> 2.123 |
| raw.earth_step_pred % | 0.2108 -> 0.2139 (sw 1.0) | |

**crab_new_forward (9 observations)**

| metric | trees | product |
|---|---|---|
| chi2_dof | 9.988 -> 9.860 (sb 1.0, z -4.84) | 9.138 -> 9.213 (sw 0.94) |
| chi2_worst | 14.94 -> 14.91 (sb 1.0) | 13.64 -> 13.86 (sw 0.997, z 5.80) |
| flux_scatter % | 0.7162 -> 0.6903 (sb 0.933) | 0.7761 -> 0.7475 (sb 0.997) |
| index | 2.105 -> 2.105 | 2.111 -> 2.110 |
| index_scatter | 0.002442 -> 0.002403 (sb 0.736) | 0.004521 -> 0.004379 (sb 0.963) |
| lc_beyond_3 % | 0.3487 -> 0.3487 | 0.4675 -> 0.4675 |
| lc_chi2_bin | 1.264 -> 1.274 (sw 0.843) | 1.306 -> 1.314 (sw 0.963) |
| line_mean % | -4.643 -> -4.689 | -3.232 -> -3.291 |
| line_scatter % | 0.9901 -> 0.9879 (sb 0.72) | 0.4896 -> 0.5092 (sw 0.963) |
| pair_chi2 | 117.3 -> 117.0 | 112.2 -> 115.7 (sw 0.877) |
| time_ratio | - | 2.083 -> 2.083 (sw 1.0, z 1.03) |
| raw.earth_step_pred % | 1.411 -> 1.443 (sw 0.957) | |

## Metrics not in the card with share >= 0.99

The gate's own `worse` list is empty: the forward suites are not in the guarded list of `harness/rules.json`. The counts below are taken from the `metrics` block of `verdict.json` by share alone, with no slack applied.

**Worse in >= 99% of the resamples: 53.** Ten largest by z:

| metric | baseline | candidate | worse by | z |
|---|---|---|---|---|
| blank_far.trees.bias_50-64 | 0.4072 | 0.8348 | 0.4277 | 32.4 |
| blank_near.trees.bias_102-154 | 0.5343 | 0.8692 | 0.3349 | 26.2 |
| blank_forward.trees.bias_50-64 | 0.6088 | 0.9470 | 0.3382 | 25.3 |
| blank_near.trees.bias_154-258 | 1.192 | 1.428 | 0.2367 | 24.0 |
| blank_near.trees.bias_50-64 | 1.033 | 1.182 | 0.1492 | 23.0 |
| blank_forward.trees.bias_154-258 | 0.2946 | 0.8043 | 0.5097 | 22.4 |
| blank_forward.product.bias_102-154 | 0.2084 | 0.6280 | 0.4196 | 20.7 |
| blank_near.product.bias_50-64 | 0.6149 | 0.7265 | 0.1116 | 19.7 |
| blank_near.product.bias_102-154 | 0.5687 | 0.7795 | 0.2108 | 19.5 |
| blank_forward.product.bias_50-64 | 0.2497 | 0.4749 | 0.2252 | 19.4 |

The remaining 43 fall into these groups:
- **Bias of the bands already positive** (27-35, 50-64, 102-154, 154-258) in near, far and forward, at the trees, product and product_level stages.
- **shape_line** in all three blank suites: blank_forward and blank_far at all three stages, blank_near at trees only.
- **shape_tilt**: `blank_forward.trees.shape_tilt`.
- **Earth step residual**: `raw.earth_step_residual` in blank_forward, blank_far and blank_near.
- **Sigma**: `product_level.sigma_27-35` (forward, far), `blank_forward.product_level.sigma_102-154`, `blank_near.product.sigma_154-258` and its product_level twin.
- **Light curve**: `lc_z_after` at product stage (forward, far), `blank_near.product_level.lc_beyond_3`.
- **Crab**: `crab_new_forward.product.chi2_worst`, `crab_forward.trees.line_scatter`, `crab_forward.product.line_scatter`, `crab_new_forward.product.time_ratio`, `crab_forward.raw.earth_step_pred`.

**Better in >= 99% of the resamples: 93** (72 of them are in the gate's list of 79, which uses 97.5%). Ten largest by z:

| metric | baseline | candidate | better by | z |
|---|---|---|---|---|
| blank_far.trees.bias_73-102 | -2.019 | -0.9656 | 1.053 | -33.2 |
| blank_far.trees.bias_35-50 | -3.149 | -2.014 | 1.134 | -31.3 |
| blank_far.trees.bias_64-73 | -3.830 | -3.537 | 0.2922 | -29.9 |
| blank_near.trees.bias_35-50 | -1.342 | -0.9431 | 0.3994 | -26.7 |
| blank_forward.trees.bias_73-102 | -1.487 | -0.6460 | 0.8412 | -26.5 |
| blank_forward.trees.bias_35-50 | -2.556 | -1.661 | 0.8951 | -25.0 |
| blank_forward.trees.bias_26-100 | -0.8622 | -0.3109 | 0.5513 | -24.5 |
| blank_forward.trees.sigma_64-73 | 1.627 | 1.501 | 0.1258 | -24.5 |
| blank_near.product_level.bias_73-102 | -0.4034 | -0.2267 | 0.1768 | -23.4 |
| blank_forward.trees.bias_64-73 | -2.992 | -2.768 | 0.2241 | -22.3 |

## Confirmations

- **Registration**: the card's SHA-256 starts `c2ed8402acff1ddaecdc6c4a`, which matches the line for id 0033 in `harness/register.jsonl` (2026-12-04T14:58:55, code `9c564540d9fa3dfaaa0456eb`).
- **Fits**: all 16 `log.json` in `E:/NeuBacH/m2_f22in3/fits` (all, fold_0..2, each with seeds 0-3) have `const_follow` 0.11. Against the same-named fits of `m2_f22in1`, the args differ only in `const_follow` (0.11 vs absent), `no_const` (False vs absent) and `out`. Monitors (29), cache, cut 347155200, epochs 120, last True, seeds, exclude lists and `best_epoch` are identical.
- **Computed after registration**: the root directory was created at 14:59:06, the fit logs are dated 15:00:22 to 15:14:38, the Crab predictions 15:17, and the forward predictions 15:37:20.
- **Config**: it differs from `docs/experiments/0031-input-table.config.json` only in `name`, `model_root`, and the predictions paths and `crab_forward.wide_band` under the new root. Tables, blank wide band, reduced data, seconds, starts and flags are identical; the input hashes of the shared files are equal in both scorecards.
- **Code hashes**: baseline run `382f33b8fd4cc4f1062c699e` (commit b1d2c76), candidate run `9c564540d9fa3dfaaa0456eb` (commit e8128d5, 0 uncommitted files). The candidate's hash equals the one in the registration line. Models hash: baseline `bcd162371f1be74e0040a5bc`, candidate `0b743e8bf8d0c59d29e126c1`.
- **Observations**: counts and obsid lists are identical per suite and stage in both runs, and no metric differs in `n` or its observations hash. Counts: blank_forward 196 / 199 / 199, blank_near 58 / 61 / 61, blank_far 138 / 138 / 138, crab_forward 3 / 3, crab_new_forward 9 / 9.
- **Tests**: 167 passed, 0 failed in both runs.
- **Sealed data**: not touched; no `--sealed`, no `--quick`.

## Irregular

- No errors in any command. The scorecard took 897 s (baseline 917 s) and produced 312 metrics, as in the baseline.
- The standards count (1 of 16) carries no information for this forward config, as noted above.
- The `worse` list of the gate is empty by construction here, while 53 metrics outside the card are worse in >= 99% of the resamples. The positive biases grow in every blank suite and stage: 27-35, 50-64, 102-154 and 154-258 keV.
- `blank_near.trees.bias_26-100` moved from -0.093 to +0.146. The card's single-fit check gave -0.24 -> +0.02 for the near level; the control passed (0.239 of 0.35).
- `crab_forward.product.pair_chi2` went 265.3 -> 311.0 (3 observations, worse in 74% of the resamples). It is not a control of the card; only the crab_new_forward pair_chi2 metrics are.
- The baseline I was given is `D:/NeuBacH/runs/0031-input-table-steps`, as the card states. The ledger line of 0031 names `D:\NeuBacH\runs\0031-input-table`, and `harness/baseline.json` is the 0007 config with other suites (`blank`, `crab_tested`, ...). I judged against the run named in the task and the card.
- Some files in the new roots are older than the registration, apparently copies: `E:/NeuBacH/crab_m2f22in3/wide_band.parquet` and `seconds.parquet` (2026-11-23; the wide band has the same hash `c266bcc5c9494399b124b8f3` as the one of `crab_m2f22in1`), and `m2_f22in3/wide_band.parquet`, `csi_gain.parquet`, `csi_peaks.parquet` (2026-12-02).
- Whether the fits themselves ran on code `9c564540` is not recorded in the fit logs. Only the registration and the scorecard carry that hash.

## Files

- Run: `D:\NeuBacH\runs\0033-constant-follows-dose\scorecard.json`, `D:\NeuBacH\runs\0033-constant-follows-dose\verdict.json`, `D:\NeuBacH\runs\0033-constant-follows-dose\scorecard.png`
- Ledger, modified by the gate and not committed: `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md`
- Scorecard log: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard-0033.log`
- Nothing else was written; my read-only helper scripts are in the same scratchpad directory.
