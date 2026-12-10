# Evaluation of experiment 0013 (structured-neighbours)

## Verdict: REJECT

The scorecard, the gate and the page all ran without errors; `errors` in `verdict.json` is empty. The gate returned exit code 1 with the reject, and the ledger line for 0013 was written.

**Reason (verbatim, the only one):**
"55 guarded metrics are worse: blank.trees.sigma_35-50, blank.trees.lc_sigma_good, blank.product.sigma_26-100, blank.product.sigma_27-35, blank.product.sigma_35-50 ..."

## Pre-checks
- **Registration:** the card's SHA-256 starts `638ab33ac4890b9e07f4e292`, which matches line 12 of `harness/register.jsonl` (id 0013, registered 2026-12-03T09:18:28).
- **Model root:** `D:/NeuBacH/m2_all`, against `D:/NeuBacH/y17_25r_e` for the baseline.
- **Tables per suite:** `table`, `wide_band`, `reduced`, `seconds` and `starts` are the same as in `harness/baseline.json` for the blank suites.
- **Differences in the config:** the predictions files differ, which is the candidate itself. The Crab `wide_band` path is `D:/NeuBacH/crab_m2all/wide_band.parquet` instead of `crab_r5/wide_band.parquet`; the two files have the same SHA-256, and the card names `crab_r5` as the template.

## Targets (both met)
| Metric | Asked | Change | share_better | z | Met |
|---|---|---|---|---|---|
| blank.trees.shape_line | 0.05 | +0.340 (1.144 -> 0.8037 %) | 1.000 | 4.4 | yes |
| blank_new.trees.shape_line | 0.03 | +0.325 (1.052 -> 0.7263 %) | 1.000 | 3.2 | yes |

## Controls
| Metric | Allowed | Moved | OK |
|---|---|---|---|
| blank.product.time_ratio | 0.03 | 0.00031 | yes |

## Guarded metrics worse (55; baseline -> candidate, share worse)

**blank.trees**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| sigma_35-50 | 1.017 -> 1.237 % | 100% |
| lc_sigma_good | 1.127 -> 1.238 % | 100% |

**blank.product**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| sigma_26-100 | 0.681 -> 0.9632 % | 100% |
| sigma_27-35 | 0.8477 -> 1.309 % | 100% |
| sigma_35-50 | 0.7458 -> 1.126 % | 100% |
| sigma_73-102 | 0.7509 -> 1.013 % | 100% |
| shape_tilt | 0.5704 -> 0.7238 % | 100% |
| chi2_dof | 0.9714 -> 1.33 | 100% |
| lc_sigma_good | 0.8512 -> 1.13 % | 100% |
| lc_sigma_added | 0.9191 -> 1.414 % | 100% |
| lc_sigma_after | 1.009 -> 1.244 % | 100% |
| lc_beyond_3 | 0.6717 -> 2.77 % | 100% |
| inject_0.pull | 1.038 -> 1.351 | 100% |
| inject_0.error | 1.506 -> 1.864 mCrab | 100% |
| inject_10.pull | 1.034 -> 1.343 | 100% |
| inject_10.error | 1.512 -> 1.871 mCrab | 100% |
| inject_100.pull | 1.029 -> 1.334 | 100% |
| inject_100.error | 1.565 -> 1.926 mCrab | 100% |

**blank.product_level**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| sigma_26-100 | 0.4644 -> 0.7081 % | 100% |
| sigma_27-35 | 0.5825 -> 1.004 % | 100% |
| sigma_35-50 | 0.5961 -> 0.9021 % | 100% |
| bias_102-154 | 0.07754 -> 0.2362 % | 100% |
| shape_tilt | 0.5655 -> 0.7277 % | 100% |
| lc_sigma_good | 0.7092 -> 0.9153 % | 100% |
| lc_sigma_added | 0.7708 -> 1.235 % | 100% |
| lc_sigma_after | 0.8822 -> 1.162 % | 100% |
| lc_beyond_3 | 0.3498 -> 1.805 % | 100% |

**blank_new.trees**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| sigma_26-100 | 1.198 -> 1.732 % | 100% |
| sigma_27-35 | 1.559 -> 1.88 % | 99% |
| sigma_35-50 | 1.18 -> 1.765 % | 100% |
| sigma_50-64 | 1.313 -> 1.715 % | 99% |
| sigma_73-102 | 1.043 -> 1.878 % | 100% |
| sigma_102-154 | 1.409 -> 2.219 % | 100% |
| sigma_154-258 | 1.952 -> 2.487 % | 99% |
| lc_sigma_good | 1.35 -> 1.998 % | 100% |
| lc_beyond_3 | 2.651 -> 5.067 % | 100% |

**blank_new.product**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| sigma_26-100 | 0.92 -> 1.152 % | 99% |
| sigma_27-35 | 1.225 -> 1.405 % | 100% |
| sigma_35-50 | 0.9852 -> 1.242 % | 100% |
| sigma_50-64 | 0.9739 -> 1.206 % | 99% |
| sigma_73-102 | 0.8466 -> 1.196 % | 100% |
| sigma_154-258 | 1.25 -> 1.639 % | 100% |
| chi2_dof | 1.052 -> 1.266 | 100% |
| lc_sigma_added | 1.117 -> 1.447 % | 100% |
| lc_sigma_after | 1.086 -> 1.518 % | 100% |
| lc_beyond_3 | 1.962 -> 3.708 % | 100% |

**blank_new.product_level**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| sigma_73-102 | 0.5957 -> 0.7588 % | 99.3% |
| sigma_154-258 | 1.25 -> 1.639 % | 100% |
| lc_sigma_added | 0.9415 -> 1.193 % | 100% |
| lc_sigma_after | 0.9335 -> 1.27 % | 100% |

**Crab**
| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| crab_tested.trees.chi2_dof | 1.479 -> 1.878 | 100% |
| crab_tested.product.chi2_dof | 1.287 -> 1.844 | 100% |
| crab_tested.product.lc_beyond_3 | 0.08073 -> 0.5113 % | 100% |
| crab_after.trees.lc_chi2_bin | 0.7607 -> 0.6936 | 99.0% |
| crab_after.product.lc_beyond_3 | 0.04114 -> 0.5759 % | 100% |

## Metrics better (the gate lists 20; the fifteen with the largest |z|)
| Metric | Baseline -> candidate | z |
|---|---|---|
| blank.trees.sigma_64-73 | 1.318 -> 0.7697 % | -6.2 |
| blank.trees.shape_line | 1.144 -> 0.8037 % | -4.4 |
| blank.trees.sigma_50-64 | 1.237 -> 0.9899 % | -4.3 |
| blank_new.trees.bias_64-73 | 0.3821 -> 0.08616 % | -4.2 |
| crab_after.trees.line_scatter | 1.194 -> 0.33 % | -3.6 |
| blank.product_level.sigma_64-73 | 0.8775 -> 0.6459 % | -3.5 |
| blank.product_level.shape_line | 0.7202 -> 0.565 % | -3.5 |
| blank.trees.sigma_102-154 | 1.29 -> 1.095 % | -3.2 |
| blank_new.trees.shape_line | 1.052 -> 0.7263 % | -3.2 |
| blank.product.sigma_64-73 | 0.8811 -> 0.6906 % | -3.0 |
| crab_tested.trees.pair_chi2 | 117.7 -> 74.35 | -3.0 |
| blank_new.product_level.bias_73-102 | -0.1051 -> -0.01139 % | -2.8 |
| blank.trees.sigma_154-258 | 1.779 -> 1.571 % | -2.7 |
| blank_new.product_level.shape_line | 0.8726 -> 0.6651 % | -2.7 |
| blank_new.product_level.sigma_64-73 | 1.119 -> 0.8314 % | -2.6 |

The other five are:
- blank_new.product.bias_35-50: -0.2049 -> -0.06155 %
- blank_new.product.shape_line: 0.9741 -> 0.6843 %
- crab_tested.trees.line_scatter: 1.375 -> 0.6003 %
- blank_new.product_level.bias_35-50: -0.1969 -> -0.09135 %
- blank_new.product_level.lc_z_added: 1.172 -> 1.062

## Standards (absolute): candidate 8 of 16, baseline 12 of 16

The candidate count is the gate's. The gate does not print a baseline count, so I applied the same bounds to the baseline values stored in `verdict.json`.

| Standard | Bounds | Baseline | Candidate |
|---|---|---|---|
| tests.failed | [0, 0] | 0 ok | 0 ok |
| blank.product.sigma_26-100 | <= 0.7 | 0.681 ok | 0.9632 NOT |
| blank.product.sigma_64-73 | <= 1.0 | 0.8811 ok | 0.6906 ok |
| blank.product.bias_26-100 | [-0.2, 0.2] | -0.05396 ok | 0.01545 ok |
| blank.product.chi2_dof | [0.85, 1.15] | 0.9714 ok | 1.33 NOT |
| blank.product.lc_z_good | [0.85, 1.15] | 1.008 ok | 1.056 ok |
| blank.product.lc_z_added | [0.85, 1.15] | 1.01 ok | 1.03 ok |
| blank.product.lc_z_after | [0.85, 1.15] | 1.019 ok | 0.9978 ok |
| blank.product.inject_10.pull | [0.85, 1.15] | 1.034 ok | 1.343 NOT |
| blank.product.inject_10.bias | [-0.2, 0.2] | -0.01894 ok | 0.1445 ok |
| blank.product.time_ratio | >= 2.0 | 2.129 ok | 2.129 ok |
| crab_tested.product.chi2_dof | <= 1.2 | 1.287 NOT | 1.844 NOT |
| crab_tested.product.index_scatter | <= 0.004 | 0.003264 ok | 0.005762 NOT |
| crab_tested.product.lc_chi2_bin | [0.85, 1.15] | 0.8207 NOT | 0.8126 NOT |
| crab_after.product.chi2_dof | <= 1.5 | 2.13 NOT | 2.113 NOT |
| crab_after.product.index_scatter | <= 0.004 | 0.00516 NOT | 0.005373 NOT |

The candidate loses four standards the baseline met: blank.product.sigma_26-100, blank.product.chi2_dof, blank.product.inject_10.pull and crab_tested.product.index_scatter.

## Oddities
- **Run time:** 224 metrics in 1325 s, against 1334 s for the baseline. This is normal, but about 22 minutes rather than the 10 the agent definition says.
- **Observation counts:** identical to the baseline in every suite. They are 289/297/297 for blank, 396/403/403 for blank_new, 18 for crab_tested and 9 for crab_after, with the same ks.
- **Per-suite "s" figures in the log:** the candidate's match the baseline's to the second in all ten lines except one (179 vs 178). I did not look into what that figure measures.
- **Unit tests:** 149 passed with 72 warnings; the baseline run had 139 passed and no warnings line. `tests.failed` is 0 for both. I did not inspect the warnings.
- **`"quick": 1` in `scorecard.json`:** both candidate and baseline carry it, and the gate did not treat either as a quick run.
- **Uncommitted code:** the working tree has uncommitted changes (the files named in the card plus `scripts/m2/fit.py`, which the card's change list does not name). The gate raised no registration or provenance error.
- **Crab chi2/dof in the log:** the candidate's crab_tested values are higher than the baseline's (trees 1.88 vs 1.48, product 1.84 vs 1.29), consistent with the guarded list.
- **Shared values:** blank_new.product.sigma_154-258 and blank_new.product_level.sigma_154-258 are the same in both runs (1.25 -> 1.639).
