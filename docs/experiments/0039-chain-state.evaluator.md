# 0039 evaluator report

**Verdict: REJECT** (gate, against `D:/NeuBacH/runs/0035-unified-v1-status`; no errors; one ledger line written for 0039).

The only reason in `verdict.json`: "10 guarded metrics are worse: blank.product.sigma_154-258, blank.product_level.sigma_154-258, blank_new.trees.bias_64-73, crab_tested.trees.chi2_dof, crab_tested.trees.flux_scatter ...". Both targets are met and all six controls hold.

## Pre-checks
- **Registration:** the card's SHA-256 starts `d5061a63523b03d7615ee60c`, which matches line 37 of `harness/register.jsonl` (id 0039, 2026-12-07T00:10:07).
- **Code:** the registered code hash `6993d7ff1da7cea62df7b0f9` equals the scorecard's; commit `d7420c6`, 0 uncommitted files at scorecard time.
- **Config:** identical to the 0035 config except the name, the model root (`E:/NeuBacH/m2_allc1`) and the Crab directories.
- **Against `harness/baseline.json`:** `table`, `reduced`, `seconds` and `starts` are the same per suite. `wide_band` is `E:/NeuBacH/inputs_v1/wide_band.parquet` rather than the baseline's, as in 0035; the card says "that of 0035 with the new root".
- **Environment:** `NEUBACH_ERROR_SHAPES` was not set.

## Targets
| metric | 0035 → 0039 | change | asked | share better | met |
|---|---|---|---|---|---|
| `blank.trees.sigma_64-73` | 1.444 → 0.7546 | +0.690 | 0.25 | 1.0 | yes |
| `blank.trees.sigma_26-100` | 1.274 → 1.122 | +0.151 | 0.04 | 1.0 | yes |

## Controls
| metric | 0035 → 0039 | moved | allowed | holds |
|---|---|---|---|---|
| `blank_new.trees.sigma_26-100` | 0.943 → 0.9492 | 0.0063 | 0.05 | yes |
| `blank_new.product.sigma_26-100` | 0.8531 → 0.8531 | 0.00001 | 0.05 | yes |
| `blank_new.product_level.sigma_27-35` | 0.9665 → 0.994 | 0.0274 | 0.08 | yes |
| `blank_new.product_level.sigma_102-154` | 0.6259 → 0.6138 | 0.0122 | 0.08 | yes |
| `blank.product.time_ratio` | 2.129 → 2.129 | 0.000002 | 0.03 | yes |
| `crab_after.product.pair_chi2` | 120.1 → 112.4 | 7.72 | 8.0 | yes (close to the limit) |

## Guarded metrics worse (10)
| metric | 0035 → 0039 | share worse |
|---|---|---|
| `blank.product.sigma_154-258` | 1.083 → 1.136 | 1.0 |
| `blank.product_level.sigma_154-258` | 1.083 → 1.136 | 1.0 |
| `blank_new.trees.bias_64-73` | 0.1492 → 0.2869 | 1.0 |
| `crab_tested.trees.chi2_dof` | 1.224 → 1.325 | 1.0 |
| `crab_tested.trees.flux_scatter` | 0.7471 → 0.7966 | 0.997 |
| `crab_tested.product.chi2_dof` | 1.136 → 1.26 | 0.997 |
| `crab_tested.product.lc_beyond_3` | 0.1346 → 0.2153 | 1.0 |
| `crab_after.trees.chi2_dof` | 2.143 → 2.452 | 1.0 |
| `crab_after.product.chi2_dof` | 1.957 → 2.045 | 0.997 |
| `crab_after.product.lc_beyond_3` | 0.2468 → 0.2879 | 1.0 |

## Metrics better (30, beyond slack)
| metric | 0035 → 0039 |
|---|---|
| `blank.trees.sigma_26-100` | 1.274 → 1.122 |
| `blank.trees.sigma_35-50` | 1.631 → 1.469 |
| `blank.trees.sigma_50-64` | 1.058 → 1.019 |
| `blank.trees.sigma_64-73` | 1.444 → 0.7546 |
| `blank.trees.sigma_73-102` | 1.557 → 1.28 |
| `blank.trees.lc_sigma_good` | 1.572 → 1.395 |
| `blank.trees.lc_beyond_3` | 7.198 → 4.277 |
| `blank.product.sigma_26-100` | 1.031 → 0.9298 |
| `blank.product.sigma_35-50` | 1.305 → 1.167 |
| `blank.product.sigma_64-73` | 1.047 → 0.6449 |
| `blank.product.sigma_73-102` | 1.188 → 1.051 |
| `blank.product.lc_sigma_good` | 1.295 → 1.152 |
| `blank.product.inject_0.error` | 1.73 → 1.655 |
| `blank.product.inject_10.error` | 1.74 → 1.669 |
| `blank.product.inject_100.error` | 1.84 → 1.773 |
| `blank.product_level.sigma_35-50` | 1.033 → 0.9295 |
| `blank.product_level.sigma_64-73` | 0.938 → 0.5651 |
| `blank.product_level.sigma_73-102` | 0.8578 → 0.7435 |
| `blank.product_level.shape_line` | 0.6061 → 0.5266 |
| `blank.product_level.lc_sigma_good` | 1.002 → 0.8902 |
| `blank_new.trees.sigma_64-73` | 0.776 → 0.7243 |
| `blank_new.product.sigma_64-73` | 0.6878 → 0.6302 |
| `blank_new.product_level.sigma_64-73` | 0.6166 → 0.5499 |
| `blank_new.product_level.lc_sigma_after` | 1.122 → 1.049 |
| `crab_tested.trees.pair_chi2` | 93.8 → 74.48 |
| `crab_tested.trees.line_scatter` | 1.226 → 0.5887 |
| `crab_tested.trees.lc_chi2_bin` | 0.6146 → 0.6741 (target 1) |
| `crab_tested.product.pair_chi2` | 132.3 → 94.58 |
| `crab_tested.product.line_scatter` | 1.239 → 0.4903 |
| `crab_tested.product.lc_chi2_bin` | 0.6653 → 0.7235 (target 1) |

## Absolute standards
The candidate meets 9 of 16; 0035 met 9 of 16. Two changed, in opposite directions:
- `blank.product.sigma_64-73` (limit ≤ 1.0): 1.047 (not met) → 0.6449 (met).
- `crab_tested.product.chi2_dof` (limit ≤ 1.2): 1.136 (met) → 1.26 (not met).

| standard | 0035 → 0039 | status |
|---|---|---|
| `tests.failed` | 0 → 0 | met |
| `blank.product.sigma_26-100` | 1.031 → 0.9298 | not met |
| `blank.product.sigma_64-73` | 1.047 → 0.6449 | now met |
| `blank.product.bias_26-100` | -0.05985 → -0.08643 | met |
| `blank.product.chi2_dof` | 0.97 → 0.9778 | met |
| `blank.product.lc_z_good` | 1.016 → 1.023 | met |
| `blank.product.lc_z_added` | 1.006 → 1.017 | met |
| `blank.product.lc_z_after` | 0.9553 → 0.9753 | met |
| `blank.product.inject_10.pull` | 1.354 → 1.343 | not met |
| `blank.product.inject_10.bias` | 0.06144 → 0.1121 | met |
| `blank.product.time_ratio` | 2.129 → 2.129 | met |
| `crab_tested.product.chi2_dof` | 1.136 → 1.26 | now not met |
| `crab_tested.product.index_scatter` | 0.006454 → 0.006039 | not met |
| `crab_tested.product.lc_chi2_bin` | 0.6653 → 0.7235 | not met |
| `crab_after.product.chi2_dof` | 1.957 → 2.045 | not met |
| `crab_after.product.index_scatter` | 0.007069 → 0.007039 | not met |

## Card readings (a) to (g)
Five of the six binding readings hold; (e) fails on `chi2_dof`.

- **(a) holds.** `blank.product.sigma_64-73` 1.047 → 0.6449 (fall 0.402, asked ≥ 0.10); `blank.product.sigma_26-100` 1.031 → 0.9298 (fell; a rise of up to 0.02 was allowed).
- **(b) holds.** No `shape_line` rises by more than 0.05:
  - `blank.trees` 0.9412 → 0.8814 (-0.060)
  - `blank.product` 0.696 → 0.6751 (-0.021)
  - `blank_new.trees` 0.7121 → 0.7176 (+0.006)
  - `blank_new.product` 0.6386 → 0.668 (+0.029)
- **(c) holds.** `sigma_154-258` of blank, limit +0.08:
  - trees 1.542 → 1.562 (+0.020)
  - product 1.083 → 1.136 (+0.053)
  - product_level 1.083 → 1.136 (+0.053)
  - The product and product_level values are nevertheless in the gate's worse list.
- **(d) holds.** No bias with |bias| < 0.3 in 0035 ends more than 0.2 further from zero. The largest moves away from zero are `blank.trees.bias_64-73` (+0.152) and `blank_new.trees.bias_64-73` (+0.138, also in the gate's worse list). Full list below.
- **(e) fails.** `crab_tested.product`:
  - `pair_chi2` 132.3 → 94.58 (holds; limit +5)
  - `index_scatter` 0.006454 → 0.006039 (holds; limit +0.0005)
  - `chi2_dof` 1.136 → 1.26 (+0.124 against a limit of +0.03: fails)
- **(f) holds.** `blank.product.inject_10.pull` 1.354 → 1.343 (limit +0.03).
- **(g) for the record.** Second gate reading against `D:/NeuBacH/runs/0007-calibration-by-era`, without `--ledger`: reject, 32 guarded metrics worse (0035: 39), 28 better, 9 of 16 standards met (0035: 9 of 16).
  - Reasons of that reading: the 32 worse; target `blank.trees.sigma_26-100` not met (better by -0.118, in 0.3 % of resamples); controls moved: `blank_new.trees.sigma_26-100` by 0.249, `blank_new.product.sigma_26-100` by 0.0669, `crab_after.product.pair_chi2` by 47.9.
  - The 32 worse against 0007:
    - `blank.trees`: `sigma_35-50`, `bias_50-64`, `sigma_73-102`, `lc_sigma_good`, `lc_beyond_3`
    - `blank.product`: `sigma_26-100`, `sigma_27-35`, `sigma_35-50`, `sigma_73-102`, `shape_tilt`, `lc_sigma_good`, `lc_sigma_added`, `lc_beyond_3`, `inject_0.pull`, `inject_0.error`, `inject_10.pull`, `inject_10.error`, `inject_100.pull`, `inject_100.error`
    - `blank.product_level`: `sigma_26-100`, `sigma_27-35`, `sigma_35-50`, `shape_tilt`, `lc_sigma_good`, `lc_sigma_added`, `lc_beyond_3`
    - `blank_new.product_level`: `bias_73-102`, `lc_sigma_added`
    - `crab_tested.trees`: `flux_scatter`, `lc_beyond_3`
    - `crab_tested.product`: `lc_chi2_bin`
    - `crab_after.product`: `lc_beyond_3`

How the 10 gate-worse metrics sit against (a) to (f):
- The two `sigma_154-258` are inside the (c) limit.
- `blank_new.trees.bias_64-73` is inside the (d) limit.
- `crab_tested.product.chi2_dof` breaks (e).
- The other six are not addressed by (a) to (f): `crab_tested.trees.chi2_dof`, `crab_tested.trees.flux_scatter`, `crab_tested.product.lc_beyond_3`, `crab_after.trees.chi2_dof`, `crab_after.product.chi2_dof`, `crab_after.product.lc_beyond_3`.

### Reading (d): every per-band bias, 0035 → 0039
The card says "seven biases per band"; the scorecard has the seven sub-bands plus 26-100, and all eight are listed.

| band | `blank.trees` | `blank.product` | `blank_new.trees` | `blank_new.product` |
|---|---|---|---|---|
| 26-100 | -0.1308 → -0.1667 | -0.05985 → -0.08643 | 0.04663 → 0.07674 | -0.08028 → -0.07805 |
| 27-35 | -0.2079 → -0.2167 | -0.05686 → -0.07908 | 0.07553 → 0.07895 | -0.1102 → -0.1276 |
| 35-50 | 0.1476 → 0.1489 | -0.00647 → -0.01464 | -0.1998 → -0.2064 | -0.2102 → -0.2192 |
| 50-64 | -0.3517 → -0.3731 (exempt) | -0.1382 → -0.159 | 0.1924 → 0.2115 | 0.02768 → 0.02593 |
| 64-73 | -0.1096 → -0.2615 | -0.03768 → -0.1039 | 0.1492 → 0.2869 | -0.008514 → 0.04522 |
| 73-102 | 0.07657 → 0.04085 | -0.01502 → -0.04066 | -0.1191 → -0.09201 | -0.1496 → -0.1427 |
| 102-154 | -0.1526 → -0.1686 | -0.01584 → -0.05296 | 0.0222 → 0.02415 | -0.03973 → -0.04785 |
| 154-258 | 0.002681 → -0.006921 | 0.007855 → -0.01186 | -0.06728 → -0.06739 | 0.003181 → 0.001376 |

`blank.trees.bias_50-64` is exempt because its |bias| is ≥ 0.3 in 0035.

## Values for the write-up (0035 → 0039)

Sigma per band:
| band | `blank.trees` | `blank.product` | `blank_new.trees` | `blank_new.product` |
|---|---|---|---|---|
| 26-100 | 1.274 → 1.122 | 1.031 → 0.9298 | 0.943 → 0.9492 | 0.8531 → 0.8531 |
| 27-35 | 1.477 → 1.46 | 1.278 → 1.241 | 1.32 → 1.333 | 1.17 → 1.203 |
| 35-50 | 1.631 → 1.469 | 1.305 → 1.167 | 1.085 → 1.077 | 0.9957 → 0.9714 |
| 50-64 | 1.058 → 1.019 | 0.8869 → 0.841 | 0.9771 → 0.987 | 0.8395 → 0.8368 |
| 64-73 | 1.444 → 0.7546 | 1.047 → 0.6449 | 0.776 → 0.7243 | 0.6878 → 0.6302 |
| 73-102 | 1.557 → 1.28 | 1.188 → 1.051 | 0.9378 → 0.9263 | 0.9098 → 0.8872 |
| 102-154 | 1.205 → 1.196 | 0.9302 → 0.945 | 1.149 → 1.162 | 0.9676 → 0.9698 |
| 154-258 | 1.542 → 1.562 | 1.083 → 1.136 | 1.564 → 1.574 | 1.116 → 1.118 |

`blank.product_level.sigma_154-258`: 1.083 → 1.136.

`shape_line`:
| stage | blank | blank_new |
|---|---|---|
| trees | 0.9412 → 0.8814 | 0.7121 → 0.7176 |
| product | 0.696 → 0.6751 | 0.6386 → 0.668 |
| product_level | 0.6061 → 0.5266 | 0.5748 → 0.6113 |

Injection, `blank.product`:
| level | pull | error (mCrab) |
|---|---|---|
| `inject_0` | 1.363 → 1.351 | 1.73 → 1.655 |
| `inject_10` | 1.354 → 1.343 | 1.74 → 1.669 |
| `inject_100` | 1.307 → 1.295 | 1.84 → 1.773 |

Crab, product stage:
| metric | `crab_tested` | `crab_after` |
|---|---|---|
| `pair_chi2` | 132.3 → 94.58 | 120.1 → 112.4 |
| `index_scatter` | 0.006454 → 0.006039 | 0.007069 → 0.007039 |
| `chi2_dof` | 1.136 → 1.26 | 1.957 → 2.045 |
| `flux_scatter` | 0.7533 → 0.7671 | 1.126 → 1.099 |

## What was seen while running
- **Scorecard:** exit 0, 232 metrics in 1579 s (0035: 1532 s); full run (quick = 1, boot = 300); no errors or tracebacks in the log.
- **Observations:** identical lists to 0035 in every metric group. Counts: blank 289 (trees) / 297 (product), blank_new 396 / 403, crab_tested 18, crab_after 9. No metric is missing on either side.
- **Unit tests:** 168 passed, 0 failed; 0035's scorecard recorded 167 passed.
- **Order of the two judge runs:** the reading against 0007 was run first without `--ledger` and its verdict saved aside; the judge against 0035 with `--ledger` was run last. The `verdict.json` left in the run directory is the one against 0035 (when 2026-12-07T02:02:21), and `LEDGER.md` has exactly one 0039 line.
- **Repository state:** `docs/experiments/LEDGER.md` is modified and uncommitted; nothing else was changed and nothing was committed.
- **Page:** `scripts/harness/page.py` ran without error.

Files are in `D:/NeuBacH/runs/0039-chain-state`:
- `scorecard.json`
- `verdict.json`
- `scorecard.png`

Outside the run directory:
- Verdict against 0007: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\verdict_vs_0007.json` (scratchpad, may be cleaned)
- Scorecard log: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\sc0039.log`
- Card: `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0039-chain-state.json`
- Ledger: `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md`
