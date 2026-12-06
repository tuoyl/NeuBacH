# 0037 evaluator report

Verdict: **REJECT** (gate exit code 1, no "cannot judge" errors). All three targets are met; the rejection comes from 11 guarded metrics worse and 3 controls moved.

Numbers are from `D:/NeuBacH/runs/0037-dose-history/verdict.json` and the two `scorecard.json` files (0037 and `D:/NeuBacH/runs/0035-unified-v1-status`). Format is "0035 -> 0037"; sb / sw are the shares of resamples better / worse.

## Checks before the run
- **Registration:** matches. The card's SHA-256 (first 24 hex) is `df5fe3119162587f60999f2a`, which is line 35 of `harness/register.jsonl` (id 0037, 2026-12-06T19:57:44). The scorecard was created 2026-12-06T21:49:39, after registration.
- **Configuration:** identical to `docs/experiments/0035-unified-v1-status.config.json` except for the model root and the paths under it (`E:/NeuBacH/m2_alld1`, `crab_m2alld1`). The root is not the baseline's.
- **Tables against `harness/baseline.json`:** `table`, `reduced`, `seconds` and `starts` are the same. The blank `wide_band` is `E:/NeuBacH/inputs_v1/wide_band.parquet`, as in 0035; the card says the config is that of 0035 with the new root.
- **Run directory:** `D:/NeuBacH/runs/0037-dose-history` did not exist before the run.

## Reasons given by the gate
1. 11 guarded metrics are worse.
2. Control moved: `blank_new.product.sigma_26-100` by 0.103, allowed 0.05.
3. Control moved: `blank_new.product_level.sigma_27-35` by 0.0982, allowed 0.08.
4. Control moved: `blank_new.product_level.sigma_102-154` by 0.162, allowed 0.08.

## Targets (all met)
| Metric | 0035 | 0037 | Improvement | Asked | sb |
|---|---|---|---|---|---|
| `blank.trees.sigma_26-100` | 1.2740 | 1.0542 | 0.2198 | 0.12 | 1.00 |
| `blank.trees.sigma_35-50` | 1.6311 | 1.2857 | 0.3454 | 0.15 | 1.00 |
| `blank.trees.sigma_73-102` | 1.5566 | 1.2223 | 0.3344 | 0.15 | 1.00 |

## Controls (absolute movement against tolerance)
| Metric | 0035 | 0037 | Moved | Allowed | Result |
|---|---|---|---|---|---|
| `blank_new.trees.sigma_26-100` | 0.9430 | 0.9202 | 0.0228 | 0.05 | ok |
| `blank_new.trees.shape_line` | 0.7121 | 0.7550 | 0.0428 | 0.05 | ok as a control, but worse as a guarded metric (sw 0.99) |
| `blank_new.product.sigma_26-100` | 0.8531 | 0.7497 | 0.1034 | 0.05 | MOVED (downwards, sb 1.00) |
| `blank_new.product_level.sigma_27-35` | 0.9665 | 0.8683 | 0.0982 | 0.08 | MOVED (downwards, sb 0.99) |
| `blank_new.product_level.sigma_102-154` | 0.6259 | 0.4634 | 0.1625 | 0.08 | MOVED (downwards, sb 0.99) |
| `blank.product_level.sigma_102-154` | 0.4485 | 0.4899 | 0.0414 | 0.08 | ok |
| `blank.product.time_ratio` | 2.1289 | 2.1289 | 0.0000 | 0.03 | ok |
| `crab_after.product.pair_chi2` | 120.11 | 114.62 | 5.49 | 8.0 | ok |
| `crab_after.trees.pair_chi2` | 85.01 | 84.33 | 0.68 | 8.0 | ok |

## Readings (a)-(e) of the card's `controls_note`
- **(a) HOLDS.**
  - `blank.product.sigma_26-100` 1.0314 -> 0.9282, a fall of 0.1032 (asked at least 0.08), sb 1.00.
  - `blank.product.inject_10.pull` 1.3537 -> 1.3076, did not rise.
- **(b) HOLDS.** No blank bias with |bias| < 0.3 in 0035 ends more than 0.2 further from zero.
  - Largest move: `blank.trees.bias_64-73` -0.1096 -> -0.2774, |bias| +0.168.
  - Other trees biases: 26-100 -0.1308 -> -0.1956; 27-35 -0.2079 -> -0.2284; 35-50 +0.1476 -> +0.0839; 73-102 +0.0766 -> -0.0010; 102-154 -0.1526 -> -0.1951; 154-258 +0.0027 -> -0.0365.
  - `blank.trees.bias_50-64` -0.3517 -> -0.4008 is not under the rule, since |bias| was already 0.3 or more in 0035.
  - Product biases all move by 0.056 or less in |bias|: 26-100 -0.0599 -> -0.0892; 27-35 -0.0569 -> -0.0792; 35-50 -0.0065 -> -0.0264; 50-64 -0.1382 -> -0.1655; 64-73 -0.0377 -> -0.0933; 73-102 -0.0150 -> -0.0464; 102-154 -0.0158 -> -0.0591; 154-258 +0.0079 -> -0.0437.
  - The scorecard holds eight bias keys per stage (the seven bands plus 26-100); all were checked.
- **(c) FAILS.**
  - `blank.trees.shape_line` 0.9412 -> 1.2266, a rise of 0.285 (limit 0.05), sw 1.00.
  - `blank.product.shape_line` 0.6960 -> 0.9010, a rise of 0.205 (limit 0.05), sw 1.00.
  - `blank.product_level.sigma_27-35` 0.9689 -> 0.9892, a rise of 0.020 (limit 0.05); this part holds.
- **(d) HOLDS.**
  - `crab_tested.product.pair_chi2` 132.25 -> 101.06 (-31.19, sb 0.987).
  - `crab_tested.product.index_scatter` 0.00645 -> 0.00583 (-0.00062).
  - `crab_tested.product.chi2_dof` 1.1362 -> 1.1307 (-0.0056).
- **(e) For the record.** The gate's command line always writes `verdict.json`, so I took the second reading by calling the gate's own `judge()` function in memory against `D:/NeuBacH/runs/0007-calibration-by-era`. Nothing was written: the `verdict.json` hash is unchanged and the ledger still has 53 lines.
  - Guarded metrics worse against the baseline trees: **33** read without a card, the same way that gives 39 for 0035 (recomputed the same way: 39). Read with card 0037 the count is 31, because the gate leaves the card's targets out of the worse list.
  - Absolute standards met: **10 of 16** (0035: 9 of 16). The one gained is `blank.product.sigma_64-73` 1.047 -> 0.8356 (limit 1.0).
  - Still not met: `blank.product.sigma_26-100` 0.9282 (limit 0.7); `blank.product.inject_10.pull` 1.308; `crab_tested.product.index_scatter` 0.00583; `crab_tested.product.lc_chi2_bin` 0.695; `crab_after.product.chi2_dof` 1.963; `crab_after.product.index_scatter` 0.00716.
  - The 33 worse against the trees:
    - `blank.trees`: sigma_27-35, sigma_35-50, bias_50-64, sigma_73-102, lc_sigma_good, lc_beyond_3.
    - `blank.product`: sigma_26-100, sigma_27-35, sigma_35-50, sigma_73-102, shape_tilt, lc_sigma_good, lc_sigma_added, lc_beyond_3, inject_0/10/100 pull and error.
    - `blank.product_level`: sigma_26-100, sigma_27-35, sigma_35-50, sigma_73-102, shape_tilt, lc_sigma_good, lc_sigma_added, lc_beyond_3.
    - Crab: `crab_tested.trees.flux_scatter`, `crab_tested.trees.lc_beyond_3`, `crab_tested.product.flux_scatter`, `crab_tested.product.lc_chi2_bin`, `crab_after.product.lc_beyond_3`.

By the card's own rule, a rejection by the gate means the dose history stays as it is.

## Guarded metrics worse against 0035 (11)
| Metric | 0035 | 0037 | Worse by | sw |
|---|---|---|---|---|
| `blank.trees.sigma_154-258` | 1.542 | 1.749 | 0.207 | 1.00 |
| `blank.trees.shape_line` | 0.9412 | 1.227 | 0.285 | 1.00 |
| `blank.product.sigma_154-258` | 1.083 | 1.222 | 0.140 | 1.00 |
| `blank.product.shape_line` | 0.696 | 0.901 | 0.205 | 1.00 |
| `blank.product_level.sigma_154-258` | 1.083 | 1.222 | 0.140 | 1.00 |
| `blank.product_level.shape_line` | 0.6061 | 0.7069 | 0.101 | 1.00 |
| `blank_new.trees.bias_50-64` | 0.1924 | 0.2555 | 0.063 | 1.00 |
| `blank_new.trees.bias_64-73` | 0.1492 | 0.2795 | 0.130 | 1.00 |
| `blank_new.trees.sigma_64-73` | 0.776 | 0.8216 | 0.046 | 0.99 |
| `blank_new.trees.shape_line` | 0.7121 | 0.755 | 0.043 | 0.99 |
| `blank.trees.flux_scatter` on `crab_tested` (`crab_tested.trees.flux_scatter`) | 0.7471 | 0.7845 | 0.037 | 0.997 |

## Ten that improved most against 0035 (of 44 better, ranked by change over its paired noise)
| Metric | 0035 | 0037 | Change | z | sb |
|---|---|---|---|---|---|
| `blank.trees.sigma_73-102` | 1.557 | 1.222 | -0.334 | -8.8 | 1.00 |
| `blank.trees.sigma_64-73` | 1.444 | 1.049 | -0.395 | -7.8 | 1.00 |
| `blank.trees.sigma_35-50` | 1.631 | 1.286 | -0.345 | -7.0 | 1.00 |
| `blank.trees.sigma_26-100` | 1.274 | 1.054 | -0.220 | -5.8 | 1.00 |
| `blank.product.sigma_64-73` | 1.047 | 0.8356 | -0.211 | -5.7 | 1.00 |
| `blank_new.trees.bias_35-50` | -0.1998 | -0.115 | -0.085 in \|bias\| | -5.6 | 0.997 |
| `blank.trees.lc_sigma_good` | 1.572 | 1.327 | -0.245 | -5.2 | 1.00 |
| `blank.product.sigma_73-102` | 1.188 | 1.014 | -0.174 | -4.4 | 1.00 |
| `blank.product.sigma_35-50` | 1.305 | 1.113 | -0.192 | -4.4 | 1.00 |
| `blank.product.lc_sigma_good` | 1.295 | 1.118 | -0.177 | -4.2 | 1.00 |

Also in the better list, with large absolute changes:
- `blank.trees.lc_beyond_3` 7.198 -> 3.728
- `blank.product.lc_beyond_3` 3.835 -> 2.491
- `blank.product.sigma_26-100` 1.031 -> 0.9282
- `crab_tested.product.pair_chi2` 132.3 -> 101.1 (sb 0.987)
- `crab_tested.product.line_scatter` 1.239 -> 0.8227 (sb 0.987)
- `crab_tested.trees.lc_chi2_bin` 0.6146 -> 0.7015

Of the 44 better, 25 are in `blank_new` (the product and product_level sigma, lc_sigma and bias metrics), 15 in `blank` and 3 in `crab_tested`.

## Observations while running
- The scorecard exited 0 after 1615 s (27 min wall, 21:22:41 to 21:49:41) and wrote 232 metrics, the same count as 0035.
- No suite has other observations than 0035: blank 289 / 297, blank_new 396 / 403, crab_tested 18, crab_after 9.
- Unit tests: 167 passed, 72 warnings. No error or traceback in the log.
- The code hash is the same in both scorecards (`9c564540d9fa3dfaaa0456eb`) and the model hashes differ, as expected.
- The suites after 2020-06, which the card expected not to move, moved coherently towards better at the product stages: three controls broke downwards and 25 `blank_new` metrics are in the better list. I report this without interpretation.
- The gate appended the 0037 line to `docs/experiments/LEDGER.md` (uncommitted). `page.py` exited 0.

Files are in `D:\NeuBacH\runs\0037-dose-history`:
- verdict.json
- scorecard.json
- scorecard.png

Elsewhere:
- `D:\NeuBacH\runs\0037-dose-history.log` (scorecard log)
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md` (one line added by the gate)
- `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\read37.py` (read-only script for the extraction and the in-memory second reading)
