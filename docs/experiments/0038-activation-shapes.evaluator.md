# 0038 evaluator report

## Verdict: REJECT

Single reason given by the gate: "4 guarded metrics are worse: blank.product.inject_0.error, blank.product.inject_10.error, blank.product.inject_100.error, crab_tested.trees.chi2_dof". The `errors` list in `verdict.json` is empty, and the ledger line for 0038 was written.

## Pre-checks
- **Registration:** the card's SHA-256 starts `7925684eb838e0d40e4c8752`, which matches line 36 of `harness/register.jsonl` (id 0038, 2026-12-06T22:10:50). The gate raised no registration error.
- **Run directory:** `D:/NeuBacH/runs/0038-activation-shapes` did not exist before the run.
- **Configuration:** it is identical to the configuration recorded in the 0035 scorecard, suite by suite, except for the model root (`E:/NeuBacH/m2_allin2e` against `E:/NeuBacH/m2_allin2`).

## Target
| Metric | 0035 -> 0038 | Change | Required | Share better | Met |
|---|---|---|---|---|---|
| `blank.product.inject_10.pull` | 1.354 -> 1.142 | 0.212 | 0.15 | 1.0 (z 5.88) | yes |

## Controls
All eight are ok, and each moved by exactly 0.0.

| Control | Moved | Allowed |
|---|---|---|
| `blank.trees.sigma_26-100` | 0.0 | 0.01 |
| `blank.product.sigma_26-100` | 0.0 | 0.05 |
| `blank_new.product.sigma_26-100` | 0.0 | 0.05 |
| `blank.product.shape_line` | 0.0 | 0.05 |
| `blank_new.product.shape_line` | 0.0 | 0.05 |
| `blank.product.time_ratio` | 0.0 | 0.03 |
| `crab_tested.product.pair_chi2` | 0.0 | 8.0 |
| `crab_after.product.pair_chi2` | 0.0 | 8.0 |

## Guarded metrics the gate lists as worse
| Metric | 0035 -> 0038 | Worse in resamples |
|---|---|---|
| `blank.product.inject_0.error` | 1.73 -> 1.897 mCrab | 100% (+27.0 sigma) |
| `blank.product.inject_10.error` | 1.74 -> 1.908 mCrab | 100% (+27.1 sigma) |
| `blank.product.inject_100.error` | 1.84 -> 2.004 mCrab | 100% (+25.3 sigma) |
| `crab_tested.trees.chi2_dof` | 1.224 -> 1.263 | 100% (+3.5 sigma) |

## Guarded metrics the gate lists as better
| Metric | 0035 -> 0038 |
|---|---|
| `blank.product.inject_0.pull` | 1.363 -> 1.149 |
| `blank.product.inject_10.pull` | 1.354 -> 1.142 |
| `blank.product.inject_100.pull` | 1.307 -> 1.123 |
| `blank.product.chi2_tail` | 4.04 -> 3.704 % |
| `blank.product_level.chi2_tail` | 5.051 -> 4.04 % |
| `blank_new.product_level.chi2_tail` | 3.474 -> 2.73 % |

## The card's readings (a)-(d)
All four hold by the card's own thresholds.

**(a) Each of inject_0 and inject_100 pull at the product stage must come closer to 1 by at least 0.10: holds.**
- `blank.product.inject_0.pull`: 1.363 -> 1.149, closer by 0.214.
- `blank.product.inject_100.pull`: 1.307 -> 1.123, closer by 0.183.

**(b) inject_10.error must not rise by more than 12 %, and |inject_10.bias| must stay below 0.2: holds.**
- `blank.product.inject_10.error`: 1.740 -> 1.908 mCrab, a rise of 9.7 %.
- `blank.product.inject_10.bias`: 0.061 -> -0.001 sigma.
- The same error rise is what the gate rejects on as a guarded metric.

**(c) chi2/dof of blank and blank_new at the three stages, and lc_z_good, must stay inside 0.85-1.15: holds.**

| Metric | 0035 -> 0038 |
|---|---|
| `blank.trees.chi2_dof` | 0.961 -> 0.950 |
| `blank.product.chi2_dof` | 0.970 -> 0.953 |
| `blank.product_level.chi2_dof` | 0.935 -> 0.930 |
| `blank_new.trees.chi2_dof` | 0.960 -> 0.971 |
| `blank_new.product.chi2_dof` | 0.955 -> 0.969 |
| `blank_new.product_level.chi2_dof` | 0.920 -> 0.927 |
| `blank.product.lc_z_good` | 1.016 -> 1.016 (identical to all digits) |

**(d) Crab at the product stage: holds.**

| Metric | 0035 -> 0038 | Change | Allowed rise |
|---|---|---|---|
| `crab_tested.product.chi2_dof` | 1.136 -> 1.174 | +0.038 | 0.05 |
| `crab_after.product.chi2_dof` | 1.957 -> 1.916 | -0.041 | 0.05 |
| `crab_tested.product.index_scatter` | 0.00645 -> 0.00653 | +0.00007 | 0.0005 |
| `crab_after.product.index_scatter` | 0.00707 -> 0.00686 | -0.00021 | 0.0005 |
| `crab_tested.product.flux_scatter` | 0.753 -> 0.729 % | -0.025 | 0.05 |

## Absolute standards
The candidate meets 10 of 16, against 9 for 0035. The one gained is `blank.product.inject_10.pull`, now 1.142 inside [0.85, 1.15].

Not met:
- `blank.product.sigma_26-100`: 1.031 (limit 0.7)
- `blank.product.sigma_64-73`: 1.047 (limit 1.0)
- `crab_tested.product.index_scatter`: 0.00653 (limit 0.004)
- `crab_tested.product.lc_chi2_bin`: 0.665 (range 0.85-1.15)
- `crab_after.product.chi2_dof`: 1.916 (limit 1.5)
- `crab_after.product.index_scatter`: 0.00686 (limit 0.004)

## Oddities seen while running
- **Controls at exactly zero:** every control moved by exactly 0.0, and the background metrics I looked at (sigma, bias, the Earth-step values, `lc_z_good`) are identical to all digits between the two runs. The card expected the controls to "stay" while being touched through the occultation monitor; the scorecard shows no movement at all there.
- **Run time and counts:** the scorecard took 1619 s against 1532 s for 0035, with exit code 0, 232 metrics and 168 tests passed. Observation counts and observation hashes match 0035 in every suite I read:

| Suite | trees | product / product_level |
|---|---|---|
| blank | 289 | 297 |
| blank_new | 396 | 403 |
| crab_tested | 18 | 18 |
| crab_after | 9 | 9 |

- **Provenance:** 0038 was run at commit `be3f474` with 0 uncommitted files and code hash `6993d7ff1da7cea62df7b0f9`, which equals the code hash in the registration line. 0035 was run at commit `9136dea` with code hash `9c564540d9fa3dfaaa0456eb`, so the code differs between the two runs, as the card's change to `nuisance.py` implies.
- **`quick` field:** both scorecards carry `"quick": 1`. The gate judged them without complaint, so I take it not to mean a `--quick` run.
- **Exit codes:** `gate judge` exited with code 1, which went with the reject verdict and no error text. `page.py` exited 0.
- **Working tree:** the only modified file is `docs/experiments/LEDGER.md` (the 0038 line the gate wrote), and it is uncommitted.

## Files
- C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0038-activation-shapes.json
- C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0038-activation-shapes.config.json
- C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md
- D:\NeuBacH\runs\0038-activation-shapes\scorecard.json
- D:\NeuBacH\runs\0038-activation-shapes\verdict.json
- D:\NeuBacH\runs\0038-activation-shapes\scorecard.png
- D:\NeuBacH\runs\0035-unified-v1-status\scorecard.json
- C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard_0038.log
