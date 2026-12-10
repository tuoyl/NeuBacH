EVALUATOR REPORT 0042

## Verdict (card reading, against D:/NeuBacH/runs/0041-short-pulse-state)

**reject**. No errors (`errors: []`). Reasons, verbatim:

1. `target not met: blank.product.inject_10.pull better by 0.0564 (asked 0.02) in 82.3% of the resamples (asked 97.5%)`
2. `control moved: blank.trees.sigma_26-100 by 0.0432, allowed 0.03`

The second reason is not the one the card stated beforehand: the control `blank.trees.sigma_26-100` moved beyond its limit. The movement is downward (0.9674 -> 0.9242 %), and the gate also lists this metric under "better".

## Pre-checks

- Registration: SHA-256 of the card starts `3faa1d6d13cc12e500c50887`; `harness/register.jsonl` line 40 has id 0042, that hash, when 2026-12-07T13:24:53. The scorecard was created after it (run started 14:48:39), and the gate raised no registration error.
- Config: `table`, `reduced`, `seconds`, `starts` and `caldb` are the same as in `harness/baseline.json` for all four suites. Model root is `E:/NeuBacH/m2_allg1`, not the baseline's `D:/NeuBacH/y17_25r_e`.
- Config difference from `harness/baseline.json`: `wide_band` of the blank suites is `E:/NeuBacH/inputs_v1/wide_band.parquet` (baseline: `D:/NeuBacH/y17_25r/wide_band.parquet`), and the Crab `wide_band` and predictions are under `E:/NeuBacH/crab_m2allg1`. The card does not explain the wide_band path.
- Against the 0041 config, the 0042 config differs only in the name and `allf1` -> `allg1`.
- Facts to note, not judged: `E:/NeuBacH/m2_allg1` was built twice; the first build exists as `E:/NeuBacH/m2_allg1_first` and was never scored. The card states beforehand that the 97.5 % share may not be reachable because the change sits in one observation.

## Target

| metric | before -> after | change | asked | share of resamples better | met |
|---|---|---|---|---|---|
| blank.product.inject_10.pull | 1.1821 -> 1.1256 | 0.0564 (z 1.02) | 0.02 | 82.3 % (asked 97.5 %) | no |

## Controls

| metric | before -> after | moved | limit | result |
|---|---|---|---|---|
| blank_new.trees.sigma_26-100 | 0.87708 -> 0.87686 % | 0.00022 | 0.005 | held |
| blank_new.product.sigma_26-100 | 0.71967 -> 0.72052 % | 0.00085 | 0.01 | held |
| crab_after.product.chi2_dof | 2.07557 -> 2.07622 | 0.00065 | 0.01 | held |
| crab_tested.product.chi2_dof | 1.21848 -> 1.23873 | 0.02025 | 0.03 | held |
| blank.product.time_ratio | 2.13361 -> 2.13538 | 0.00177 | 0.02 | held |
| blank.trees.sigma_26-100 | 0.96743 -> 0.92422 % | 0.04321 | 0.03 | **moved** |

## Guarded metrics

**Worse: none** (`worse: []`).

**Better: 15** (before -> after; share of resamples worse):

| metric | before -> after | share worse |
|---|---|---|
| blank.raw.earth_step_residual | 0.9443 -> 0.9115 % | 0 % |
| blank.trees.sigma_26-100 | 0.9674 -> 0.9242 % | 0 % |
| blank.trees.sigma_27-35 | 1.348 -> 1.288 % | 0 % |
| blank.trees.sigma_35-50 | 1.143 -> 1.103 % | 0 % |
| blank.trees.sigma_73-102 | 1.010 -> 0.9649 % | 0 % |
| blank.trees.sigma_102-154 | 1.144 -> 1.060 % | 0 % |
| blank.trees.sigma_154-258 | 1.524 -> 1.460 % | 0 % |
| blank.trees.lc_sigma_good | 1.203 -> 1.161 % | 0 % |
| blank.trees.lc_beyond_3 | 2.068 -> 1.968 % | 0 % |
| blank.product.sigma_102-154 | 0.8626 -> 0.8161 % | 0 % |
| blank.product.sigma_154-258 | 1.036 -> 0.9636 % | 0.7 % |
| blank.product.shape_tilt | 0.5906 -> 0.5404 % | 0.3 % |
| blank.product_level.sigma_154-258 | 1.036 -> 0.9636 % | 0.7 % |
| blank.product_level.shape_tilt | 0.5886 -> 0.5404 % | 1 % |
| crab_tested.trees.lc_chi2_bin | 0.6695 -> 0.6944 (target 1) | 0 % |

## Standards

The candidate meets **10 of 16**; the 0041 run meets 9 of 16. The one gained is `blank.product.inject_10.pull` (1.1821 -> 1.1256, band 0.85-1.15).

Not met:

| standard | value | limit |
|---|---|---|
| blank.product.sigma_26-100 | 0.7444 | <= 0.7 |
| crab_tested.product.chi2_dof | 1.2387 | <= 1.2 |
| crab_tested.product.index_scatter | 0.004578 | <= 0.004 |
| crab_tested.product.lc_chi2_bin | 0.7370 | 0.85-1.15 |
| crab_after.product.chi2_dof | 2.0762 | <= 1.5 |
| crab_after.product.index_scatter | 0.005685 | <= 0.004 |

## Observation lists against 0041

Every suite and case has the same observations in the same order, so the comparison is paired throughout:

- blank: trees 283, product 291, product_level 291
- blank_new: trees 396, product 403, product_level 403
- crab_tested: trees 18, product 18
- crab_after: trees 9, product 9

The observation hashes in the metrics agree as well (e.g. `dab7e16e5db30b7c` for blank.product in both runs).

## Requested values (0041 -> 0042, from the two scorecard.json)

| metric | before -> after |
|---|---|
| blank.product.inject_10.pull | 1.1821 -> 1.1256 |
| blank.product.inject_10.error | 1.5632 -> 1.5518 mCrab |
| blank.product.sigma_26-100 | 0.7500 -> 0.7444 % |
| blank.trees.sigma_26-100 | 0.9674 -> 0.9242 % |
| blank.product.time_ratio | 2.1336 -> 2.1354 |
| crab_tested.product.chi2_dof | 1.2185 -> 1.2387 |
| crab_tested.product.pair_chi2 | 74.15 -> 75.81 (27 dof) |
| crab_tested.product.index_scatter | 0.004693 -> 0.004578 |
| crab_tested.product.lc_chi2_bin | 0.7221 -> 0.7370 |
| crab_after.product.chi2_dof | 2.0756 -> 2.0762 |
| blank_new.product.sigma_26-100 | 0.7197 -> 0.7205 % |
| blank_new.trees.sigma_26-100 | 0.8771 -> 0.8769 % |

## Record reading against D:/NeuBacH/runs/0007-calibration-by-era (no card, no ledger)

- **Verdict: "cannot judge"** (gate exit code 2).
- Error, verbatim: `evaluated on other observations than the baseline: blank.product, blank.product.inject_0, blank.product.inject_10, blank.product.inject_100 ...`
- Reasons, verbatim: `8 guarded metrics are worse: blank.trees.bias_50-64, blank.product.inject_10.error, blank.product.inject_100.error, blank.product_level.sigma_27-35, crab_tested.trees.flux_scatter ...`; `no experiment card: nothing was registered to be expected`
- 111 of the 224 compared metrics are unpaired because the observation lists differ.
- **Worse: 8** (0007 -> 0042):

| metric | before -> after | pairing |
|---|---|---|
| blank.trees.bias_50-64 | -0.0308 -> -0.3191 % | unpaired, z 2.97 |
| blank.product.inject_10.error | 1.512 -> 1.5518 mCrab | unpaired, z 2.5 |
| blank.product.inject_100.error | 1.5645 -> 1.6417 mCrab | unpaired, z 4.52 |
| blank.product_level.sigma_27-35 | 0.5825 -> 0.7123 % | unpaired, z 3.03 |
| crab_tested.trees.flux_scatter | 0.6205 -> 0.7094 % | paired, worse in 99.7 % |
| crab_tested.trees.lc_beyond_3 | 0.0 -> 0.0621 % | paired, worse in 100 % |
| crab_tested.product.lc_chi2_bin | 0.8207 -> 0.7370 | paired, worse in 99.7 % |
| crab_after.product.lc_beyond_3 | 0.0411 -> 0.2057 % | paired, worse in 100 % |

- **Better: 49**: 6 in blank.trees, 6 in blank.product and blank.product_level, 32 in blank_new, 5 in crab_tested (trees chi2_dof, pair_chi2, line_scatter; product pair_chi2, line_scatter). The full list is in the record file.
- **Standards: 10 of 16 for the candidate; 0007 meets 12 of 16.** 0007 fails crab_tested.product.chi2_dof 1.2868, crab_tested.product.lc_chi2_bin 0.8207, crab_after.product.chi2_dof 2.1297 and crab_after.product.index_scatter 0.005160. Against 0007 the candidate additionally fails blank.product.sigma_26-100 (0.7444) and crab_tested.product.index_scatter (0.004578).

## Run notes

- The scorecard ran once, 14:48:39 to 15:14:52 local, exit 0: 232 metrics in 1568 s (0041: 1550 s). Full run (`quick` 1), 300 resamples, no `--sealed`.
- Unit tests: 177 passed, 0 failed, 72 warnings.
- Provenance: commit 7b2aeab, 0 uncommitted files, code hash `2546743c7bf4ca180bb1077d`, the same as the code hash in the register line.
- The card judge exited with code 1 (reject); `page.py` exited 0.
- Verdict handling was done as instructed: the card verdict was copied, the record reading run, its verdict copied, and the card verdict restored; `cmp` confirms the run directory's `verdict.json` is identical to the copy.
- `docs/experiments/LEDGER.md` gained exactly one line for 0042, from the card judge; the record reading added none. It is the only modified file in the working tree and is not committed.
- Nothing failed. The sealed directory was not touched, and no code, config, rules or card was edited.

Files are in C:\Users\youli\Documents\Work\NeuBacH\out\harness\0042:
- verdict_card.json
- verdict_record_vs_0007.json

Other paths:
- D:\NeuBacH\runs\0042-saa-timers\scorecard.json
- D:\NeuBacH\runs\0042-saa-timers\verdict.json (the card verdict)
- D:\NeuBacH\runs\0042-saa-timers\scorecard.png (page against 0041)
- C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\LEDGER.md
- C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scorecard_0042.log
- C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\record.log
