## Evaluation of 0048 (csi-ratio): gate verdict REJECT

All numbers below are from `D:/NeuBacH/runs/0048-csi-ratio/verdict.json` (written 2026-12-10T01:41:07), unless marked as from `scorecard.json`.

### Reasons (verbatim from the gate)
1. `5 guarded metrics are worse: crab_tested.trees.chi2_dof, crab_tested.product.chi2_dof, crab_after.trees.chi2_dof, crab_after.product.chi2_dof, crab_after.product.lc_beyond_3`
2. `target not met: blank_new.trees.sigma_26-100 better by 0.0119 (asked 0.02) in 78.7% of the resamples (asked 97.5%)`

`errors` is empty: the gate found the registration, the observation lists and the reference's files in order.

### Targets
| metric | reference -> candidate | change (asked) | share better (asked 97.5 %) | met |
|---|---|---|---|---|
| `blank.trees.sigma_26-100` | 0.8723 -> 0.8102 % | 0.0621 (0.02) | 99.7 %, z 3.43 | yes |
| `blank_new.trees.sigma_26-100` | 0.8713 -> 0.8594 % | 0.0119 (0.02) | 78.7 %, z 0.71 | NO |

### Control
- `blank.product.time_ratio`: 2.135 -> 2.135, moved 6.7e-06 (allowed 0.01): ok.

### Guarded metrics worse (5)
| metric | reference -> candidate | worse by | share worse | z |
|---|---|---|---|---|
| `crab_tested.trees.chi2_dof` | 1.338 -> 1.374 | 0.0353 | 100 % | +4.3 |
| `crab_tested.product.chi2_dof` | 1.249 -> 1.312 | 0.0638 | 99.7 % | +2.8 |
| `crab_after.trees.chi2_dof` | 2.325 -> 2.413 | 0.0887 | 100 % | +3.8 |
| `crab_after.product.chi2_dof` | 2.156 -> 2.266 | 0.1098 | 100 % | +6.5 |
| `crab_after.product.lc_beyond_3` | 0.1234 -> 0.1645 % | 0.0411 | 100 % | +1.1 |

### Guarded metrics better (23)
| metric | reference -> candidate | share worse | z |
|---|---|---|---|
| `blank.trees.sigma_26-100` | 0.8723 -> 0.8102 % | 0.3 % | -3.4 |
| `blank.trees.sigma_27-35` | 1.232 -> 1.144 % | 0 % | -4.1 |
| `blank.trees.sigma_35-50` | 1.010 -> 0.9428 % | 0 % | -3.8 |
| `blank.trees.sigma_73-102` | 0.8799 -> 0.8131 % | 0 % | -3.4 |
| `blank.trees.sigma_102-154` | 0.9984 -> 0.9422 % | 1.7 % | -2.4 |
| `blank.trees.sigma_154-258` | 1.482 -> 1.416 % | 0.7 % | -3.0 |
| `blank.trees.chi2_tail` | 3.534 -> 3.180 % | 0 % | -1.0 |
| `blank.trees.lc_sigma_good` | 1.058 -> 1.014 % | 0 % | -2.7 |
| `blank.product.sigma_26-100` | 0.6374 -> 0.5844 % | 0.3 % | -2.7 |
| `blank.product.sigma_27-35` | 0.8721 -> 0.7969 % | 0 % | -3.3 |
| `blank.product.sigma_35-50` | 0.7620 -> 0.7006 % | 0 % | -3.3 |
| `blank.product.sigma_73-102` | 0.7011 -> 0.6499 % | 0.7 % | -2.5 |
| `blank.product.sigma_102-154` | 0.7216 -> 0.6775 % | 1.3 % | -2.3 |
| `blank.product.sigma_154-258` | 0.8403 -> 0.7893 % | 0.3 % | -2.6 |
| `blank.product.lc_sigma_added` | 0.9666 -> 0.8877 % | 2.3 % | -1.9 |
| `blank.product_level.sigma_27-35` | 0.5730 -> 0.5281 % | 1.3 % | -2.1 |
| `blank.product_level.sigma_35-50` | 0.5268 -> 0.4880 % | 0.7 % | -2.0 |
| `blank.product_level.sigma_102-154` | 0.3912 -> 0.3466 % | 0.3 % | -2.0 |
| `blank.product_level.sigma_154-258` | 0.8403 -> 0.7893 % | 0.3 % | -2.6 |
| `blank.product_level.chi2_tail` | 4.811 -> 3.093 % | 0 % | -2.2 |
| `blank_new.trees.shape_tilt` | 0.7116 -> 0.6787 % | 0 % | -3.8 |
| `blank_new.product_level.sigma_73-102` | 0.5235 -> 0.4809 % | 0 % | -4.9 |
| `blank_new.product_level.sigma_102-154` | 0.5007 -> 0.4660 % | 0 % | -5.1 |

Of the 23, 20 are in the `blank` suite (before 2020-06) and 3 in `blank_new`.

### Standards
Candidate meets 13 of 16; the reference 0045 meets 12 of 16 (from the `absolute` block of the reference run's own `verdict.json`).
- Newly met: `crab_tested.product.lc_chi2_bin` 0.8411 -> 0.8804 (required 0.85 to 1.15).
- Still not met: `crab_tested.product.chi2_dof` 1.312 (<= 1.2), `crab_after.product.chi2_dof` 2.266 (<= 1.5), `crab_after.product.index_scatter` 0.005759 (<= 0.004).

### Readings the card fixed before the result (same `verdict.json`; none of these is named worse by the gate)
- (a) `lc_sigma_good`. The card expected a change below +0.02; the gate's slack is 0.03.
  - `blank.trees` 1.058 -> 1.014 (-0.0438, named better)
  - `blank.product_level` 0.5899 -> 0.5913 (+0.0015, worse in 65 % of resamples)
  - `blank_new.trees` 0.9862 -> 1.009 (+0.0223, worse in 93.3 %) — above the card's own +0.02
  - `blank_new.product_level` 0.6593 -> 0.6687 (+0.0094, worse in 88.3 %)
  - Not among the card's four, for comparison: `blank.product` 0.8086 -> 0.7808; `blank_new.product` 0.8246 -> 0.8473 (+0.0227, worse in 96.3 %).
- `sigma_154-258` of the trees: `blank` 1.482 -> 1.416 (named better); `blank_new` 1.466 -> 1.447 (-0.019, better in 85 %).
- (g) `pair_chi2` (card: must not rise by more than 5):
  - `crab_tested.trees` 64.82 -> 62.75 (-2.07)
  - `crab_tested.product` 74.20 -> 75.71 (+1.52)
  - `crab_after.trees` 98.32 -> 92.63 (-5.69)
  - `crab_after.product` 101.9 -> 100.9 (-1.03)
- `line_mean`:
  - `crab_tested.trees` -1.951 -> -2.021 %
  - `crab_tested.product` -1.766 -> -1.798 %
  - `crab_after.trees` -1.335 -> -1.392 %
  - `crab_after.product` -1.578 -> -1.581 %
- `blank_new.product.sigma_26-100` 0.6725 -> 0.6636 (-0.0089, better in 76 %); `blank.product.sigma_26-100` is in the better list above.
- Readings (b) to (f) of the card are not scorecard metrics and were not evaluated here.

### Checks before the run
1. **Registration: ok.** SHA-256 of `docs/experiments/0048-csi-ratio.json` starts `c46b0a3d772cdbda55ae0333`; line 46 of `harness/register.jsonl` has id 0048 with that hash, registered 2026-12-09T23:51:41, code `170e5b83c5ba041fe1e16182`. The candidate root `E:/NeuBacH/m2_allj1` was created at 23:51:55, after the registration.
2. **Configuration: ok, with one thing to know.** `harness/baseline.json` still describes 0007 (root `D:/NeuBacH/y17_25r_e`), not the reference 0045 (root `E:/NeuBacH/m2_allh3`).
   - Against `harness/baseline.json`: `table`, `reduced`, `seconds` and `starts` are identical in all four suites. `wide_band` differs: `E:/NeuBacH/inputs_v1/wide_band.parquet` and `E:/NeuBacH/crab_m2allj1/wide_band.parquet`, against `D:/NeuBacH/y17_25r/wide_band.parquet` and `D:/NeuBacH/crab_r5/wide_band.parquet`.
   - Against the reference's config: only the root names differ, as the card states. The hashes in the two scorecards are identical for `table`, both `wide_band` files and `seconds`; only the predictions differ.
   - The candidate's model root is neither the baseline's nor the reference's.

### Run
- Scorecard: full (`quick` = 1), no `--sealed`, exit 0, 232 metrics in 1538 s (reference 1576 s; normal).
- Unit tests: 178 passed (reference 177 passed).
- Observations per suite are the same ids in the same order as the reference, so every metric is paired:
  - `blank`: 283 (trees), 291 (product, product_level)
  - `blank_new`: 396, 403
  - `crab_tested`: 18
  - `crab_after`: 9
- `gate judge` returned exit code 1 together with the reject; `verdict.json` was written and the ledger line for 0048 was appended. `page.py` exit 0.
- Files written: the run directory and the 0048 line of `docs/experiments/LEDGER.md` (the only modified file in the working tree, uncommitted). Nothing else was edited; nothing was rerun.

### Odd things seen
- **Code hash differs between the two scorecards.** Candidate `170e5b83c5ba041fe1e16182` (commit c4e5e1b, 0 uncommitted); reference `2546743c7bf4ca180bb1077d` (commit 67e319f, 1 uncommitted). The committed difference in `src/` is 4 lines in `src/neubach/models/structured.py`: positions off the Earth (the fill value in 347 s of P0501293039) are set to NaN in `geometry`. The gate raised no error for it. I cannot see what the reference's one uncommitted file was.
- **The candidate root was finished 66 s before the scorecard started.** The last calibration file, `models_live/eras.json`, was written at 01:14:08 and the scorecard started at 01:15:14. The file lists of `models_live` and `eras` match the reference root's, and no other Python process was running, so the root was complete when scored.
- **`crab_after.product.lc_beyond_3` is named worse at z = +1.1.** Its share worse is 100 % because resamples without a change are not counted (9 observations).
- No errors or tracebacks in any command.

### Paths
- Run: `D:/NeuBacH/runs/0048-csi-ratio` (`scorecard.json`, `verdict.json`, `boot.npz`)
- Figure: `D:/NeuBacH/runs/0048-csi-ratio/scorecard.png`
- Reference: `D:/NeuBacH/runs/0045-calibration-without-short-state`
- Card: `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0048-csi-ratio.json`
- Config: `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0048-csi-ratio.config.json`
- Ledger: `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md`
- Scorecard log: `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/scorecard-0048.log`
