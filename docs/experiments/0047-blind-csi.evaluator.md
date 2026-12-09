Evaluation of experiment 0047 (blind-detector CsI monitors): the gate says REJECT.

Both targets were met. The rejection comes from 5 guarded metrics counted as worse and 2 controls that moved more than allowed (both downward). Every number below is from `verdict.json` or the two `scorecard.json` files.

## 1. Checks before the run

- **Registration: passes.** The card's SHA-256 starts `94c5ebdde3306ee9f31d03b4`, which matches line 45 of `harness/register.jsonl` (id 0047, registered 2026-12-09T18:39:01, code `170e5b83c5ba041fe1e16182`). The candidate scorecard was created at 20:33:19, after registration, with the same code hash.
- **Config against the reference run 0045:** it differs only in `name`, `model_root`, the prediction files of all four suites, and the Crab `wide_band` path. `table`, blank `wide_band`, `reduced`, `seconds`, `caldb`, `starts` and the injection flags are identical, and the unchanged files have identical hashes in both runs.
- **Config against `harness/baseline.json`:** that file is still the 0007 config. `table`, `reduced`, `seconds` and `starts` are the same. The blank `wide_band` differs (`D:/NeuBacH/y17_25r/wide_band.parquet` there, `E:/NeuBacH/inputs_v1/wide_band.parquet` here); the card does not explain this, but it is the same file as in 0045.
- **Model root:** `E:/NeuBacH/m2_alli1`, which is neither the baseline's (`D:/NeuBacH/y17_25r_e`) nor the reference's (`E:/NeuBacH/m2_allh3`).

**Does the card name every differing input file?** It names the directories, not the files.
- It names `E:/NeuBacH/m2_alli1`, `E:/NeuBacH/crab_m2alli1` and `crab_new_m2alli1`, and says the config "differs from that of the reference only in the names of the roots". The comparison confirms that statement.
- The three files that actually differ are not spelled out: `m2_alli1/cross_live/test_predictions.parquet`, `crab_m2alli1/predictions.parquet` and `crab_m2alli1/wide_band.parquet`.
- `crab_m2alli1/wide_band.parquet` has the same full hash (`c266bcc5c9494399b124b8f3`) and size (56473602 bytes) as the reference's, so it is the same content under a new path.
- The card names `crab_new_m2alli1`, but the config reads nothing from it. Both Crab suites read `crab_m2alli1`, as the reference config reads only `crab_m2allh3`.

## 2. Run

- The scorecard ran in full (no `--quick`, no `--sealed`), exit 0, 232 metrics in 1547 s; the reference took 1576 s.
- Unit tests: 178 passed, 0 failed (reference: 177 passed).
- Observation lists are identical and in the same order in every suite and case, so all comparisons are paired:

| Suite | trees | product | product_level |
|---|---|---|---|
| blank | 283 | 291 | 291 |
| blank_new | 396 | 403 | 403 |
| crab_tested | 18 | 18 | – |
| crab_after | 9 | 9 | – |

- `gate judge` exited with code 1, which is its code for a reject (`gate.py` line 290), not a failure. `errors` in `verdict.json` is empty.
- `page.py` wrote `D:/NeuBacH/runs/0047-blind-csi/scorecard.png`.
- The gate appended the 0047 line to `docs/experiments/LEDGER.md`; that file is now modified and uncommitted. Nothing else in the repository changed.

## 3. Verdict and reasons, as the gate printed them

```
verdict: REJECT
  5 guarded metrics are worse: blank.trees.sigma_154-258, blank.product_level.lc_sigma_good, blank_new.trees.sigma_154-258, blank_new.trees.lc_sigma_good, blank_new.product_level.lc_sigma_good
  control moved: blank.product.sigma_26-100 by 0.0632, allowed 0.03
  control moved: blank_new.product.sigma_26-100 by 0.0575, allowed 0.03
```

## 4. Targets (both met)

| Metric | Reference | Candidate | Change (asked 0.02) | Share of resamples better | Met |
|---|---|---|---|---|---|
| blank.trees.sigma_26-100 | 0.87233 | 0.81048 | better by 0.0618 (z 2.96) | 1.000 | yes |
| blank_new.trees.sigma_26-100 | 0.87134 | 0.83235 | better by 0.0390 (z 2.46) | 0.9967 | yes |

## 5. Controls (2 of 5 failed)

| Metric | Reference | Candidate | Moved | Allowed | Gate |
|---|---|---|---|---|---|
| blank.product.sigma_26-100 | 0.63745 | 0.57422 | 0.0632 (a decrease) | 0.03 | **not ok** |
| blank_new.product.sigma_26-100 | 0.67248 | 0.61501 | 0.0575 (a decrease) | 0.03 | **not ok** |
| blank.product.sigma_154-258 | 0.84033 | 0.86624 | 0.0259 (up) | 0.05 | ok |
| blank_new.product.sigma_154-258 | 0.89354 | 0.87557 | 0.0180 (down) | 0.05 | ok |
| blank.product.time_ratio | 2.1354 | 2.1354 | 1.9e-05 | 0.01 | ok |

Both failed controls moved downward; the gate also lists them among the metrics that got better (share better 1.000 and 0.9933).

## 6. Guarded metrics: 5 worse, 29 better

**Worse (all in %):**

| Metric | Reference | Candidate | Worse by | Share worse | z |
|---|---|---|---|---|---|
| blank.trees.sigma_154-258 | 1.4815 | 1.5389 | 0.0574 | 0.9933 | +2.2 |
| blank.product_level.lc_sigma_good | 0.58987 | 0.66673 | 0.0769 | 1.000 | +5.7 |
| blank_new.trees.sigma_154-258 | 1.4659 | 1.5299 | 0.0640 | 0.9967 | +2.6 |
| blank_new.trees.lc_sigma_good | 0.98617 | 1.0529 | 0.0668 | 1.000 | +3.6 |
| blank_new.product_level.lc_sigma_good | 0.65934 | 0.72669 | 0.0674 | 1.000 | +4.1 |

**Better (reference -> candidate):**

| Suite and case | Metric | Reference | Candidate |
|---|---|---|---|
| blank.trees | sigma_26-100 | 0.8723 | 0.8105 |
| blank.trees | sigma_27-35 | 1.232 | 1.137 |
| blank.trees | sigma_35-50 | 1.010 | 0.9254 |
| blank.trees | sigma_50-64 | 0.9285 | 0.8730 |
| blank.trees | sigma_73-102 | 0.8799 | 0.8313 |
| blank.trees | chi2_tail | 3.534 | 2.827 |
| blank.product | sigma_26-100 | 0.6374 | 0.5742 |
| blank.product | sigma_27-35 | 0.8721 | 0.7896 |
| blank.product | sigma_35-50 | 0.7620 | 0.6722 |
| blank.product | sigma_50-64 | 0.6306 | 0.5831 |
| blank.product | sigma_73-102 | 0.7011 | 0.6459 |
| blank.product | shape_line | 0.5593 | 0.5231 |
| blank.product_level | sigma_50-64 | 0.4833 | 0.4393 |
| blank_new.trees | sigma_26-100 | 0.8713 | 0.8324 |
| blank_new.trees | sigma_27-35 | 1.215 | 1.159 |
| blank_new.trees | sigma_50-64 | 0.9408 | 0.8663 |
| blank_new.trees | sigma_73-102 | 0.8714 | 0.8334 |
| blank_new.trees | shape_line | 0.8790 | 0.8268 |
| blank_new.trees | shape_tilt | 0.7116 | 0.6657 |
| blank_new.product | sigma_26-100 | 0.6725 | 0.6150 |
| blank_new.product | sigma_27-35 | 0.9071 | 0.8525 |
| blank_new.product | sigma_35-50 | 0.8054 | 0.7435 |
| blank_new.product | sigma_50-64 | 0.6943 | 0.6199 |
| blank_new.product | sigma_73-102 | 0.7125 | 0.6438 |
| blank_new.product | sigma_102-154 | 0.7878 | 0.7197 |
| blank_new.product | shape_line | 0.6246 | 0.5822 |
| blank_new.product_level | sigma_50-64 | 0.4881 | 0.4443 |
| blank_new.product_level | sigma_102-154 | 0.5007 | 0.4384 |
| blank_new.product_level | shape_line | 0.5934 | 0.5532 |

**Standards:** the candidate meets 12 of 16; the reference values meet the same 12. Missed in both runs:

| Standard | Limit | Candidate | Reference |
|---|---|---|---|
| crab_tested.product.chi2_dof | at most 1.2 | 1.253 | 1.2486 |
| crab_tested.product.lc_chi2_bin | 0.85 to 1.15 | 0.83331 | 0.84112 |
| crab_after.product.chi2_dof | at most 1.5 | 2.2408 | 2.1558 |
| crab_after.product.index_scatter | at most 0.004 | 0.0056085 | 0.0058354 |

## 7. Requested values (reference -> candidate; "sw" is the share of resamples worse)

**Blank-sky error ratios**
- blank.product.chi2_dof: 0.98112 -> 0.97960
- blank_new.product.chi2_dof: 0.97234 -> 0.97630

(The five control metrics you asked for are in section 5.)

**Light-curve metrics, blank**

| Case | Metric | Reference | Candidate | sw |
|---|---|---|---|---|
| trees | lc_z_good | 1.0074 | 1.0101 | |
| trees | lc_sigma_good | 1.0576 | 1.0613 | 0.59 |
| trees | lc_beyond_3 | 1.0175 | 1.1009 | 0.70 |
| product | lc_z_good | 1.0047 | 0.99525 | |
| product | lc_sigma_good | 0.80863 | 0.82490 | 0.79 |
| product | lc_z_added | 1.0224 | 0.98787 | |
| product | lc_sigma_added | 0.96658 | 0.90039 | 0.05 |
| product | lc_z_after | 0.98249 | 0.94098 | |
| product | lc_sigma_after | 0.93461 | 0.87763 | 0.06 |
| product | lc_beyond_3 | 0.57741 | 0.52689 | |
| product_level | lc_z_good | 1.0050 | 0.99930 | |
| product_level | lc_sigma_good | 0.58987 | 0.66673 | 1.00 (worse) |
| product_level | lc_z_added | 1.0463 | 0.99393 | |
| product_level | lc_sigma_added | 0.83536 | 0.80544 | |
| product_level | lc_z_after | 0.99780 | 0.97362 | |
| product_level | lc_sigma_after | 0.82179 | 0.79251 | |
| product_level | lc_beyond_3 | 0.37532 | 0.33201 | |

**Light-curve metrics, blank_new**

| Case | Metric | Reference | Candidate | sw |
|---|---|---|---|---|
| trees | lc_z_good | 0.98142 | 0.98433 | |
| trees | lc_sigma_good | 0.98617 | 1.0529 | 1.00 (worse) |
| trees | lc_beyond_3 | 1.0793 | 1.3257 | 0.98, not counted |
| product | lc_z_good | 1.0167 | 1.0085 | |
| product | lc_sigma_good | 0.82457 | 0.86163 | 0.973, not counted |
| product | lc_z_added | 0.99269 | 0.97175 | |
| product | lc_sigma_added | 1.1107 | 1.0606 | |
| product | lc_z_after | 0.83399 | 0.84221 | |
| product | lc_sigma_after | 1.0817 | 1.0641 | |
| product | lc_beyond_3 | 1.0751 | 0.92392 | |
| product_level | lc_z_good | 1.0292 | 1.0205 | |
| product_level | lc_sigma_good | 0.65934 | 0.72669 | 1.00 (worse) |
| product_level | lc_z_added | 1.0205 | 1.0015 | |
| product_level | lc_sigma_added | 0.99561 | 0.98217 | |
| product_level | lc_z_after | 0.79705 | 0.81743 | |
| product_level | lc_sigma_after | 0.92935 | 0.96092 | 0.84 |
| product_level | lc_beyond_3 | 0.82118 | 0.77804 | |

**bias_154-258 (%)**

| Metric | Reference | Candidate |
|---|---|---|
| blank.trees | -0.11277 | -0.10549 |
| blank.product (product_level identical) | -0.04077 | -0.02285 |
| blank_new.trees | -0.00160 | -0.03334 |
| blank_new.product (product_level identical) | +0.00306 | -0.00901 |

**Crab.** The scorecard has no metric called "normalisation"; it carries `flux_scatter` and a per-observation `flux50`, whose mean over observations I give from the `cases` of each `scorecard.json`.

| Metric | crab_tested.trees | crab_tested.product | crab_after.trees | crab_after.product |
|---|---|---|---|---|
| pair_chi2 | 64.815 -> 62.702 | 74.196 -> 74.696 | 98.318 -> 85.507 | 101.90 -> 91.408 |
| pair_chi2 change | -2.11 | +0.50 | -12.81 (sw 0.053) | -10.49 (sw 0.14) |
| chi2_dof | 1.3383 -> 1.3611 (sw 0.87) | 1.2486 -> 1.2530 (sw 0.53) | 2.3245 -> 2.4042 (sw 0.967) | 2.1558 -> 2.2408 (sw 0.98) |
| line_mean (%) | -1.9505 -> -1.9227 | -1.7663 -> -1.7909 | -1.3352 -> -1.3838 | -1.5780 -> -1.5775 |
| index | 2.1057 -> 2.1044 | 2.1048 -> 2.1036 | 2.1086 -> 2.1072 | 2.1065 -> 2.1060 |
| index_scatter | 0.0038279 -> 0.0036497 | 0.0036992 -> 0.0036427 | 0.0066109 -> 0.0065691 | 0.0058354 -> 0.0056085 |
| flux_scatter (%) | 0.65346 -> 0.65393 | 0.70183 -> 0.68233 | 1.0120 -> 1.0313 | 1.0295 -> 1.0390 |
| mean flux50 | 0.0022879 -> 0.0022883 | 0.0022892 -> 0.0022888 | 0.0022834 -> 0.0022837 | 0.0022864 -> 0.0022859 |

None of the four `chi2_dof` changes is counted as worse by the gate.

## 8. Card against the numbers

- **"the blank sky loses nothing" (hypothesis):** the gate counts 5 guarded blank-sky metrics as worse (section 6). The trial numbers in the card for 154-258 keV were about level (1.57 -> 1.59 and 1.31 -> 1.35); the scorecard trees give 1.4815 -> 1.5389 and 1.4659 -> 1.5299.
- **Controls on product sigma_26-100 (within 0.03):** they moved by 0.063 and 0.057, both downward.
- **Reference values in the card's notes:** all agree with the reference scorecard (0.872, 0.871, 0.637, 0.840, 0.894, 2.135), except `blank_new.product.sigma_26-100`, noted as 0.673 where the scorecard has 0.67248.
- **Trial sizes in the target notes:** -0.10 and -0.05; measured -0.062 and -0.039. Both still exceed the registered 0.02.
- **Reading (b), blank bias_154-258 within 0.1:** holds; the largest move is 0.032 (blank_new.trees). The other half of (b), the Crab background falling 0.3-0.4 % at 154-258 keV, is not a scorecard metric and I did not check it.
- **Reading (c), pair_chi2 must not rise by more than 5:** holds; the changes are -2.11, +0.50, -12.81 and -10.49.
- **Reading (f), blank lc_z_good and chi2_dof stay within their standards:** holds (blank.product.chi2_dof 0.9796, lc_z_good 0.99525, lc_z_added 0.98787, lc_z_after 0.94098).
- **Readings (a), (d), (e):** not scorecard quantities; not checked.
- **"no second may be lost":** `blank.product.time_ratio` moved by 1.9e-05 and `crab_tested.product.time_ratio` by 4.3e-06, so not exactly zero. Observation counts and Crab exposures are unchanged.
- **Wording inside the card:** `cost` says "no fit", while `change` describes a new root built by `scripts/m2/forward_all.sh` with `--epochs 120`, seeds 0-3. I did not verify which is right.

## 9. Odd things seen

- **Code hash differs between the two runs.** Candidate: `170e5b83c5ba041fe1e16182` at commit d823321 with 0 uncommitted files. Reference: `2546743c7bf4ca180bb1077d` at commit 67e319f with 1 uncommitted file. Between those commits `src/` changed only in `src/neubach/models/structured.py` (+4 lines, commit 5ae41b4, the `geometry()` fill-value fix), with one test added. The gate raised no error about it.
- **`blank.product.outside` and `blank.product_level.outside` (info metrics) went from 0.34364 % to 0.** `blank_new` is unchanged at 0.24814.
- **Flag shares moved in `blank` only:** `blank.trees.flagged` 1.0601 -> 0.70671 and `blank.product.flagged` 27.491 -> 26.804; `blank_new` is unchanged.
- **Metrics worse in nearly every resample but not counted by the gate:**
  - `blank.product.inject_0.error`, `inject_10.error`, `inject_100.error`: 1.3104 -> 1.3334, 1.3185 -> 1.3424, 1.3869 -> 1.4127 mCrab, share worse 1.00 each.
  - `crab_tested.product.lc_beyond_3`: 0.053691 -> 0.080537, share worse 1.00.
  - `crab_tested.trees.chi2_worst` (not guarded): 2.0079 -> 2.0570, share worse 0.993.
- **`blank_new.product.lc_z_after` is 0.834 in the reference and 0.842 in the candidate,** below 0.85 in both; it is not one of the absolute standards.
- When I started, another Python process (`scratchpad/e47/leaksize47.py`, not mine) was running; it ended within about 20 s and the scorecard was started after that.
- `docs/state.md` and `harness/baseline.json` still name 0007 as the baseline; the judgement was made against 0045 as instructed.

## Files

- `D:/NeuBacH/runs/0047-blind-csi/scorecard.json`
- `D:/NeuBacH/runs/0047-blind-csi/verdict.json`
- `D:/NeuBacH/runs/0047-blind-csi/scorecard.png`
- `D:/NeuBacH/runs/0047-blind-csi/boot.npz`
- `D:/NeuBacH/runs/0045-calibration-without-short-state/scorecard.json` (reference, untouched)
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (0047 line appended by the gate, uncommitted)
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0047-blind-csi.json` and `0047-blind-csi.config.json` (unchanged)
- `C:/Users/youli/Documents/Work/NeuBacH/harness/register.jsonl` (line 45)
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval47_scorecard.log` (scorecard log)
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/eval47/extract.py` and `out.txt` (read-only extraction; `out.txt` has long lines truncated)
