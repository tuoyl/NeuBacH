## Evaluation of 0045 (calibration without short-pulse state)

**Card verdict: REJECT.** All three targets were met, but two guarded Crab metrics got worse and one control moved (towards better). Nothing failed while running; I committed nothing.

### Checks before the run
- **Registration:** the card's SHA-256 starts `099a27d55cc75fe6a717f606`, and line 43 of `harness/register.jsonl` holds id 0045 with that hash (registered 2026-12-07T18:26:37, before the scorecard at 19:19).
- **Configuration:** it is identical to `docs/experiments/0043-occulted-in-fit.config.json` except that the root is `E:/NeuBacH/m2_allh3` and the Crab directory `E:/NeuBacH/crab_m2allh3`. The table, reduced data, `crab_frozen/seconds.parquet`, `inputs_v1/wide_band.parquet` and the `starts` are the same.
- **Against `harness/baseline.json`:** predictions and wide_band differ, as for cards 0039-0043; the card's `change` names the new root. The model root is neither the baseline's (`D:/NeuBacH/y17_25r_e`) nor 0043's (`m2_allh1`).

### Card verdict (against `D:/NeuBacH/runs/0043-occulted-in-fit`)
Reasons, verbatim:
1. `2 guarded metrics are worse: crab_tested.trees.chi2_dof, crab_tested.product.chi2_dof`
2. `control moved: blank.product.sigma_26-100 by 0.0196, allowed 0.015`

The `errors` list is empty.

**Targets (all met):**

| Metric | 0043 | 0045 | Change | Asked | Share of resamples better |
|---|---|---|---|---|---|
| `blank.trees.lc_z_good` | 0.347 | 1.007 | +0.646 | 0.4 | 100% |
| `blank.trees.chi2_dof` | 0.7832 | 0.978 | +0.195 | 0.1 | 100% |
| `crab_tested.trees.lc_chi2_bin` | 0.2953 | 0.731 | +0.436 | 0.2 | 100% |

**Controls:**

| Metric | 0043 | 0045 | Moved | Allowed | Result |
|---|---|---|---|---|---|
| `blank.trees.sigma_26-100` | 0.8723 | 0.8723 | 0.0 | 0.001 | ok |
| `blank_new.product.sigma_26-100` | 0.6726 | 0.6725 | 0.000144 | 0.001 | ok |
| `crab_after.product.chi2_dof` | 2.156 | 2.156 | 0.0000252 | 0.005 | ok |
| `blank.product.sigma_26-100` | 0.6571 | 0.6374 | 0.0196 | 0.015 | **moved** |
| `blank.product.time_ratio` | 2.135 | 2.135 | 0.00025 | 0.005 | ok |

The control that moved went towards better (smaller), in 100% of the resamples (z = -6.0).

**Guarded metrics worse (2):**
- `crab_tested.trees.chi2_dof`: 1.059 -> 1.338, worse in 100% of the resamples (+6.0 sigma).
- `crab_tested.product.chi2_dof`: 1.164 -> 1.249, worse in 99.67% (+2.0 sigma).

**Guarded metrics better (17):**

| Metric | 0043 | 0045 | Share better |
|---|---|---|---|
| `blank.trees.chi2_dof` | 0.7832 | 0.978 | 100% |
| `blank.trees.lc_z_good` | 0.347 | 1.007 | 100% |
| `blank.product.chi2_dof` | 0.9199 | 0.9811 | 100% |
| `blank.product.lc_z_good` | 0.8677 | 1.005 | 100% |
| `blank.product.lc_z_added` | 0.8593 | 1.022 | 98.7% |
| `blank.product.lc_sigma_added` | 0.997 % | 0.9666 % | 100% |
| `blank.product.lc_z_after` | 0.8048 | 0.9825 | 99.7% |
| `blank.product.lc_beyond_3` | 0.6714 % | 0.5774 % | 100% |
| `blank.product.inject_0.error` | 1.381 mCrab | 1.310 mCrab | 100% |
| `blank.product.inject_10.error` | 1.389 mCrab | 1.319 mCrab | 100% |
| `blank.product.inject_100.error` | 1.454 mCrab | 1.387 mCrab | 100% |
| `blank.product_level.chi2_dof` | 0.9148 | 0.9708 | 99.7% |
| `blank.product_level.lc_z_good` | 0.861 | 1.005 | 100% |
| `blank.product_level.lc_sigma_good` | 0.638 % | 0.5899 % | 100% |
| `blank.product_level.lc_z_after` | 0.7955 | 0.9978 | 99.7% |
| `crab_tested.trees.lc_chi2_bin` | 0.2953 | 0.731 | 100% |
| `crab_tested.product.lc_chi2_bin` | 0.7787 | 0.8411 | 99.3% |

**Standards:** the candidate meets 12 of 16; 0043 also meets 12 of 16, but a different set. Not met by 0045:
- `crab_tested.product.chi2_dof` 1.249 (limit 1.2 or less); 0043 met it with 1.164.
- `crab_tested.product.lc_chi2_bin` 0.8411 (range 0.85-1.15).
- `crab_after.product.chi2_dof` 2.156 (limit 1.5 or less).
- `crab_after.product.index_scatter` 0.005835 (limit 0.004 or less).

0045 regains `blank.product.lc_z_after` (0.8048 -> 0.9825), which 0043 had lost. Counts for the references are computed from the reference values in the verdict files against the same bounds.

**Pairing:** all suites are paired. 205 of 232 metrics are paired; the remaining 27 carry no resample error (information metrics), and there is no "other observations" error.

### Record reading against `D:/NeuBacH/runs/0042-saa-timers` (no card, no ledger)
**Verdict: REJECT.** Reasons, verbatim:
1. `5 guarded metrics are worse: blank.trees.bias_64-73, blank_new.trees.bias_26-100, blank_new.trees.bias_27-35, blank_new.trees.shape_line, crab_after.product.chi2_dof`
2. `no experiment card: nothing was registered to be expected`

**Worse (5), all paired:**

| Metric | 0042 | 0045 | Share worse | Sigma |
|---|---|---|---|---|
| `blank.trees.bias_64-73` | -0.2029 % | -0.2421 % | 99.3% | +3.0 |
| `blank_new.trees.bias_26-100` | 0.1158 % | 0.1515 % | 99.0% | +2.3 |
| `blank_new.trees.bias_27-35` | 0.1502 % | 0.2136 % | 99.0% | +2.7 |
| `blank_new.trees.shape_line` | 0.7882 % | 0.879 % | 100% | +4.6 |
| `crab_after.product.chi2_dof` | 2.076 | 2.156 | 100% | +3.0 |

These are exactly the five the card's `controls_note` (d) lists as left over from 0043.

**Better (54), all paired** (values 0042 -> 0045; share of resamples better):

*blank.trees*
- `sigma_26-100` 0.9242 -> 0.8723 % (99.7%)
- `sigma_27-35` 1.288 -> 1.232 % (99.3%)
- `sigma_35-50` 1.103 -> 1.010 % (100%)
- `sigma_73-102` 0.9649 -> 0.8799 % (100%)
- `sigma_102-154` 1.060 -> 0.9984 % (100%)
- `lc_sigma_good` 1.161 -> 1.058 % (100%)
- `lc_beyond_3` 1.968 -> 1.018 % (100%)

*blank.product*
- `sigma_26-100` 0.7444 -> 0.6374 % (100%)
- `sigma_27-35` 0.9899 -> 0.8721 % (100%)
- `sigma_35-50` 0.8775 -> 0.762 % (100%)
- `sigma_50-64` 0.7339 -> 0.6306 % (99.7%)
- `sigma_64-73` 0.5731 -> 0.5069 % (99.7%)
- `sigma_73-102` 0.8397 -> 0.7011 % (100%)
- `sigma_102-154` 0.8161 -> 0.7216 % (100%)
- `sigma_154-258` 0.9636 -> 0.8403 % (100%)
- `shape_tilt` 0.5404 -> 0.4093 % (100%)
- `lc_sigma_good` 0.9594 -> 0.8086 % (100%)
- `lc_beyond_3` 1.068 -> 0.5774 % (98%)
- `inject_0.error` 1.542 -> 1.310 mCrab (100%)
- `inject_10.error` 1.552 -> 1.319 mCrab (100%)
- `inject_100.error` 1.642 -> 1.387 mCrab (100%)

*blank.product_level*
- `sigma_26-100` 0.4942 -> 0.3943 % (99.3%)
- `sigma_27-35` 0.7123 -> 0.573 % (100%)
- `sigma_35-50` 0.6606 -> 0.5268 % (100%)
- `sigma_64-73` 0.506 -> 0.4517 % (99.3%)
- `sigma_73-102` 0.5529 -> 0.4575 % (98.7%)
- `sigma_154-258` 0.9636 -> 0.8403 % (100%)
- `shape_tilt` 0.5404 -> 0.4094 % (100%)
- `lc_sigma_good` 0.6892 -> 0.5899 % (100%)

*blank_new.raw and blank_new.trees*
- `blank_new.raw.earth_step_residual` 1.062 -> 0.7699 % (99%)
- `blank_new.trees.lc_sigma_good` 1.078 -> 0.9862 % (100%)

*blank_new.product*
- `sigma_26-100` 0.7205 -> 0.6725 % (99.7%)
- `sigma_27-35` 0.976 -> 0.9071 % (98.7%)
- `bias_35-50` -0.1692 -> -0.1046 % (100%)
- `sigma_50-64` 0.757 -> 0.6943 % (100%)
- `sigma_73-102` 0.770 -> 0.7125 % (100%)
- `sigma_154-258` 1.010 -> 0.8935 % (98%)
- `shape_tilt` 0.5879 -> 0.5461 % (99.3%)
- `chi2_dof` 0.9412 -> 0.9723 (98.7%)
- `lc_sigma_good` 0.9018 -> 0.8246 % (100%)

*blank_new.product_level*
- `sigma_27-35` 0.7726 -> 0.6931 % (100%)
- `bias_35-50` -0.2271 -> -0.1478 % (99.7%)
- `sigma_64-73` 0.530 -> 0.4888 % (99.7%)
- `sigma_154-258` 1.010 -> 0.8935 % (98%)
- `shape_tilt` 0.5819 -> 0.5456 % (98%)
- `chi2_dof` 0.8988 -> 0.928 (98.7%)
- `lc_sigma_good` 0.7379 -> 0.6593 % (100%)

*Crab*
- `crab_tested.trees.flux_scatter` 0.7094 -> 0.6535 % (99%)
- `crab_tested.trees.pair_chi2` 70.58 -> 64.82 (97.7%)
- `crab_tested.trees.lc_chi2_bin` 0.6944 -> 0.731 (99.3%)
- `crab_tested.trees.lc_beyond_3` 0.06207 -> 0 % (100%)
- `crab_tested.product.lc_chi2_bin` 0.737 -> 0.8411 (100%)
- `crab_after.product.line_scatter` 0.4131 -> 0.3271 % (99%)
- `crab_after.product.lc_beyond_3` 0.2057 -> 0.1234 % (100%)

**Standards:** 0045 meets 12 of 16; 0042 meets 10 of 16. Not met by 0042:
- `blank.product.sigma_26-100` 0.7444
- `crab_tested.product.chi2_dof` 1.239
- `crab_tested.product.index_scatter` 0.004578
- `crab_tested.product.lc_chi2_bin` 0.737
- `crab_after.product.chi2_dof` 2.076
- `crab_after.product.index_scatter` 0.005685

Against 0042, 0045 gains `blank.product.sigma_26-100` (0.6374) and `crab_tested.product.index_scatter` (0.003699) and loses none.

### Record reading against `D:/NeuBacH/runs/0007-calibration-by-era`
**Verdict: CANNOT JUDGE.** The error is `evaluated on other observations than the baseline: blank.product, blank.product.inject_0, blank.product.inject_10, blank.product.inject_100 ...`. The `blank` suite is unpaired (88 metrics of `blank.trees`, `blank.product`, `blank.product_level`); `blank_new` and Crab are paired. The reasons also carry `no experiment card: nothing was registered to be expected`.

Counts: 3 worse, 64 better. The worse:
- `blank.trees.bias_50-64`: -0.03083 -> -0.3388 % (+3.2 sigma, unpaired, no share).
- `blank_new.product.lc_z_after`: 1.007 -> 0.834, worse in 99.3% (+3.3 sigma).
- `crab_after.product.lc_beyond_3`: 0.04114 -> 0.1234 %, worse in 100% (+1.7 sigma).

Standards: 0045 meets 12 of 16; 0007 meets 12 of 16, and the same four are unmet (0007 values: `crab_tested.product.chi2_dof` 1.287, `crab_tested.product.lc_chi2_bin` 0.8207, `crab_after.product.chi2_dof` 2.13, `crab_after.product.index_scatter` 0.00516).

### Requested values, 0042 | 0043 | 0045

| Metric | 0042 | 0043 | 0045 |
|---|---|---|---|
| `blank.product.inject_10.pull` | 1.126 | 1.097 | 1.069 |
| `blank.product.inject_10.error` (mCrab) | 1.552 | 1.389 | 1.319 |
| `blank.product.chi2_dof` | 0.9681 | 0.9199 | 0.9811 |
| `blank.product.lc_z_good` | 0.9876 | 0.8677 | 1.005 |
| `blank.product.lc_z_added` | 0.9649 | 0.8593 | 1.022 |
| `blank.product.lc_z_after` | 0.8971 | 0.8048 | 0.9825 |
| `blank.trees.lc_z_good` | 0.9751 | 0.347 | 1.007 |
| `blank.trees.chi2_dof` | 0.9552 | 0.7832 | 0.978 |
| `crab_tested.trees.lc_chi2_bin` | 0.6944 | 0.2953 | 0.731 |
| `crab_tested.product.chi2_dof` | 1.239 | 1.164 | 1.249 |
| `crab_tested.product.lc_chi2_bin` | 0.737 | 0.7787 | 0.8411 |
| `crab_tested.product.line_mean` | -1.859 | -1.764 | -1.766 |
| `crab_after.product.chi2_dof` | 2.076 | 2.156 | 2.156 |
| `blank.product.sigma_26-100` (%) | 0.7444 | 0.6571 | 0.6374 |
| `blank_new.product.sigma_26-100` (%) | 0.7205 | 0.6726 | 0.6725 |

Two further values that bear on the readings:
- `crab_tested.trees.chi2_dof` is 1.297 | 1.059 | 1.338, so the guarded metric that got worse against 0043 sits slightly above its 0042 value.
- `blank_new.product.lc_z_after` is 0.8427 | 0.8342 | 0.834 (0007: 1.007). It is below 0.85 in all three, is not among the 16 standards, and this card does not change it.

### Readings the card fixed beforehand (values only)
- **(a)** `blank.product.lc_z_good`, `lc_z_added`, `lc_z_after` and `chi2_dof` all moved towards 1; `lc_z_after` is back inside 0.85-1.15.
- **(b)** `blank.product.inject_10.pull` is 1.069, inside 0.85-1.15; it fell rather than rose, and the stated error is 1.319 mCrab.
- **(c)** `crab_tested.product.chi2_dof` rose to 1.249, above the standard of 1.2; `line_mean` is unchanged (-1.764 -> -1.766).
- **(d)** The five leftover reasons of 0043 are exactly the five worse metrics against 0042.

### Oddities
- **Run time:** the scorecard took 1576 s (0043: 1570 s, 0042: 1568 s), which is normal. It produced 232 metrics; 177 tests passed with 72 warnings.
- **Observation counts:** blank trees 283, blank product 291, blank_new trees 396, blank_new product 403, crab_tested 18, crab_after 9. They pair fully with 0043 and 0042.
- **Gate exit codes:** 1 for the two rejects and 2 for cannot judge; these are verdict codes, not failures.
- **Ledger:** the card judgement appended one line for 0045 to `docs/experiments/LEDGER.md` (reject); the record readings added none. The working tree now has `docs/experiments/LEDGER.md` and `harness/register.jsonl` modified and `out/harness/0045/` new.
- **Verdict restore:** the card verdict was restored into the run directory; `cmp` against `verdict_card.json` reports them identical.

### Files
- `D:/NeuBacH/runs/0045-calibration-without-short-state/scorecard.json`
- `D:/NeuBacH/runs/0045-calibration-without-short-state/verdict.json` (card verdict, restored)
- `D:/NeuBacH/runs/0045-calibration-without-short-state/scorecard.png` (page against 0043)
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0045/verdict_card.json`
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0045/verdict_record_vs_0042.json`
- `C:/Users/youli/Documents/Work/NeuBacH/out/harness/0045/verdict_record_vs_0007.json`
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/scorecard_0045.log` (scorecard log)
