## 0050 evaluation: gate verdict ACCEPT, no reasons, no errors

Run `D:/NeuBacH/runs/0050-source-out-of-csi-v2` judged against `D:/NeuBacH/runs/0045-calibration-without-short-state`. All numbers below are from `D:/NeuBacH/runs/0050-source-out-of-csi-v2/verdict.json`, except the pre-checks and the run facts (scorecard log and the two `scorecard.json`).

### Pre-checks
- **Card registered with its present content:** SHA-256 of `docs/experiments/0050-source-out-of-csi-v2.json` starts `37cf53140dd539682dc4aced`; line 48 of `harness/register.jsonl` has id `0050` and that hash (registered 2026-12-10T03:55:26, code `170e5b83c5ba041fe1e16182`).
- **Config against `harness/baseline.json`:**
  - `table` is the same in both blank suites (`D:/NeuBacH/y17_25r/table.parquet`); `reduced`, `seconds`, `starts`, `caldb` are the same.
  - The blank `wide_band` is `E:/NeuBacH/inputs_v1/wide_band.parquet`, not the `D:/NeuBacH/y17_25r/wide_band.parquet` of `harness/baseline.json`. It is the file of the reference run 0045, which is not the run of `harness/baseline.json`.
  - The card says the config "differs from the reference's only in the names of the roots". Checked against `docs/experiments/0045-calibration-without-short-state.config.json`: true (`m2_allh3` -> `m2_allm1`, `crab_m2allh3` -> `crab_m2allm1`).
  - Model root `E:/NeuBacH/m2_allm1` is neither the baseline's (`D:/NeuBacH/y17_25r_e`) nor the reference's (`E:/NeuBacH/m2_allh3`).
- The run directory did not exist before the run.

### Commands
All three exited 0.
- Scorecard: 232 metrics in 1541 s (reference 1576 s), full run (`quick` 1, 300 resamples), 04:49 to 05:15.
- Gate: `verdict: ACCEPT`; it appended the 0050 line to `docs/experiments/LEDGER.md` (the only modified file in the repository, uncommitted).
- Page: `D:/NeuBacH/runs/0050-source-out-of-csi-v2/scorecard.png`.

### Verdict
- `verdict`: **accept**
- `reasons`: `[]` (empty)
- `errors`: `[]` (empty)

### Targets
| metric | reference | candidate | change (improvement) | asked | z | share of resamples better | met |
|---|---|---|---|---|---|---|---|
| `crab_tested.product.chi2_dof` | 1.24857 | 1.20501 | 0.04356 | 0.02 | 3.98 | 1.000 | yes |
| `crab_tested.trees.chi2_dof` | 1.33827 | 1.31345 | 0.02481 | 0.01 | 2.48 | 0.9833 (asked 0.975) | yes |

### Controls
| metric | reference | candidate | moved | within | share worse / better | ok |
|---|---|---|---|---|---|---|
| `blank.trees.sigma_26-100` | 0.872331 | 0.872331 | 0 | 0.002 | none (identical) | yes |
| `blank_new.trees.sigma_26-100` | 0.871342 | 0.871342 | 0 | 0.002 | none (identical) | yes |
| `blank.product.sigma_26-100` | 0.637445 | 0.637410 | 3.52e-05 (lower) | 0.005 | worse 0, better 1.0 | yes |
| `blank.product.time_ratio` | 2.13539 | 2.13539 | 0 | 0.005 | none (identical) | yes |

### Worse and better lists
- `worse`: `[]` (empty).
- `better`: `crab_tested.product.chi2_dof`, 1.249 -> 1.205, worse in 0 % of the resamples, z -3.98. It is the only entry.

### Absolute standards
Candidate meets 12 of 16; the reference values in the same verdict file also meet 12 of 16, and the same four fail.

| failing standard | limit | reference | candidate |
|---|---|---|---|
| `crab_tested.product.chi2_dof` | <= 1.2 | 1.24857 | 1.20501 |
| `crab_tested.product.lc_chi2_bin` | 0.85 to 1.15 | 0.841125 | 0.845833 |
| `crab_after.product.chi2_dof` | <= 1.5 | 2.15579 | 2.17678 |
| `crab_after.product.index_scatter` | <= 0.004 | 0.0058354 | 0.00586205 |

The 12 met: `tests.failed` 0; `blank.product.sigma_26-100` 0.6374; `sigma_64-73` 0.5069; `bias_26-100` -0.1032; `chi2_dof` 0.9811; `lc_z_good` 1.0047; `lc_z_added` 1.0224; `lc_z_after` 0.9825; `inject_10.pull` 1.0737; `inject_10.bias` 0.0173; `time_ratio` 2.135; `crab_tested.product.index_scatter` 0.003633.

### Oddities

**Run facts**
- No errors or tracebacks in the scorecard log. Unit tests: 178 passed, 0 failed, 72 warnings (reference: 177 passed, 72 warnings).
- Observation lists and their order are identical to the reference in every suite and case, with the same exposures: blank 283 / 291 / 291, blank_new 396 / 403 / 403, crab_tested 18 / 18, crab_after 9 / 9.
- No metric is missing on either side (232 on both). `tests.failed` is the only non-info metric marked unpaired.
- Input hashes: all blank inputs, both Crab `wide_band` and `seconds` are the same as the reference's; only the Crab `predictions.parquet` differs.
- The scorecard recorded commit `1f18ab3`, 0 uncommitted files, code hash `170e5b83c5ba041fe1e16182`, equal to the code hash in the register line. HEAD moved during the session (it was `1780018` at the start; three newer commits about the mentor role and roadmap are now on the branch). I did not make them.
- The card's `change` lists `docs/experiments/0050-source-out-of-csi-v2.md` and `.evaluator.md`; neither exists yet.

**Guarded metrics that moved the wrong way without being counted worse**

93 of 232 metrics differ at all. Slack below is the gate's formula with the rules stored in the verdict file.

`crab_after` (9 observations):
| metric | reference | candidate | worse by | slack | share worse |
|---|---|---|---|---|---|
| `product.chi2_dof` | 2.15579 | 2.17678 | 0.0210 | 0.0431 | 0.953 |
| `trees.index_scatter` | 0.00661089 | 0.00666695 | 5.6e-05 | 0.02 | 1.000 (z 4.1) |
| `product.index_scatter` | 0.0058354 | 0.00586205 | 2.7e-05 | 0.02 | 0.976 |
| `trees.pair_chi2` | 98.318 | 99.176 | 0.858 | 1.97 | 0.983 |
| `product.pair_chi2` | 101.898 | 102.308 | 0.410 | 2.04 | 0.787 |
| `trees.line_scatter` | 0.98667 | 0.99053 | 0.0039 | 0.03 | 0.817 |
| `product.line_scatter` | 0.32708 | 0.32782 | 0.0007 | 0.03 | 0.62 |
| `trees.lc_chi2_bin` | 0.80277 | 0.80093 | 0.0018 | 0.02 | 0.567 |

- Not guarded: `crab_after.trees.chi2_worst` 5.3557 -> 5.4904 (share worse 0.67); `crab_after.product.chi2_worst` 5.8150 -> 5.9091 (share worse 0.973, z 3.7).
- Moved the right way in `crab_after`: `trees.chi2_dof` 2.32453 -> 2.32149; `trees.flux_scatter` 1.01202 -> 1.00870 (share better 0.957); `product.flux_scatter` 1.02952 -> 1.02560 (0.957); `product.lc_chi2_bin` 0.94832 -> 0.95272; `raw.earth_step_pred` 0.3027 -> 0.1094 (share better 0.583).

`crab_tested`, trees case (18 observations):
| metric | reference | candidate | worse by | slack | share worse |
|---|---|---|---|---|---|
| `trees.index_scatter` | 0.00382789 | 0.0039447 | 0.000117 | 0.02 | 0.9898 |
| `trees.flux_scatter` | 0.653463 | 0.655022 | 0.0016 | 0.03 | 0.917 |
| `trees.pair_chi2` | 64.815 | 64.967 | 0.151 | 1.30 | 0.833 |
| `trees.line_scatter` | 0.62016 | 0.62240 | 0.0022 | 0.03 | 0.88 |
| `raw.earth_step_pred` | -0.0668 % | -0.2363 % | 0.169 | 0.03 | 0.503 (z 1.0) |

- `crab_tested.raw.earth_step_pred` is the only guarded metric whose change exceeds its slack; it is not counted worse because the share of resamples is 0.503.
- The `crab_tested` product case moved the right way: `index_scatter` 0.003699 -> 0.003633 (share better 0.970), `flux_scatter` 0.70183 -> 0.69673 (0.96), `pair_chi2` 74.196 -> 73.884 (0.95), `lc_chi2_bin` 0.841125 -> 0.845833 (1.0). Also `crab_tested.trees.lc_chi2_bin` 0.73100 -> 0.73614 (0.933).
- Info metrics: `line_mean` moved by about +0.08 to +0.10 % in all four Crab cases (e.g. `crab_tested.trees` -1.9505 -> -1.8517); the fitted index fell by about 0.001 in all four.

Blank suites:
- No trees or raw metric of `blank` or `blank_new` differs, and no `product_level` metric differs. 55 product metrics differ (32 in `blank`, 23 in `blank_new`).
- The sigma and bias changes are at 5e-5 or below (largest: `blank.product.sigma_102-154` 0.721645 -> 0.721597).
- Injection metrics moved more:
  - `blank.product.inject_10.pull` 1.06872 -> 1.07368 (+0.0050, share worse 0.857, slack 0.0214)
  - `blank.product.inject_100.bias` 0.00085 -> -0.01441 sigma (worse by 0.0136, share worse 0.513, slack 0.1)
  - `blank.product.inject_0.error` 1.3104 -> 1.3106 mCrab (+0.0002, share worse 0.99, slack 0.03)
  - `blank.product.inject_10.error` 1.3185 -> 1.31874 (share worse 0.933)
  - `blank.product.inject_10.bias` 0.01999 -> 0.01733 (right way); `inject_100.pull` 1.0597 -> 1.0567 (right way)
- `blank_new.product.lc_z_after` 0.833993 -> 0.833971: worse in 1.000 of the resamples, by 2.2e-05 (slack 0.02).

**Against what the card states (facts only)**
| quantity | card (emulation or expectation) | run |
|---|---|---|
| `crab_tested.product.chi2_dof` | 1.2000, better in 99.9 % | 1.2050, 100 % |
| `crab_tested.trees.chi2_dof` | 1.3134, better in 99.4 % | 1.3135, 98.33 % |
| `crab_after.trees.chi2_dof` | 2.3212 | 2.3215 |
| `crab_after.product.chi2_dof` | 2.1718 (+0.016; expected +0.01 to +0.03) | 2.1768 (+0.021) |
| `blank.product.inject_10.pull` | about +0.008 | +0.0050 |
| `blank.product.sigma_26-100` | 0.00004 in 0049 | 3.5e-05 |

- The card expects the scatter of index and flux and `pair_chi2` of `crab_after` to move the wrong way inside the slack. Index scatter and `pair_chi2` did; `flux_scatter` of `crab_after` moved the right way in both cases.
- Wrong-way moves the card does not mention: the four `crab_tested.trees` metrics above, `crab_tested.raw.earth_step_pred`, `crab_after.*.line_scatter`, and the change of `blank.product.inject_100.bias`.

### Files
- `D:/NeuBacH/runs/0050-source-out-of-csi-v2/scorecard.json`
- `D:/NeuBacH/runs/0050-source-out-of-csi-v2/verdict.json`
- `D:/NeuBacH/runs/0050-source-out-of-csi-v2/scorecard.png`
- `D:/NeuBacH/runs/0050-source-out-of-csi-v2/boot.npz`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (one line added by the gate, uncommitted)
- Scorecard log: `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/scorecard-0050.log`
