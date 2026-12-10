## Evaluation of 0049 (source-out-of-csi): REJECT

All numbers below are from `D:/NeuBacH/runs/0049-source-out-of-csi/verdict.json` unless marked otherwise.

### Verdict and reasons
- **verdict: reject**; `errors`: none.
- The only reason, verbatim: `target not met: crab_tested.trees.chi2_dof better by 0.0248 (asked 0.01) in 97.0% of the resamples (asked 97.5%)`

### Pre-checks
- **Registration:** passed. The card's SHA-256 starts `c639295531897fae5368078e`, and line 47 of `harness/register.jsonl` carries id 0049 with that hash (registered 2026-12-10T02:20:55, code `170e5b83c5ba041fe1e16182`).
- **Config against `harness/baseline.json`:** `table`, `reduced`, `seconds`, `starts` and `caldb` are identical per suite. The model root `E:/NeuBacH/m2_allk1` is neither that of `baseline.json` (`D:/NeuBacH/y17_25r_e`) nor that of the reference 0045 (`E:/NeuBacH/m2_allh3`). The blank `wide_band` differs from `baseline.json`; see oddity 1.
- **Run directory:** it did not exist before the run, and nothing was overwritten.

### Targets

| metric | reference | candidate | change (better by) | asked | z | share better | met |
|---|---|---|---|---|---|---|---|
| `crab_tested.product.chi2_dof` | 1.2486 | 1.2047 | 0.0439 | 0.02 | 3.83 | 100% | yes |
| `crab_tested.trees.chi2_dof` | 1.3383 | 1.3135 | 0.0248 | 0.01 | 1.95 | 97.0% (asked 97.5%) | **no** |

### Controls (all ok)

| metric | reference | candidate | moved | within |
|---|---|---|---|---|
| `blank.trees.sigma_26-100` | 0.87233 | 0.87233 | 0.0 | 0.002 |
| `blank_new.trees.sigma_26-100` | 0.87134 | 0.87134 | 0.0 | 0.002 |
| `blank.product.sigma_26-100` | 0.637445 | 0.637406 | 3.9e-05 | 0.005 |
| `blank.product.time_ratio` | 2.13539 | 2.13539 | 0.0 | 0.005 |

### Guarded metrics
- **Worse:** none (the list is empty).
- **Better:** one, `crab_tested.product.chi2_dof` 1.249 -> 1.205 (worse in 0% of the resamples, -3.8 sigma).

### Absolute standards
The candidate meets 12 of 16; the reference also meets 12 of 16, and the same four fail.

| failing standard | candidate | reference | required |
|---|---|---|---|
| `crab_tested.product.chi2_dof` | 1.2047 | 1.2486 | <= 1.2 |
| `crab_tested.product.lc_chi2_bin` | 0.8452 | 0.8411 | 0.85 - 1.15 |
| `crab_after.product.chi2_dof` | 2.1858 | 2.1558 | <= 1.5 |
| `crab_after.product.index_scatter` | 0.005875 | 0.005835 | <= 0.004 |

The 12 met, with candidate values:
- `tests.failed` 0
- `blank.product.sigma_26-100` 0.6374
- `blank.product.sigma_64-73` 0.5069
- `blank.product.bias_26-100` -0.1032
- `blank.product.chi2_dof` 0.9811
- `blank.product.lc_z_good` 1.005
- `blank.product.lc_z_added` 1.022
- `blank.product.lc_z_after` 0.9825
- `blank.product.inject_10.pull` 1.077
- `blank.product.inject_10.bias` 0.0189
- `blank.product.time_ratio` 2.135
- `crab_tested.product.index_scatter` 0.003611

### Oddities

1. **Baseline pointers disagree with the reference I was given.** `harness/baseline.json` and `docs/state.md` still name 0007 (`D:/NeuBacH/y17_25r_e`, run `0007-calibration-by-era`), while the judgement was made against 0045, which the ledger records as "reject". The candidate's blank `wide_band` (`E:/NeuBacH/inputs_v1/wide_band.parquet`) and its prediction files differ from `baseline.json` but match the 0045 config. The card only says the config "differs from the reference's only in the names of the roots", which holds.

2. **The two scorecards were made by different code.** The candidate's code hash is `170e5b83c5ba041fe1e16182` (commit 56830b1) and the reference's is `2546743c7bf4ca180bb1077d` (commit 67e319f). `git diff 67e319f 56830b1 -- src/ tests/` shows 4 added lines in `src/neubach/models/structured.py` and 6 in `tests/test_structured.py` (commit c9cc91d, `geometry()`). Unit tests went from 177 to 178 passed, 0 failed, 72 warnings in both. The candidate's hash equals the one in the register line, so `src/` did not change between registration and scoring. The gate raised no error about this.

3. **Blank product metrics moved, though only minutely.** 93 of 232 metrics differ from the reference. No `blank*.trees.*`, `blank*.product_level.*` or `blank*.raw.*` metric moved, and the blank prediction, table and wide_band files have the same hashes as the reference's. But 32 `blank.product.*` and 23 `blank_new.product.*` metrics changed:
   - Sigma and bias per band up to 102-154 keV, `shape_*`, `chi2_dof` and `lc_*` moved by 1e-6 to 5e-5.
   - Many of these moves are one-directional in the resamples: every `sigma_*` is better in 100%, `blank_new.product.lc_z_after` (0.833993 -> 0.833969) is worse in 100%, and `blank.product.shape_tilt` is worse in 99.7%. All are far below slack.
   - The injection metrics moved 100 to 1000 times more than the rest:

   | metric | reference | candidate | share worse |
   |---|---|---|---|
   | `blank.product.inject_10.pull` | 1.0687 | 1.0769 | 90.7% |
   | `blank.product.inject_100.pull` | 1.0597 | 1.0669 | 68.7% |
   | `blank.product.inject_100.bias` | 0.00085 | 0.00956 sigma | 57% |
   | `blank.product.inject_10.bias` | 0.01999 | 0.01886 sigma | 51.3% |
   | `blank.product.inject_0.error` | 1.31040 | 1.31063 mCrab | 99.0% |
   | `blank.product.inject_10.error` | 1.31850 | 1.31871 mCrab | 99.3% |
   | `blank.product.inject_100.error` | 1.38690 | 1.38713 mCrab | 80% |

   None of these is counted as worse.

4. **Several Crab metrics moved the wrong way in nearly all resamples, below slack, so not counted.**

   | metric | reference | candidate | share worse |
   |---|---|---|---|
   | `crab_after.product.chi2_dof` | 2.1558 | 2.1858 (+0.0300, z 1.52) | 95.7% |
   | `crab_after.trees.chi2_dof` | 2.3245 | 2.3410 (+0.0164) | 66% |
   | `crab_after.trees.index_scatter` | 0.006611 | 0.006679 | 100% |
   | `crab_after.product.index_scatter` | 0.005835 | 0.005875 | 100% |
   | `crab_after.trees.pair_chi2` | 98.32 | 99.38 | 98.7% |
   | `crab_after.product.pair_chi2` | 101.90 | 102.36 | 76% |
   | `crab_after.product.chi2_worst` (not guarded) | 5.815 | 5.976 | 97.3% |
   | `crab_after.trees.chi2_worst` (not guarded) | 5.356 | 5.616 | 67% |
   | `crab_tested.trees.index_scatter` | 0.003828 | 0.003975 | 99.0% |
   | `crab_tested.trees.pair_chi2` | 64.82 | 64.98 | 81% |
   | `crab_tested.trees.line_scatter` | 0.6202 | 0.6235 | 90% |
   | `crab_tested.trees.flux_scatter` | 0.6535 | 0.6555 | 92% |

5. **Crab metrics that moved the right way but are not in the `better` list.**

   | metric | reference | candidate | share better |
   |---|---|---|---|
   | `crab_tested.product.lc_chi2_bin` | 0.8411 | 0.8452 | 100% |
   | `crab_tested.product.pair_chi2` | 74.20 | 73.82 | 95.3% |
   | `crab_tested.product.flux_scatter` | 0.7018 | 0.6959 | 96.7% |
   | `crab_tested.product.index_scatter` | 0.003699 | 0.003611 | 95.6% |
   | `crab_after.trees.flux_scatter` | 1.0120 | 1.0090 | 95.3% |
   | `crab_after.product.flux_scatter` | 1.0295 | 1.0255 | 95.3% |

6. **Info metrics (unpaired, not judged).**

   | metric | reference | candidate |
   |---|---|---|
   | `crab_tested.trees.index` | 2.10570 | 2.10434 |
   | `crab_tested.product.index` | 2.10476 | 2.10339 |
   | `crab_after.trees.index` | 2.10864 | 2.10772 |
   | `crab_after.product.index` | 2.10647 | 2.10520 |
   | `crab_tested.trees.line_mean` | -1.951% | -1.881% |
   | `crab_tested.product.line_mean` | -1.766% | -1.714% |
   | `crab_after.trees.line_mean` | -1.335% | -1.264% |
   | `crab_after.product.line_mean` | -1.578% | -1.528% |
   | `crab_tested.raw.earth_step_pred` | -0.067% | -0.230% |
   | `crab_after.raw.earth_step_pred` | +0.303% | +0.117% |

   The two `earth_step_pred` rows are paired; their share worse is 50% and 41%.

7. **Run mechanics were normal.**
   - No errors or tracebacks; scorecard exit 0; 232 metrics on both sides, none missing.
   - The scorecard took 1565 s against 1576 s for the reference. That is about 26 minutes, not the 10 the evaluator definition states.
   - Observation counts match the reference's earth-step lists (253 / 347 / 15 / 9). The log shows blank 283 (trees) and 291 (product), blank_new 396 and 403, crab_tested 18, crab_after 9. Every judged metric is paired.
   - `gate judge` returned exit code 1 together with the reject verdict; `verdict.json` and the ledger line were written. `page.py` exited 0.
   - Of the Crab inputs, only `predictions.parquet` differs from the reference's; the Crab `wide_band.parquet` has the same hash.

8. **Working tree.** `docs/experiments/LEDGER.md` now has the 0049 line appended by the gate and is uncommitted. `harness/budget.jsonl` was already modified before I started. I edited and committed nothing.

9. **Not done.** The readings (a)-(f) of the card's `controls_note` are not in `verdict.json`, and I did not perform them.

### Files
- `D:/NeuBacH/runs/0049-source-out-of-csi/scorecard.json`
- `D:/NeuBacH/runs/0049-source-out-of-csi/verdict.json`
- `D:/NeuBacH/runs/0049-source-out-of-csi/scorecard.png` (one-page figure against the reference)
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (new last line for 0049)
- `C:/Users/youli/AppData/Local/Temp/claude/a7d237c66336187b/b688a7f8-4eaa-4092-8b8e-536342a728c1/scratchpad/scorecard.log` (scorecard console log)
