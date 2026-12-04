## Experiment 0026 (residual state): gate verdict ACCEPT

The gate accepted with no errors and no reasons (exit code 0), and one line was appended to `docs/experiments/LEDGER.md`. Numbers below are from `D:/NeuBacH/runs/0026-residual-state/verdict.json` unless marked otherwise. `page.py` was skipped as instructed.

### Pre-checks

- **Card registration:** the card's SHA-256 starts `1dad1f53848a0bb56813e3ed`; line 25 of `harness/register.jsonl` carries id 0026 with that hash, registered 2026-12-04T03:22:35.
- **Order of events:** all candidate data were written after registration (root log 03:23:10, Crab predictions 03:27–03:28, error model 03:30, forward predictions 03:46:58). The scorecard was created at 04:00:30.
- **Code and commit:** the code hash is `6e46703685a834b36d29e714` at registration, now, and in the candidate scorecard. The scorecard records commit `e656b63` with 1 uncommitted file (see "Odd").
- **Baseline scorecard provenance:** commit `992ef0a`, code `a65f31d662d837d81da4fc11`, 10 uncommitted files. The code differs from the candidate's.
- **Configurations:** the suites are the forward ones (`blank_forward`, `blank_near`, `blank_far`, `crab_forward`, `crab_new_forward`), not those of `harness/baseline.json`. The 0025 and 0026 configs have the same suite names, tables, wide-band tables, reduced directory, seconds files, `starts` and CALDB.
- **Config differences:** only the model root (`E:/NeuBacH/m2_f22u4L` against `m2_f22t4L`), the three `predictions` paths, and `crab_forward.wide_band` (`crab_m2f22u4L/wide_band.parquet`, byte-identical to the `t4L` one).
- **Fits:** 16 fit directories in both roots, and every `model.pt` has the same hash. All other files in `fits/*` are also identical, so nothing was refitted.
- **Prediction logs:** each of the three logs has the "residual state" line.
  - `predict_crab.log`: "residual state from 347155200: 3 of 3 observations after the cut corrected; factor at 26-100 keV 0.973 to 1.000"
  - `predict_crab_new.log`: "9 of 9 ... 0.971 to 1.000"
  - `forward_predict.log`: "194 of 199 ... 0.973 to 1.000"
- **Cross-predictions inside the training period:** `predictions_any_elevation.parquet` and `cross_live/test_predictions.parquet` are byte-identical between the two roots. So are `table.parquet`, `wide_band.parquet`, `csi_gain.parquet`, `csi_peaks.parquet`, `aperture_crab.parquet` and `occult_fit.npz`.
- **Error models:** all four `error_model*.npz` files, in `models_live` and in both eras, have equal numerical arrays. `error_model_occult`, `_occult_tied` and `_tied` are byte-identical.
- **Calibration files that differ:** only `error_model.npz` in `models_live`, `eras/after/models_live` and `eras/before/models_live`. The difference is the string `note_source`, which holds the root's own path; this is why the scorecard's model hash differs. Every `*.json`, `blind_*.txt` and `eras/*/occult_fit.npz` is identical.
- **Forward predictions, column by column:** same rows, obsid and time; only the 39 `p_NN` columns differ. `s_*`, `sb_*` and `blind_*_pred` are equal.
  - The ratio is one factor per observation and bin, constant within an observation to 1e-7.
  - Five observations have factor exactly 1: P0501293026 to P0501293030, the first after the cut.
  - Sampled factor ranges: `p_00` 1.000–1.052, `p_20` 0.980–1.006, `p_38` 0.970–1.010.
- **Crab predictions:** the 16 + 1 observations before the cut have factor exactly 1. The 3 + 9 after the cut are all corrected (`p_00` up to 1.05).

### Verdict details

**Targets (both met):**

| Target | Baseline -> candidate | Change | Asked | Share of resamples better | z |
|---|---|---|---|---|---|
| `blank_far.trees.bias_64-73` | -3.897 -> -0.389 % | 3.508 | 2.0 | 100% | 28.5 |
| `blank_far.trees.bias_26-100` | -1.444 -> -0.330 % | 1.114 | 0.6 | 100% | 21.1 |

**Controls (all ok):**

| Control | Baseline -> candidate | Moved | Allowed | Share worse |
|---|---|---|---|---|
| `blank_near.trees.sigma_26-100` | 0.9105 -> 0.8978 | 0.0126 | 0.06 | 33.7% |
| `blank_near.trees.lc_sigma_good` | 1.0643 -> 1.0542 | 0.0101 | 0.06 | 42.0% |
| `blank_far.trees.shape_line` | 1.0008 -> 1.0167 | 0.0159 | 0.10 | 55.7% |
| `blank_far.trees.sigma_26-100` | 1.3420 -> 1.2795 | 0.0625 | 0.20 | 1.3% |
| `blank_forward.product.time_ratio` | 1.97333 -> 1.97350 | 0.00017 | 0.03 | 52.3% |

- **Guarded metrics:** worse 0, and 126 metrics are in the "better" list. The only guarded key present in this comparison is `tests.failed`; the forward suites match none of the guard patterns in `rules.json`. So "0 worse" says nothing about the forward metrics.
- **Standards:** candidate 1 of 16 (`tests.failed` = 0); baseline (its own `verdict.json`) 1 of 16. The other 15 are "missing" in both, because they are keyed on `blank.*`, `crab_tested.*` and `crab_after.*`, which these configs do not have.
- **Unit tests** (scorecard): 158 passed, 0 failed; the baseline had 155.

### Requested metrics, baseline -> candidate (share of resamples in which the candidate is worse)

**blank_near**

| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| `trees.bias_26-100` | -0.131 -> +0.095 % | 39.3% |
| `trees.sigma_26-100` | 0.910 -> 0.898 | 33.7% |
| `trees.chi2_dof` | 1.523 -> 1.038 | 0% |
| `trees.lc_sigma_good` | 1.064 -> 1.054 | 42.0% |
| `trees.shape_line` | 0.835 -> 0.675 | 0.3% |
| `trees.shape_tilt` | 0.522 -> 0.596 | 98.0% |
| `trees.bias_27-35` | 0.277 -> 0.359 | 94.3% |
| `trees.bias_35-50` | -1.356 -> -0.203 | 0% |
| `trees.bias_64-73` | -1.319 -> -0.434 | 0% |
| `trees.bias_73-102` | -0.361 -> -0.073 | 3.7% |
| `trees.bias_102-154` | 0.520 -> 0.292 | 1.0% |
| `product.bias_26-100` | -0.0006 -> +0.185 | 80.0% |
| `product.sigma_26-100` | 0.690 -> 0.661 | 6.3% |
| `product.chi2_dof` | 1.489 -> 1.149 | 0% |
| `product.shape_tilt` | 0.478 -> 0.503 | 81.7% |
| `product.shape_line` | 0.703 -> 0.649 | 4.0% |
| `product.bias_64-73` | -1.076 -> -0.366 | 0% |
| `product.lc_sigma_good` | 0.876 -> 0.848 | 5.7% |
| `product.lc_beyond_3` | 1.321 -> 1.057 | 0% |
| `product_level.sigma_26-100` | 0.410 -> 0.359 | 1.0% |
| `product_level.chi2_dof` | 1.409 -> 1.061 | 0% |

**blank_far**

| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| `trees.bias_26-100` | -1.444 -> -0.330 | 0% |
| `trees.sigma_26-100` | 1.342 -> 1.279 | 1.3% |
| `trees.chi2_dof` | 3.486 -> 1.265 | 0% |
| `trees.lc_sigma_good` | 1.532 -> 1.512 | 21.0% |
| `trees.shape_line` | 1.001 -> 1.017 | 55.7% |
| `trees.shape_tilt` | 1.176 -> 1.064 | 2.7% |
| `trees.bias_27-35` | -0.199 -> -0.232 | 68.7% |
| `trees.bias_35-50` | -3.197 -> -0.374 | 0% |
| `trees.bias_64-73` | -3.897 -> -0.389 | 0% |
| `trees.bias_73-102` | -2.162 -> -0.459 | 0% |
| `trees.bias_102-154` | -0.812 -> -0.386 | 0% |
| `product.bias_26-100` | -0.776 -> -0.110 | 0% |
| `product.sigma_26-100` | 1.187 -> 0.997 | 0.7% |
| `product.chi2_dof` | 3.535 -> 1.600 | 0% |
| `product.shape_tilt` | 0.997 -> 0.823 | 0% |
| `product.shape_line` | 0.943 -> 1.027 | 84.0% |
| `product.bias_64-73` | -2.819 -> -0.297 | 0% |
| `product.lc_sigma_good` | 1.445 -> 1.249 | 0% |
| `product.lc_beyond_3` | 6.856 -> 3.509 | 0% |
| `product_level.sigma_26-100` | 0.901 -> 0.767 | 9.7% |
| `product_level.chi2_dof` | 3.383 -> 1.440 | 0% |

**crab_forward (3 observations)**

| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| `trees.chi2_dof` | 10.30 -> 6.49 | 3.0% |
| `trees.pair_chi2` | 237.2 -> 93.3 | 0% |
| `trees.line_scatter` | 1.578 -> 0.271 % | 0% |
| `trees.index_scatter` | 0.00105 -> 0 | 0% |
| `product.chi2_dof` | 7.38 -> 5.40 | 0% |
| `product.pair_chi2` | 183.8 -> 164.4 | 26.8% |
| `product.line_scatter` | 0.716 -> 0.271 % | 26.8% |
| `product.line_mean` | -3.486 -> -2.421 % | information only, no share |
| `product.index_scatter` | 0.00445 -> 0.00246 | 0% |

**crab_new_forward (9 observations)**

| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| `trees.chi2_dof` | 10.70 -> 7.07 | 0% |
| `trees.pair_chi2` | 117.9 -> 102.5 | 18.7% |
| `trees.line_scatter` | 0.994 -> 0.545 % | 3.3% |
| `trees.index_scatter` | 0.00237 -> 0.00328 | 90.8% |
| `product.chi2_dof` | 9.80 -> 6.62 | 0% |
| `product.pair_chi2` | 114.2 -> 115.0 | 49.7% |
| `product.line_scatter` | 0.472 -> 0.418 % | 33.0% |
| `product.line_mean` | -4.005 -> -2.328 % | information only, no share |
| `product.index_scatter` | 0.00444 -> 0.00359 | 15.4% |

### Worse than the baseline in at least 97% of resamples and beyond the slack

There are four. None is guarded here, but each would be under the `blank.*` name.

| Metric | Baseline -> candidate | Worse by | Slack | Share worse | z |
|---|---|---|---|---|---|
| `blank_far.product.bias_50-64` | -0.129 -> -0.527 % | 0.398 | 0.03 | 100% | 7.6 |
| `blank_near.product.bias_27-35` | 0.417 -> 0.470 % | 0.053 | 0.03 | 99.0% | 2.6 |
| `blank_forward.product.lc_z_after` | 0.827 -> 0.738 (target 1) | 0.089 | 0.02 | 99.0% | 2.1 |
| `blank_near.trees.shape_tilt` | 0.522 -> 0.596 % | 0.074 | 0.03 | 98.0% | 2.1 |

Just below 97%, also beyond the slack:

| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| `blank_far.product.sigma_50-64` | 1.105 -> 1.175 | 96.7% |
| `blank_forward.product_level.sigma_50-64` | 0.674 -> 0.777 | 96.0% |
| `blank_far.product_level.sigma_50-64` | 0.756 -> 0.888 | 94.7% |
| `blank_far.product.lc_z_after` | 0.916 -> 0.803 | 94.7% |
| `blank_forward.product.sigma_50-64` | 1.049 -> 1.104 | 94.7% |
| `blank_near.trees.bias_27-35` | 0.277 -> 0.359 | 94.3% |
| `crab_new_forward.trees.index_scatter` | 0.00237 -> 0.00328 | 90.8% |

The remaining 50–64 keV entries, for reference (beyond the slack, lower shares):

| Metric | Baseline -> candidate | Share worse |
|---|---|---|
| `blank_forward.product.bias_50-64` | +0.097 -> -0.302 | 89.3% |
| `blank_far.trees.bias_50-64` | +0.104 -> -0.302 | 78.0% |
| `blank_far.trees.sigma_50-64` | 1.585 -> 1.622 | 88.3% |

### Twelve most important improvements

All are in the verdict's "better" list. Where `blank_forward` repeats near plus far, the far or near entry is given.

| # | Metric | Baseline -> candidate | Share better | z |
|---|---|---|---|---|
| 1 | `blank_far.trees.bias_35-50` | -3.197 -> -0.374 % | 100% | 39.3 |
| 2 | `blank_far.trees.bias_64-73` | -3.897 -> -0.389 % | 100% | 28.5 |
| 3 | `blank_far.trees.bias_73-102` | -2.162 -> -0.459 % | 100% | 25.9 |
| 4 | `blank_far.product.bias_64-73` | -2.819 -> -0.297 % | 100% | 22.5 |
| 5 | `blank_far.trees.bias_26-100` | -1.444 -> -0.330 % | 100% | 21.1 |
| 6 | `blank_far.trees.chi2_dof` | 3.486 -> 1.265 | 100% | 15.7 |
| 7 | `blank_far.product.chi2_dof` | 3.535 -> 1.600 | 100% | 14.0 |
| 8 | `blank_near.trees.bias_35-50` | -1.356 -> -0.203 % | 100% | 12.9 |
| 9 | `blank_far.product.bias_26-100` | -0.776 -> -0.110 % | 100% | 9.4 |
| 10 | `blank_near.trees.chi2_dof` | 1.523 -> 1.038 | 100% | 8.5 |
| 11 | `blank_far.trees.lc_beyond_3` | 15.15 -> 4.75 % | 100% | 6.6 |
| 12 | `crab_forward.trees.pair_chi2` | 237.2 -> 93.3 | 100% (3 observations) | not ranked |

Other improvements worth knowing:
- `blank_far.trees.chi2_tail` 95.65 -> 13.77 % and `blank_far.product.chi2_tail` 95.65 -> 34.06 % (both pass through the error model, which is the same in the two roots).
- `blank_far.product.sigma_26-100` 1.187 -> 0.997.
- `blank_far.product.lc_sigma_good` 1.445 -> 1.249.
- `crab_forward.trees.line_scatter` 1.578 -> 0.271.
- `crab_new_forward.product.chi2_worst` 14.30 -> 8.43.

### Odd

- **A file appeared during the run:** `scripts/m2/csi_step.py` (untracked, 3269 bytes, mtime 03:49:28). `git status` was clean when I started and the scorecard began at 03:48:03. I did not create it. It is outside `src/`, so the code hash is unaffected, but it is why the scorecard records 1 uncommitted file.
- **Exact zero:** `crab_forward.trees.index_scatter` is 0.0 with se 0.0 in the candidate scorecard (3 observations; baseline 0.00105).
- **Five uncorrected observations:** 194 of 199 forward blank-sky observations carry the state; P0501293026–030, the first after the cut, have factor exactly 1.
- **Per-bin factors exceed the logged range:** the log quotes the 26–100 keV factor as 0.973–1.000, but the lowest bin (`p_00`) goes up to 1.052 on the blank sky and 1.05 on the Crab.
- **Observation counts and run time:** counts are identical to the baseline in every suite (same observation hashes): trees 196/58/138, product 199/61/138, Crab 3 and 9. The run took 744 s against 748 s, with 301 metrics in both and no errors or tracebacks in the log.

### Files

- `D:/NeuBacH/runs/0026-residual-state/scorecard.json`
- `D:/NeuBacH/runs/0026-residual-state/verdict.json`
- `D:/NeuBacH/runs/0026-residual-state/boot.npz`
- `D:/NeuBacH/runs/0026-residual-state.log`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md` (modified by the gate, uncommitted)
