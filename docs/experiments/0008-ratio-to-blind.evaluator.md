## Evaluation of experiment 0008 (ratio-to-blind): REJECT

The gate rejected the candidate for one reason: the target `blank_far.product.chi2_dof` improved by 1.70 where 4.0 was asked. The other four targets were met and both controls held.

### 1. Checks before the run
- **Registration:** OK. The card's SHA-256 starts `7642cf338503e40def4eda6a`, which with id `0008` is line 8 of `harness/register.jsonl` (registered 2026-12-02T17:34:42).
- **Tables per suite:** the candidate has the same five suites as the reference configuration, with the same `starts`, `table`, `wide_band`, `reduced`, `seconds` and `caldb`. Only the predictions differ (`y17_22m/forward`, `crab_f22m`, `crab_new_f22m`), as the card states.
- **One path differs:** `crab_forward.wide_band` is `D:/NeuBacH/crab_f22m/wide_band.parquet` against `D:/NeuBacH/crab_f22/wide_band.parquet`. The two files are byte-identical (same SHA-256, `c266bcc5...`).
- **Model root:** `D:/NeuBacH/y17_22m`, which is neither the reference root (`y17_22r`) nor the baseline root (`y17_25r_e`).
- **Run directory:** `D:/NeuBacH/runs/0008-ratio-to-blind` did not exist before the run.

### 2. Verdict and reasons
- **Verdict:** `reject`, with `errors: []`.
- **Only reason:** "target not met: blank_far.product.chi2_dof better by 1.7 (asked 4) in 99.7% of the resamples (asked 97.5%)".

### 3. Targets

| Metric | Reference -> candidate | Change (asked) | Share better | Met |
|---|---|---|---|---|
| `blank_far.trees.bias_26-100` | -4.408% -> +0.980% | 3.427 (1.5) | 1.0 | yes |
| `blank_far.trees.sigma_26-100` | 4.825% -> 2.302% | 2.523 (1.5) | 1.0 | yes |
| `blank_far.product.sigma_26-100` | 3.757% -> 1.846% | 1.910 (0.8) | 1.0 | yes |
| `blank_far.product.chi2_dof` | 15.37 -> 13.68 | 1.698 (4.0) | 0.9967 | **no** |
| `crab_new_forward.trees.chi2_dof` | 46.05 -> 28.23 | 17.81 (15.0) | 1.0 | yes |

### 4. Controls
- `blank_near.product.sigma_26-100`: 0.7079% -> 0.7061%, moved 0.0017 (allowed 0.15), ok.
- `blank_forward.product.time_ratio`: 1.967 -> 1.969, moved 0.0022 (allowed 0.03), ok.

### 5. Guarded metrics
- **Worse (guarded):** 0. This is vacuous: the guards in `harness/rules.json` cover `blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`, `sealed_*` and `tests.failed`, so none of the forward suites is guarded. Only `tests.failed` was effectively guarded (0 -> 0).
- **Better:** 123 metrics, counted by the gate over all metrics, guarded or not.

Because the "worse" list could not catch anything here, I applied the gate's own `is_worse` rule (beyond slack and worse in at least 99% of resamples) to the rows of `verdict.json`. These 26 unguarded metrics would count as worse; they did not enter the verdict:

- **Crab, default product**
  - `crab_new_forward.product.chi2_dof` 8.815 -> 13.36
  - `crab_forward.product.chi2_dof` 6.668 -> 11.36
  - `crab_forward.product.chi2_worst` 10.7 -> 23.1
  - `crab_new_forward.product.lc_chi2_bin` 2.443 -> 3.403
- **Shape, trees**
  - `blank_forward.trees.shape_line` 1.807 -> 3.401%
  - `blank_forward.trees.shape_tilt` 3.470 -> 4.421%
  - `blank_far.trees.shape_line` 1.785 -> 3.141%
  - `blank_far.trees.shape_tilt` 2.896 -> 4.833%
- **Shape, product_level**
  - `blank_forward.product_level.shape_line` 1.773 -> 2.405%
  - `blank_far.product_level.shape_line` 1.941 -> 2.506%
- **High-band bias**
  - `blank_forward.product.bias_102-154` 0.644 -> 1.113%
  - `blank_forward.product.bias_154-258` 1.070 -> 1.606% (same values for `product_level`)
  - `blank_far.product.bias_102-154` 0.606 -> 1.239%
  - `blank_far.product.bias_154-258` 1.042 -> 1.752% (same values for `product_level`)
- **Near quarters, product**
  - `blank_near.product.bias_64-73` -0.754 -> -0.939%
  - `blank_near.product.bias_102-154` 0.719 -> 0.859%
  - `blank_near.product.bias_154-258` 1.126 -> 1.320%
  - `blank_near.product.lc_sigma_good` 0.964 -> 1.153%
- **Near quarters, product_level**
  - `blank_near.product_level.bias_26-100` -0.427 -> -0.646%
  - `blank_near.product_level.bias_64-73` -0.922 -> -1.138%
  - `blank_near.product_level.bias_154-258` 1.126 -> 1.320%
  - `blank_near.product_level.lc_z_good` 1.222 -> 1.458
  - `blank_near.product_level.lc_sigma_good` 0.830 -> 1.118%
  - `blank_near.product_level.lc_beyond_3` 1.399 -> 2.495%

Two more are beyond slack but just under the 99% share:
- `crab_new_forward.product.chi2_worst` 12.02 -> 23.27 (share worse 0.973)
- `blank_near.product.lc_beyond_3` 1.324 -> 2.306% (share worse 0.990)

A selection of the 123 better metrics (the full list is in `verdict.json`):

- **Far quarters, trees**
  - `bias_27-35` -8.81 -> +0.76%
  - `bias_35-50` -10.37 -> +3.04%
  - `sigma_27-35` 6.10 -> 3.29%
  - `sigma_64-73` 5.14 -> 2.43%
  - `chi2_dof` 26.3 -> 18.4
  - `lc_z_good` 5.60 -> 2.50
  - `lc_beyond_3` 54.7 -> 27.0%
- **Far quarters, product**
  - `bias_26-100` -0.993 -> -0.057%
  - `sigma_27-35` 5.69 -> 2.15%
  - `sigma_35-50` 6.12 -> 3.30%
  - `sigma_64-73` 3.59 -> 2.26%
  - `lc_z_good` 3.84 -> 2.71
  - `lc_z_after` 2.52 -> 1.55
  - `lc_beyond_3` 31.1 -> 24.0%
- **Far quarters, product_level**
  - `sigma_26-100` 2.91 -> 1.82%
  - `chi2_dof` 15.79 -> 13.76
- **All forward blank sky**
  - `blank_forward.trees.bias_26-100` -2.845 -> +0.677%
  - `blank_forward.trees.sigma_26-100` 4.651 -> 2.038%
  - `blank_forward.trees.chi2_dof` 19.84 -> 13.95
  - `blank_forward.product.sigma_26-100` 3.168 -> 1.584%
  - `blank_forward.product.chi2_dof` 11.46 -> 10.22
- **Near quarters**
  - `blank_near.trees.chi2_dof` 4.48 -> 3.39
  - `blank_near.trees.bias_50-64` 3.30 -> 1.68%
  - `blank_near.trees.shape_line` 1.68 -> 1.18%
  - `blank_near.trees.shape_tilt` 1.27 -> 0.92%
  - `blank_near.product.chi2_dof` 2.612 -> 2.401
  - `blank_near.product.sigma_50-64` 1.136 -> 0.896%
- **Crab, trees**
  - `crab_new_forward.trees.chi2_worst` 85.6 -> 51.9
  - `crab_new_forward.trees.pair_chi2` 1236 -> 450
  - `crab_new_forward.trees.line_scatter` 4.37 -> 1.57%
  - `crab_forward.trees.pair_chi2` 3143 -> 926
- **Crab, product**
  - `crab_new_forward.product.flux_scatter` 0.695 -> 0.476%
  - `crab_new_forward.product.pair_chi2` 508 -> 338

### 6. Absolute standards
- **Candidate:** 1 of 16, namely `tests.failed` = 0. The other 15 are reported "missing" because they are keyed on `blank.*`, `crab_tested.*` and `crab_after.*`, which a forward scorecard does not contain.
- **Reference:** `verdict.json` does not store its count. It has the same suites and `tests.failed` = 0, so the same accounting gives 1 of 16.
- The standards say nothing in this judgement.

### 7. Oddities while running
- **No errors.** The scorecard exited 0 with 301 metrics in 744 s (reference: 743 s). `gate judge` exited 1, which goes with the REJECT; there was no traceback. `page.py` exited 0.
- **Observation counts:** identical to the reference in every suite (blank_forward 196/199/199, blank_near 58/61/61, blank_far 138/138/138, crab_forward 3, crab_new_forward 9). Product exposure is 1 ks larger (1186 against 1185 ks; blank_far 828 against 827 ks).
- **Unit tests:** 143 passed with 72 warnings, against 139 passed in the reference log, which shows no warning count. The four extra tests fit the card's added tests; I did not look into the warnings.
- **Crab product against trees:** the trees-only fit improved while the default product got worse on the same observations (console lines: crab_forward 40.24 -> 23.78 trees, 6.67 -> 11.36 product; crab_new_forward 46.05 -> 28.23 trees, 8.81 -> 13.36 product).
- **A file appeared during the run:** `scripts/harness/forward_compare.py` (untracked, written 23:17:26, about 40 s after the scorecard started at 23:16:48). I did not write it. It is outside `src/`, so it is not in the scorecard's code hash.
- **Log file:** I redirected the scorecard console output to `D:/NeuBacH/runs/0008-ratio-to-blind.log`, following the convention of the earlier runs.
- **Working tree:** `gate judge --ledger` appended the 0008 row to `docs/experiments/LEDGER.md` (now modified). `harness/budget.jsonl` was already modified before I started. Nothing was committed.

Files are in `D:/NeuBacH/runs/0008-ratio-to-blind`:
- scorecard.json
- verdict.json
- scorecard.png
- boot.npz

Other paths:
- `D:/NeuBacH/runs/0008-ratio-to-blind.log`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0008-ratio-to-blind.json`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0008-ratio-to-blind.config.json`
- `D:/NeuBacH/runs/0008-forward-reference` (reference run)
