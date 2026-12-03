## Experiment 0010 (structured-forward): verdict REJECT

All numbers below are from `D:/NeuBacH/runs/0010-structured-forward/verdict.json` (written 2026-12-03T06:03:57), candidate against `D:/NeuBacH/runs/0008-forward-reference`.

### Pre-checks
- **Registration: OK.** SHA-256 of the card starts `212ecfa6e98a48bcac90d113`; this and id 0010 are on line 9 of `harness/register.jsonl` (registered 05:26:17). The three candidate prediction files are dated 05:32 to 05:50, after registration.
- **Configuration: OK, with one thing to know.** The candidate does not use the suites of `harness/baseline.json` at all; it uses the five forward suites of `docs/experiments/0008-forward-reference.config.json`, which the card names as the reference. Against that config, tables, wide-band files, reduced directory, `seconds` files and `starts` are the same per suite; only the predictions differ. `crab_forward.wide_band` has another path (`crab_m2f22` instead of `crab_f22`) but the two files are byte-identical. Model root `D:/NeuBacH/m2_f22` is neither the baseline's (`y17_25r_e`) nor the reference's (`y17_22r`).

### Reasons (both, verbatim)
1. `target not met: blank_far.trees.sigma_26-100 better by 1.48 (asked 2) in 100.0% of the resamples (asked 97.5%)`
2. `control moved: blank_near.product.sigma_26-100 by 0.621, allowed 0.15`

No errors in `verdict.json`.

### Targets (5 of 6 met)
| Metric | Reference -> candidate | Change | Asked | Share better | Met |
|---|---|---|---|---|---|
| `blank_far.trees.bias_26-100` | -4.408% -> -1.203% | 3.20 | 1.5 | 100% | yes |
| `blank_far.trees.sigma_26-100` | 4.825% -> 3.346% | 1.48 | 2.0 | 100% | **no** |
| `blank_far.trees.chi2_dof` | 26.30 -> 5.636 | 20.66 | 8.0 | 100% | yes |
| `blank_far.product.sigma_26-100` | 3.757% -> 2.032% | 1.72 | 0.8 | 100% | yes |
| `blank_far.product.chi2_dof` | 15.37 -> 5.390 | 9.98 | 3.0 | 100% | yes |
| `crab_new_forward.trees.chi2_dof` | 46.05 -> 10.73 | 35.32 | 15.0 | 100% | yes |

The missed target is a real improvement in every resample, but smaller than the registered amount.

### Controls (1 of 2 held)
- `blank_near.product.sigma_26-100`: 0.708% -> 1.329%, moved 0.621 against 0.15 allowed, in the worse direction (worse in 99.7% of the resamples). **Not held.**
- `blank_forward.product.time_ratio`: 1.967 -> 1.976, moved 0.0087 against 0.03 allowed. Held.

### Guarded metrics
- **Worse: 0. This is empty by construction, not by result.** The guards in `harness/rules.json` are `blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`, `sealed_*`, `tests.failed`; none of the forward suites match, so only `tests.failed` (0 -> 0) was guarded here.
- **Better: 138 metrics listed** (the list is not restricted to guarded ones). Examples:
  - `blank_forward.trees.chi2_dof` 19.84 -> 4.54
  - `blank_forward.product.chi2_dof` 11.46 -> 4.367
  - `blank_forward.product.sigma_26-100` 3.168% -> 1.915%
  - `blank_forward.product.shape_tilt` 3.617% -> 1.366%
  - `blank_near.product.chi2_dof` 2.612 -> 2.053
  - `crab_forward.trees.chi2_dof` 40.24 -> 10.14
  - `crab_new_forward.product.pair_chi2` 507.8 -> 257.8
  - `crab_new_forward.product.lc_chi2_bin` 2.443 -> 1.048

### Unguarded metrics that moved the wrong way
77 of the 301 metrics moved the wrong way. The gate did not judge these; the ones below are worse in at least 99% of the resamples.

- **Crab at the product stage:**
  - `crab_forward.product.chi2_dof` 6.668 -> 11.02 (share worse 100%)
  - `crab_new_forward.product.chi2_dof` 8.815 -> 11.92 (99%)
  - `crab_forward.product.chi2_worst` 10.70 -> 21.81
  - `crab_new_forward.product.chi2_worst` 12.02 -> 19.78
  - `crab_forward.product.line_scatter` 1.043% -> 2.428% (100%)
  - Info only, unpaired: `line_mean` at the product stage went from -1.749% to -5.648% (`crab_forward`) and from -1.857% to -6.444% (`crab_new_forward`).
- **64-73 keV bias, more negative in every blank suite:**
  - `blank_far.product.bias_64-73` -1.825% -> -4.538%
  - `blank_forward.product.bias_64-73` -1.466% -> -3.620%
  - `blank_near.product.bias_64-73` -0.754% -> -1.755%
  - `blank_near.trees.bias_64-73` 0.212% -> -1.694%
  - `blank_forward.trees.bias_64-73` -2.861% -> -3.769%
  - the `product_level` values follow the same pattern (far: -1.717% -> -4.561%)
- **Level at the product stage:**
  - `blank_far.product_level.bias_26-100` -0.704% -> -1.496% (100%)
  - `blank_forward.product.bias_26-100` -0.659% -> -1.059% (99.7%)
  - `blank_far.product.bias_102-154` 0.606% -> 1.320% (99%)
- **Near quarters, beyond the control:**
  - `blank_near.product.lc_beyond_3` 1.324% -> 4.635% (100%)
  - `blank_near.product.lc_sigma_added` 1.049% -> 1.491% (99%)
  - `blank_near.product.lc_sigma_good` 0.964% -> 1.655% (98%)
  - `blank_near.product.bias_102-154` 0.719% -> 1.195% (100%)
  - `blank_near.product.outside` 0% -> 1.639% (info)

### Standards
Candidate meets 1 of 16 (`tests.failed` = 0). The other 15 are reported as "missing" because they refer to suites `blank`, `crab_tested` and `crab_after`, which a forward config does not contain. `verdict.json` holds no count for the baseline; the reference run has the same suites, so it would be 1 of 16 for the same reason, but I did not compute that.

### Oddities while running
- **Scorecard:** exit 0, 301 metrics in 756 s (reference: 301 in 743 s). Nothing unusual in timing.
- **Observation counts:** identical to the reference in every suite (196/199/199, 58/61/61, 138/138/138, 3, 9).
- **Exposure:** product exposure is slightly larger than the reference: `blank_forward` 1190 ks against 1185 ks, `blank_far` 831 ks against 827 ks. This is consistent with the small `time_ratio` rise.
- **Unit tests:** 147 passed with 72 warnings; the reference run had 139 passed and no warnings line. The eight extra tests fit the new `tests/test_structured.py`; I did not look at the warnings.
- **Gate exit code:** `gate judge` exited with code 1 on the reject. It wrote `verdict.json` and the ledger row normally, so I treated it as the verdict's exit code and went on to the page.
- **Files written:** the gate appended the 0010 row to `docs/experiments/LEDGER.md` (uncommitted). I also wrote the scorecard log beside the run, as earlier runs have. Nothing else was edited, nothing was rerun, and the sealed directory was not touched.

### Files
- `D:/NeuBacH/runs/0010-structured-forward/verdict.json`
- `D:/NeuBacH/runs/0010-structured-forward/scorecard.json`
- `D:/NeuBacH/runs/0010-structured-forward/scorecard.png`
- `D:/NeuBacH/runs/0010-structured-forward.log`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/LEDGER.md`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0010-structured-forward.json`
- `C:/Users/youli/Documents/Work/NeuBacH/docs/experiments/0010-structured-forward.evaluator.md`
