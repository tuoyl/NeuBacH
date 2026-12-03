Experiment 0011 (elevation-edge): the gate's verdict is REJECT. The single registered target was missed on both conditions, although nothing guarded got worse and 68 metrics got better.

## Checks before running
- **Registration:** the card's SHA-256 starts `71b7ca8fc918e866563d2845`, which matches line 10 of `harness/register.jsonl` (id 0011, registered 2026-12-03T07:55:09).
- **Suites and tables:** the candidate config does not name the suites of `harness/baseline.json` (`blank`, `blank_new`, `crab_tested`, `crab_after`). It uses the forward suites instead, and the card says why: it is judged against the run of 0010, "the same model without the change". Against `docs/experiments/0010-structured-forward.config.json` it is identical suite by suite (tables, wide band, seconds, reduced, starts), except for the name, the model root and the prediction paths.
- **Model root:** `D:/NeuBacH/m2_f22e`, which is neither that of `harness/baseline.json` (`y17_25r_e`) nor that of 0010 (`m2_f22`).

## Verdict (from `verdict.json`)
- **Verdict:** reject; `errors` is empty.
- **Only reason:** "target not met: blank_near.product.sigma_26-100 better by 0.135 (asked 0.2) in 96.0% of the resamples (asked 97.5%)".

**Target**

| Metric | Baseline | Candidate | Change | Asked | Share better | Met |
|---|---|---|---|---|---|---|
| `blank_near.product.sigma_26-100` | 1.3292 % | 1.1946 % | better by 0.1346 (z 1.75) | 0.2, in 97.5% of resamples | 0.96 | no |

**Controls (all ok)**

| Metric | Moved | Allowed | Values |
|---|---|---|---|
| `blank_near.trees.sigma_26-100` | 0.0 | 0.02 | 1.0502 both |
| `blank_far.trees.chi2_dof` | 0.0 | 0.05 | 5.6364 both |
| `blank_forward.product.time_ratio` | 0.00046 | 0.03 | 1.97584 -> 1.97537 |

**Guarded metrics that got worse:** none (the `worse` list is empty).

**Guarded metrics that got better:** 68, all in the `product` and `product_level` cases. Values are baseline -> candidate.

- **`blank_forward.product`:**
  - bias_35-50: -2.011 -> -1.864
  - bias_64-73: -3.620 -> -3.317
  - sigma_64-73: 2.512 -> 2.391
  - bias_102-154: 1.278 -> 1.103
  - bias_154-258: 0.926 -> 0.713
  - shape_line: 1.704 -> 1.625
  - chi2_dof: 4.367 -> 3.947
  - chi2_tail: 91.96 -> 89.45
  - lc_beyond_3: 14.47 -> 13.00
- **`blank_forward.product_level`:**
  - bias_26-100: -1.213 -> -1.072
  - bias_27-35: -0.853 -> -0.712
  - bias_35-50: -2.146 -> -1.937
  - bias_64-73: -3.694 -> -3.356
  - sigma_64-73: 2.326 -> 2.217
  - bias_73-102: -0.411 -> -0.346
  - bias_102-154: 1.038 -> 0.974
  - bias_154-258: 0.926 -> 0.713
  - shape_line: 1.721 -> 1.617
  - chi2_dof: 4.448 -> 4.060
  - chi2_tail: 90.45 -> 87.94
  - lc_z_good: 1.912 -> 1.792
  - lc_beyond_3: 11.43 -> 10.02
- **`blank_near.product`:**
  - sigma_50-64: 1.311 -> 1.163
  - bias_64-73: -1.755 -> -1.593
  - sigma_64-73: 1.149 -> 1.058
  - bias_102-154: 1.195 -> 1.050
  - bias_154-258: 1.191 -> 0.948
  - shape_line: 0.947 -> 0.879
  - chi2_dof: 2.053 -> 1.918
  - chi2_tail: 73.77 -> 65.57
  - lc_sigma_good: 1.655 -> 1.492
  - lc_sigma_added: 1.491 -> 1.353
  - lc_beyond_3: 4.635 -> 4.371
- **`blank_near.product_level`:**
  - bias_26-100: -0.645 -> -0.550
  - bias_27-35: -0.506 -> -0.415
  - bias_35-50: -1.522 -> -1.390
  - sigma_50-64: 1.031 -> 0.882
  - bias_64-73: -1.936 -> -1.735
  - bias_154-258: 1.191 -> 0.948
  - shape_line: 0.927 -> 0.848
  - chi2_dof: 2.003 -> 1.892
  - chi2_tail: 68.85 -> 63.93
  - lc_z_good: 1.552 -> 1.408
  - lc_z_added: 1.495 -> 1.391
  - lc_beyond_3: 3.768 -> 3.580
- **`blank_far.product`:**
  - bias_26-100: -1.448 -> -1.351
  - bias_35-50: -2.415 -> -2.227
  - bias_64-73: -4.538 -> -4.168
  - bias_102-154: 1.320 -> 1.129
  - bias_154-258: 0.793 -> 0.595
  - chi2_dof: 5.390 -> 4.844
  - lc_beyond_3: 18.68 -> 16.70
- **`blank_far.product_level`:**
  - bias_26-100: -1.496 -> -1.332
  - bias_27-35: -1.030 -> -0.863
  - bias_35-50: -2.459 -> -2.213
  - bias_64-73: -4.561 -> -4.158
  - bias_102-154: 1.243 -> 1.155
  - bias_154-258: 0.793 -> 0.595
  - shape_line: 1.539 -> 1.473
  - chi2_dof: 5.528 -> 5.018
- **`crab_forward.product` (3 observations):**
  - chi2_dof: 11.02 -> 9.66
  - chi2_worst: 21.81 -> 18.67
  - pair_chi2: 745.1 -> 567.3
  - line_scatter: 2.428 -> 1.981
- **`crab_new_forward.product` (9 observations):**
  - chi2_dof: 11.92 -> 10.67
  - chi2_worst: 19.78 -> 17.64
  - pair_chi2: 257.8 -> 207.0
  - line_scatter: 1.023 -> 0.826

**Standards:** the candidate meets 1 of 16, and the baseline run 0010 also meets 1 of 16. Only `tests.failed` = 0 is met; the other 15 are "missing" because they are defined on suites this forward configuration does not have (`blank`, `crab_tested`, `crab_after`).

## Oddities seen while running
- **No errors:** the scorecard exited 0 with no error or traceback in the log. It produced 301 metrics in 757 s, against 756 s for 0010, so the duration is normal. It is a full scorecard (`quick` = 1, boot 300).
- **Observation counts:** identical to 0010 in every suite and case.
  - `blank_forward`: 196 / 199 / 199
  - `blank_near`: 58 / 61 / 61
  - `blank_far`: 138 / 138 / 138
  - `crab_forward`: 3
  - `crab_new_forward`: 9
- **Gate exit code:** `gate judge` exited with code 1 on the REJECT. I took this as its way of signalling a reject, not a failure, since `verdict.json` and the ledger row were both written.
- **Trees case almost unchanged, with one exception:** every `.trees.` metric is bit-identical to 0010 except `flagged`. The card says every 'trees' metric must stay exactly. `flagged` is not a registered control and the gate did not count it.
  - `blank_forward.trees.flagged`: 57.14 % -> 56.63 %
  - `blank_near.trees.flagged`: 6.90 % -> 5.17 %
  - `blank_far.trees.flagged`: unchanged at 78.26 %
- **Usable time:** moved minutely and inside tolerance.
  - `blank_far.product.time_ratio`: 1.96309 -> 1.96242 (worse in 98% of resamples)
  - `blank_near.product.time_ratio`: 2.006043 -> 2.006075
- **Unit tests:** 148 passed (147 in 0010), consistent with the one test the card adds.
- **Code hash:** the candidate scorecard has `b6eefa314862803e4dda1517`, while 0010 and the card's registration line have `8b2294508815b9c7952d6bd7`. The card declares a change under `src/`. The working tree has uncommitted files.
- **Ledger:** the gate appended the 0011 row to `docs/experiments/LEDGER.md`. I edited nothing else.

## Files
- Run: `D:/NeuBacH/runs/0011-elevation-edge` (`scorecard.json`, `verdict.json`, `boot.npz`, `scorecard.png`)
- Log: `D:/NeuBacH/runs/0011-elevation-edge.log`
- Page figure: `D:/NeuBacH/runs/0011-elevation-edge/scorecard.png`
- Baseline run: `D:/NeuBacH/runs/0010-structured-forward`
- Card: `docs/experiments/0011-elevation-edge.json`
- Config: `docs/experiments/0011-elevation-edge.config.json`
- Ledger: `docs/experiments/LEDGER.md`
