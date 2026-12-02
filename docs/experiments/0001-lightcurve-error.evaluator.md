<!-- Report of the evaluator agent (fresh context), pasted as delivered on 2026-11-27. Not edited. -->

## Evaluation of experiment 0001-lightcurve-error

**Verdict: REJECT** (gate exit code 1; `verdict.json` written 2026-11-27T16:18:41; `errors` is empty, so this is not "cannot judge").

All numbers below are from `D:/NeuBacH/runs/0001-lightcurve-error/verdict.json` unless marked otherwise.

### Pre-checks (steps 1 and 2)
- **Registration:** found. The line in `harness/register.jsonl` is `{"id": "0001", "sha256": "6ea265eb798e9233ca8d8ac9", "when": "2026-11-27T16:02:24", "file": "docs\\experiments\\0001-lightcurve-error.json", "code": "d4f49fdce0227094ca172e81"}`. The SHA-256 of the card file now starts with `6ea265eb798e9233ca8d8ac9`, so the card is unchanged since registration.
- **Configuration:** the three suites (`blank`, `crab_tested`, `crab_after`) name exactly the same tables as `harness/baseline.json`. The model root is `D:/NeuBacH/y123r_lc`, against `D:/NeuBacH/y123r` for the baseline.
- **Candidate scorecard `created`:** 2026-11-27T16:18:30, which is after the registration at 16:02:24. The gate raised no registration reason.
- **Baseline files:** unchanged. The judge listed nothing under "cannot judge", and a separate read-only `gate verify D:/NeuBacH/runs/0000-baseline` printed `unchanged` (exit 0).

### Reasons (complete list)
1. `target not met: blank.product.lc_z_added better by 0.0813, asked 0.08`

The amount (0.0813) is above the asked 0.08. The same file gives `share_better` 0.9633 for this metric against the rule `share_better` 0.975, which is the condition that failed. The gate's reason string does not mention the share.

### Targets
| metric | baseline -> candidate | asked `by` | change | z | `share_better` | met |
|---|---|---|---|---|---|---|
| `blank.product.lc_z_good` | 0.8257 -> 1.0026 | 0.08 | +0.1716 | 5.68 | 1.000 | yes |
| `blank.product.lc_z_added` | 0.8256 -> 0.9069 | 0.08 | +0.0813 | 2.84 | 0.9633 (`share_worse` 0.0367) | **no** |
| `crab_tested.product.lc_chi2_bin` | 0.5456 -> 0.7487 | 0.08 | +0.2031 | 12.03 | 1.000 | yes |

### Controls
All seven are ok, each with `moved` = 0.0 (values identical to the baseline):
- `blank.product.sigma_26-100`: 0.7153, within 0.002
- `blank.product.lc_sigma_good`: 0.8873, within 0.002
- `blank.product.chi2_dof`: 0.9529, within 0.002
- `blank.product.time_ratio`: 2.1272, within 0.002
- `blank.trees.lc_z_good`: 0.9937, within 0.002
- `crab_tested.product.chi2_dof`: 1.1107, within 0.002
- `crab_after.product.chi2_dof`: 3.1774, within 0.005

### Guarded metrics worse and better
- **Worse (`worse`):** none.
- **Better (`better`):** two.
  - `blank.product.lc_z_good`: 0.8257 -> 1.003 (worse in 0% of resamples, -5.7 sigma)
  - `crab_tested.product.lc_chi2_bin`: 0.5456 -> 0.7487 (worse in 0% of resamples, -12.0 sigma)

### Metrics that moved but are in neither list
Of 138 shared metrics, 8 differ at all; the other 130 are identical. Besides the three targets, these five moved:
- `blank.product.lc_z_after`: 0.9021 -> 1.0212 (`worse_by` -0.0767, `share_better` 0.777)
- `blank.product_level.lc_z_good`: 0.9208 -> 0.9975 (`worse_by` -0.0766, `share_better` 0.960)
- `blank.product_level.lc_z_added`: 0.8767 -> 0.8830 (`worse_by` -0.0062, `share_better` 0.913)
- `blank.product_level.lc_z_after`: 0.9497 -> 1.0185 (`worse_by` -0.0318, `share_better` 0.640)
- `crab_after.product.lc_chi2_bin`: 1.4459 -> 1.6299 (`worse_by` +0.1840, se 0.182, z +1.01, `share_worse` 0.67). It is guarded and beyond the slack, but not counted as worse because `share_worse` is below the rule's 0.99.

### Standards (`absolute`)
The candidate meets **12 of 16**; the baseline meets **10 of 16**. The baseline count is computed from the baseline values in `verdict.json` against the same bounds, and agrees with `docs/state.md` ("10 / 16").
- **Newly met:**
  - `blank.product.lc_z_good`: 0.8257 -> 1.003, range [0.85, 1.15]
  - `blank.product.lc_z_added`: 0.8256 -> 0.9069, range [0.85, 1.15]
- **Still not met:**
  - `blank.product.sigma_26-100`: 0.7153 (limit 0.7)
  - `crab_tested.product.lc_chi2_bin`: 0.7487, range [0.85, 1.15]
  - `crab_after.product.chi2_dof`: 3.177 (limit 1.5)
  - `crab_after.product.index_scatter`: 0.007148 (limit 0.004)
- **Met by both:** `tests.failed` 0, `blank.product.sigma_64-73` 0.9265, `blank.product.bias_26-100` -0.0681, `blank.product.chi2_dof` 0.9529, `blank.product.lc_z_after` 1.021 (baseline 0.9021), `blank.product.inject_10.pull` 1.033, `blank.product.inject_10.bias` -0.0492, `blank.product.time_ratio` 2.127, `crab_tested.product.chi2_dof` 1.111, `crab_tested.product.index_scatter` 0.00328.

### Run notes
- **Scorecard run:** started 16:07:55, finished 16:18:31, exit code 0, no errors. It was a full run (`quick` 1, `boot` 300, schema 1) and was run once.
- **Duration:** 631 s against 623 s for the baseline.
- **Observation counts:** identical to the baseline in every suite (blank.trees 289, blank.product 297, blank.product_level 297, crab_tested 18/18, crab_after 9/9). Per-metric observation lists and all nine input-table hashes are also identical.
- **Unit tests:** 117 passed, 0 failed (baseline 115 passed). `tests/test_products.py` was modified at 16:04:08.
- **Provenance in the candidate scorecard:** commit `4b87a0c`, 37 uncommitted files (baseline 35), code `92de13c912400568f7212d87`, models `a1dd0478892d4a32e69e8480`. The baseline has code `bc8a85a1cd8aa143553fb5db` and models `2f99979560f9d40c3b0f96bc`.
- **Gate and page:** the gate was run exactly once and appended one line for 0001 to `docs/experiments/LEDGER.md`. The page was written to `D:/NeuBacH/runs/0001-lightcurve-error/scorecard.png`.

### Oddities (stated without interpretation)
1. **Code hash at registration differs from the baseline scorecard's.** Registration recorded `d4f49f…`; the baseline scorecard has `bc8a85…`. File times show `src/neubach/eval/gate.py` and `tests/test_gate.py` modified at 15:53:29, between the baseline scorecard (15:41:39) and the registration.
2. **`harness/rules.json` has modification time 16:00:52.** That is after the baseline scorecard and 92 s before the card was registered. Its `status` field says it was confirmed by the user on 2026-11-27.
3. **`src/neubach/products/lightcurve.py` was modified but is not named in the card's `change` field.** It has the same time, 16:03:56, as `background.py` and `scripts/cross_year/tie_fit.py`, 92 s after registration. The files are untracked in git, so I could not diff them.
4. **`scripts/cross_year/retrain_all.sh` was modified at 16:19:35, after the verdict was written at 16:18:41.** Its earlier time was 16:03:56. I did not edit it. It is outside `src/`, so it is not in the scorecard's code hash.
5. **Only `tie.json` differs between the two model roots.** By hash, `D:/NeuBacH/y123r_lc/models_live` and `D:/NeuBacH/y123r/models_live` hold the same 54 file names, and `tie.json` alone differs (6682 -> 11154 bytes, written 16:05:34). `error_model_tied.npz` in the candidate root was rewritten at 16:05:00 with content identical to the baseline's. The logs are `D:/NeuBacH/y123r_lc/logs/tie_fit.log` (16:05:00) and `tie_fit_occulted.log` (16:05:34).

I edited no files, made no commits or downloads, and did not touch `D:/NeuBacH/sealed`.

Files are in `D:/NeuBacH/runs/0001-lightcurve-error`:
- scorecard.json
- boot.npz
- verdict.json
- scorecard.png

The run log is `D:/NeuBacH/runs/0001-lightcurve-error.log`.
