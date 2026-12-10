<!-- Evaluator agent (fresh context), 2026-11-27. Excerpt: verdict, checks and oddities as delivered; its tables of
     targets, controls and moved metrics repeat verdict.json of the run directory and are not copied here. -->

**Verdict: REJECT** (gate exit code 1; `verdict.json` written 2026-11-27T17:22:18, `errors: []`). The only failure is the resampling share of `blank.product.lc_z_added`: 0.873 against the 0.975 asked.

Reason (the only one): `target not met: blank.product.lc_z_added better by 0.172 (asked 0.1) in 87.3% of the resamples (asked 97.5%)`

Procedure checks: registration passed (hash `6632208326351d53e8c2e3a7`, 17:07:31); configuration passed (same tables as the baseline, model root `D:/NeuBacH/y123r_lc2`); candidate scorecard created 17:22:08, full run, 628 s, 138 metrics; baseline unchanged; of the 54 model files only `tie.json` differs; observation counts as the baseline; gate run once; 117 tests passed. Controls: all eight `moved: 0.0`. `worse`: none. Standards: candidate 12 of 16, baseline 10 of 16.

### Oddities
1. Files changed after registration (17:07:31) are all named in the card's `change` field; `background.py`, `lightcurve.py`, `tie_fit.py`, `retrain_all.sh` all at 17:08:19, within 4 ms of one another and 48 s after registration. That looks like prepared files put in place at once, not edits made after registering. `tests/test_products.py` 17:09:36.
2. `docs/experiments/0002-lightcurve-error-cut.config.json` is dated 17:09:11; the card's `change` field does not name it.
3. Harness files changed after the baseline scorecard but before this registration: `harness/rules.json`, `scripts/harness/page.py`, `scripts/harness/state.py` at 16:00:52; `src/neubach/eval/gate.py` at 16:22:41, after the verdict on 0001. The ledger line of 0001 has a different reason format from the one produced now.
4. The calibration log reports "284 blank-sky observations, 17496 s left out by the aperture monitor; 215 carry an occultation correction". The card's mechanism text quotes 18.6 ks left out, in 48 of 297 observations.
5. Both scorecards carry `"quick": 1`; the gate did not treat either as a quick run.
6. I started the `until` wait loop twice by mistake. It only reads; the scorecard itself was started once.
