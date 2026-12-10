SKEPTIC REPORT 0031

**Verdict: holds with conditions.** The input cleaning holds: the far-quarter gain is the repair of the nine observations and equals deleting them. The Crab part does not hold as written: the -0.7% shift is a change in how much the Crab itself leaks into the predicted background, and about two thirds of that leak is still there. The gate's accept adds no evidence of its own.

Nothing in the repository, data, roots or runs was changed; no training was run; the sealed directory was not touched.

## The six questions

| # | Question | Result | Evidence in short |
|---|---|---|---|
| 1 | Leak | found (pre-existing, reduced, not removed) | No fitted numbers and no test-period data in the fits. But the source enters the background through the monitor `self_acd_s32`, in reference and candidate alike. |
| 2 | Forced, not physical | found | The card's mechanism for the Crab shift ("faulty seconds left out, cleaner fit") does not explain why the shift is -0.83% with the Crab in view and +0.04% with the Crab behind the Earth. |
| 3 | One source, one epoch | found, by construction | The blank-sky gain is nine observations of 2024-07-25 to 08-30, after the training only. The Crab shift is on all 10 Crab-new observations (-0.70 to -0.94%), but only while the source is in view. |
| 4 | Tuned on the test | found (disclosed) | The full trial chain and its scorecard existed at 11:20:52; the card was registered at 11:39:21. All 301 metrics of the final scorecard are bit-identical to the trial's. Seven variants are listed in the card. This is the fifth card on the same August 2024 batch (0025, 0027, 0029, 0030, 0031). |
| 5 | Scope | found (small) | `box_fault` acts on 38 scored observations, not the eleven the card lists. The Crab predictions carry no flags, so the Crab suites are scored without them. |
| 6 | Errors | not found | Stated errors are not made smaller: the error-model inflation is 1.34 to 1.33. Far quarters remain understated: product `chi2_dof` 3.47 (3.55 with the nine deleted), `chi2_tail` 94%. |

## Claim 1: the gain equals deleting the nine — holds

Recomputed from the product files of both runs (`bands.py`), `blank_far`:

| Metric | Reference | Reference without the nine | Candidate | Candidate, the 129 untouched |
|---|---|---|---|---|
| trees `sigma_26-100` | 3.313 | 0.949 | 0.981 | 0.980 |
| trees `shape_tilt` | 1.131 | 0.983 | 0.983 | 0.982 |
| trees `bias_26-100` | -0.552 | -1.208 | -1.236 | -1.257 |
| product `sigma_26-100` | 1.736 | 0.943 | 0.913 | 0.922 |
| product `shape_tilt` | 0.965 | 0.873 | 0.848 | 0.862 |
| product `bias_26-100` | -0.468 | -0.696 | -0.720 | -0.723 |

- After repair the nine sit among their neighbours: trees 26-100 keV residuals -0.07 to -1.86% (108: +0.98), against -3.72 to +0.24% for P0601293103–116 (`nine.py`).
- The old and new caches differ only inside the eleven listed exposures: 97334 s of inputs, 17423 s of counts, no state, no mask (`cachecmp.py`).
- On the 129 untouched far observations the 26-100 keV residual changes by mean -0.047, sd 0.092 (trees). The largest are P0701293009 (-0.59) and, in the product, P0601293017 (-0.76); these come from the refit, not from the data.

## Claim 2: the more negative bias is only unmasking — holds at 26-100 keV, not band by band

`blank_far.trees`, change of the bias split into unmasking (reference without the nine) and refit (candidate minus reference on the 129 untouched):

| Band | Total change | Unmasking | Refit on the 129 |
|---|---|---|---|
| 26-100 | -0.684 | -0.656 | -0.049 |
| 35-50 | -0.863 | -0.655 | -0.238 |
| 73-102 | -0.787 | -0.610 | -0.187 |
| 102-154 | -0.842 | -0.644 | -0.212 |
| 50-64 | -0.486 | -0.572 | +0.109 |
| 64-73 | -0.542 | -0.618 | +0.094 |

- At 35-50, 73-102 and 102-154 keV about a quarter of the move is the refit.
- The near quarters contain none of the nine, so everything there is the refit: `bias_35-50` -0.088, `bias_73-102` -0.090, `bias_102-154` +0.119 nearer zero, `bias_64-73` +0.043 nearer zero, `sigma_35-50` +0.033, `sigma_73-102` +0.027, `shape_line` -0.016.
- **Is the refit a harm on untouched observations? Not shown.** It is a redistribution among bands of at most 0.12% in the near quarters and 0.24% in the far ones, with as many bands better as worse.
- **It is below the noise of a refit.** In source-free seconds (Crab-new observations with the Crab behind the Earth, 261687 s) the level differs among the four seeds by 0.28–0.64% per band. The difference of two four-seed means therefore has a noise of 0.20–0.42% (`misc.py`).
- The gate's share of 0.99 and z of 7–8 for these near metrics measure consistency across observations. A common shift from a refit is not covered by that bootstrap.
- In the single-seed control fits the near level goes -0.20 to -0.25% when the flagged seconds are left out, and to -0.21% with the frozen seconds alone. So the part beyond noise, if any, belongs to `box_fault`.

## Claim 3: the 192 seconds and the Crab — flag well founded, explanation wrong

**The flag**
- 192 usable `box_fault` seconds before the cut, in 28 exposures; frozen 180 s; 372 = 356 training + 16 validation (`fault.py`).
- The three stretches are not "a box that delivers hardly an event". In all three, **all three boxes deliver zero events** for 33–54 s, while high voltage, event good time and live time (0.95–0.97) say the detectors are on (`look.py`). P0401293110: 42 s at 2% of the rate; P0401293030: 57 s at 11%; P0301293075: 36 s at 17%.
- All three are files rebuilt from 1K hourly data. This is a gap in the event stream that the event good time does not mark, so it belongs in the reduction as well as in a flag.
- 130 of the 192 s have less than half the rate of their exposure. 49 s are within 20% of it: runs of 1–5 s at edges, flagged by `box_odd`. They are harmless in number, but the flag does take normal seconds.
- P010129313601 (1359 s): box 1 delivers 0–322 events against about 6100 in the others, in six runs at the end of the exposure. Well founded. It lies before the start of this cache (2019-07), so it played no part here.
- P020204113401 (225 s): two boxes at 75% of the third. Well founded as "not alike".
- Only 28 flagged seconds in the whole cache are official good time.

**The Crab shift**
- Reproduced from the control fits (`crabshift.py`): frozen seconds left out alone +0.016%; all flags left out -0.865% (good time, 26-100 keV, seed 0). Four-seed means: -0.830%, per observation -0.70 to -0.94%.
- **With the Crab behind the Earth (same observations, elevation below -3°) the shift is +0.036%**, per observation -0.18 to +0.23%. The shift exists only with the source in view.
- **The cause is one exponent.** `self_acd_s32` (veto-tagged NaI events of the science detectors, 32 s) goes from 0.27–0.28 to 0.11–0.12, and `veto_s32` from -0.09/-0.08 to -0.02, in all four seeds of both roots (`E:/NeuBacH/m2_f22w4L/logs/fit_all*.log` against `E:/NeuBacH/m2_f22in1/logs/fit_all*.log`).
- So 135 s of empty event stream (0.006% of the training seconds) carried 60% of the weight of that monitor.
- **The Crab raises that monitor.** At 293 Earth crossings of the Crab-new observations `self_acd_s32` steps by +12.1 ± 1.7% when the Crab appears. On blank sky (812 crossings, 177 observations) it steps by -2.5 ± 0.8% (`step.py`, `step2.py`).
- **Direction: supported by evidence independent of the scorecard.**

| Step at Earth crossing, in view / occulted, 26-100 keV | Value |
|---|---|
| Blank sky, observed counts | +0.94 ± 0.47% |
| Blank sky, prediction | -0.65 ± 0.25% |
| Crab, reference prediction | +2.47 ± 0.55% |
| Crab, candidate prediction | +1.48 ± 0.53% |
| Crab, candidate minus reference | -0.99 ± 0.06% |
| Blank sky, candidate minus reference | -0.009 ± 0.028% |

- The candidate moves toward what the blank sky shows. But about +2% of background (candidate) against +3% (reference) still appears with the source, relative to the model's own blank-sky step.
- These absolute steps are uncertain: by observation means they are +2.2 ± 1.0 and +1.1 ± 1.0. Only the difference is firm.
- **Fragile: yes.** The size of the source response is not fixed by ordinary blank-sky data; 135 seconds moved it by a factor 2.4. Nothing in the training constrains the remaining 0.11.
- The scorecard agrees with this reading. `crab_new_forward.trees.pair_chi2` does not move (117.41 to 117.34); it is insensitive to a common level change. The product `pair_chi2`, the power-law `chi2_dof` (10.30 to 9.99) and `line_mean` (-5.33 to -4.64) improve. `flux_scatter` gets worse in three of four Crab cases, with share 0.96–1.0.
- I did not attribute the product `pair_chi2` gain between the changed prediction and the changed exposure-loss curve (k1 at 50-73 keV 3.25 to 2.87).

## Claim 4: no leak from the change — holds

- Shares are causal: `shares_before` takes `start < start`. P0601293118–122 use P0601293111, 112, 114, 115, 116, the latest starting 15.9 days before. P0501293008 and P0501293081 use the five exposures before them, the latest 4.9 h before.
- Nothing of the test period enters the fits beyond what the reference had. Before the cut only P0501293008 changes: 472 s of inputs, 138 of them usable. The control fit on the new cache with all flags kept equals the reference fit.
- `box_dead` and `box_odd` read the event totals, which contain the science counts. The criteria are zero events, or 25% between boxes over 16 s, with no model. The products apply them to a new observation in the same way.
- In the scored data they remove 155 s (far) and 18 s (near) of 1.19 Ms. That cannot select on the residual at a visible level.

## Claim 5: discrepancies — all explained, none changes a metric

- **17175 against 17141:** the three categories overlap (frozen and doubled 33 s, fault and doubled 1 s). 7946 + 1271 + 7958 - 34 = 17141.
- **97334 against 97718:** 97334 is seconds of the cache (float32 inputs of the model) that differ, which I reproduced. 97718 is rows of the table in which any of 170 columns changes. I did not trace the 384 s row by row.
- **Silent against completed seconds:** `exposure_box_sums` counts silent seconds with all 18 detectors on. `load_exposure` completes every second with a silent box and one working box.
- **Old table in the scorecard config:** the scorecard reads only `time`, `obsid` and `veto` from `table`. `veto`, `live`, `mask_wide` and `all_on` are identical in all 12441349 rows of the old and new tables. Observed counts come from the predictions file, `wide_lo` from the new `wide_band.parquet`. No metric is inconsistent; only the recorded hash names the old table.
- **Not in the card:** 38 far and 11 near observations change exposure in the product. Most lose 1–5 s to `box_fault`; P0601293036 and P0601293094 lose 48 s each, P0601293115 belongs to an exposure with 155 flagged usable seconds. Some gain seconds because the aperture calibration of the new root differs (P0701293010 +62 s, P0701293021 +10 s).
- `box_shares.log` names the path `inputs_v1_shares`; the file now lies in `inputs_v1`.

## Claim 6: is the accept empty — yes

- `emul31/run/scorecard.json` (11:20:52, root `emul31/root2` with 16 fits) and the final `scorecard.json` agree bit for bit in all 301 metrics.
- Targets and control tolerances were set from it, so the gate could only fail if the build were not reproducible.
- `docs/harness.md` section 4 forbids running the full flow of the change and the scorecard before registration. The trial was exactly that. It is disclosed in the card, but it is a breach of the protocol, not a "cheap emulation".
- **What the result establishes:** (a) the chain is deterministic; (b) on evidence outside the gate, the two repairs bring the nine observations to their neighbours and equal deletion; (c) the fit depended on 135 seconds of empty event stream through one monitor.

## Conditions

1. Record 0031 as a cleaning of inputs with the "nine deleted" row beside it, as the card already says. Not a gain of the model.
2. Before the unified model is fitted, test `self_acd_s32` as a monitor on sources: either drop or replace it, or add the Earth-crossing step of the prediction on the Crab as a scorecard metric and a control of every later card. Blank-sky value for comparison: prediction -0.65%, observed +0.94%.
3. Carry the flags into the Crab tables, caches and predictions (`scripts/cross_year/crab_exposure.py` calls `load_exposure` without shares or `single`), and search the Crab exposures for event gaps and box faults.
4. Mark the event gaps in the reduction's event good time, and describe them correctly in the write-up.
5. Trim the edge behaviour of `box_odd` (runs of 1–5 s at normal rate).
6. Do not run the full chain and scorecard before registration again. If a trial is needed, register first with tolerances from the bootstrap errors.
7. A sealed run cannot confirm the cleaning: per the 0030 review, the 14 blank-sky observations of 2024-07-15 to 08-25 are all in the development set.

## The write-up must not claim

- That the gate's acceptance is evidence for anything but reproducibility.
- That the Crab `pair_chi2` improvement (117.86 to 112.22) or the -0.7% shift shows a better background on sources. It shows a smaller source leak whose remaining size is unknown.
- That "a box counted as on delivers hardly an event" in the three stretches. All boxes are empty there.
- That the per-band biases of the far quarters moved only by unmasking.
- That the near-quarter movements are either a harm or a gain. They are inside the noise of a refit.

## Could not check

- Whether Crab exposures contain event gaps, silent or doubled boxes; I did not locate their reduced files.
- How the product `pair_chi2` gain divides between the changed prediction and the changed exposure-loss curve.
- A full attribution of the -0.99% to single exponents. The size is consistent in sign and order with -0.16 times the +12 to +15% step of the monitor, but medians over bins do not allow more.
- The sealed pipeline.
- Whether the remaining +2% step on the Crab is all source leak; the Crab and blank-sky orbits differ.

## Files

Scripts and logs are in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic31`:
- `bands.py`, `bands.log`, `bands.pkl`
- `checks.py`, `checks.log`
- `crabshift.py`, `crabshift.log`
- `step.py`, `step.log`, `step_crab.csv`
- `step2.py`, `step2.log`
- `fault.py`, `fault.log`
- `look.py`, `look.log`
- `misc.py`, `misc.log`
- `nine.py`, `nine.log`
- `cachecmp.py`, `cachecmp.log`

Material read:
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0031-input-table.json`
- `D:\NeuBacH\runs\0031-input-table\verdict.json` and `scorecard.json`
- `D:\NeuBacH\runs\0025-fixed-length-reference\scorecard.json`
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\data\dataset.py`
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\products\background.py`
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\eval\scorecard.py`
- `E:\NeuBacH\m2_f22in1\logs` and `E:\NeuBacH\m2_f22w4L\logs`
- `E:\NeuBacH\inputs_v1`

doubt: the cleaning of the nine observations stands, but the Crab shift is a change of the source's leak into the background through `self_acd_s32` (exponent 0.27 to 0.11, set by 135 s of empty event stream), not a cleaner fit; the test that settles it is the step of the predicted background at Earth crossings of the Crab against the blank-sky step, with `self_acd_s32` removed from the monitors — if the Crab step falls to the blank-sky value and the blank-sky metrics hold, the monitor was the leak.
