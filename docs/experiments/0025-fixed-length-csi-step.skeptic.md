## Skeptic review of experiment 0025 (CsI step detector, fixed-length fits)

**Summary.** The fix of the August 2024 campaign is real and its physics checks out. But the accept covers more than that, and three things weaken it:

1. The detector also fires on one training observation, P0202041079 (2019-12-06), which is not a common CsI scale change. Rescaling it changes every fit that sees it.
2. That refit, not the campaign, causes all the unnamed movements: 38% of the far bias shift, every near-quarter change, a worse default product on the far observations outside the campaign, and the Crab "gain".
3. The target and all five controls had known outcomes from 0023/0024 on the same observations, so the gate could not have rejected.

I ran no fit and changed nothing. "Scatter without observation X" below is a plain standard deviation of the per-observation residuals in the two `scorecard.json`, not the scorecard's `sigma_sys`.

### The six checks

**1. Leak: not found.**
- The expectation has 19 coefficients, fitted on every 7th usable second before the cut; they are identical in all 16 fits and reproduce from the cache to 2e-11.
- They use inputs only, never the science counts. The left-out folds' seconds enter this fit, but only as inputs.
- The scale of an observation is the median of its own monitor rates, which a new observation can also compute.
- No Crab observation is scaled (largest log scale +0.044), so the source does not enter through the scale.

**2. Forced, not physical: found.** The mechanism explains the target and about 62% of the far bias shift. It does not explain:
- **The shift on untouched far observations.** All 132 far observations other than the campaign and P0601293117 move the same way: mean −0.39 points, sd 0.21, 100% negative. The card says "nothing elsewhere".
- **The near-quarter movements** (see (c)).
- **The far product getting worse outside the campaign** (see check 3).
- **The Crab gain** (see (f)).

**3. One source, one epoch: found.**
- The target is carried by five observations of one campaign, P0601293118–122, taken within 19 hours on 2024-08-29/30.
- Without them, far raw scatter is 1.349 → 1.366 (n = 133).
- At the default product the aggregate gain (1.736 → 1.187) is carried by one observation, P0601293122 (+15.19% → −2.25%). The reference's occultation monitor had already rescued the other four.
- Without P0601293122 the product scatter is 1.111 → 1.188; without all five it is 1.030 → 1.199, and mean |residual| is 0.912 → 1.092.
- The gate's "better in 69% of resamples" for this metric is about the share of resamples that contain P0601293122 (63%).

**4. Tuned on the test: found, for the design, not for the threshold value.**
- The August 2024 failure was diagnosed on the scored far observations (0020). Three forms were then tried on them (0021 colours, 0022 continuous, 0023 step); card 0023 says "this is the third form looked at on these observations".
- At least two regressor sets were tried; CsI/shield alone was dropped because of light curves on near and far.
- The fit length (120 epochs, not 60) was chosen on near-quarter χ² after the cut (card 0025: "near 377–435, so 120"). This applies to both roots, so it does not bias the comparison, but both absolute forward numbers are selected on the test.
- The threshold 0.1 is not at a sharp optimum: any value from 0.087 to 0.25 selects the same six observations.
- The ledger holds three judgments of the same detector on the same 138 observations (0023, 0024, 0025).

**5. Scope: found.**
- The change is not "five observations and nothing else". It alters the training input of P0202041079 and therefore every fit that sees it.
- The controls left out the metrics that show this: far bias, far product scatter, and anything on the Crab at the product stage.
- No forward suite is guarded by `harness/rules.json`, so "no guarded metric worse" tested nothing.
- `src/neubach/models/structured.py` was modified at 03:21:42 and card 0026 registered at 03:22:35, after the scorecards (03:18:26) but before this review. The 0025 numbers are unaffected, but the working copy no longer has the code hash `a65f31d6…` recorded in the scorecards.
- 0026 is built on the 0025 candidate.

**6. Errors: not found.**
- The change does not shrink the errors used for the forward observations: the "after" era covariance factor is ×1.34 against ×1.35, and the median per-bin error 1.54% against 1.55%.
- Far χ²/dof stays near 3.5 in both roots, so the errors are untrue in both and nothing was claimed.
- P0202041079 is in the calibration sample of both roots; only P0202041136 and P0401293090 are left out.

### (a) Threshold, regressors, and what the detector acts on

Log scale per observation, recomputed from `D:/NeuBacH/m2_forward/cache_all`:

| Group | Observations | Log scale |
|---|---|---|
| Before the cut, ordinary | 312 | robust sd 1.8%; largest 0.086 (P0202041100) |
| Before the cut, fired | 1 (P0202041079) | +0.252 (scale 1.287) |
| After the cut, ordinary | 194 | largest 0.072 (P0501293039) and 0.069 (P0601293117) |
| After the cut, fired | 5 (the campaign) | −0.331 to −0.375 |
| Crab, both sets | 29 | largest +0.044 (2025-04-02); none fired |

- **The campaign is a genuine common-mode CsI drop.** Total over band (`self_csi/csi_b0`) is 13.2–14.2, the same as its neighbours, with every band about 31% low and shield, particle monitor and blind detector in range. After the fix the five sit at −0.9% to −2.9%, in line with the rest of the far quarters.
- **P0202041079 is not.** Its CsI bands are normal (`csi_b0` 805, neighbours 739–988). Only the total is high (`self_csi/csi_b0` 19.2 against 14.4–16.5), and `self_short_s256` is 708 against 36–75.
- **The detector still divides all 19 CsI columns by 1.29 there.** Left out of the fit (fold 1), its level error goes from −18.5…−19.5% to −8.9…−10.1%, still about 10% wrong.
- **The implementer's own note agrees.** `docs/backlog.md`, written while 0025 ran, says "the background itself is different in this state".
- **So it is a patch for one campaign.** It has one true positive event and one misapplied event. It has no check that the bands move together, and a change under 10% passes unflagged.
- **Drift toward the threshold.** The ordinary median after the cut rises from +0.003 (2023) to +0.011 (2024) to +0.040 (2025, 15 observations, largest 0.050). An ordinary observation crossing 0.1 would have its CsI inputs jump by 10%.

### (b) Far bias −0.55% → −1.44%

Unweighted per-observation means from the two scorecards: −0.506 → −1.512 (shift 1.006).

| Part | Contribution | Share |
|---|---|---|
| Five campaign observations (mean change −17.1 points) | −0.62 | 62% |
| The other 133 observations | −0.39 | 38% |

- Without the five, the far level is −1.09 → −1.49: a real extra over-prediction, not something "revealed".
- It is not seed noise. The four all-data seed pairs give −0.36, −0.39, −0.44, −0.42 on the far quarters, −0.04 to −0.07 near, −0.65 to −0.69 in 2025, and −0.008 before the cut.
- It grows with time since the cut (−0.34 points per year, R² 0.66) and is not explained by an observation's own CsI scale (R² 0.26).
- The cause is isolated by the fold fits. Folds 0 and 2 train on P0202041079 and show −0.42 to −0.62 far in all 8 pairs. Fold 1 leaves it out and shows exactly 0.000 in all 4 pairs.
- The product bias (−0.47 → −0.78) is the same effect carried through.

### (c) Near-quarter metrics

- The detector acts on no near observation (largest |log scale| 0.072). Every change comes from the refit through P0202041079 and from the calibrations built on its cross-predictions.
- The effects are small and systematic: level −0.04 to −0.07 and scatter +0.02 to +0.04, in each of the four seeds.
- `lc_beyond_3` 1.31 → 1.72% is 16 → 21 bins of 1223, spread over 7 observations.
- `chi2_tail` is 19 → 23 of 58 observations: four cross the limit of 62.4, moving from 61.2–62.1 to 63.2–65.2.
- Of the `chi2_dof` change 1.492 → 1.523, 0.008 is predictions and 0.024 is the covariance.
- `sigma_50-64`: the sd of the per-observation residual goes 0.986 → 1.050.

### (d) Controls

- The two controls that failed in 0023/0024 (`blank_near.trees.chi2_dof`, `crab_new_forward.trees.chi2_dof`) were replaced. The stated reason, dependence on the error model, is technically sound and was written into `docs/harness.md` before registration.
- Every replacement had a known outcome from the earlier runs:

| Control | Movement already seen | Allowed |
|---|---|---|
| `blank_near.trees.sigma_26-100` | +0.029 (0023) | 0.06 |
| `blank_near.trees.lc_sigma_good` | +0.015 (0023) | 0.06 |
| `crab_new_forward.trees.pair_chi2` | 0.2 (0024, quoted in the card) | 12 |

- The target (1.2) was known to give 1.97.
- The accept therefore adds no evidence beyond 0023/0024; it only confirms the result is reproducible.

### (e) The resume with edited scripts

No number can have changed.
- Both shell scripts run with `set -e`, and `aperture_fit.py` failed on its last line, after `aperture.json` was saved.
- The three skipped steps had finished before the stop, with scripts that are unmodified.
- The resume reran the aperture fit and everything after it in the normal order.
- Nothing reads `aperture_crab.parquet`.
- Both roots were treated the same way.
- `scripts/m2/predict.py` has mtime 02:53:55, after the last prediction (02:51:38); the `--state` code is inert without the option.
- I did not rerun anything to confirm determinism.

### (f) The Crab

- The detector acts on no Crab observation. The three in `crab_forward` have scales 1.000, 1.025 and 1.043.
- The product gain 270 → 184 comes from one observation, P0702840004 (2025-02-13). Its two pairs go 270, 270 → 184, 188 and its χ² 524 → 432.
- The route is the side effect in (b): the candidate's raw level in 2025 is about 0.7% lower, so the occultation monitor corrects more (−1.97% → −2.99%, "outside training" weight 0.10 → 0.37).
- The same switch newly judges 7 far blank-sky observations "outside the training" (3 → 10 of 133 outside the campaign). Their mean residual goes −0.17% → +1.41%.
- The metric is fragile: it moved 336 → 270 between the 0024 and 0025 references from calibrations alone.
- `crab_new_forward` has no 2025 observation hit this way, so it does not move.

### Files
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0025-fixed-length-csi-step.json`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\experiments\0025-fixed-length-csi-step.evaluator.md`
- `C:\Users\youli\Documents\Work\NeuBacH\docs\backlog.md` (note (b) on P0202041079)
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\models\structured.py` (`csi_log_scale`, `csi_scaled`)
- `D:\NeuBacH\runs\0025-fixed-length-csi-step\scorecard.json` and `verdict.json`
- `D:\NeuBacH\runs\0025-fixed-length-reference\scorecard.json`
- `E:\NeuBacH\m2_f22t4L\fits\*\per_observation.parquet` and `E:\NeuBacH\m2_f22w4L\fits\*\per_observation.parquet`
- Scratch tables (per-observation scales and residuals): `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\scale_blank.csv`, `blank_far_trees.csv`, `blank_far_product.csv` in the same folder

doubt: the campaign fix is real, but the candidate also rescales one training observation in a different instrument state (P0202041079), which shifts every untouched far observation by −0.4% (−0.7% in 2025), worsens the default product outside the campaign and produces the Crab "gain", while the controls could not fail. Settling test: refit both roots with P0202041079 kept out of the training (or the detector applied only at prediction, with a check that the CsI bands move together) — near-quarter metrics must then be identical, the far bias shift must shrink to the campaign's −0.62, and far product scatter without the campaign must not rise; then run the detector on events it was not built on (the 2017–2019 blank sky in `D:/NeuBacH/m2_forward/cache_all_l`).
