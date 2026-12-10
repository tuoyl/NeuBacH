## Skeptic review of experiment 0026 (residual state after the cut)

**Summary.** The gain is real: it is causal, spread over every period and campaign, insensitive to the form's constants, and it shows on the Crab, which the state never sees. Three things limit what the accept means:

1. The state is measured on the fit's good time at the raw stage but applied to all seconds. At the default product it over-corrects 50–64 keV by about 0.4% in every year.
2. It removes the slow trend but adds about 19% to the campaign-to-campaign level scatter.
3. Targets and controls were all known from the emulation, which is the same computation as the experiment, so the gate could not have rejected.

I ran no fit, scorecard or gate and changed nothing. Sources: (S) the per-observation tables or metrics of `scorecard.json`, (V) `verdict.json`, (E) my emulation with `state_factors` on `fits/all*/per_observation.parquet` (fit's good time, observations with live > 1000 s: 129 of the 138 far). The emulation reproduces the scorecard on the far quarters: level −1.60 → −0.41 (E) against −1.54 → −0.36 (S, same observations).

### The six checks

**1. Leak: not found.**
- **Causality.** For every third target after the cut I scrambled the counts of all observations starting later than 5 days before it, itself included. The factor did not change (max difference 0).
- **Inputs.** The state uses 464 observations, all `kind=blank`, `role=train` in `harness/split_v1.csv`. No Crab and no sealed observation is among them. The Crab logs name `m2_f22u4L/fits/all/model.pt`, so the Crab uses the same blank-sky table.
- **Inside the training period.** `--state` is switched off with `--folds` (`predict.py` line 74), so cross-predictions cannot be touched. The evaluator found them and the error-model arrays identical.
- **Two small deviations from the card's wording.**
  - `share` (the normalisation) uses the predictions, not the counts, of all post-cut observations including later ones. Effect on a factor: 3e-5.
  - A campaign's time is the start of its last observation, not its end.
- **Free numbers.** Nothing is fitted to the scored data. There are about six form choices (2 d, 5 d, `least=3`, `clip=3`, no level step, the grids) against 42 campaigns after the cut (13 near, 29 far).

**2. Forced, not physical: found in part.**
- **The targets are explained.** The state follows monotone drifts (E, campaign means):

| Component | 2023-01 | 2025-02 |
|---|---|---|
| Bin 0 (26.6–29.5 keV), shape residual | +0.9% | +6.5% |
| 67 keV bin, shape residual | −1.8% | −4.9% |
| Level | about 0 | −2.7% |

- **The level lags by a third.** With the shape corrected, every band sits at −1.2 to −1.3% (E, shape only). The level component removes it down to −0.41. After the state all far bands are at −0.23 to −0.52 (S, trees).
- **Not explained by the card: 50–64 keV at the product stage.** See question 4.
- **Not explained: within-period scatter rises.** See check 3.

**3. One source, one epoch: not found.**
- **Every far period gains** (S, trees):

| Period | n | bias 26–100 | bias 64–73 |
|---|---|---|---|
| 2023 Q4 | 39 | −1.10 → −0.40 | −2.82 → −0.50 |
| 2024 Q1 | 30 | −1.28 → −0.20 | −3.44 → −0.37 |
| 2024 Jun–Aug, rest | 24 | −0.71 → +0.26 | −4.05 → +0.28 |
| 2024 Q4 | 25 | −2.48 → −0.72 | −5.24 → −0.85 |
| August 2024 five | 5 | −2.00 → −1.04 | −4.53 → −0.15 |
| 2025 | 15 | −2.57 → −0.45 | −6.31 → −0.80 |

- **Without the August 2024 five and without 2025** (118 observations): −1.36 → −0.28 and −3.74 → −0.38.
- **Share of far observations with smaller |residual|:** 85% (26–100), 99% (64–73), 42% (50–64).
- **The gain is a removed trend, not less scatter** (S, far trees 26–100):

| Quantity | Before | After |
|---|---|---|
| sd of quarter means | 0.753 | 0.276 |
| Pooled sd within a quarter | 1.178 | 1.249 |
| Campaign means, successive differences / √2 | 0.592 | 0.703 |
| Campaign means, lag-1 autocorrelation | 0.53 | 0.18 |

  The plain sd rises in each of the six periods (for example 2024 Q4 0.81 → 1.03). The control `blank_far.trees.sigma_26-100` (1.342 → 1.279) hides this because it mixes trend and scatter.

**4. Tuned on the test: found for two switches, not for the targets.**
- **The far targets are flat to every choice** (E). With `least` 1/2/3/6, level step allowed, no step for the bins, step grid to 4%, single values of q or s, `apart` 0.5–5 d, `clip` 0/2/3: far bias 26–100 stays between −0.20 and −0.57, and 64–73 between −0.21 and −0.86. Without the state they are −1.60 and −4.12.
- **No weight piles at the top of a grid.** No component has more than half its weight at the largest q, and the step weights are spread at 0.1–0.4 per value.
- **`least=3` is fitted to the first three campaigns of 2023**, whose levels were +1.5, −1.1, +1.4%. Near level sd (E): 0.990 with `least=1`, 0.939 with 2, 0.892 with 3 (0.903 without the state). With `least=1` the control `blank_near.trees.sigma_26-100` (allowed 0.06) would have moved by about +0.09. At the cut of 2024 the order is reversed (0.875 against 0.893).
- **The clip rests on one event.** On this base it acts only on the campaigns of 2024-08-13 and 2024-08-29 and never on the level. Far bias with and without it: −0.41 against −0.42.
- **Ledger.** This is the fourth judgment of a post-cut blank-sky recalibration on these 199 observations (0018, 0019, 0020 rejected at the other cut, 0026).

**5. Scope: found.**
- **The code does what the card says.** Between the two code hashes only `state_factors`, `_campaigns` and the three grids were added to `src/`.
- **The state is applied where it was never measured.** It is measured on the fit's good time and applied to every second; the product uses 1.97 times the good time. The card's emulation covered good time only, which is the direction `docs/harness.md` asks emulations to include.
- **The controls could not fail.** See question 7.
- **The state hides the base.** It absorbs the −0.4% side effect of 0025 almost completely (question 3). After it, forward biases can no longer tell two base fits apart at the 0.4% level, which matters for judging 0027 on top of it.

**6. Errors: not found (nothing is claimed), but they are not true on the far quarters.**
- χ²/dof (S): far trees 1.265, product 1.600, product_level 1.440; near 1.04–1.15. `chi2_tail` on far is 13.8% and 34.1%.
- `state_factors(variance=True)` exists but the product does not use it, so the state's own uncertainty is in no stated error.
- `blank_forward.product.lc_z_after` 0.827 → 0.738 means the errors on the added time are more overstated; that is the harmless direction.

### Your seven questions

**1. Causality.** Answered in check 1: no target and nothing later than 5 days before it enters its factor; the Crab enters nowhere; zero inside the training period holds.

**2. What carries the gain.** It is not one step. Far results (E):

| State used | bias 26–100 | bias 64–73 | median χ², level free |
|---|---|---|---|
| None | −1.60 | −4.12 | 450 |
| As run | −0.41 | −0.48 | 88 |
| Frozen at 2023-10-01 (13 near campaigns) | −1.31 | −1.85 | 191 |
| Frozen after 3 campaigns | −1.59 | −3.73 | 265 |
| One constant observed/predicted ratio of all near observations | −1.48 | −2.84 | 191 |
| No step for the bins | −0.42 | −0.47 | 86 |
| Near campaigns left out of the state | −0.36 | −0.56 | — |
| Every 2nd far campaign only | −0.44 | −0.67 | — |
| Every 4th campaign only | −0.78 | −1.17 | — |
| Delay 15 d | −0.45 | −0.57 | 93 |
| Delay 30 d | −0.55 | −0.69 | 99 |
| Delay 90 d | −0.82 | −1.03 | 123 |

- A re-normalisation frozen at the end of the near quarters gives about 60% of the line gain and under 25% of the level gain.
- Leaving any single one of the 42 campaigns out of the state keeps far bias 26–100 in −0.35…−0.48 and 64–73 in −0.40…−0.57. Without the August 2024 campaign: −0.43 and −0.47.
- The gain depends on a blank-sky campaign every few weeks.

**3. The base.** Far without the August five, 124 observations (E):

| Base | bias 26–100 | bias 64–73 |
|---|---|---|
| 0025 candidate | −1.58 → −0.39 | −4.10 → −0.49 |
| Reference `m2_f22w4L` | −1.18 → −0.34 | −3.96 → −0.44 |

- About 0.35 of the 1.19 level gain (30%) is the state undoing the 0025 side effect; of the line gain, 0.09 of 3.6.
- On the reference the gains are 0.84 and 3.52, still above the asked 0.6 and 2.0.
- After correction the two bases agree per observation: mean difference −0.04, sd 0.19.
- On the reference the clip is essential. For the 8 targets after the August campaign the level factor is 0.993 with it and 1.070 without (residual −1.6% against −8.3%).

**4. What got worse.**
- **At the raw stage 50–64 keV is not a fault.** The per-bin shape residual of bins 8–12 goes from +0.2…+1.7% to within ±0.12% (E). The band was at +0.1% only because a +1.5% shape excess cancelled the −1.4% level error; now it shows the level remainder (−0.30) like every other band. The normalisation does not push anything there, and the step at the cut is immaterial.
- **At the product stage it is a real over-correction.** Band residual minus the 26–100 residual (S, far product):

| Band | Before | After |
|---|---|---|
| 50–64 | +0.59 | −0.42 |
| 35–50 | −0.78 | +0.43 |

  - For 50–64 the after value is −0.25, −0.39, −0.36 in 2023, 2024, 2025.
  - It is not carried by the August five: the absolute 50–64 residual without them goes −0.03 → −0.41.
  - At the raw stage the same 50–64 quantity goes +1.56 → +0.02. The product had only +0.6 to remove and the state removes about 1.0.
  - Cause: I could not check which of the two it is, the added seconds or the product's own bin-wise corrections.
- **The 50–64 scatter.** The absolute sd rises (product 1.118 → 1.187, S) while the sd relative to the level falls (0.909 → 0.673). This is the lost cancellation plus the level noise of check 3.
- **`blank_near.trees.shape_tilt` and `bias_27-35`.** On the near quarters the drift is small, so the state mostly adds its campaign noise; the 27–35 bias moves with the near level shift (−0.13 → +0.10).
- **Lowest bin.** The factor up to 1.052 is measured, and it still lags: the far shape residual of bin 0 goes from +4.7% (rms 5.2%) to +0.7% (rms 1.6%).
- **Two observations are hurt through the product's "outside training" switch.** It goes off for 18 and on for 2 (P0601293079, P0601293107). P0701293036 goes from weight 0.17 to 1.0: raw −1.37 → +0.79, product −2.24 → −3.75, 102–154 keV −2.9 → −6.5.

**5. The form and the cut of 2024.** Emulation on `D:/NeuBacH/m2_f23p` (single seed, 88 observations after the cut, without the August five):

| Quantity | No state | State | 0019 median |
|---|---|---|---|
| Level bias | −0.03 | −0.15 | — |
| Level sd | 1.10 | 1.12 | — |
| bias 64–73 | −0.43 | −0.23 | — |
| Line against its sides | −0.61 | −0.06 | — |
| Line sd | 0.98 | 1.01 | 1.13 |
| Median χ², level free | 252 | 123 | 116 |
| Same, first half of 2024 | 191 | 114 | 86 |

- The two targets of this card cannot replicate there: there is no −1.4% level or −3.9% line bias to remove.
- For the form to stand, the replication must show:
  - level bias and scatter not worse than without the state;
  - shape χ² about halved, and not worse than the 0019 median on the same fits;
  - the Crab `pair_chi2` as a control (0020 failed on it);
  - product-stage 50–64 and 35–50 biases as controls;
  - the clip tested on fits without the CsI step. There the targets after August 2024 are −0.24% with it and −2.09% (sd 5.1) without.
- A different cut exposes `least=3` and the clip. The grids and the step are not exposed.

**6. Errors and the Crab.**
- Errors: see check 6.
- **The Crab gain is not one observation.** The power-law χ² falls in 11 of 12 observations. The exception is 2023-01-19 (150 → 150), 12 days after the cut.
- **The drift of the line residual disappears** (S, trees):

| Date | Before | After |
|---|---|---|
| 2023-01-19 | −3.0 | −2.2 |
| 2023-11-12 | −4.5 | −2.3 |
| 2024-01-14 | −5.3 | −2.9 |
| 2025-02-13 | −6.8 | −2.7 |
| 2025-04-02 | −7.2 | −2.8 |

  The last one is 50 days after the last blank-sky campaign.
- **`crab_forward.trees.pair_chi2` 237 → 93** is the mean of three pairs (median 181 → 79). Two of the three observations improve (χ² 327 → 233 and 666 → 338).
- **`crab_new_forward` agrees only in part.**
  - Trees: mean 117.9 → 102.5, median 102.4 → 76.2.
  - Product: mean 114.2 → 115.0, no gain, although every product χ² falls (for example 493 → 298).
  - `trees.index_scatter` 0.00237 → 0.00328: the later observations lose 0.002–0.004 in index.
- A constant −2.2…−3.0% line residual remains on every Crab observation, including the one the state does not touch.

**7. Controls.**
- None could have failed:
  - near level scatter and far `shape_line` were emulated on these observations and fits (0.87 → 0.85; 1.07 → 1.10 against 0.1 allowed);
  - far sigma was emulated as an improvement and given 0.2;
  - `lc_sigma_good` cannot be moved by a factor that is constant within an observation;
  - `time_ratio` cannot be moved by a prediction.
- The targets were set at 60% of the emulated change.
- Should have been controls:
  - `blank_far.product.bias_50-64` (V: worse in 100% of resamples; under a `blank.*` name it is a guarded metric);
  - `blank_far.product.bias_35-50`, relative to the level;
  - the Crab `pair_chi2` at the product stage;
  - `crab_new_forward.trees.index_scatter`;
  - `blank_near.trees.shape_tilt`;
  - a campaign-to-campaign scatter, which the scorecard does not have.

### Files
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\models\structured.py` (`state_factors`, lines 216–307)
- `C:\Users\youli\Documents\Work\NeuBacH\scripts\m2\predict.py` (lines 74, 94–110)
- `D:\NeuBacH\runs\0026-residual-state\scorecard.json` and `verdict.json`
- `D:\NeuBacH\runs\0025-fixed-length-csi-step\scorecard.json`
- `D:\NeuBacH\runs\0025-fixed-length-reference\scorecard.json`
- `E:\NeuBacH\m2_f22u4L\fits\all*\per_observation.parquet`, `E:\NeuBacH\m2_f22w4L\fits\all*\per_observation.parquet`, `D:\NeuBacH\m2_f23p\fits\all\per_observation.parquet`
- Scratch scripts `common.py` and `a1.py` … `a13.py` in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic26`

stands: the raw-stage gain is causal, broad, robust to the form and confirmed on a source the state never sees, and about 70% of the level target and 97% of the line target survive on the reference base; but it is a trade-off, not a clean accept — the default product is over-corrected by 0.4% in 50–64 keV in every year, campaign-to-campaign level scatter rises by 19%, one observation (P0701293036) is broken through the "outside training" switch, and the form (`least`, clip) is untested beyond the campaigns it was drawn from. What would settle it: (1) measure the state on the product's residual over the usable time, or check per second whether the 50–64 excess differs outside the good time, with `blank_far.product.bias_50-64` and `bias_35-50` as controls; (2) the registered replication at the cut of 2024 on new fits with and without the CsI step, judged on the list under question 5; (3) with the user's yes, one `--sealed` run on `sealed_forward`.
