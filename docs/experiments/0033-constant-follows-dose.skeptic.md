SKEPTIC REPORT 0033

**Verdict: holds with conditions.** The 26-100 keV level gain is real and reproducible, but it is a level trend correction, not demonstrated physics, and it should not enter the unified model as is.

All numbers below are computed from the two `scorecard.json`, `verdict.json`, the fit logs, the model files and the cross-predictions. I ran one diagnostic fit into my scratch directory (seed 0, options of 0031, phi 0, no cut, so it sees the data to 2025-02). It uses the forward observations and is a diagnosis only; nothing may be tuned from it. Nothing in the project was changed and the sealed set was not touched.

## The six standard checks

| Check | Result | Evidence |
|---|---|---|
| 1. Leak | not found | One free number (phi) against 56-61 near observations. The cross-predictions and calibrations were rebuilt on the new root exactly as for 0031. |
| 2. Forced, not physical | found | See points 1 and 2 below. |
| 3. One source, one epoch | not found for the level | Far trees: \|residual\| at 26-100 keV is smaller in 85.5% of the 138 observations, and in 71-100% of each of the six far quarters. It is not visible on the Crab and is slightly negative inside the training (points 3 and 4). |
| 4. Tuned on the test | partly found | Phi is not at the far optimum (the far quarters ask for 0.19; 0.11 was used), so it was not tuned on far. But the target of 0.3 was set after seeing the single-fit far gain of 0.77, and the near calibration is weak (point 2). No near-identical cards in the ledger. |
| 5. Scope | found, on the controls only | The code does what the card says (commits `3a525c2`, `feb74bf`: `structured.py` and `fit.py`). The controls leave out `shape_line`, every per-band bias, the `product_level` case and `crab_forward.product.pair_chi2`, which are the metrics that got worse. |
| 6. Errors | not found | The error models are practically unchanged (covariance x5.51 -> x5.49). Far `lc_z_good` moves towards 1 (trees 1.468 -> 1.109), `lc_z_after` moves away (0.810 -> 0.757). |

## 1. Physics or level knob: a knob

- **The fit did not redistribute anything.** The four-seed mean one-year weight per bin changes by 6% at most, and the three shares stay at 0.68 / 0.14 / 0.18. The change is "add 0.11 x c_i to the one-year loading" along a direction the training cannot see.
- **The dose clock cannot be told from a straight line in time.** Over the 196 forward observations, 1 - a_1y correlates 0.997 with time since the cut (0.211 per year).
- **A linear-in-time factor does as well.** On the baseline's per-observation 26-100 keV residuals (trees, exposure-weighted), with one number calibrated on the near quarters to the same near mean as the candidate (+0.13):

  | Knob | far bias | far rms about zero | far rms about its mean |
  |---|---|---|---|
  | baseline | -1.27 | 1.61 | 0.990 |
  | candidate (phi 0.11) | -0.55 | 1.07 | 0.923 |
  | linear in time | -0.28 | 0.96 | 0.921 |
  | k x (1 - a_1y), no refit | -0.76 | 1.22 | 0.953 |

- **One phi does not fit the bands.** The phi that would zero each band in the far quarters (trees):

  | Band (keV) | 27-35 | 35-50 | 50-64 | 64-73 | 73-102 | 102-154 | 154-258 |
  |---|---|---|---|---|---|---|---|
  | phi needed | -0.02 | +0.30 | -0.10 | +1.44 | +0.21 | +0.06 | +0.03 |
  | change relative to 26-100 | 1.10 | 1.61 | 0.61 | 0.41 | 1.49 | 1.25 | 0.92 |

  The 67 keV band has the largest deficit (-3.90%) and gets the least. Four bands that needed nothing get +0.4 to +0.9%.
- **It is slightly better than grey, not much.** Mean |bias| over the seven bands, far trees: 1.479 -> 1.325; a grey shift of the same 26-100 size would give 1.391.
- **The all-data fit does not put the falling part where phi puts it.** Share of the pre-cut rate added to the one-year loading:

  | Band (keV) | 27-35 | 35-50 | 50-64 | 64-73 | 73-102 | 102-154 | 154-258 |
  |---|---|---|---|---|---|---|---|
  | added by phi | +1.9 | +3.1 | +1.7 | +1.4 | +3.2 | +2.6 | +1.8 |
  | added by the all-data fit | -0.5 | +0.6 | -5.9 | +6.5 | -0.2 | -1.1 | -1.1 |

  Per-bin correlation between the two is 0.12. The all-data fit instead lowers the constant (23.0% -> 16.1% of the 26-100 keV rate), raises the prompt part (0.67 -> 0.74) and raises the 19-day and 86-day states at 35-50 keV (5.1 -> 11.5%) and 73-102 keV (3.6 -> 6.8%). That is shorter clocks, not the longer one the card conjectures. This is one seed and the partition is degenerate, so it is an indication, not a measurement.

## 2. Leak and tuning: the far gain is not independent evidence of the mechanism

- **Any monotonic clock would give it.** Any factor calibrated on near with the right sign produces a far gain; the far scores were seen before registration (the card says so). What the run adds is reproducibility: fit.py's near level is -0.23 to -0.25 in the four baseline seeds and +0.02 to +0.05 in the four candidate seeds.
- **The near calibration has a signal-to-noise of about 1 and depends on the scoring.**
  - The card's rule on fit.py's score (-0.24) gives phi 0.115.
  - The same rule on the scorecard's own near residuals gives 0.050 at the trees stage and 0.001 at the product stage, where near was already at -0.00 and is now pushed to +0.16.
  - Bootstrap of the near observations (trees): phi 68% interval -0.008 to +0.112, 95% interval -0.084 to +0.169. The far gain at the implied phi is at least 0.3 in 55% of resamples.
- **The "near and far ask for different phi" claim is weakly supported.** On the scorecard it is 0.05 +- 0.06 (near) against 0.19 (far), about 2 sigma. By quarter the 26-100 keV values are -0.07, +0.15, -0.04 for the three near quarters, then 0.22, 0.18, 0.16, 0.17, 0.21, 0.18. So the far quarters follow a proportional law with phi about 0.19 while 1 - a_1y doubles (0.22 -> 0.41); that also holds for linear time.
- **What undermines the mechanism is the spread per band, not near against far.**

## 3. Inside the training: a small price

Cross-predictions of the two roots, 311 observations from 2019-07 to 2022-12, good time:

- **Bias:** unchanged, at most 0.03 in any band or year.
- **Scatter beyond counting noise:** worse in every paired resample at 26-100 keV (1.50 -> 1.55), 35-50 (2.10 -> 2.16), 73-102 (1.25 -> 1.31) and 102-154 (1.25 -> 1.28). Better at 50-64 (1.37 -> 1.34) and 64-73 (0.77 -> 0.74).
- **Where:** almost all in 2019 (26-100 keV: 2.97 -> 3.09); 2020-2022 are unchanged to 0.01. The usable time gives the same picture, and `tie_fit.log` agrees (spectra 26-100: 1.60 -> 1.64).
- **Validation likelihood:** worse with phi 0.11 in four of four seeds, by 0.0012 to 0.0017 per second (seed 0, phi 0.25: 0.0031; phi 0.6: 0.0056), monotonic in phi. That is small, about 430 in -lnL over 292 ks.
- **Residual against a_1y:** the baseline's cross residual has a negative slope in five of eight bands (73-102 keV: -6.2 +- 2.5 % per unit), meaning the prediction already follows too much there; only 64-73 keV asks for more (+8.5 +- 1.6). The errors are naive, because a_1y has only a few independent epochs.

The training period gives no support for the form and a slight indication against it.

## 4. On the Crab: nothing at the trees stage, a small real harm at the product stage

- **Trees stage.** The Crab flux at 50 keV rises by +0.03% (2023-01) to +0.24% (2025-04), monotonic in time as expected. Chi2 changes by -0.2 to -4% per observation (inside fit noise), `pair_chi2` is 117.3 -> 117.0 and 247.3 -> 245.8, and flux scatter is 0.716 -> 0.690. The line residual is more negative in 12 of 12 observations, by 0.0003 to 0.0006.
- **Product stage, 9 new observations.** `pair_chi2` goes 112.2 -> 115.7. The five up to 2024-03 are unchanged or better; the four from 2024-09 on are all worse (chi2 +7.7, +7.9, +7.5, +10.6, i.e. 1.6-2.2%).
- **Product stage, 3 observations.** The 265 -> 311 is one observation, P0702840004 (2025-02): chi2 499.3 -> 531.3, the other two -0.3 and -1.9.
- **Why it is not noise.** It has a mechanism and is ordered in time. With the better raw level the occultation monitor's "outside training" probability drops (P0702840004: 0.086 -> 0.011; P0702840001: 0.078 -> 0.015; P0702840013: 0.038 -> 0.006), and its 64-73 keV correction shrinks by 9-18% (-0.0324 -> -0.0267). The line residual grows (-0.0405 -> -0.0432). This is the effect the ledger already diagnosed after 0010.
- **Size.** Below the 5% the harness allows as a conclusion, and `share_worse` is 0.74 and 0.88.
- **In favour.** Product flux scatter 0.776 -> 0.7475, better in 99.7% of resamples.

## 5. Product stage: no double correction, but the band gain is a cancellation

- **No over-correction in the far quarters.** Far product bias at 26-100 keV is -0.72 -> -0.29, still negative. Occultation offsets and slopes are unchanged to 0.02.
- **No net gain per band at the product stage.** Mean |bias| over the seven bands (exposure-weighted): far 0.933 -> 0.934, near 0.611 -> 0.685. Far product moves from the verdict: 27-35 keV +0.37 -> +0.81, 50-64 +0.07 -> +0.35, 102-154 +0.03 -> +0.55, 154-258 +0.42 -> +0.68, against 35-50 -1.71 -> -1.02 and 73-102 -1.01 -> -0.35.
- **The `product_level` case is harmed and no control covered it.** On `blank_forward`: `sigma_102-154` 0.481 -> 0.641 and `sigma_27-35` 1.070 -> 1.159, both worse in all resamples. On far: `sigma_102-154` 0.501 -> 0.689 (93%).
- **The tie calibration became less reproducible.** Its slope for the lowest bin went 1.11 -> 1.29, and "halves differ by rms" 0.20 -> 0.27.
- **`shape_line` is worse in every blank suite** (far trees 0.898 -> 1.017, far product 0.804 -> 0.925, all resamples).

## 6. What the write-up must not claim, and adoption

Must not claim:
- that long-lived activation in the constant was shown to follow the dose. The data cannot tell the one-year state from linear time, the spectral signature does not match, and the training period does not support it;
- that the far gain is an independent confirmation;
- that the product is better in level. It is better at 26-100 keV by cancellation; per band it is unchanged in far and worse in near;
- that the Crab confirms it;
- that the one-year state is "too short a clock". The only indication points to shorter states.

May claim:
- the 26-100 keV level drift of the trees stage is roughly halved (far -1.236 -> -0.534, sigma 0.981 -> 0.907; chi2 per observation lower in 91% of far observations);
- the gain is spread over observations and quarters, for a price of about 3% in scatter inside the training and worse biases at 27-35, 50-64 and above 102 keV.

Unified model: not as is. Conditions before adoption:
1. the following share must be per bin and determined by data, not one number set on 56 observations;
2. controls must include the per-band biases, `shape_line`, `product_level.sigma_102-154` and `sigma_27-35`, and `crab_forward.product.pair_chi2`;
3. it must pass the settling test below.

As a new baseline for further forward experiments it is a trade-off (level against bands, `product_level` and the line), which by `CLAUDE.md` goes to the user with a recommendation.

## Files

Scripts and outputs are in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic33`:
- `params.py`, `params2.py` (per-bin constants and one-year loadings)
- `obs_states.py` (states per observation and quarter)
- `forward.py` (bands, quarters, alternative knobs, bootstrap of phi)
- `cross.py`, `cross2.py` (inside the training)
- `crab.py` (Crab per observation, Earth step)
- `fit_full.log` and `fit_full\all` (the diagnostic fit)

doubt: the gain is a one-number trend correction that a straight line in time reproduces (far bias -0.28 against the candidate's -0.55) and whose spectrum does not match the residual (phi needed per band -0.10 to +1.44; no net per-band gain at the product stage, 0.933 -> 0.934); the test that would settle it is a pre-registered replication at the cut of end 2023, where a_1y spans 0.78-1.03 in training so the fit itself can tell constant from one-year state per bin: phi 0 against phi 0.11 against a fitted per-bin share, judged per band on 2024-01 to 2025-02 with the controls above, and, with the user's yes, the sealed 2025-03 half-year after the orbit raise, where the dose states and linear time part ways.
