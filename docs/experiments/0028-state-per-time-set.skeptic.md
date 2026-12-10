## Skeptic review of experiment 0028 (state per time set)

**Summary.** The three targets are real, causal and broad, as in 0026. The split also does what it was built for: the good/added contrast per band is gone at the product stage. But the form repeats the fault of 0026 in a third kind of second. The occulted seconds, which the occultation monitor reads, take the added-time state although they drift with the good time. That is where the product's positive offset at 27-50 keV comes from. The noise is the same as in 0026 and is not caused by the split.

I ran no fit, scorecard or gate and changed nothing. Sources: (S) `scorecard.json`, (V) `verdict.json`, (C) check and light-curve files of the run directories, (P) sums I made from the per-second prediction files of x4L and v4L, (E) my emulation. The emulation reproduces the factors in the prediction files to 6e-8. Followed by the occultation correction (no tie, no aperture cut) it reproduces the product's pattern: far sigma_102-154 1.036 -> 1.147 (S: 1.017 -> 1.182), observations taken as outside 3 -> 4 (S: same).

### The six checks

**1. Leak: not found.**
- Causality (E): scrambling the counts of every observation that starts later than 5 d before the target changes its factor by 0, for both sets, every 7th target.
- Inputs: all 511 observations in `state_sums.parquet` are `blank`/`train` in `harness/split_v1.csv`; no Crab, no sealed observation.
- Calibrations: tie and occultation are fitted on cross-predictions inside the training (logs), not on the scored data.
- Free numbers: nothing is fitted; no new constant.

**2. Forced, not physical: found in part.**
- Explained: the raw targets, and the removal of the good/added contrast (attack 1).
- Not explained by the card: the far product at 35-50 and 27-35 keV, the near product biases, and the noise above 100 keV. All three come from the product's monitors acting after the state (attacks 1 and 2).
- The two-part mechanism is not tested by this form; form (b) does not use it.

**3. One source, one epoch: not found for the targets.**
- Far product 26-100 by period (S, unweighted means): 2023 Q4 -0.60 -> -0.02; 2024 Q1 -0.60 -> +0.18; 2024-06 -0.52 -> +0.06; 2024-07/08 -0.60 -> -0.02; 2024-10 to 2025-02 -0.69 -> +0.30.
- Without the five of 2024-08-29: -0.63 -> +0.12, and 64-73 keV -2.90 -> -0.26.
- The gain is a removed mean, not smaller errors. Share of the 138 far observations with smaller |residual| (S): 64-73 98%, 35-50 70%, 26-100 64%, 50-64 41%, 102-154 41%. Sd per observation at 26-100: 1.020 -> 1.042.
- The over-shoot grows with time: last period +0.30 (26-100), +0.56 (35-50), +0.49 (102-154).
- Crab (S): the power-law chi2 falls in all 9 new observations in both cases. Inside the training the state is zero by construction.

**4. Tuned on the test: found for the form, not for constants.**
- The good/added difference was found on these far observations, three forms were emulated on them, (b) was chosen by these metrics, and it was scored on them.
- This is the fifth judgment of a post-cut blank-sky recalibration on these 199 observations (0018, 0019, 0020, 0026, 0028).
- The card's emulation is honest: I reproduce it (campaign scatter 0.596 / 0.677 / 0.657 against the card's 0.62 / 0.69 / 0.68; near tilt 0.577 / 0.636 / 0.671).

**5. Scope: found.**
- `predict.py` line 128 gives the added state to every second that is not `mask_good`. The set it was measured on is `usable & ~mask_good`.
- Of 2,299,767 non-good seconds with a prediction, 641,335 (28%) are of the measured kind (P).
- The ones that matter are the 335,180 occulted seconds (elevation < -3 deg), which the occultation monitor reads in 145 of 199 observations. The card mentions only the Crab seconds outside the good time.
- Controls: see attack 5.

**6. Errors: not found (none is changed), but still not true on the far quarters.**
- Far product chi2_dof 3.71 -> 1.39, chi2_tail 97% -> 19.6% (1% expected), lc_z_good 1.39 -> 1.28 (S).
- The state's own uncertainty is in no stated error: posterior sd of the level 0.42%, per bin 0.3-0.5% (E), against a product sigma_26-100 of 1.04%.

### Your six attacks

**1. Did the split do what it was for? Yes for the contrast, no for the offset.**
- Every usable second belongs to one of the two sets (P): 612,577 good and 641,335 added. No second is `mask_good` without `mask_wide`.
- The contrast is removed. Product residual of added minus good light-curve bins, far (C):

| Band | 0027 | 0026 | 0028 |
|---|---|---|---|
| 35-50 | +0.47 | +0.56 | -0.02 |
| 50-73 | -0.21 | -0.30 | -0.06 |
| 73-102 | +0.79 | +0.76 | +0.06 |
| 102-154 | +0.66 | +0.68 | +0.04 |

- At 26-100 keV the product never had the contrast (0027: good -0.59, added -0.65), because the tie removed it. The 0.76% raw difference that motivated the split did not reach the product in that band.
- Where the far product's +0.74 at 26-100 comes from (count-weighted, C and P):
  - raw usable prediction: +0.49 (-0.62 -> -0.12; good -1.03 -> -0.25, added -0.27 -> -0.02);
  - tie: +0.31. It raised the background by 0.39% in 0027 and by 0.08% now; the state per set does the tie's job. In 0026 it stayed at 0.40%.
  - occultation monitor: -0.11. It still lowers the background by 0.36% (0027: 0.47%, 0026: 0.18%).
- The offset at 27-50 keV is the occultation monitor (E, far, pooled):

| Stage | 35-50 | 27-35 |
|---|---|---|
| Raw usable with the state | -0.15 | +0.05 |
| After the occultation correction | +0.49 | +0.56 |
| Scorecard (with tie and aperture cut) | +0.33 | +0.41 |

- It sits in good and added bins alike (C, 35-50: +0.38 and +0.36). So "the good time exactly as 0026 had it" holds at the raw stage only: good bins at 35-50 were +0.03 in 0026 (another base).
- Cause: the occulted seconds are a third kind. Paired within an observation (P), occulted minus good is -1.95 +- 0.14 near and -2.11 +- 0.12 far; occulted minus added is -2.03 near and -2.56 far. They drift with the good time, slightly more.
- The added state moves their far residual only from -3.02 to -2.76, against the calibration's mean of -1.48. The monitor reads the rest as a shift of this observation and removes it from seconds the state has already corrected.
- If the occulted seconds take the good state (E, far, before the tie): 26-100 +0.23 -> +0.07, 35-50 +0.49 -> +0.22, 73-102 +0.19 -> -0.16.
- The near offset is mostly the state itself: raw usable 26-100 +0.02 -> +0.26 (good +0.14, added +0.35), plus +0.11 from the tie. The shape state removes a cancellation (26-100 near zero, above 100 keV +1.0 to +1.5) and the level component barely acts in 2023.
- Seconds 1000-1500 s after the SAA are made worse: raw +0.10 -> +0.37 (P); product "after" bins +0.41, at 35-50 +0.87 (C).

**2. The new noise: it is not the split and not the added state.**
- The added state is not noisier than the good one (E):

| Quantity | Good | Added |
|---|---|---|
| Campaigns after the cut | 42 | 41 |
| Median counts per campaign, 26-100 | 3.3e6 | 3.9e6 |
| Posterior sd of the level | 0.42% | 0.41% |
| Campaign-to-campaign step of the factor, 102-154 | 0.126% | 0.127% |

- At the raw stage over the usable time the state per set lowers the scatter above 100 keV (E): sigma_102-154 1.184 -> 1.107, sigma_154-258 1.400 -> 1.366.
- The rise appears after the occultation correction. Without a state the monitor cut sigma_102-154 from 1.184 to 1.036; with the state it raises it from 1.107 to 1.147. Its slopes were calibrated on predictions without a state.
- The 0026 form does the same: 1.198 on this base (E); S of 0026: sigma_102-154 1.183 against 1.182, sigma_154-258 1.301 against 1.277.
- The campaign-to-campaign cost is the level component, in every form (E, raw, usable time, far, successive differences / sqrt 2):

| Form | Campaign scatter | Bias 26-100 |
|---|---|---|
| No state | 0.596 | -0.62 |
| 0028 | 0.657 | -0.12 |
| One shape, level per set | 0.656 | -0.12 |
| Good shape, level per set | 0.651 | -0.32 (50-64 back at -0.58) |
| Good state times a difference state | 0.704 | -0.03 |
| Shape per set, no level | 0.610 | -0.01 |

- So neither a shared shape nor a fitted difference gives the bias gain without the noise. A shared shape above 100 keV is slightly worse (sigma_102-154 1.130 against 1.107).

**3. Is the split real? Real as a contrast, incomplete as a description.**
- It replicates paired within an observation (P), added minus good: near +0.07 +- 0.10, far +0.62 +- 0.08; 2023 Q4 +0.37, 2024 +0.58, 2025 +1.49. With the state: +0.05 +- 0.08.
- "Added" is not one kind. Against the good time of the same observation, added seconds within 4400 s after the SAA are +0.78 +- 0.10 and the others (mostly low rigidity) +0.32 +- 0.14. After the state: +0.23 and -0.25.
- The 34 far observations whose added time is more than 60% not after the SAA stay at -0.53 in the added time (pooled; without the state -0.74). The 63 with under 10% are at +0.25. It does not hold there.
- The mechanism is confirmed in part: within the good time, seconds after the SAA are 0.25 +- 0.09 more over-predicted; low rigidity is +0.42 +- 0.12 less. It does not explain why low-rigidity seconds away from the SAA behave nearly like good time. Its strongest out-of-sample prediction, the occulted seconds, holds in sign and was not used.
- Crab: could not check the split. Product pair_chi2 is 115.8 against 115.0 for the 0026 form (S); the Crab is insensitive to a 0.3% band change.
- Crab trees case (the good state only, S): the first five observations keep their index within 0.001; the four from 2024-09 fall by 0.002-0.005. The state creates an offset between epochs (means 2.1065 and 2.1026; 0027: 2.1063 and 2.1054). In the product it removes one (2.1086 and 2.1140 become 2.1061 and 2.1064). The two cases disagree about which is right.

**4. The outside-training switch: found, systematic in sign, small.**
- The state raises every occulted residual (far mean -3.15 -> -2.88, C) against a reference fixed at -1.48 +- 1.26. Positive outliers move out, negative ones in.
- Far: 8 observations change their weight by more than 0.05; 2 up (occulted residual +3%), 6 down (-5.8%). Mean |product residual| of the 8: 1.47 -> 1.84%. Both groups get worse.
- P0701293036: occulted +3.13 -> +3.50 while the raw usable residual is +0.84 -> +1.38. The monitor misleads there with or without the state; the state only pushes the weight across 0.5.

**5. Scope and honesty of the card.**
- Controls that could not fail:
  - `time_ratio` (moved 0.0001 of 0.01);
  - the four trees-case controls on level, sigma and line: the trees case is exactly the emulated computation of 0026 on this base;
  - `blank_far.product.sigma_26-100` (0.15 allowed, bootstrap moves are 0.02);
  - `crab_new_forward.product.pair_chi2` (15 allowed, se 27, known not to move in 0026);
  - `blank_near.trees.shape_tilt` passes only because 0.1 was put above the known cost; it is worse in 98.7% of resamples (V).
- Only `blank_far.product.bias_50-64` could fail. The targets were known from the skeptic's emulation of 0026.
- The two controls `docs/harness.md` asks for and the card did not make controls are the two that went wrong: `blank_far.product.bias_35-50` (+0.332, reported only) and `crab_new_forward.trees.index_scatter` (left out; worse in 92%).
- Claims not supported by what was run:
  - "leaves the good time exactly as 0026 had it": not at the product stage;
  - "removes the over-correction": true at 50-64, not at 35-50;
  - "a second takes the factor of its kind": 72% of the seconds given the added state are not of the measured kind.
- P0601293117: the aperture monitor compares observed with predicted low-band counts. The lower prediction made one more stretch exceed its limit: seconds left out 155 -> 222 (C). It is the only observation where this differs. So a prediction can move `time_ratio`.

**6. What must be true for this form to enter the unified model.**
1. Every second any stage of the product reads has a state measured on its kind. The occulted seconds are a third set.
2. The tie, the occultation slopes and the outside-training reference are calibrated on predictions that carry the state. Now they are calibrated where the state is zero, and correct the same thing a second time.
3. `mask_good` is a sufficient description of the kind. It is not for added time away from the SAA.
4. The level's campaign noise (+10% raw, +15% product) is accepted or the level is estimated another way.
5. A blank-sky campaign every few weeks.
6. `least` and the clip replicate at the cut of 2024.
- Cheapest test, no fit: a third set "occulted" in `state_sums.py` with its own state in `predict.py`. Before the card, emulate state, occultation and tie over the usable time; `k6.py` does the first two.
- Registered controls for it: `blank_far.product.bias_35-50` and `bias_27-35` within 0.3 of zero, `sigma_102-154` and `sigma_154-258` against 0027, `lc_sigma_added`, the Crab trees `index_scatter` with a tolerance that can fail, and the campaign scatter.
- My stand-in (occulted take the good state) says the offset would go and the noise above 100 keV would not (sigma_102-154 1.147 -> 1.165). The noise needs point 2.

### Files
- `C:\Users\youli\Documents\Work\NeuBacH\scripts\m2\predict.py` (lines 124-134), `C:\Users\youli\Documents\Work\NeuBacH\scripts\m2\state_sums.py` (lines 52-53)
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\products\background.py` (`hidden`, lines 444-450 and 478-489), `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\products\occultation.py`
- `D:\NeuBacH\runs\0028-state-per-time-set`, `D:\NeuBacH\runs\0027-csi-step-coherent`, `D:\NeuBacH\runs\0026-residual-state` (scorecards, verdict, check and light-curve files)
- `E:\NeuBacH\m2_f22x4L\state_sums.parquet`, `E:\NeuBacH\m2_f22x4L\forward\test_predictions.parquet`, `E:\NeuBacH\m2_f22v4L\forward\test_predictions.parquet`
- Scratch scripts and tables in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic28`: `agg.py`, `k1.py`, `k3.py` to `k10.py`, `em.py`; tables `fwd_kinds.parquet`, `fwd_hidden.parquet`, `checks.parquet`, `lc_kinds.parquet`, `factors.npz`

doubt: the raw gain stands and the split removes the good/added contrast, but the form is not what the card says it is. The occulted seconds read by the occultation monitor take the added-time state while they drift with the good time, so the product is corrected twice (far 35-50 keV: raw -0.15, product +0.33; 27-35 +0.41, in good and added seconds alike). The noise of 0026 is unchanged (product sigma_102-154 1.02 -> 1.18, campaign scatter +15%) and comes from the level component and from monitors calibrated without a state. The two harness controls the card left out are the two that failed. What would settle it: a registered, no-fit run with a third state for the occulted seconds, emulated first through occultation and tie over the usable time, with the controls listed under attack 6; then the occultation slopes refitted on state-carrying predictions of the near quarters and judged on the far ones; then the replication at the cut of 2024.
