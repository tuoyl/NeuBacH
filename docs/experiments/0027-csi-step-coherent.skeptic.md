## Skeptic review of experiment 0027 (CsI step, nine bands, prediction only)

**Summary.** The side effects of 0025 are gone and the level of the five campaign observations is repaired. But the "other instrumental state" is something more specific than the card says, and the common scale is not the right correction for it: it under-corrects by about 2% of the background and leaves a shape error, hidden in the level by the model's own over-prediction at that date. The detector recognises this one event and almost nothing smaller.

Sources: [S] = the two `scorecard.json` / `verdict.json`; [C] = computed by me from the caches, the written products, the gain table and the reduced files. I ran no fit, no scorecard, no gate, and did not touch `sealed`. One small CPU emulation with the four existing all-data fits (225k rows) reproduces the reference and candidate prediction files to 4e-7 and 1.3e-6.

### What the state is [C]
- **Detectors 12–17 deliver no CsI events in the campaign.** In `D:/NeuBacH/reduced3` (P0601293118, …121; 3000 s each) their `counts/csi` is 5–7 counts/s against 380–470 in detectors 0–11; `counts/csi_acd` likewise. P0601293116 and P0701293006 are normal in all 18.
- **The root's own gain table already shows it.** In `csi_gain.parquet`, the five exposures are the only ones of 729 with three or more outlier detectors, always among 12–17; detectors 0–11 are unchanged to the third decimal and the HV is unchanged.
- **Against the neighbours the step is one factor.** Against P0601293114–116 and P0701293006–010: total −0.366, b0–b7 −0.356 to −0.381, b8 −0.426. `csia`/`csi` ratios are unchanged; `self_short` and `self_acd` did not step.
- **"21 to 41% low, not one factor" is mostly the stale expectation.** The 2019–2022 expectation has drifted band by band; the neighbours sit at b6 +0.133, b5 +0.084, b8 −0.079.

### The six checks
**1. Leak: not found.**
- 190 coefficients are fitted on 380,365 s before the cut, from inputs only.
- The scale is the observation's own monitor median, with no science counts.

**2. Forced, not physical: found.**
- **Level.** The eight neighbours stand at −2.67% at 26–100 keV [S]; the corrected five at −0.79% (−1.86 to +0.34) [S].
- **Per-band variant against the neighbours** [C]: level −2.24 to −3.45 (mean −2.95, the neighbours' level); shape rms against the neighbours 0.97% over bins 0–20 (the neighbours themselves 0.5–1.0).
- **The card's common scale** [C]: shape rms 2.55%, worse than uncorrected (2.13). Bin 0 is +6 points and bins 8–11 are −2 to −4 points against the neighbours.
- **The card's rejected alternative was the wrong one.** "A factor per band over-corrects to −5…−6%" reproduces (−5.3 to −6.4) only when each band is scaled to the drifted expectation; that also removes the drift the other 133 keep.
- **Tilt metrics moved where the mechanism predicts nothing.** `blank_far.trees.shape_tilt` 1.131 → 1.241, worse in all resamples [S]. The five's tilt (27–50 minus 73–154 keV) went from −0.6…−2.0 to +1.5…+3.2; the 133 others are −0.25 ± 1.12 [S].

**3. One source, one epoch: found.**
- One event, five observations within 19 hours; the 133 others, every near observation and every Crab observation are identical [S, evaluator].
- Plain scatter without the five: 1.349 → 1.349 (trees), 1.030 → 1.030 (product) [S].
- The product gain without P0601293122 is 1.111 → 1.022 [S].

**4. Tuned on the test: found, for the form.**
- This is the sixth judgment on the same 138 observations (0021–0025, 0027).
- The nine-band rule was built by excluding the hits of the total-rate rule on the same 700 observations.
- The common scale was chosen on the level residual of the five.
- The threshold window that gives this list is 0.066 to 0.208; both ends are these observations, the upper one the campaign's own weakest band.

**5. Scope: found, for the controls.**
- The code does what the card says. The later edit of `predict.py` is inert for 0027 (diff read).
- Six of seven controls are identities by construction, and the bias control was computable beforehand. They test the implementation, which is real evidence against a repeat of 0025, but not the hypothesis.
- No control on the shape or on the product's spectra of the five, which is where it went wrong.
- The detector lives only in `scripts/m2/predict.py`. Neither the predictions file nor the product records that an observation was rescaled.

**6. Errors: found, local.**
- The error model is unchanged.
- The four observations the occultation monitor used to treat as "outside the training" lose that branch: flags 4,4,4,3 → 2,2,2,1 [S].
- Their product χ² sums 629 → 1076, and each stands at the 87th–98.5th percentile of the 133 (median 116.6) [S].
- `blank_far.product.chi2_dof` is 3.746 → 3.713, better in 54% of resamples, although the level scatter fell 42% [S].
- P0601293121 now carries only the flag every far observation has.

### Your five questions
**1. Rule or description of one campaign: a description.**
- **Smaller events go unseen.** Because the expectation has drifted, a uniform drop must exceed 0.245 (median, 2024 H2) or 0.298 (2025 H1, largest 0.341) to be recognised; the campaign's 0.36 clears 2025 by 0.02–0.06 [C]. Share of observations where a uniform drop the size of k lost detectors (ln(1−k/18)) would be recognised, with the level error if missed (0.40 per log unit, from the five):

| Detectors lost | Recognised 2024 H2 | Recognised 2025 H1 | Level error if missed |
|---|---|---|---|
| 1 | 0% | 0% | 2.3% |
| 2 | 0% | 0% | 4.9% |
| 3 | 11% | 0% | 7.6% |
| 4 | 61% | 7% | 10.7% |
| 5 | 100% | 80% | 14.0% |

- **Bands moving by different signs** are never recognised, by construction.
- **A change during an observation** gives all or nothing through the median. No observation tests it: the nearest blank sky is 16 days before and 41 days after, and the Crab observation of 2024.712 is normal. The state lasted between 19 hours and about 34 days.
- **A Crab observation in that state: could not check**, none exists.
- **Margin against false positives is real and grows.** After the cut the bands fan out; 0–6% of observations have all nine on one side, largest 0.044. The predecessor's worry (total +0.04 in 2025) no longer applies.
- **The drift follows the altitude** (b6 r = −0.85, b8 +0.67), and altitude is not a regressor.

**2. Right, or only right in the level: only in the level, and that partly by compensation.**
- The sub-band pattern is not what the far quarters look like. 50–64 keV minus the level is −1.3 to −2.6 in the five; the 133 others are +1.49 ± 0.76 with minimum −1.02 [S]. 27–35 minus 50–64 keV is +4.9 to +7.1 against −0.03 ± 1.36, maximum +3.76 [S].
- The neighbour-referenced per-band scale does better on shape and puts the five on their neighbours (see check 2).
- **Not settled:** summed over all seconds, NaI counts of detectors 12–17 relative to 0–11 are 6–12% above the neighbours in all five (neighbours' spread 4–5%). I could not tell whether the background of those six detectors is itself different.

**3. The bias control: the card's claim holds, with one addition.**
- The 133 others average −1.093 in both cards [S]. The metric is count-weighted, hence 0.478 instead of the 0.58 of the unweighted mean (0.576).
- Of the 29 worse metrics, 24 bias metrics are that arithmetic.
- The four `shape_tilt` metrics are the correction's own shape error.
- `lc_z_after` (product_level 0.893 → 0.782) is the error model over-covering more.
- Addition: locally the over-prediction is 2.7%, so the five at −0.8 hide about 1.9 points. When 0028 removes the drift they will stand out.

**4. Paths the checks do not see.**
- **Few usable seconds.** There is no minimum; every development observation has at least 3128 usable seconds (Crab 5666). On chunks of ordinary observations the rule fires in 64 of 22,716 chunks of 256 s (scales 0.58–2.03) and 10 of 5554 of 1000 s, none of 1650 of 3000 s [C].
- **No usable seconds** (P0401293999, 9 of 33 launch-era Crab): never corrected.
- **Crab from the launch on:** recomputed, none of 24 + 10 fires; largest 0.024 [C].
- **Blind-detector prediction** is not corrected: +4.5 to +47% off in the five [S, check files]. It feeds a flag only.
- **Sealed observations: could not check.** By the altitude dependence, the offsets after the 2025-03 orbit raise should return toward those of 2023.

**5. Honesty of the card.**
- Targets and controls could not fail, and the card says it is confirmatory.
- Not supported by what was run: "every band low … one common factor", "a factor per band over-corrects", and "repairs the campaign" for the default product's spectra.
- Supported: the list of five, 700 observations from the launch, no training observation, no Crab.

### Files
- Scratch scripts and tables: `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic27` (`s12.py` is the scale-variant emulation, `s15.py` the per-detector rates, `per_all_l.csv` the per-observation band medians)
- `E:\NeuBacH\m2_f22v4L\csi_gain.parquet`
- `D:\NeuBacH\reduced3\P0601293118\P060129311801-20240829-01-01_he.h5`
- `C:\Users\youli\Documents\Work\NeuBacH\src\neubach\models\structured.py` (`csi_step_scale`)
- `D:\NeuBacH\runs\0027-csi-step-coherent\scorecard.json`, `D:\NeuBacH\runs\0025-fixed-length-reference\scorecard.json`

doubt: the level repair and the absence of side effects are real, but the state is "detectors 12–17 without CsI events", the common scale under-corrects it by about 2% with a shape error 2.6 times that of a per-band correction (masked by the model's own −2.7% at that date), and the detector cannot see a loss of one to four detectors (2–11% error) or act within an observation. Settling test: from the reduced files, rebuild the CsI columns of ordinary blank-sky and Crab observations with detectors 12–17 left out (and with 1, 2, 3 detectors, and another group), predict with the existing fits, and compare with their intact predictions — share recognised per half-year, level and per-bin shape error of the common scale against per-band factors from the remaining detectors' shares; then judge the five against their neighbours, not against zero.
