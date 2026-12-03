## Skeptic review of 0018 (rolling forward recalibration)

**Bottom line:** the far-quarter gain is real, causal, broad and also shows on the Crab. The accept itself proves little, because nothing in this card or in the rules could have rejected it, and the result is a trade-off: shape better everywhere, level worse on the near quarters, plus a new failure mode. I changed nothing and did not touch `D:/NeuBacH/sealed`.

### Findings, by severity

**A. The gate could not reject this run — found; weakens the accept strongly (it is a trade-off, which by CLAUDE.md goes to the user).**
- `harness/rules.json` guards `blank.*`, `blank_new.*`, `crab_tested.*`, `crab_after.*`. The five suites here are none of these, so `worse: []` is empty by construction.
- The only control is `blank_forward.product.time_ratio`, which a per-observation multiplicative factor cannot move (moved 0.0005).
- `blank_near.product.sigma_26-100` was the control that rejected 0010 and 0012 (allowed 0.15). It is not in this card; it moved 0.709 -> 0.855 (+0.146, share_worse 1.00).
- Had `blank_near` been guarded, about 14 metrics would count as worse (share_worse >= 0.99, beyond slack). Examples:
  - `blank_near.trees.sigma_26-100` 0.907 -> 1.158
  - `blank_near.trees.lc_beyond_3` 1.55 -> 4.33
  - `blank_near.product.sigma_102-154` 0.907 -> 1.111
  - `blank_near.product.sigma_154-258` 1.241 -> 1.614
  - `blank_near.product.lc_sigma_good` 0.890 -> 1.070
- Also `blank_forward.product_level.bias_102-154` 0.21 -> 0.37 and `blank_far.product_level.bias_102-154` 0.32 -> 0.51 (both share_worse 1.00).
- Harness §9 says forward verdicts are judged against `0008-forward-reference`; this one was judged against 0012. The card declares it and it gives no advantage, but it is a deviation.

**B. The correction carries a transient failure of the model forward — found; weakens (new failure mode, answers your point 5).**
- The five blank-sky observations of 2024-08-29/30 (P0601293118–122) have observed/predicted at 26–100 keV of 1.14–1.16 for the structured model. The count rate is normal (207–230 c/s) and the reference trees give 0.96–1.06 on the same seconds. So the model under-predicted by 15% in that campaign; the sky did not change. No other after-cut observation exceeds 1.05.
- **Crab P0702840001 (2024-09-17):** its only neighbours are these five, 17.7–18.5 days old, giving a factor of 1.141.
  - Raw stage: chi2 302 -> 868, which alone makes `crab_new_forward.trees.pair_chi2` 112.9 -> 904.9, `chi2_worst` 14.1 -> 23.5 and `line_scatter` 0.99 -> 2.61.
  - Product: rescued only because the occultation monitor declares it outside the training (probability 1.0); chi2 310 -> 253. An observation with few occulted seconds would keep a 14% error.
- **Blank-sky cluster of 2024-10-10** (no neighbour within 30 days, so the 120-day window reaches back to August): raw level -2.1/-2.5/-1.7% -> -5.8/-6.2/-5.4%.
- **P0601293119:** the product level goes +1.15% -> +14.16% and chi2 154 -> 967, because the outside-training decision flips 1.0 -> 0.0 under the recalibrated product. One observation, 1375 s.
- The window has no outlier rejection and no test that the neighbours agree with each other.

**C. The blank-sky test is the easy case — found; weakens mildly (your points 2 and 6).**
- Blank sky is taken in campaigns of about five pointings within a day (median gap between consecutive observations 0.23 d, p90 13 d, max 92 d; 1.7 usable observations per week).
- For 25% of the 199 targets the nearest neighbour is 0.50–0.65 d old, i.e. the same campaign. Median nearest neighbour 7.1 d; median weighted age 11.7 d.
- 170 targets have at least 3 neighbours in 30 days; 29 (15%) fall to the 120-day window (10 near, 19 far); none are uncorrected.
- 13 forward observations (good-time live under 1000 s, or absent from the table) are targets but never neighbours.
- **Gap sensitivity (my emulation, structured model, far quarters, median chi2 / level-free / level scatter):**

| Minimum neighbour age | chi2 | level-free | level sd |
|---|---|---|---|
| 0.5 d (card) | 175 | 88 | 3.22% |
| 2 d | 186 | 95 | 3.82% |
| 5 d | 190 | 95 | 3.82% |
| 10 d | 203 | 99 | 3.80% |

  From 2024 Q4 the chi2 goes 166 -> 203 -> 214 -> 214. The shape gain survives without same-campaign neighbours; the level gain on the far quarters does not.
- **Operations:** the claim is now "forward, given that blank sky up to 12 hours before the observation is reduced and at hand, with at least 3 pointings in 30 (else 120) days". With a realistic delivery delay the 5–10 d rows apply.
- **On a source:** the Crab supports it. Product chi2 falls on 9 of 9 new and 3 of 3 old forward Crab; `crab_new_forward.product.chi2_dof` 8.77 -> 5.09 and `crab_forward.product.chi2_dof` 7.62 -> 4.14. Line residual per observation goes -4.15% -> -2.06% (new) and -3.89% -> -2.03% (old), about the 2.6 points gained on blank sky. A uniform -2% remains, and 5.09 is still far from usable.
- Crab neighbours are 1.4–18 d old. P0702840013 (2025-04-02) has none within 30 days (later blank sky is sealed and absent from the table), so it uses neighbours 50 d and older.

**D. Calibrations were fitted where the correction does nearly nothing — found; weakens mildly.**
- In the cross-predictions the usable neighbours belong to other folds, so they are in the training sample of the fold's own fit. Their factor at 26–100 keV is 0.989–1.014, against 0.970–1.060 (Crab up to 1.141) after the cut.
- So the tie, the occultation fit, the error model and the outside-training decision have never seen the level noise the factor adds after the cut. The P0601293119 flip is one symptom.
- "Should be 1" metrics do not show a problem:
  - `blank_near.product.chi2_dof` 1.33 -> 0.95; `blank_far.product.chi2_dof` 3.46 -> 1.53
  - `blank_near.product.lc_z_good` 0.92 -> 1.05
  - `blank_far.product.lc_z_added` 1.61 -> 1.84 (share_worse 0.62, not significant)

**E. Targets were set after emulating on the scored observations — found; a note that lowers the weight of "4 of 4 met".**
- The card says so itself (windows of 30 and 60 days both emulated). Emulation scripts in the shared scratch directory are dated 16:03–16:08; registration is 16:13:38.
- Targets ask 1.0 / 0.15 / 0.8 / 1.4 where the result is 2.30 / 0.32 / 1.93 / 2.61. The scorecard confirms the emulation through the pipeline; it is not a blind prediction.
- The same 199 observations have now judged 0008, 0010, 0011, 0012 and 0018.
- The constants (0.5 d, 30 d, e-fold 10 d, at least 3, 120 d) are round and inherited from 0013; no sign of fine tuning.

**F. Causality — leak not found.**
- The target cannot enter its own factor: the neighbour's start is its first good second, which is 3–16375 s after the target's template start, and it must be more than 0.5 d earlier.
- No neighbour of any forward target has a second after the target's start (0 cases).
- All 509 rows of `per_observation.parquet` have role `train` in `harness/split_v1.csv`; no sealed observation. The table is identical in `m2_f22w` and `m2_f22n`.
- In fit `all`, validation blocks are taken only before the cut (`valid = before & ...`) and the scales come from training rows.
- Crab factors use blank sky only.
- Free numbers: 39 per target, measured on 3–18 earlier observations, none on the target.
- The factor in the candidate file matches my recomputation (median difference 0.0000, max 0.017, at the edge of the 0.5 d rule).
- Remaining non-forward items, unchanged from the baseline: the exposure loss is refitted on 19 Crab observations including the three of `crab_forward` (k at 50–73 keV 3.40 -> 3.29), and the CsI gain table uses all time.

**G. Fairness claim — confirmed independently (your point 3).**
From the per-second files, good time, live over 1000 s, counting noise only, far quarters, median chi2 (level-free in brackets):

| Model | Uncorrected | With the correction |
|---|---|---|
| Reference trees (`y17_22r`) | 4345 (3557) | 706 (317) |
| Structured (`m2_f22w`) | 668 (468) | 175 (88) |

- These match your numbers exactly. From 2024 Q4 the structured model goes 909 -> 166.
- My good-time sums reproduce `per_observation.parquet` (counts exact, predictions to 2e-7).
- The correction gives the trees a factor of 6 and the structured model a factor of 4. What 0018 shows is "rolling recalibration helps", more than "the structured model extrapolates".

**H. Where the near-quarter losses come from, and the normalised factor (your point 4) — the mechanism explains them.**
- The factor carries the neighbours' level error, which is noisier than the model's own level on the near quarters. Level rms per quarter at the product stage: Q0 0.95 -> 1.16, Q1 0.55 -> 0.50, Q2 0.63 -> 0.93. In Q0 the chi2 does not gain at all (41 -> 41).
- Largest single losses: the 2023-03-12 campaign (P0501293043–045, +1.3 points each at the raw stage) and 2023-07-25.
- The light-curve losses are the same thing: a constant offset per observation pushes whole observations over 3%. The card's "nothing is expected there" was wrong, but it is explained.
- **Level-normalised factor, my emulation at the raw stage:**

| Quarters | Level scatter | chi2 (unnormalised -> normalised) | Level-free chi2 |
|---|---|---|---|
| Near | 1.51% -> 1.10% (uncorrected 1.11%) | 157 -> 174 (uncorrected 323) | unchanged |
| Far | 3.22% -> 3.54% | 175 -> 230 | 88, unchanged |
| From 2024 Q4 | — | 166 -> 327 | unchanged |

  So it removes the near loss at the raw stage and gives up part of the far gain, because there the mean level offset is real.
- At the product stage (tie, occultation, `lc_beyond_3`) this could not be checked without a run.

**I. The gain is not carried by a few observations — not found.**
- `blank_far`: better in 134 of 138 (raw stage) and 135 of 138 (product); the top five carry 14% of the gain; every quarter Q3–Q8 improves.
- `blank_near`: better in 47 of 58 and 50 of 61.
- Per-observation shape scatter does not move (`blank_far.product.shape_line` 0.953 -> 0.952, `shape_tilt` 0.943 -> 0.977). The gain is the removal of a slowly varying mean residual spectrum (`blank_far.product.bias_64-73` -2.82 -> +0.21), as the card says.
- After the correction every band has a small positive bias (+0.1 to +0.7%).

### Checklist

| Item | Result |
|---|---|
| 1. Leak | not found (F) |
| 2. Forced, not physical | not found for the gain; found for unpredicted losses in light curves, above 100 keV, and the transient carry-over (B, H) |
| 3. One source, one epoch | not found (I); Crab agrees (C) |
| 4. Tuned on the test | found, mild (E) |
| 5. Scope | no code change confirmed; controls do not cover the risk — found (A) |
| 6. Errors | not found on the scored metrics; could not check errors where the factor is noisy and there is no occultation (D) |

doubt: the far-quarter shape gain is real and causal, but the accept is a trade-off the gate could not see (no forward suite is guarded, the near-quarter control of 0010/0012 was dropped) and the correction propagates a transient model failure (factor 1.14 on a Crab, +14% on a blank-sky product). What would settle it: one registered rerun with (i) the factor normalised to leave the level unchanged, (ii) neighbours at least 5 days old and rejected when they disagree with each other or exceed a few percent in level, (iii) `blank_near.product.sigma_26-100`, `blank_near.product.lc_beyond_3` and `crab_new_forward.trees.pair_chi2` as controls — and the same correction applied to the reference trees as the comparison run.
