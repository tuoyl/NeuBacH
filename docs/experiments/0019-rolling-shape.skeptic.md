## Skeptic review of 0019 (rolling recalibration, shape only)

**Bottom line:** the accept stands as an improvement over 0012. The gain is causal, broad, and the near-quarter losses of 0018 are gone. Three things weaken it: the August 2024 failure is smaller, not gone; the "far level got worse" is one observation whose rescue broke; and "far better than the trees" is a factor of 3, not 7. I changed nothing and did not touch `D:/NeuBacH/sealed`.

### Findings, by severity

**A. The August 2024 campaign still sets the correction of what follows — found; weakens (your point 2).**
- **Crab P0702840001:** its 5 neighbours are all from the 2024-08-29/30 campaign (17.7–18.5 d old), so the median is the median of one campaign and protects nothing. Its factor runs 0.929–1.082 per bin, with the level kept.
  - Raw chi2 is 302 -> 868 (0018) -> 299 (0019): no gain, where the other eight Crab gain 23–55%.
  - Its net spectrum no longer agrees with the others: mean pair chi2 of its pairs 86 -> 292 (raw) and 98 -> 212 (product), recomputed from the written spectra.
  - The whole rise of `crab_new_forward.trees.pair_chi2` 112.9 -> 152.3 is this one observation. Without it the pairs go 121.4 -> 112.5 (raw) and 124.4 -> 120.5 (product).
  - The control (within 60) passed at 39 only because one bad observation in nine is diluted.
- **P0601293119 (blank sky): not fixed.** Product level is +1.15% (0012) -> +14.16% (0018) -> +14.12% (0019); chi2 154 -> 967 -> 709.
  - The factor is not the cause: its level change on this target is -0.09%.
  - The cause is the recalibrated product layer. Usable occulted seconds fall 1084 -> 512, the check file says "no occulted seconds in the normal mode: the background is as predicted", and the occultation level is not applied.
  - It is the only far observation whose outside-training decision differs from 0012 (6 -> 5 rescued).
- **Cluster of 2024-10-10: gone.** Raw level is -2.1/-2.5/-1.7% (0012) -> -5.8/-6.2/-5.4% (0018) -> -1.7/-2.1/-1.3% (0019); raw chi2 127/157/129 -> 39/47/30. Its 27 neighbours in the 120-day window include the August five, and the median outvotes them.
- **Exposure to the same failure:** 65 of 199 blank targets (48 of 138 far) and 3 of 9 new Crab have at most 5 neighbours, which is typically one campaign.

**B. What got worse against 0012 — found, mostly one observation; weakens mildly (your point 4).**
- **`blank_far.product.sigma_26-100` 1.74 -> 2.09 is P0601293119 alone.** Standard deviation of the per-observation residual, 0012 -> 0019:

| Far set, product | 26–100 keV | 102–154 keV | 154–258 keV |
|---|---|---|---|
| All 138 | 1.743 -> 2.092 | 2.016 -> 2.610 | 2.175 -> 2.804 |
| Without P0601293119 | 1.742 -> 1.700 | 2.023 -> 2.111 | 2.182 -> 2.224 |
| Without the five of 2024-08-29/30 | 1.008 -> 0.987 | 1.078 -> 1.122 | 1.169 -> 1.188 |

  The same holds for `product_level.sigma_102-154` (0.840 -> 1.076; without the five 0.663 -> 0.714). The far scatter is dominated by that one campaign in every run.
- **A real, small loss above 100 keV:** about 4% more scatter once the August five are removed, and at the raw stage `blank_far.trees.sigma_102-154` 3.835 -> 3.989 (share worse 1.00). The mechanism is the factor's own noise: an unweighted median of 3–10 neighbours in bins with few counts.
- **`shape_tilt` on the near quarters** (0.546 -> 0.675 raw, 0.470 -> 0.537 product) is the same thing. The tilt of the applied factor scatters by 0.46% on the near quarters, and adding 0.40% in quadrature to 0.546 gives 0.675. The card did not predict it, but it is explained.
- **Against 0018:** the near quarters are restored (`blank_near.product.sigma_26-100` 0.855 -> 0.690, `lc_beyond_3` 2.30 -> 1.47). On the far quarters 0019 is better in 80 of 138 at the product stage and 66 of 138 raw, so it is equal in chi2.
- **Reason not to adopt?** No. But the recipe needs a guard against single-campaign neighbour sets, and the P0601293119 regression is a defect of the product layer to fix separately.

**C. "With the same correction the structured model is far better than the trees" — supported, but not by 1.49 against 10.4; weakens the wording (your point 3).**
- The comparison run is what it says. The trees' applied factors match my recomputation to 1e-15, from 185 forward plus 448 out-of-fold cross-predicted observations. The total level is kept (sd 0.08%).
- `chi2_dof` divides by each model's own error model, and the trees' calibrations were not refitted. The sign of that mismatch: for the corrected trees the product is worse than the raw stage (4.88 -> 10.38; median chi2 per observation 124 -> 272), while for the uncorrected trees it was better (26.3 -> 15.4). I could not separate the unrefitted calibrations from the added time.
- **Defensible numbers, far quarters, structured against trees:**
  - Raw `chi2_dof` 1.55 against 4.88, a factor of 3 (2.6 up to 2024 Q3, 7 from 2024 Q4).
  - Product `sigma_26-100` 2.09 against 3.33; `shape_tilt` 1.04 against 2.93; `shape_line` 1.08 against 2.10; `lc_beyond_3` 5.5 against 26.6.
- **Two exceptions to state:**
  - In 2024 Q3 the trees have the better raw level (rms 3.59% against 7.31%): the August failure belongs to the structured model alone.
  - On the Crab the gap is small: `crab_new_forward.product.chi2_dof` 4.96 against 7.30, and the trees' line residual is nearer zero (-1.54% against -2.15%).
- A shape-only correction leaves the trees' main fault, the level (raw bias -3.3%), untouched by design. With the level-carrying correction of 0018 the gap was a factor of 4 (unchanged from the 0018 review, G).
- Minor asymmetry: the structured model's neighbours before the cut are in-sample predictions of fit `all`, the trees' are out-of-fold. It touches only targets in early 2023.

**D. Implementation against the card — as stated; leak not found (your point 1).**
- Applied factors equal `neighbour_factors(before=True, nearest=5, shape_only=True, robust=True, days=30)` on `per_observation.parquet` to 6e-8, for 199 blank, 3 + 9 Crab.
- `per_observation.parquet` and `model.pt` are byte-identical to those of `m2_f22w`; all 509 rows have role `train` in the split.
- No neighbour is younger than 5.002 d. 35 targets (25 far) use the 120-day window; none are uncorrected.
- Free numbers: 39 per target from 3–42 earlier observations, none from the target.
- **Notes:**
  - "Level unchanged" holds for the 26–258 keV total (sd 0.04%). The factor is a tilt: 26–100 keV moves by -0.37% on average (range -0.75 to +0.16) and above 100 keV by +0.5%.
  - The median is unweighted, so in the 120-day window a neighbour 110 d old counts as much as one 6 d old.
  - If no window has three neighbours the factor is silently 1; no flag reaches the product.
  - The card lists `scripts/m2/README.md` as changed; it is not modified in the working tree.

**E. Calibrations saw a third of the correction — found; weakens mildly (item 6, smaller than in 0018).**
- Rms of (factor - 1) per bin is 0.6% in the cross-predictions the calibrations were fitted on, 1.0% on the near quarters and 1.9% on the far quarters.
- `blank_near.product.chi2_dof` is 0.97 and `lc_z_good` 0.94: true errors.
- `blank_far.product.chi2_dof` is 1.49, so errors are still understated by about 22% after the training.
- `blank_far.product.lc_z_added` goes 1.61 -> 2.00 (share worse 0.70, not significant; P0601293119 is 14% off over its 7.8 ks).

**F. Gate and tuning — unchanged from the 0018 review (A, E).**
- No forward suite is guarded, the run is judged against 0012 rather than 0008, and targets were set after emulation on the scored observations.
- New: the far level (`blank_far.product.sigma_26-100`) was not a control.
- The design (5 d, median, shape only) came from the 0018 review of these same 199 observations, which have now judged seven experiments. The constants are round.

**G. Breadth — not found.** 0019 is better than 0012 in 137 of 138 far observations (raw) and 136 of 138 (product); the top five carry 11% of the gain; every quarter from 2023 Q4 to 2025 Q1 improves; product chi2 falls on 9 of 9 new and 3 of 3 old forward Crab.

### What this result does not show (your point 5)
- **Nothing after 2025-02.** The latest blank target is 2025-02-11. The one later Crab (P0702840013, 2025-04-02) has neighbours 50–114 d old, all from before the orbit raise, and still goes 520 -> 219 raw. That is one observation.
- **No step change in the development data except August 2024, and there the recipe failed** (no gain, and a wrong shape carried onto the next Crab). After a real step such as the 2025-03 orbit raise, the factor describes the old state for 5–30 d by construction, and up to 120 d if blank sky is sparse.
- **The level is untouched by design.** If the level drifts in 2025 (dose rate up, activation low), only the tie and the occultation monitor answer it, and A shows that rescue is fragile.
- **The correction is growing.** Uncorrected median chi2 is 85 in 2023 Q4 and 255 in 2025 Q1; the factor's rms is 1.0% -> 1.9%. A further half year is an extrapolation of the correction's size as well as of the model.
- **It depends on the blank-sky cadence** (1.7 per week, reduced within 5 d). This was not tested at a lower cadence.
- **On sources:** a uniform -2.2% line residual remains on the Crab while blank sky is at -0.27%, and Crab chi2/dof 4.96 is far from usable (unchanged from 0018).
- **The sealed forward set cannot test this recipe as the rules stand.** Sealed observations may not enter a calibration, so neighbours would only be development blank sky from before 2025-03: the window ages to 120 d and from about 2025-06 the factor is 1. Testing it needs the user's decision on whether earlier sealed blank sky may serve as neighbours.

### Checklist

| Item | Result |
|---|---|
| 1. Leak | not found (D) |
| 2. Forced, not physical | not found for the gain; unpredicted losses are explained (B); the P0601293119 regression is not explained by the card's mechanism (A) |
| 3. One source, one epoch | not found for the gain (G); the losses are one blank-sky observation and one Crab (A, B) |
| 4. Tuned on the test | found, mild, unchanged from 0018 (F) |
| 5. Scope | code as the card says; far level not a control; README not changed (D, F) |
| 6. Errors | true on the near quarters, 22% understated on the far quarters; calibrations saw a third of the correction (E) |

doubt: the shape gain is real, causal and broad, and 0019 is a better forward recipe than 0012 and 0018, but the August 2024 failure is only smaller (a single-campaign neighbour set gives Crab P0702840001 no gain and a discordant shape; P0601293119 loses its occultation rescue under the recalibrated product, which alone makes the far level look worse), and "far better than the trees" is a factor of 3 at the raw stage, not 7. What would settle it: one registered rerun with a guard on the neighbour set (at least two campaigns, or drop neighbours whose own level is off by more than about 5%, else the 120-day window), with `blank_far.product.sigma_26-100` and the pair chi2 of P0702840001 as controls and the trees' calibrations refitted for the comparison; and, with the user's yes and a decision on sealed blank sky as neighbours, one `--sealed` run on the 61 observations after 2025-03.
