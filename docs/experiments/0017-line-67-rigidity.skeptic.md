## Skeptic review of 0017 (line-67-rigidity)

**Conclusion: no leak and no unfair comparison found, but the accept is weak.** The gain comes from interpolating between blank-sky neighbours in time, not from the structured line model. It is carried by two epochs while the product gets worse in mid-2019 to 2022, and it distorts the line profile inside the window, which no guarded metric sees. Nothing invalidates the gate's verdict by its own rules; four findings weaken it.

Numbers marked (S) are from the two `scorecard.json` / `verdict.json`. Numbers marked (E) are my own read-only emulation on good-time sums per observation, with my own statistic (64-73 keV against bins 11-12 and 16-17, counting noise subtracted). The emulation reproduces the written structured predictions to a median ratio of 1.0000, but its values are not the scorecard's `shape_line`.

### 1. Gain is the neighbour factor, not the structured line — FOUND, weakens (item 2, your question 4)

Line scatter (E), blank to 2020-06 | blank_new:

| Variant | blank | blank_new |
|---|---|---|
| Trees (baseline) | 0.70 | 0.86 |
| Structured line, no neighbour factor | 0.74 | 0.71 |
| With neighbours, both sides, 30 d (as run) | 0.50 | 0.51 |
| Neighbours before only | 0.60 | 0.57 |
| Neighbours at least 10 d away, both sides | 0.54 | 0.60 |
| Neighbours at least 10 d away, before only | 0.65 | 0.60 |
| Neighbour factor applied to the trees alone | 0.75 | 0.80 |

- **Before 2020-06** the structured line alone gives nothing; the whole gain is the correction from blank sky within ±30 d.
- **After 2020-06** the model alone gives a modest gain, all of it in 2023 and later.
- **The card's mechanism** ("the line of the structured model is right above 5 GV") therefore does not explain the gain on `blank`.
- **Cross-validation conditions:** blank-sky starts have a median gap of 0.2 d, so a target's nearest usable neighbour is a median 0.9 d away, with 6 before and 6 after. A source observation in a gap, or anything after the last blank sky, does not have this.
- **Crab:** P0302290001 had no blank sky within 30 d; P0702840004 (2025.12) had 10 before and none after, and it is the observation that got worse (finding 5).
- **Forward use** is untested, as the card itself says.

### 2. Epoch trade-off inside the guarded product metric — FOUND, weakens (item 3)

Mean squared 64-73 keV residual per observation, %² (S, per-observation tables, paired bootstrap):

| Suite and case | Epoch | n | Baseline → candidate | Resamples worse |
|---|---|---|---|---|
| blank.product | 2017 to 2018.5 | 91 | 1.620 → 1.144 | 0% |
| blank.product | 2018.5 to 2019.5 | 98 | 0.620 → 0.682 | 81% |
| blank.product | 2019.5 to 2020.6 | 108 | 0.346 → 0.554 | 100% |
| blank_new.product | 2020.6 to 2022 | 115 | 0.412 → 0.541 | 98% |
| blank_new.product | 2022 to 2023 | 89 | 0.497 → 0.478 | 40% |
| blank_new.product | 2023 to 2024 | 100 | 1.049 → 0.495 | 0% |
| blank_new.product | 2024 onwards | 99 | 3.403 → 1.768 | 0% |

- **The default product at the line is worse where the trees are already good** (mid-2019 to 2022, 223 observations) and better where they are poor (start of mission, orbit decay).
- **`blank.product.sigma_64-73`** (0.881 → 0.856, share_worse 0.22) is the balance of these. Without the 5 observations with the largest gains, the rms goes 0.812 → 0.835.
- **Concentration:** |residual| is smaller in only 50-55% of observations in every suite. In `blank.trees` the top 5 observations carry 48% of the drop in the sum of squares and the top 10 carry 75%, all from 2017-11 to 2018-01 plus one other. In `blank_new` the top 5 carry 70-76%.
- **The card's claim** that extending to ≥5 GV removes the product-layer inconsistency is only partly borne out.
- **Process:** this is a trade-off, which by `CLAUDE.md` goes to the user.

### 3. Line profile inside the window is distorted; `chi2_tail` is the symptom — FOUND, weakens (items 2 and 6, your question 5)

From the product spectra of both runs, scatter of bin 15 against bin 13 beyond counting noise:

| Case | Baseline → candidate | Resamples worse |
|---|---|---|
| blank.product | 0.63% → 0.97% | 100% |
| blank_new.product | 0.60% → 0.76% | 100% |
| blank.trees | 0.58% → 0.71% | 95% |
| blank_new.trees | 0.77% → 0.74% | 27% |

- **Example:** P0101293062 improves in the band (64-73 keV residual −1.24 → +0.06%) while its chi2 goes 40.6 → 65.1; the bin 13/14/15 residuals go from −0.8/−0.1/+0.1% to −0.7/+1.1/+3.0%.
- **Why the targets miss it:** `shape_line` and `sigma_64-73` sum over the window. It shows only in chi2.
- **`blank.product.chi2_tail`** goes 4.38 → 6.40% (13 → 19 of 297, share_worse 1.0); `blank.trees.chi2_tail` 3.46 → 4.15 (10 → 12). Both are in `not_guarded` in `harness/rules.json`, so the gate could not object.
- **Mean chi2** rises in all four blank cases (blank.product 37.88 → 38.76).
- **In `blank_new` the tail falls** (26 → 19), so this is mixed, not uniformly bad.
- **Stated SYS_ERR** at the line bins is unchanged or slightly smaller, and the error model was refitted in-sample (`calibration_in_sample`). Whether the errors stay true out of sample could not be checked.

### 4. Selection on the judged data — FOUND, weakens (item 4, your question 3)

- **The three targets carried no new information.** In 0016 the two `trees.shape_line` targets were already met at the same values (0.893, 0.724), and `blank_new.product.sigma_64-73` was already 1.127 → 0.977, against a 0.08 ask.
- **The only open outcome was one guard**, `blank.product.sigma_64-73`. Across the five variants on the same suites it read 0.691, 0.858, 0.960, 0.946, 0.856.
- **Passing that guard is cheap:** it only requires that the metric is not worse in 99% of resamples.
- **The 5 GV rule** was chosen from a per-rigidity-cell table of line scatter on these same cross-predictions, as the card states. It is a coarse choice among about four cells.
- **I cannot put a number on the selection share.** Qualitatively, "target met" is not evidence here, and "no guard worse" was reached on the fifth try.
- **No sign of a hidden rerun:** registration (14:48:28) precedes the model root (14:48:29).

### 5. Crab does not confirm "holds on sources" — FOUND, weakens mildly (item 3)

- **`crab_after.product.chi2_dof`** 2.130 → 2.165 is entirely P0702840004 (chi2 204.6 → 217.9); the other eight sum to −1.4.
- **`crab_after.product.flux_scatter`** 1.039 → 1.059 is worse in 99.3% of resamples, but the change (+0.021) is under the 0.03 slack. In 0016 the share was 100%.
- **`crab_after.product.chi2_worst`** 5.53 → 5.89 (share_worse 0.98) is unguarded.
- **Predicted Crab gains are not significant:** `line_scatter` 0.748 → 0.586 (share_better 0.963), `pair_chi2` 160 → 147 (share_worse 0.17).
- **Trees case:** the mean Crab line residual deepens, −0.79 → −1.39% in `crab_tested` (16 of 18 more negative) and −0.58 → −1.22% in `crab_after` (8 of 9). In `crab_tested` the scatter reduction is largely the first observation (sd without it 0.89 → 0.70).
- **Product case:** the mean is unchanged in `crab_tested` (−0.96 → −0.94) and deepens in `crab_after` (−0.73 → −0.96, 7 of 9). The `crab_tested` sd without the first observation goes 0.68 → 0.71.

### 6. Scope and controls — FOUND, note (item 5)

- **The controls could not fail.** `trees.sigma_73-102` is exactly 0.0 because those bins are untouched, and `time_ratio` moved by 1e-6. The quantities at risk (profile inside the window, `chi2_tail`, Crab flux scatter, per-epoch product) were not controls.
- **Small systematic spillover** through the refitted calibrations: `blank.product.sigma_73-102` +0.0019 (share_worse 0.99) and `product_level` +0.0022 (1.0), both under the slack.
- **`D:/NeuBacH/m2_hyb4/models_live` holds no science trees.** The 39 `s_##.txt` files of the baseline root are absent. The candidate is prediction files plus calibrations.
- **No single tested path applies it to a new observation.** That would need the trees, `fits/all`, dose states, a cache, the neighbour sums and the hybrid step. This matters before it is made baseline.
- **The change also rests on rejected machinery** that the card's "change" field does not list: the 0013 structured fit with 29 monitors, `neighbour_factors`, and `dose_states.py --before`.

### 7. Leak — NOT FOUND (item 1, your question 1)

- **Folds:** `predict.py` marks the target's fold as unusable. Recomputed, 0 targets are among their own usable neighbours in all three folds (214/208/211 targets). `fit_fold_2.log` leaves out 231 observations, matching the 231 that `predict_cross.log` predicts with that fit.
- **Self-exclusion:** the |dt| > 0.5 d rule excludes the target itself, and start times in `per_observation.parquet` match the template to 0 s.
- **Validation blocks** (`fit.py` lines 104-108) are drawn after removing the left-out fold and only choose the epoch.
- **Crab counts** enter no fit. Their neighbours are blank sky that is in-sample for `fits/all`, the same situation as for cross-predicted targets.
- **Free numbers:** about 41k in the structured fit, on 3.3-5.3 million seconds of 389-624 observations, target fold excluded. Per target, effectively 3 line-bin factors come from about 11 other observations.
- **Not a leak, but:** neighbours on both sides in time are information a forward observation does not have (finding 1).
- **Same as baseline:** tie, occultation and error model are fitted on the scored blank sky, and `exposure_loss.json` comes from the Crab.

### 8. Like for like — NOT FOUND (your question 2)

- **Observation lists** are identical in all 10 cases.
- **Inputs:** table, wide_band and seconds have the same hashes; the Crab wide_band is the same file under another path.
- **Exposures:** identical for trees, within 0.05% for product.
- **Calibrations** were remade by the same `calibrate.sh`. `reference.json` and `exposure_loss.json` were also recomputed from the candidate's predictions, which is the same procedure as for the baseline.
- **Seconds:** all 2,171,302 good-time seconds changed; 78% of usable seconds changed (the 22% below 5 GV keep the trees); no usable second lacks a structured prediction.

doubt: the accepted gain is time interpolation between blank-sky neighbours (none before 2020-06 without them), bought with a worse default product at the line in mid-2019 to 2022 and a distorted profile inside the window that only the unguarded `chi2_tail` sees, and it was reached as the fifth variant with targets already known to be met. What would settle it: (a) the forward hybrid (trees and structured fit to the end of 2022, `--neighbours-before`, the forward branch of `hybrid_all.sh`) judged against `0008-forward-reference`; (b) on the development suites, two ablation runs registered beforehand, one without `--neighbours` and one with `--neighbours-before`, with `blank.product.sigma_64-73` per epoch and bin 15 against bin 13 as controls; (c) only then, with the user's yes, one sealed run (`sealed_interleaved` for interpolation, `sealed_forward` for extrapolation).
