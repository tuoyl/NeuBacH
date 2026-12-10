## Review of 0043 -> 0045 (fits of 0043 + calibrations of 0045, `E:/NeuBacH/m2_allh3`)

**Recommendation.** Adopt as reference of the unified model: **yes**. Replace the baseline (trees, 0007): **not yet**. No leak found and the blank-sky gain is real and follows the card's mechanism, but at 26-100 keV it is smaller in the bulk than the headline, the Crab after the training goes the other way, and nothing has tested it forward or on sealed data.

I changed nothing and ran no training and no scorecard. `D:/NeuBacH/sealed` was not touched. The only model evaluation was a CPU prediction of 347 seconds.

### Findings, by severity

**1. Late Crab is worse, and its background moved where blank sky did not. FOUND (cause not identified).**
- `crab_after.product.chi2_dof` 2.076 -> 2.156, worse in 100% of the resamples (`out/harness/0045/verdict_record_vs_0042.json`).
- Per observation, chi2 rises in 8 of 9 (median +2.2, sum 691.4 -> 717.9), so it is not one outlier.
- Raw output, late Crab: `crab_after.trees.pair_chi2` 94.1 -> 98.3, worse in 90% of the resamples. It is not flagged, but it uses no error model and no response.
- From the `*_he_bkg.pha` of the two runs, the product background on the 9 late Crab observations moved +0.15% at 26-100 keV (sd 0.18) and +0.24% at 27-35 keV (sd 0.27), positive in 8 of 9. On the 403 blank-sky observations of the same era it moved -0.015% and -0.033%. That is about 2.5-3 sigma with n = 9.
- The difference is already in the raw in-view prediction (new / old - 1, quiet seconds, short state out): late Crab +0.074% against blank -0.058% at 26-100 keV; +0.097% against -0.099% at 27-35 keV. At elevation 60-100 deg, where the Crab has most of its time, it is +0.13..+0.17% against -0.05..-0.08%. So it is not a function of elevation alone.
- Early period: Crab +0.057% against blank +0.062% in the product. No difference there, and early Crab `index_scatter` improves (0.00458 -> 0.00370).
- The card's mechanism predicts no Crab-specific shift. The write-up's reading ("smaller than the response dip") does not explain why the Crab moves and blank sky does not.

**2. Do the inputs read the source? COULD NOT CHECK at the needed precision.**
- No input was added; elevation is geometric and carries no source information.
- Predicted limb step, crossing-weighted: early Crab +1.34% against blank +1.11%; late Crab +0.60% against blank_new +0.31%. That is consistent, but the Crab means have se 1.4% and 0.9%.
- Reading (b) of the 0043 card ("within 0.6 of blank") cannot be decided by this metric. The early Crab mean of -0.07% is set by two observations: P0111605063 (one crossing, -17.5%) and P0202041252 (-2.90 -> +3.60).
- I measured the limb step of all 27 monitors on Crab against blank (330 against 12,476 crossings, balanced over rises and sets). No monitor differs by more than 1.4 sigma, but the errors are 2-14%, far above the 0.2-0.3% that would matter.
- Crab occulted seconds (truth known, never fitted), 26-100 keV, obs / new - 1: +0.34% early, +0.46% late, against +0.04% and +0.07% on blank. The same Crab-minus-blank offset exists in 0042 (-1.32 / -1.29 against -1.64 / -1.76), so 0043 did not create it. Late 154-258 keV went from -0.06% to -0.71% on Crab (blank +0.21% -> -0.17%).

**3. The 26-100 keV product gain is concentrated; the 154-258 keV gain is broad. FOUND (partly).**
Per-observation residuals of the two `scorecard.json`, default product:

| | sd 0042 -> 0045 | MAD | residual smaller in | share of the fall of sum r² from the top 10 |
|---|---|---|---|---|
| blank 26-100 | 0.747 -> 0.641 | 0.747 -> 0.691 | 58% | 68% |
| blank_new 26-100 | 0.724 -> 0.676 | 0.654 -> 0.627 | 56% | 89% |
| blank 154-258 | 0.967 -> 0.845 | 0.980 -> 0.734 | 56% | 51% |
| blank_new 154-258 | 1.015 -> 0.899 | 0.921 -> 0.660 | 59% | 62% |

- Without the ten largest gainers, sd at 26-100 keV goes 0.661 -> 0.620 (blank) and 0.677 -> 0.672 (blank_new). That selection is biased against the gain, so the MAD is the fairer number: about -7% early and -4% late, against the headline -14% and -7%.
- The largest single moves are switches of the "outside the training" branch of the occultation monitor, not smooth improvement:
  - P0701293036: outside 0.739 -> 0.001, residual -2.79 -> +0.44; about 28% of the late 26-100 keV fall.
  - P0101293131: 0.722 -> 0.002, -2.65 -> -0.32.
  - P0101293156 goes the other way: 0.029 -> 0.720, -0.23 -> -2.34.
- Half-years that got worse at 26-100 keV: 2020H2 (0.814 -> 0.922, n = 20), 2022H2 (0.609 -> 0.713), 2023H1 (0.622 -> 0.640). At 154-258 keV: 2022H1 (1.045 -> 1.208). The other 12 half-years improve.
- The control of 0043 that failed (`blank_new.product.sigma_26-100`, +0.048 towards better) is carried by about ten observations.
- Raw output after 2020-06 did not improve (0.877 -> 0.871, better in 65% of resamples). Reading (a) of the card did not hold there.

**4. The mechanism holds where it should. NOT FOUND (no forcing).**
- Observations with the occultation correction applied: sd 26-100 keV 0.728 -> 0.590 (n = 221) and 0.708 -> 0.634 (n = 290); 154-258 keV 0.857 -> 0.659 and 0.957 -> 0.777.
- Observations without it: 0.801 -> 0.763 and 0.763 -> 0.773; 154-258 keV unchanged (1.252 -> 1.263, 1.151 -> 1.153). This is the negative control the mechanism predicts.
- Occultation slope at 26-100 keV rose 0.45 -> 0.68 (early) and 0.43 -> 0.63 (late); the offset went from +0.63% to -0.05% (`logs/occult_fit_before.log`, `occult_fit_after.log`).
- Side effect: the 70 early observations without occulted seconds now have a mean residual of -0.23% (was -0.10%).

**5. Leak through the occulted seconds. NOT FOUND.**
- `fit.py --exclude` leaves out whole observations (`meta.obsid.isin(...)`), so their occulted seconds go with them. `test_predictions.parquet` has 700 observations and none with more than one fold.
- All 11,499,348 template seconds carry the same obsid in the cache; no duplicated seconds. Fit logs: 230 / 234 / 231 observations left out.
- `--last` is used, so the validation block chooses nothing.
- The 701 cache observations all have role `train` in `harness/split_v1.csv`; no sealed observation is in the fit. P0401293999 is in every fit and never predicted, which is harmless.
- Crab predictions come from the `all` fit, which holds blank sky only.
- Occultation calibration: `occult.json` is fitted in-sample (the known `calibration_in_sample` limit), but `occult_fit.py` also scores with slopes from the other half of the visits. There the gain is the same: usable, changes, monitor, 26-100 keV 0.74 -> 0.59 (210 observations) and 0.72 -> 0.60 (273). Not circular.

**6. Stated errors: true only in-sample. FOUND (limit, not a fault).**
- `error_model_occult.npz` is built from the same corrected spectra it then describes ("chi2 of its own spectra 38.3"). Its 1 sigma per bin fell 0.86 -> 0.76% (early) and 0.98 -> 0.86% (late); the injected-source error fell 1.552 -> 1.319 mCrab.
- So `blank.product.chi2_dof` 0.981 and the `lc_z` values near 1 are close to tautological.
- The only data the calibration did not see is the Crab: chi2/dof 1.249 and 2.156, the latter rising.
- `blank_new.product.lc_z_after` is still 0.834, outside 0.85-1.15.

**7. Exploding predictions; occulted seconds entered the fit without the products' quality cuts. FOUND (already there in 0042, more exposed now).**
- P0501293039, 347 occulted seconds (351544835-351545181) that pass the products' `hidden()` cuts, about 280 counts/s observed. No monitor or geometry input I checked is outside its 1-99% range.
- Cross-prediction (fold 2): 1.5e34 in h3, 6e11 in g1. The h3 fits that trained on the stretch give 284 (fold_0, fold_1, all).
- So the model has a singular direction that training on the stretch hides and a new observation can hit. I did not identify the input.
- It also explains why fold_2's validation likelihood degrades over the epochs (-914.1 -> -911.3; the others move by 0.1 or less).
- The product residual of this observation is normal in both runs (-0.23, -0.34), so something downstream rejects the stretch. I did not trace which step (probably `OC.normal`).
- The fit takes occulted seconds with `all_on`, pointing and elevation below -3 deg only; 49% of them pass the products' cuts (t_saa > 300, tn_saa > 300, cor > 8). The in-view fit has the same range, so this is consistent with the card. None is at the lowered voltage (0 of 2,659,356).

**8. The five guarded metrics worse against 0042.**
- `blank_new.trees.shape_line` 0.788 -> 0.879, worse in 100% of resamples: real, at raw level only (`blank_new.product.shape_line` 0.639 -> 0.625). It continues the late-line trend left open since 0040. Harmless for the default product, but not for the unified model as a model.
- The three raw biases move by 0.04-0.06% (99% of resamples): small, and the product-level biases after 2020-06 are not worse. Before 2020-06, `blank.product.bias_64-73` -0.072 -> -0.122 is worse in 98.7%, just under the 99% threshold, and `blank.product.bias_26-100` -0.048 -> -0.103 in 93%. That is a common overprediction of about 0.05% in the early product.
- `crab_after.product.chi2_dof`: finding 1; not harmless until explained.

**9. Calibration repair of 0045. Justified; not tuned.**
- The six observations are flagged by an instrument criterion fixed in 0041, before these results, and every good second of them is flagged (e.g. P0101293067: 16305 of 16305).
- The products already leave them out, so the calibrations now match the products.
- The repaired early error model returns to the level of 0042 (level amplitude 0.011 against 0.014; 1 sigma 1.27% against 1.35%), not below it.
- The era after is unchanged (controls moved 0.0001 and 0.00003), and the prediction files of h1 and h3 are byte-identical (`cmp`).
- Other readers:
  - `occult_fit.py` does not read the flag, but the six drop out through `mask_good & usable` (278 observations in both roots).
  - `aperture_fit.py` and `tie_fit.py --product-lightcurve` go through the repaired `tie_fit.load`.
  - `occultation_factors` in `tie_fit.py` and `hidden_normal` in `background.py` do not read the flag. That is harmless today only because these six give no product; a partly flagged observation would use flagged occulted seconds.
- Attribution gap: 0045 against 0042 mixes the fit change and the repair. No "0042 with repaired calibrations" run exists, so part of the 54 better metrics (for example the error falling 1.389 -> 1.319) belongs to the repair.

**10. Protocol.**
- Registration order is right: 0043 at 15:20:10 with root and scorecard after; 0045 at 18:26:37, calibration logs from 18:31, scorecard 19:46.
- 0044 was dropped on a calibration log (289 spectra, amplitude 0.046), not on a scored metric, and is in the ledger. That is acceptable, but 0045 is a post-hoc repair whose targets are the metrics 0043 failed.
- No forward test. `docs/harness.md` section 9 asks for a fit cut at the end of 2022 when the model itself changes. All evidence here is interleaved cross-prediction.
- No sealed run.
- The reference is now five gate-rejected steps (0040, 0041, 0042, 0043, 0045) from the last accepted state, each judged against the previous rejected one. Against the trees the gate says "cannot judge" (291 against 297 observations).
- The adoption rests on the agent's reading of one user sentence in `docs/decisions.md`. With five guarded metrics worse, one of them on the Crab, this is a trade-off in the sense of `CLAUDE.md`.
- Both scorecards (0043, 0045) were made with one uncommitted file.

### Before replacing the baseline
1. A paired judgment against the trees with the same observation list (`without`), already planned.
2. A forward fit (cut 2022) with `--occulted 3` against `0008-forward-reference`.
3. Explain the late-Crab shift: compare new / old prediction on Crab and blank at matched elevation, Sun angle and rigidity, and say which input carries it.
4. Find the input behind the P0501293039 explosion and guard against it; confirm which product step rejects such a stretch.
5. A sealed run, which needs the user's yes. It is the only test of the gain and of the stated errors on data the calibrations did not see.
6. Put the decision to the user with a recommendation, since it is a trade-off.

Scratch scripts are in `C:\Users\youli\AppData\Local\Temp\claude\a7d237c66336187b\b688a7f8-4eaa-4092-8b8e-536342a728c1\scratchpad\skeptic45` (`perobs.py`, `folds.py`, `crab.py`, `bkg.py`, `elv2.py`, `huge2.py`, `stretch.py`, `monstep2.py`, `verdict2.py`).

doubt: the blank-sky gain is real and not leaked, but the Crab after the training fits worse with a background shift blank sky does not show, and the 26-100 keV gain after 2020-06 rests on about ten observations; a forward fit with `--occulted` plus the sealed run, and an explanation of the late-Crab shift, would settle it.
