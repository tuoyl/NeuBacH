# Cross-year test (docs/plan.md 8.7)

Trained on the first year of blank sky, tested on the second. Paths are fixed to
`D:/NeuBacH` (reduced data `reduced2`, output `y12`). Run from the repository root.

| Script | What it does |
| --- | --- |
| `build.py` | CsI gain table and per-second table of the observations named in id lists (run with `python -I`) |
| `run.py` | Full spectra, 39 bins: trees on the count rate (`live`) or on the ratio to the blind detector's expected rate (`blind`) |
| `physics.py` | Per observation: background level, dose in the SAA and I-125 lines over two years; extrapolations without trees |
| `trees.py` | Tree stage with the slow level or the I-125 component given in different ways |
| `figure.py` | Summary figure |

## Third-year test

With `NEUBACH_CROSS=3` in the environment the same scripts train on the first two years and test on the third
(table under `D:/NeuBacH/y123`, built with `build.py` from the three id lists). Results: `docs/plan.md` 8.8.

## Adequacy and origin of the residual (docs/plan.md 8.9 - 8.11)

- `adequacy.py`: error budget, structure of the residuals, false lines, light curves, spectrum by spectrum
- `blind_check.py`: the blind detector predicted the same way
- `per_detector.py`: narrow against wide field of view, single detectors
- `geometry.py`: attitude in the local frame and to the field line as inputs
- `orbit_samples.py`, `dose_history.py`, `dose_test.py`: orbit model, dose map, dose history without gaps, activation states as inputs
- `usability.py`: residual spectra as level, slope, gain and lines; level from the high-energy bins; error model with covariance, checked on unseen spectra (8.12)
- `diagnostics.py`: pulse-width distribution, temperature and high voltage per detector and exposure
- `residual_figure.py`: residual spectra of the test observations, as predicted and with the known shapes fitted
- `train_save.py`, `apply_source.py`: keep the trained model and apply it to other observations without retraining
- `crab_check.py`, `crab_shape.py`: the model in observations of a bright source: blind detector, source behind the Earth, stability of the subtracted spectrum (8.13)
- `error_model.py`: why the error model gave too large a chi2, and the estimator that does not, judged on spectra left out (8.14)
- `product_reference.py`: error model and reference of the checks, written next to the saved trees for `neubach.products.background`
- `crab_fit.py`: products of the Crab observations, and a power law fitted through the response to each (8.14)
- `injection.py`: a power-law source added to blank-sky spectra and fitted back: bias and coverage of its flux and index (8.14)
- `official_split.py`, `official_pha.py`, `holdout_run.py`, `official_bkg.py`: the official background (the algorithm of `hebkgmap`, written again from its source) and ours on the same held-out observations of the first year (8.15)
- `data_amount.py`: accuracy against the length of the training period, the distance in time to it, and the density of the training observations (8.15)

- `official_lc.py`: the light-curve branch of `hebkgmap` next to ours, second by second (blank sky or Crab); `crab_official.py`: both backgrounds under Crab spectra (8.16)
- `crab_fit_compare.py`: Crab net spectra fitted with a power law through the response: the official background in the official good time, ours in the same seconds and in the usable time (8.16)
- `crab_probe.py`: the standing figure of merit (8.17): net light curves of the 17 Crab observations in bins of 128 s, split into an exposure-like and a background-like part; fits the loss of exposure per energy band (`exposure_loss.json`)
- `residual_probe.py`: quick screen of candidate inputs against the error inside an observation; `band_models.py`: variants of the inputs retrained on band models and scored the same way; `high_band.py`: counts of the science detectors above 258 keV (8.18)
- `hebkgmap_run.py`: writes the events of an exposure in the layout `hebkgmap` reads, runs the official script itself and the re-implementation on them, and compares channel by channel. Run on 2026-11-24 on two Crab exposures: spectrum, light curve and STAT_ERR agree (plan 8.19). The official script needs numpy before 2; give an interpreter that has it in `HEBKGMAP_PYTHON`
- `good_time.py`: error of the model in the time the official good-time selection drops (COR, SAA timers, high-background map), the official algorithm in the same seconds, and the Crab net rate there; `crab_exposure.py`: the loss of source photons with the rate of the anticoincidence shield (8.16)

The figures and the PDF of the status report are made by `scripts/report/` (`figures.py`, `figures_compare.py`, `error_arrays.py`, `crab_raw.py`, `build_pdf.sh`, `pdf_pages.ps1`); its text is `docs/report/report.html`.
- `tie_fit.py`: slopes of the high-band tie (neubach.products.tie) from blank sky, what the tie gains for light curves and spectra, and the error model of spectra tied in level; writes `tie.json` and `error_model_tied.npz` into the models directory (8.18 item 7).
- `wide_band.py`: counts of the two wide-field detectors in the bins of the spectra, per second, from the reduced exposures; `aperture_fit.py`: calibration of the aperture monitor (neubach.products.aperture) on blank sky and what the flag does on the Crab; writes `aperture.json` (8.18 item 8).
- `high_band.py`, `monitor_band.py`, `band_models.py`, `residual_probe.py`: the experiments of 8.18 items 2 and 6 (candidate inputs, counts above 258 keV as inputs or as a monitor).
- `crab_products.py`: every Crab observation of the tested period through `neubach.products.background` (good time; usable time; usable time with the tie), with power-law fits and light curves; writes `crab_products.json` (8.18 item 10).
- `line_fit.py`: calibration of the line monitor (`neubach.products.line`: I-125 state from the dose history and line contrast of the blind detector) on blank sky, writes `line.json`; `wide_band.py --blind` extracts the blind detector bin by bin for observations that are not in the table. An experiment that is not used in products: it fails on the Crab (plan 8.19)
- `occult_fit.py`: calibration of the occultation monitor (`neubach.products.occultation`: the science detectors while the Earth hides the field, against their prediction, set the prediction of the time in view right bin by bin) on the blank sky after the training, cross-validated; writes `occult.json`, `error_model_occult.npz`, `error_model_occult_tied.npz` (plan 8.20). `crab_products.py` runs the Crab with and without it and compares the net spectra of every two observations without a response
- `figures_saa.py` (scripts/report): light-curve error against the time since the SAA, blank sky and Crab (plan 8.21). `tie_fit.py` now calibrates the systematic error of light-curve bins in three classes: good time, added time, and added time within `exposure.AFTER_SAA` of an SAA passage
- `exposure.frozen` (plan 8.23): seconds in which the telemetry repeats one value of the shield rate; left out of the good and the usable time by the products and by `crab_probe.py`
- `retrain.py`, `retrain_all.sh` (plan 8.25): retraining on all blank sky of the table. Three folds of blocks of five observations give predictions of every observation by a fit that has not seen it (`<new root>/cross_live`), on which the error model, the tie, the occultation monitor and the aperture monitor are calibrated; the models for new observations are trained on everything. `apply_source.py` keeps the per-second inputs of source observations (fourth argument), so a new set of trees only predicts again. First run: `D:/NeuBacH/y123r` (blank sky to day 1090), Crab in `D:/NeuBacH/crab_r`
- `lines_over_time.py` (plan 8.28): full-resolution occulted spectra 2017-2025 (blank sky and Crab), positions and strengths of the 31, 57, 67 and 191 keV lines, high voltage, orbit altitude, science / blind-detector ratio, tree inputs against the training range; outputs in `D:/NeuBacH/official/lines/`, figures by `scripts/report/figures_lines.py`
- `occultation` state "outside the training" (plan 8.29): the occulted residual of 26-100 keV decides between the blank-sky spread inside the training and a wide shift (`FAR_SIGMA`, `FAR_PRIOR`); outside, the occulted measurement is taken in full and the high-band tie keeps only its changes in time (every bin renormalised to the occultation level). The low bound of the normal-mode level is 0.70 (was 0.85, which dropped the normal pieces of 2025). `occult_fit.py` writes `state_mean`, `state_var`; the earlier calibration is kept as `models_live/occult_linear.json`. Figures by `scripts/report/figures_far.py`
- `crab_products.py` now takes its per-observation fits and summaries from `neubach.eval.source` (shared with the scorecard, docs/harness.md); the numbers are unchanged
- `archive_list.py` (plan 5.4): queries the public search of the HXMT archive for blank-sky observations and writes the download list of those not on disk (`data/urls_blank_sky_2020_2025.txt`, every tenth first), a table and `blank_sky_archive.png`; downloads nothing. The list is read by `python -m neubach.data.prepare`
- `calibration_sample.py`, `calibrate.sh` (experiments 0006, 0007; the baseline since 2026-12-02): the calibrations of a retrained root leave out the observations the blind detector flags (`calibration_sample.json`), fit the occultation offset on the seconds the default product keeps (`occult_fit.py --product-seconds`), and are made once per era (`--from`, `--until` on `tie_fit.py`, `occult_fit.py`, `calibration_sample.py`); `models_live/eras.json` tells `products()` which set an observation takes. `retrain_all.sh` calls `calibrate.sh`.
- `forward.py`: a forward test. `cut` writes the table of the observations before a date for `retrain.py`; `predict` predicts the later observations with the saved models, in the layout of the cross-predictions, for a blank-sky suite of the scorecard.
- `forward_all.sh`: the forward test of one way of training as one script (retraining to the cut with the options given, Crab predictions, `calibrate.sh`, forward predictions); `docs/harness.md` section 9.
- `retrain.py --monitor`: ratio models (experiment 0008). The trees of a science bin predict its counts per unit of the smoothed rate of the blind detector in the same band, which enters the offset; `features.json` then has `monitor` and `monitor_shift`, and `neubach.products.background.predict` applies them.
