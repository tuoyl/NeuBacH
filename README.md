# NeuBacH

**Neu**ral **Bac**kground model for Insight-**H**XMT: a physics-informed, data-driven
background model that produces background spectra and light curves for pointed
observations of the HE, ME and LE telescopes.

This repository is being rebuilt as version 2. The design and the literature it
rests on are documented (in Chinese) in:

- [docs/plan.md](docs/plan.md) — technical plan, milestones and open questions
- [docs/literature.md](docs/literature.md) — survey of the HXMT instruments and
  background, background models of other missions, and machine-learning methods

## Status

| Component | State |
| --- | --- |
| Evaluation in the convention of the official background papers (`neubach.eval`) | implemented, tested |
| Activation-state features from the irradiation history (`neubach.physics`) | implemented (fixed time constants), tested |
| Level-1 download and reduction to HE PI count cubes, GTI masks, live time and 1 s parameter tables, following the HXMTDAS v2.07 HE tasks (`neubach.io`, `neubach.data`) | implemented, tested on one ObsID |
| Level-1 download and reduction: first year of blank sky reprocessed with per-detector CsI channel spectra | 123 observations, see `docs/plan.md` 8.3 |
| M1 baseline: band-wise Poisson boosted trees with feature-group ablation (`neubach.models.baseline`) | trained and evaluated on the first year of blank-sky data; see `docs/plan.md` 8.1 |
| Relative gain of the CsI crystals from their own spectral peaks, and CsI counts in bands of a common channel scale (`neubach.data.csi_gain`) | gain table of the first year, tested; `docs/plan.md` 8.3 |
| Background spectrum of each held-out observation in 39 bins, 26-258 keV, with tables and figures of observed spectrum, background and residual (`neubach.models.spectrum`) | first year; `docs/plan.md` 8.4 |
| Slow rise of the background (long-lived activation) taken from the blind detector; the science detectors are modelled as a ratio to it (`neubach.models.slow`) | first year; `docs/plan.md` 8.5 |
| Irradiation history between observations from a fitted orbit and a dose map, folded with nuclear mean lives (`neubach.physics.history`) | tested; the 19 h state follows the measured 191 keV line (I-123) with a correlation of 0.89; `docs/plan.md` 8.6 |
| Line inventory of the first year and background components built from it (`scripts/physics_study/`) | the physical picture holds (I-125, I-123, Ta fluorescence, rising production rate); no robust gain in the spectral fit over 8.5; `docs/plan.md` 8.6 |
| Cross-year test: trained on the first year, tested on the second (`scripts/cross_year/`); a component of known size added to the trees (`fit_band(additive=...)`) | plain count-rate trees extrapolate best (0.96 % per observation, 26-100 keV); I-125 as an additive component helps in its line bins; `docs/plan.md` 8.7 |
| Third-year test: trained on the first two years, tested on 64 observations of the third (`NEUBACH_CROSS=3`) | count-rate trees: bias +0.05 %, 0.84 % per observation (26-100 keV), no bias above 100 keV; the blind-level model is worse (1.36 %) and drifts |
| Datasets, models, product tools | planned, see the milestones in the plan |

## Install and test

```bash
pip install -e ".[dev]"
pytest
```

## Version 1

The first attempt, a transformer regressor over 32 s windows for HE, is kept
unchanged in [`legacy/`](legacy/) for reference. Its fine-tuned model and test
set are on Zenodo: https://zenodo.org/records/17476734
