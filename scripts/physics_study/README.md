# Physics study of the first year (docs/plan.md 8.6)

Working scripts of the study, kept as they were run. Paths are fixed to
`D:/NeuBacH` (table `m1_csi/table.parquet`, reduced data `reduced2`, output `m2`).
Run from the repository root with the project environment; `cells.py` reads the
reduced files directly and is run with `python -I`.

| Script | What it does |
| --- | --- |
| `cells.py` | Full-resolution NaI spectra of every exposure in cells of rigidity and time since the SAA, science detectors and blind detector |
| `lines.py` | Three difference spectra: end minus start of the year, right after minus far from the SAA, low minus high rigidity |
| `decomp.py` | Per channel: constant + 59.4 d saturation curve + linear rise; positions of the lines in each part |
| `drivers.py`, `dose_trend.py` | Particle monitor inside the SAA against date and altitude; bands against date |
| `monitor.py` | Intensity of the 191 keV line per exposure |
| `history.py` | Orbit fit, dose map, dose history of the eight days before every observation, activation states |
| `hist_check.py`, `fig_checks.py` | 191 keV line against the 19 h state; 67 keV band against the 59.4 d curve |
| `scaling.py` | Slow rise by time since the SAA |
| `refs.py` | References of science and blind detector from the geomagnetic coordinates only |
| `obs_study.py`, `obs_study2.py`, `obs_study3.py` | Slow terms compared on the excess of each observation; levels built from a few amplitudes of the blind detector |
| `tree_exp.py` | The same offsets with the boosted trees on top, on a set of bins |
| `resid.py` | Remaining residuals of the current model against orbit and instrument quantities |
| `dose_states.py` | Activation states (0.6 h to 1 y) from the measured dose of the continuous housekeeping, 2019 on (plan 8.33) |
| `dose_forward.py`, `dose_rolling_figure.py` | Step 0 of the structured model: per observation and bin, blind band + states + constant fitted before a cut and applied after it; one cut at the end of 2022 and a rolling cut |
| `blank_stages.py` | A blank-sky suite through the steps of the product layer on every k-th observation (diagnosis after 0014) |
| `crab_stages.py` | A source suite of a scorecard configuration through every case of the products: which step changes the fit (diagnosis after 0008 and 0010) |
| `forward_shape.py` | After experiment 0008: residual per bin of the blank sky after the cut for the reference trees, the ratio trees and four ties to the blind detector without trees (ratio or affine, to the band or to the same bin) |
| `forward_shape_share.py` | The predictions of 0008 times the share of every bin in its band from the blind spectrum of the observation: the check that decided against a card (backlog 0b) |

The reconstruction of the dose history is also in the package, with tests:
`neubach.physics.history`.
