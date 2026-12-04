# Structured model (plan 4.1, 8.33; backlog item 6)

The model is `neubach.models.structured`: prompt part (a small network of position and pointing, times measured
monitors as a power law) + activation (linear in the states of the measured dose, non-negative) + constant, Poisson
likelihood over the 39 bins, fitted per second on the GPU.

| Script | What it does |
| --- | --- |
| `cache.py` | The seconds of a table as arrays (inputs of the trees, counts, dose states); `--all` keeps every second, for `predict.py` |
| `fit.py` | One fit before a cut; `--exclude` leaves a fold of the cross-predictions of the trees out; scores per observation |
| `figure.py` | The forward profile of fits next to the trees (development figure) |
| `predict.py` | Predictions in the layout of the pipeline: the `p_##` of a file of tree predictions replaced; `--edge` holds low elevations at the edge of the fitted range (0011); the mean over the seeds `<tag>_s*` (0024); `--state <cut>` multiplies observations after the cut by the residual state measured by earlier blank sky (`state_factors`, 0026), with `--state-sums` one state for the good time and one for the time the product adds (0028); `--csi-step <npz>` predicts an observation whose nine CsI bands are all off in the same direction with its CsI rates divided by one scale (0027) |
| `csi_step.py` | The expectation of the CsI rates for `predict.py --csi-step`, and the list of the observations the detector acts on in a cache (`--apply`) |
| `csi_fill.py` | The CsI inputs of the seconds in which a box of six detectors delivered no CsI events, completed from the other boxes (`neubach.data.dataset.csi_silent_boxes`, `fill_silent`), for `predict.py --csi-fill` (experiment 0029) |
| `single_rows.py` | The seconds of the exposures in which a box of detectors delivered every event twice, with the second copies removed (`neubach.data.dataset.doubled_boxes`, `halve_doubled`, `load_exposure(single=True)`): observed counts, monitors, the prediction of the blind detector and the wide-field counts, for `predict.py --rows` (experiment 0030) |
| `state_sums.py` | Counts and predictions per blank-sky observation, summed over the good time and over the time the product adds, for `predict.py --state-sums` |
| `emulate_trees_on_model.py` | Emulation before a card: trees with the rate of the structured model in the offset, scored forward per observation |
| `hybrid.py`, `hybrid_all.sh` | Trees with the shape (0014) or only the narrow structure (0015, `--narrow 2 --where good`) of the structured model, as a model root with its calibrations |
| `recalibrate.py` | The rolling correction by earlier blank sky (`neighbour_factors`) applied to predictions that exist already, e.g. the trees (comparison run of 0019) |
| `root.py` | A model root next to the tree root it shares the training table with |
| `forward_all.sh` | Start to finish: three fold fits, the fit on everything before the cut, predictions, `calibrate.sh`, forward predictions (experiment 0010) |

Dose states: `scripts/physics_study/dose_states.py` (`D:/NeuBacH/m2_forward/states.npz`, to day 4803 of the mission;
`states_to_4850.npz` for the last Crab observation). Caches: `D:/NeuBacH/m2_forward/cache` (usable time, the fits of
2026-12-03), `cache_all`, `cache_crab`, `cache_crab_new2` (every second).
