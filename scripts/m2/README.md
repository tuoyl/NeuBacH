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
| `box_shares.py` | The table of box sums by exposure (`box_shares.parquet` of a model root): what each box of six detectors contributes to the CsI monitors; `load_exposure`, `build_table` and the reader of the products take the shares of the five exposures before the one at hand from it |
| `input_table.py` | The input table of the unified model (experiment 0031): the table of a tree root with both repairs of the boxes built in (silent box completed, events delivered twice counted once; `load_exposure(shares, single=True)`), the flags `csi_silent`, `csi_filled`, `box_doubled`, `box_dead`, `box_odd`, `box_fault` on every second, the changed seconds as `rows.parquet` for `predict.py --rows`, and the identity checks against the table it starts from. Supersedes `csi_fill.py` and `single_rows.py`, which are kept as the record of 0029 and 0030 |
| `state_sums.py` | Counts and predictions per blank-sky observation, summed over the good time and over the time the product adds, for `predict.py --state-sums` |
| `emulate_trees_on_model.py` | Emulation before a card: trees with the rate of the structured model in the offset, scored forward per observation |
| `hybrid.py`, `hybrid_all.sh` | Trees with the shape (0014) or only the narrow structure (0015, `--narrow 2 --where good`) of the structured model, as a model root with its calibrations |
| `recalibrate.py` | The rolling correction by earlier blank sky (`neighbour_factors`) applied to predictions that exist already, e.g. the trees (comparison run of 0019) |
| `root.py` | A model root next to the tree root it shares the training table with |
| `forward_all.sh` | Start to finish: three fold fits, the fit on everything before the cut, predictions, `calibrate.sh`, forward predictions (experiment 0010) |

The options a root was fitted with are in `<root>/fits/<tag>/log.json` (key `args`; the reference fits of 0025 read 29 monitors, the setting of 0012).
Take them from there when a fit is to be repeated, not from memory: the defaults of `fit.py` are another model (two monitors).

Dose states: `scripts/physics_study/dose_states.py` (`D:/NeuBacH/m2_forward/states.npz`, to day 4803 of the mission;
`states_to_4850.npz` for the last Crab observation). Caches: `D:/NeuBacH/m2_forward/cache` (usable time, the fits of
2026-12-03), `cache_all`, `cache_crab`, `cache_crab_new2` (every second).

New observations (not in any fit): `recipes/new_observations.sh` takes reduced data to predictions in one pass
(build.py with the gain trend of the development peaks, wide_band.py, input_table.py, cache.py --all, add_states.py,
`template_rows.py`, predict.py); `recipes/dry_run_list.py` and `recipes/dry_run_compare.py` are its dry run on
development data (docs/experiments/sealed-0003-dry-run.md). A gain table made from a sparse list alone is wrong for
about a quarter of its observations: always give build.py `--peaks-with`.

A refit that takes new observations into the fit: `recipes/refit_with.sh` (experiment 0054) repeats the recipe of the
unified root `E:/NeuBacH/m2_allm1` with every setting as it was; `recipes/refit_inputs.py` appends the seconds of the
new observations that start before a given time to the cache of the fits and gives them folds. The calibrations stay
on the blank sky of the reference; the new observations are predicted into `<new root>/new/`.
