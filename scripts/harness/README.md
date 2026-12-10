# Harness scripts (docs/harness.md)

The scorecard and the gate are in the package (`python -I -m neubach.eval.scorecard`, `python -I -m neubach.eval.gate`).
Here is what goes around them:

| Script | What it does |
| --- | --- |
| `page.py` | one page of a scorecard (`<run>/scorecard.png`), next to the baseline when one is given |
| `state.py` | rewrites `docs/state.md` from the scorecard of the baseline |
| `make_split.py` | which observations are sealed (`harness/split_v1.csv`), from the archive's list alone |
| `forward_ladder.py` | the forward test in one figure: the observations from 2023 on under three sets of trees (`docs/harness.md` section 9) |
| `forward_compare.py` | a candidate of the forward test against its reference and the baseline in period, quarter by quarter |
| `crab_by_date.py` | chi2 per degree of freedom of the power-law fit of every Crab observation against its date, from scorecards |
| `occulted_line.py` | the 64-73 keV lines behind the Earth on a source: occulted residual of the line band minus that of 26-100 keV in the product's own occulted seconds, per observation and as a mean with its error, from the check files of scorecard runs (standard reading of a card that touches the line region) |
| `sealed_read.py` | the only way a sealed scorecard or verdict is read: summary rows of the sealed suites (`card`), a verdict's lists and the paired errors of the main rows (`pair`); never the per-observation part |
| `sealed_counts.py` | what may be read of a work directory of `new_observations.sh` on sealed observations: counts from fixed patterns of the logs and per suite from the files (outliers, repairs, pairing, gains moved against an older gain table); the logs are never printed whole |
| `gain_analogues.py` | where the CsI gain table goes wrong without neighbours in time, on the development peaks: a list built alone, lists of the shape of the sealed set, a single exposure after the end of the peaks |

Files in `harness/`: `baseline.json` (configuration of the scorecard: model root and the tables of every suite),
`rules.json` (tolerances, guarded metrics, standards), `split_v1.csv` (the sealed split), `register.jsonl` (experiment
cards registered before their runs), `sealed_log.jsonl` (every run that read the sealed data).
