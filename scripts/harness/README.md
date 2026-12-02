# Harness scripts (docs/harness.md)

The scorecard and the gate are in the package (`python -I -m neubach.eval.scorecard`, `python -I -m neubach.eval.gate`).
Here is what goes around them:

| Script | What it does |
| --- | --- |
| `page.py` | one page of a scorecard (`<run>/scorecard.png`), next to the baseline when one is given |
| `state.py` | rewrites `docs/state.md` from the scorecard of the baseline |
| `make_split.py` | which observations are sealed (`harness/split_v1.csv`), from the archive's list alone |

Files in `harness/`: `baseline.json` (configuration of the scorecard: model root and the tables of every suite),
`rules.json` (tolerances, guarded metrics, standards), `split_v1.csv` (the sealed split), `register.jsonl` (experiment
cards registered before their runs), `sealed_log.jsonl` (every run that read the sealed data).
