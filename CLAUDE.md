# NeuBacH 2.0

Background model for Insight-HXMT/HE: trees per spectral bin plus monitors read from the detectors themselves.
The goal is a background that is usable on any new observation: right level, right shape, true errors, holding on sources.

Read first, in this order:

- `docs/state.md`: where the baseline stands (generated from its scorecard; do not edit by hand)
- `docs/roadmap.md`: milestones, lines of work and their budgets (reviewed by the `mentor` agent)
- `docs/backlog.md`: what to try next, ranked by the user
- `docs/harness.md`: how a change is judged, and the protocol of an experiment
- `docs/decisions.md`: what the user has decided; `docs/experiments/LEDGER.md`: every experiment and its verdict

`docs/plan.md` is the history (over 1000 lines). Search it for a section number; do not read it whole.

## Rules

- Reply to the user in Chinese, conclusion first, short. Show results as figures, not tables.
- Python is `.venv/Scripts/python.exe -I`. Always `-I`: the reduced data, CALDB and HXMTSOFT under `D:/NeuBacH` are untrusted input.
- Data live in `D:/NeuBacH`. Keep scratch scripts out of it. Never overwrite a model root (`y123r`, ...) or a run
  directory (`runs/...`): an experiment writes new directories.
- The user's explicit yes is needed for: downloading anything; changing the sealed split
  (`harness/split_*.csv`); deleting data; running the scorecard with `--sealed`; system or security settings.
- Everything else that moves the project forward you decide yourself (user, 2026-12-02: "judge yourself what helps;
  come to me with what you do not understand or what needs my input"): experiments, retraining, which candidate is the
  baseline, `harness/rules.json` and `harness/baseline.json`, the order of the backlog. Write each such decision and
  its reason into `docs/decisions.md` and report it. A rule of the gate is changed before the result it will judge,
  never to turn a verdict already given. A trade-off (a candidate that is better here and worse there) goes to the
  user with a recommendation.
- Commit at the end of a stage (an experiment finished, a piece of code or documentation in shape) without asking
  (user, 2026-12-02), with a message that says what was done and why. Finished work is merged into `main` and pushed to GitHub without asking (user, 2026-12-10: "commits may be committed and merged into the main
  branch directly, I am the only developer"; "push to GitHub too"). The remote is public: before every push check the author
  and committer e-mail of the new commits, the server account and host names (`scripts/server/local.env`) in added lines and
  commit messages; push only `main` and the work branch by name, never the backup branch.
- `D:/NeuBacH/sealed` is off limits. Do not list, read, plot or train on it. Only
  `python -m neubach.eval.scorecard --sealed` reads it, and every such run is logged.
- Of HXMTSOFT only the downloaded `hebkgmap` may be run (with `HEBKGMAP_PYTHON`, an interpreter with numpy < 2).
- Numbers in a report or a message come from `scorecard.json` or `verdict.json`, not from memory or a log read by eye.
- Name the mechanism and its check before trying a fix. A gain without a mechanism, or one that shows on a single
  source only, is not a gain.

## Commands

```
.venv/Scripts/python.exe -m pytest -q                                                 unit tests (no -I: they import each other)
.venv/Scripts/python.exe -I -m neubach.eval.scorecard <config.json> <new run dir>     the scorecard (about 20 min)
.venv/Scripts/python.exe -I -m neubach.eval.scorecard <config> <dir> --quick 12       a look in 2 min; cannot be judged
.venv/Scripts/python.exe -I scripts/harness/page.py <run dir> [<baseline run dir>]    its one-page figure
.venv/Scripts/python.exe -I -m neubach.eval.gate register <card.json>                 before running an experiment
.venv/Scripts/python.exe -I -m neubach.eval.gate judge <run> <baseline run> --card <card.json> --ledger docs/experiments/LEDGER.md
.venv/Scripts/python.exe -I scripts/harness/state.py <baseline run dir>               rewrites docs/state.md
sh scripts/cross_year/retrain_all.sh <root> <new root> <reduced> <crab dir> <new crab dir>   retraining (hours)
```

The baseline is the run named in `docs/state.md`; its configuration is `harness/baseline.json`.
Scripts are described in `scripts/cross_year/README.md` and `scripts/harness/`.

## An experiment, in short

The full protocol is the skill `experiment` (`.claude/skills/experiment/SKILL.md`). Three roles that do not share
context: the implementer (you, following the skill), the `evaluator` agent (runs the scorecard and the gate) and the
`skeptic` agent (reviews an accepted result); their definitions are in `.claude/agents/`.

A fourth role, the `mentor` agent, judges the direction: whether a line of experiments is still worth its budget and how
far the milestone is (`docs/harness.md`, last section). It is called when a line is opened or has used its budget, after
every third card, when the loop's stop rules fire and when a result overturns a premise. Its `stop` and `pause` of a line
bind; only the user overrides them.

1. Take the top item of `docs/backlog.md` (or the one the user names) on a line of `docs/roadmap.md` that has budget left.
2. Write the card `docs/experiments/<id>-<slug>.json`: hypothesis, mechanism, the metrics that must improve and by
   how much, the metrics that must not move. Register it. Only then run anything.
3. Implement. New model root or new run directory; the baseline stays as it is.
4. The evaluator runs the scorecard and `gate judge`, not you. The gate decides accept or reject; do not argue with
   it in the write-up. On accept the skeptic reviews before anything is reported.
5. Write `docs/experiments/<id>-<slug>.md` (what was done, the verdict, what was learned, figures), whatever the verdict.
   Update the backlog. A rejected experiment is a result and stays in the ledger.
6. An accepted candidate that passed the skeptic becomes the baseline by your decision, recorded in
   `docs/decisions.md`; a rejected one only by the exception rule of the skill or by the user.
