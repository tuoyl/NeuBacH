---
name: experiment
description: Run one experiment of the NeuBacH backlog through the harness (card, register, implement, scorecard, independent evaluation, write-up). Use for "next experiment", "run the loop", "try item N of the backlog", or as the body of /loop.
---

# One experiment through the harness

Read `CLAUDE.md`, `docs/state.md`, `docs/backlog.md` and the last lines of `docs/experiments/LEDGER.md` first.
The argument, if any, names the backlog item; otherwise take the first item under "现在能做" that has no ledger line.

Stop and ask the user instead of going on when the item needs a download, the sealed data or a change of
`harness/split_*.csv`, the deletion of data, a trade-off (better here, worse there), or when the mechanism is unclear
(then do the diagnosis the item asks for and report; a diagnosis is not an experiment and needs no card). A change of
`harness/rules.json` or `harness/baseline.json` and a commit are yours to decide (`CLAUDE.md`): write the decision and
its reason into `docs/decisions.md`; a rule is changed before the result it will judge, never after.

## Steps

1. **Card.** `docs/experiments/<id>-<slug>.json` from `TEMPLATE.json`: hypothesis, mechanism, the change (files and
   steps), targets (metric keys of the scorecard, each with the least improvement that would count) and controls
   (metrics the mechanism says must not move, with a tolerance). Say in `mechanism` what you expect of every guarded
   metric that might move the wrong way. Numbers for the targets may come from the baseline scorecard and from
   arithmetic, never from a trial run of the change. `change` lists every file that will be touched, documentation
   included; a file changed and not listed is a finding against the experiment (0001).
2. **Register.** `.venv/Scripts/python.exe -I -m neubach.eval.gate register <card>`. Nothing of the change runs before this.
3. **Implement.** Smallest change that tests the hypothesis. New model root (`D:/NeuBacH/<name>`) or calibration
   written to a copy; the baseline root is read-only. Add or adjust unit tests; `.venv/Scripts/python.exe -m pytest -q` passes.
   The configuration of the candidate is `docs/experiments/<id>-<slug>.config.json` (copy of `harness/baseline.json`
   with the new model root or tables).
4. **Look.** `scorecard ... --quick 12` into the scratchpad is allowed to find bugs. Do not tune on it: a second
   variant of the change is a new experiment with its own card.
5. **Hand over to the evaluator** (agent `evaluator`, fresh context). Give it only: the card, the config, the baseline
   run directory, the id. Do not give it your expectation of the outcome. It runs the full scorecard into
   `D:/NeuBacH/runs/<id>-<slug>`, the gate with `--card` and `--ledger docs/experiments/LEDGER.md`, the page with the
   baseline, and reports the verdict with the numbers from `verdict.json`.
6. **If the verdict is accept, hand over to the skeptic** (agent `skeptic`, fresh context): the card, the list of
   changed files, the run directory. It looks for reasons the gain is not real. Its findings go into the write-up
   unedited.
   After a reject, take what the change added to the default pipeline (`retrain_all.sh`) out again and say so in the
   write-up; code that does nothing without the rejected calibration may stay.
7. **Write up** `docs/experiments/<id>-<slug>.md` in Chinese, whatever the verdict (the report of the evaluator goes
   in unedited as `<id>-<slug>.evaluator.md`, and every oddity it lists gets an answer): what was changed, the verdict and
   its reasons, the numbers (from `verdict.json`), what the skeptic found, what was learned, the figure
   (`<run>/scorecard.png`). Update `docs/backlog.md`: remove or rewrite the item, add what the experiment turned up.
8. **Decide and report.** Under the delegation of 2026-11-27 (`docs/decisions.md`) you decide whether an accepted
   candidate becomes the baseline and whether a rejected one is adopted by exception; write the decision and its
   reasons into `docs/decisions.md` and the ledger, update `harness/baseline.json`, `harness/baseline/scorecard.json`
   and `docs/state.md`. An exception needs: the mechanism confirmed by a check that is independent of the scored
   metric, all controls unmoved, no guarded metric worse, and a gain on data the change was not calibrated on.
   Then report: verdict first, the figure via SendUserFile, what you decided and why.

## In a loop

Budget (docs/decisions.md, 2026-12-02): at most 20 percentage points of the weekly total ("Weekly · all models") per
day. At the start of every iteration read the plan usage (`mcp__ccd_session_mgmt__get_usage`) and append it to
`harness/budget.jsonl`; the first reading of a day is that day's start. Stop for the day and ask when the reading is
20 points above it (after a weekly reset, count from the reset).

Direction (docs/roadmap.md, the mentor of docs/harness.md): before writing a card, check that its line is active and has
budget left, and write the line into the card (key `line`). Call the agent `mentor` (fresh context; give it nothing but
the reason for the review) when a new line is opened, when a line has used its budget, after every third card, when one
of the stop rules below fires, and when a result overturns the premise of a card. Store its report unedited as
`docs/reviews/<date>-mentor.md`, update `docs/roadmap.md` from it, and do not open a card on a line it stopped.

One experiment per iteration. End the loop and report when: the next item needs the user (see above); two experiments
in a row were rejected for the same reason; three in a row brought no accepted change; or the budget the user gave is
used up. A retraining (hours) may be started when the experiment needs it (user, 2026-12-02); run it alone, the PC
has no memory for two heavy jobs.
