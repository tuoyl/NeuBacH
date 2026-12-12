"""Reading H32: does the line region drift after the dose step of 2024-05 as after the orbit raise of 2025-03? Report only.

    python -I scripts/physics_study/line_step_2024.py

Registered in docs/readings/2026-12-12-h32-line-step-2024.json before the run (mentor review 30). Stage 1 reads the
dose states and the dates of the observations only; residuals are read only if the forward arm has the power.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neubach.eval.scorecard import batches  # noqa: E402

T0 = pd.Timestamp("2012-01-01")
sec = lambda d: (pd.Timestamp(d) - T0).total_seconds()   # noqa: E731
ARMS = {"F": ("D:/NeuBacH/runs/0053-cut2023-reference", ["blank_forward"]), "C": ("D:/NeuBacH/runs/0056-xspec-form-reread", ["blank_new"])}
OUT = Path("docs/readings/2026-12-12-h32-line-step-2024.result.json")
rng = np.random.default_rng(32)
st = np.load("D:/NeuBacH/m2_forward/states_launch_2025.npz")
days = np.arange(sec("2024-03-01"), sec("2024-08-01"), 86400.0)
ln19 = np.interp(days, st["time"], np.log(np.maximum(st["s_19d"].astype(float), 1e-12)))
r30 = ln19[30:] - ln19[:-30]
j = int(r30.argmax())                                   # the 30-day window with the largest rise
d1 = np.diff(ln19[j:j + 31])
t0 = float(days[j + int(d1.argmax())])                  # the day of the largest one-day rise within it
out = {"t0": str((T0 + pd.to_timedelta(t0, unit="s")).date()), "rise_30_days": float(r30.max()), "largest_one_day_rise": float(d1.max()),
       "rise_within_5_days_of_t0": float(np.interp(t0 + 5 * 86400, days, ln19) - np.interp(t0 - 86400, days, ln19))}


def rows(run, suites):
    card = json.load(open(Path(run) / "scorecard.json"))["suites"]
    seen = {}
    for s in suites:
        for r in card[s]["cases"]["product"]["observations"]:
            seen.setdefault(r["obsid"], r)
    return sorted(seen.values(), key=lambda r: r["start"])


def windows(start):
    d = (start - t0) / 86400.0
    return (d >= 0) & (d < 60), (d >= 120) & (d < 180)


f = rows(*ARMS["F"])
e, l = windows(np.array([r["start"] for r in f]))
err = float(0.62 * np.sqrt(1 / max(e.sum(), 1e-9) + 1 / max(l.sum(), 1e-9)))
out["power"] = {"n_0_60_days": int(e.sum()), "n_120_180_days": int(l.sum()), "expected_error_of_S": err, "limit": 0.26, "enough": bool(err <= 0.26)}
if not out["power"]["enough"]:
    out["word"] = "no power"
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1)); sys.exit(0)

out["arms"] = {}
for name, (run, suites) in ARMS.items():
    ob = rows(run, suites)
    start = np.array([r["start"] for r in ob]); e, l = windows(start)
    r = {b: 100 * np.array([x["residual"][b] for x in ob]) for b in ("27-35", "35-50", "50-64", "64-73", "73-102", "102-154")}
    obsv = {"D": r["64-73"] - 0.5 * (r["50-64"] + r["73-102"]), "35-50 minus neighbours": r["35-50"] - 0.5 * (r["27-35"] + r["50-64"]), "73-102 minus 102-154": r["73-102"] - r["102-154"]}
    k = batches(start); members = [np.flatnonzero(k == q) for q in range(k.max() + 1)]
    dr = [np.concatenate([members[q] for q in rng.integers(0, len(members), len(members))]) for _ in range(500)]
    res = {"n_early": int(e.sum()), "n_late": int(l.sum())}
    for on, y in obsv.items():
        S = float(y[l].mean() - y[e].mean())
        bs = [y[i][l[i]].mean() - y[i][e[i]].mean() for i in dr if l[i].any() and e[i].any()]
        res[on] = {"S": S, "error": float(np.std(bs)), "early": float(y[e].mean()), "late": float(y[l].mean())}
    arms = res; out["arms"][name] = arms
F = out["arms"]["F"]; S, E = F["D"]["S"], F["D"]["error"]
ctl = all(abs(F[c]["S"]) <= 2 * F[c]["error"] for c in ("35-50 minus neighbours", "73-102 minus 102-154"))
out["word"] = "recurs" if S >= 0.38 and S > 2 * E and ctl else ("does not recur" if S + 2 * E < 0.38 else "cannot tell")
C = out["arms"]["C"]["D"]
out["arm C"] = "seen even in fit" if C["S"] >= 0.38 and C["S"] > 2 * C["error"] else "says nothing"
OUT.write_text(json.dumps(out, indent=1), encoding="utf-8"); print(json.dumps(out, indent=1))
