"""Reading H31: the line region after the orbit raise against the 85.7-day dose state. Report only.

    python -I scripts/physics_study/line_lag.py

Registered in docs/readings/2026-12-12-h31-line-lag.json before the run (mentor review 29).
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
KEV = {"50-64": 14.0, "64-73": 9.0, "73-102": 29.0}
RUNS = {"v1.0": "D:/NeuBacH/runs/0057-widths-v10", "refit, cross-predicted": "D:/NeuBacH/runs/0057-widths-r1cross"}
rng = np.random.default_rng(31)
st = np.load("D:/NeuBacH/m2_forward/states_launch_2025.npz")
tt = st["time"]
S = {k: np.log(np.maximum(st["s_" + k].astype(float), 1e-12)) for k in ("19d", "86d", "1y")}
at = lambda k, t: np.interp(t, tt, S[k])   # noqa: E731
out = {}

# earlier epochs, from the states only
grid = np.arange(sec("2019-03-01"), sec("2025-08-31"), 86400.0)
rise = at("19d", grid[30:]) - at("19d", grid[:-30])
g30 = grid[30:]
m25 = (g30 >= sec("2025-02-15")) & (g30 <= sec("2025-04-15"))
m_before = g30 < sec("2025-01-01")
out["earlier epochs"] = {"rise_2025": float(rise[m25].max()), "largest_rise_2019_2024": float(rise[m_before].max()),
                         "date_of_largest": str((T0 + pd.to_timedelta(g30[m_before][rise[m_before].argmax()], unit="s")).date()),
                         "exists": bool(rise[m_before].max() >= 0.5 * rise[m25].max())}


def fit(x, y, e):
    w = 1 / e ** 2
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    b = (w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum()
    return b, ym - b * xm, float((w * (y - ym - b * (x - xm)) ** 2).sum())


def draws(k, n=300):
    members = [np.flatnonzero(k == j) for j in range(k.max() + 1)]
    return [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(n)]


def wins(X, y, e, dr):
    return float(np.mean([np.argmin([fit(x[i], y[i], e[i])[2] for x in X]) == 0 for i in dr]))


arms = {}
for name, run in RUNS.items():
    obs = json.load(open(Path(run) / "scorecard.json"))["suites"]["dry_raise_61"]["cases"]["product"]["observations"]
    start = np.array([r["start"] for r in obs]); mi = (T0 + pd.to_timedelta(start, unit="s")).month.to_numpy()
    O = {b: np.array([r["observed"][b] for r in obs]) for b in ("27-35", "35-50", "50-64", "64-73", "73-102", "102-154")}
    Pd = {b: np.array([r["predicted"][b] for r in obs]) for b in O}
    r = {b: 100 * (O[b] / Pd[b] - 1) for b in O}
    er = {b: 100 * np.sqrt(O[b]) / Pd[b] for b in O}
    D = r["64-73"] - 0.5 * (r["50-64"] + r["73-102"]); eD = np.sqrt(er["64-73"] ** 2 + 0.25 * (er["50-64"] ** 2 + er["73-102"] ** 2))
    x86, x19, xt = at("86d", start), at("19d", start), (start - sec("2025-03-01")) / 86400.0
    ratio = at("19d", start) - at("1y", start)
    k = batches(start); dr = draws(k)
    res = {}
    # P1 (v1.0 only): the prediction is written before the observed curve is formed
    if name == "v1.0":
        refg = np.arange(sec("2024-03-01"), sec("2025-03-01"), 86400.0)
        ref = float(np.mean(at("19d", refg) - at("1y", refg)))
        pred = {int(m): [float(s * (ratio[mi == m].mean() - ref)) for s in (12.0, 5.6)] for m in np.unique(mi)}
        perr = {int(m): [float(s * abs(ratio[mi == m].mean() - ref)) for s in (1.4, 0.8)] for m in np.unique(mi)}
        res["P1"] = {"reference_ln_ratio": ref, "predicted_by_month": pred}
        obs_m, ok = {}, True
        for m in np.unique(mi):
            w = 1 / eD[mi == m] ** 2; d, e = float(np.average(D[mi == m], weights=w)), float(1 / np.sqrt(w.sum()))
            lo = min(pred[int(m)][0] - 2 * np.hypot(e, perr[int(m)][0]), pred[int(m)][1] - 2 * np.hypot(e, perr[int(m)][1]))
            hi = max(pred[int(m)][0] + 2 * np.hypot(e, perr[int(m)][0]), pred[int(m)][1] + 2 * np.hypot(e, perr[int(m)][1]))
            obs_m[int(m)] = {"D": d, "error": e, "inside": bool(lo <= d <= hi)}; ok &= obs_m[int(m)]["inside"]
        res["P1"] |= {"observed_by_month": obs_m, "pass": bool(ok)}
    # P2
    b, a, c2 = fit(x86, D, eD)
    chi = {"86d": c2, "time": fit(xt, D, eD)[2], "19d": fit(x19, D, eD)[2]}
    share = wins([x86, xt, x19], D, eD, dr)
    extra = float(np.sqrt(max(np.var(D - a - b * x86) - np.mean(eD ** 2), 0.0)))
    planted = [wins([x86, xt, x19], a + b * x86 + rng.normal(0, np.hypot(eD, extra)), eD, draws(k, 100)) >= 0.9 for _ in range(200)]
    res["P2"] = {"slope_per_ln_state": float(b), "slope_error": float(np.std([fit(x86[i], D[i], eD[i])[0] for i in dr])), "chi2": chi, "n": int(len(D)),
                 "share_of_draws_86d_best": share, "better": bool(share >= 0.9), "power": float(np.mean(planted)), "excess_scatter_percent": extra}
    # P3: the amplitude is written first
    early, late = np.isin(mi, (3, 4)), np.isin(mi, (7, 8))
    h = 1 - 0.5 * (Pd["50-64"].sum() / KEV["50-64"] + Pd["73-102"].sum() / KEV["73-102"]) / (Pd["64-73"].sum() / KEV["64-73"])
    amp = float(100 * h * (x86[late].mean() - x86[early].mean()))
    res["P3"] = {"hump_share": float(h), "change_ln_s86d": float(x86[late].mean() - x86[early].mean()), "expected_change_percent": amp}

    def change(i):
        wl, we = 1 / eD[i][late[i]] ** 2, 1 / eD[i][early[i]] ** 2
        return float(np.average(D[i][late[i]], weights=wl) - np.average(D[i][early[i]], weights=we))
    oc, oe = change(np.arange(len(D))), float(np.std([change(i) for i in dr if late[i].any() and early[i].any()]))
    lo, hi = sorted((amp / 2, amp * 2))
    res["P3"] |= {"observed_change_percent": oc, "error": oe, "pass": bool(lo - 2 * oe <= oc <= hi + 2 * oe)}
    # P4
    ctl = {"35-50 minus neighbours": (r["35-50"] - 0.5 * (r["27-35"] + r["50-64"]), np.sqrt(er["35-50"] ** 2 + 0.25 * (er["27-35"] ** 2 + er["50-64"] ** 2))),
           "73-102 minus 102-154": (r["73-102"] - r["102-154"], np.hypot(er["73-102"], er["102-154"]))}
    res["P4"] = {}
    for cn, (y, e) in ctl.items():
        s = fit(x86, y, e)[0]; se = float(np.std([fit(x86[i], y[i], e[i])[0] for i in dr]))
        res["P4"][cn] = {"slope": float(s), "error": se, "zero": bool(abs(s) <= 2 * se)}
    res["P4"]["pass"] = bool(all(v["zero"] for v in res["P4"].values()))
    arms[name] = res
out["arms"] = arms
p2 = all(a["P2"]["better"] for a in arms.values()); p3 = all(a["P3"]["pass"] for a in arms.values()); p4 = all(a["P4"]["pass"] for a in arms.values())
power = min(a["P2"]["power"] for a in arms.values())
out["verdict"] = {"P1": arms["v1.0"]["P1"]["pass"], "P2 better": p2, "P3": p3, "P4": p4, "power": power,
                  "word": "form supported" if p2 and p3 and p4 else ("cannot tell" if power < 0.8 else "not supported")}
Path("docs/readings/2026-12-12-h31-line-lag.result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
