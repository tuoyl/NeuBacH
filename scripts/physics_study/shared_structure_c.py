"""Reading H30 (c): do the gain-outlier flags carry the 64-73 keV trend after the orbit raise? Development data only.

    python -I scripts/physics_study/shared_structure_c.py [--out out/harness/shared_structure_c]

Registered in docs/readings/2026-12-12-shared-structure-c.json before the run (mentor review 28).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neubach.eval.scorecard import batches  # noqa: E402

T0 = pd.Timestamp("2012-01-01")
date = lambda t: T0 + pd.to_timedelta(np.asarray(t, float), unit="s")   # noqa: E731
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("out/harness/shared_structure_c")
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(28)
out = {}

# c1
dev_t = pd.read_parquet("D:/NeuBacH/y17_25r/csi_gain.parquet")
rel = pd.read_parquet("E:/NeuBacH/fwd25/work/root/csi_gain.parquet")
g = pd.concat([dev_t[date(dev_t.time) >= "2025-01-01"], rel], ignore_index=True)
g["dev"] = np.log(g.gain_meas / g.gain_trend)
g["day"] = g.time / 86400.0
ok = g[~g.outlier.astype(bool) & np.isfinite(g.dev)]
jitter = float(1.4826 * np.median(np.abs(ok.dev - np.median(ok.dev))))
flag8 = g[(g.det == 8) & g.outlier.astype(bool)]
near = lambda d: np.abs(d[:, None] - flag8.day.to_numpy()[None, :]).min(1) <= 30   # noqa: E731
stat = {}
for det, part in ok.groupby("det"):
    p = part[near(part.day.to_numpy())]
    e = np.hypot(p.gain_meas_err.to_numpy(float), jitter)
    w = 1 / e ** 2
    stat[int(det)] = {"n": int(len(p)), "mean_percent": float(100 * (w * p.dev).sum() / w.sum()), "error_percent": float(100 / np.sqrt(w.sum()))}
s8 = stat[8]
sign = float(np.sign(flag8.dev.mean()))
out["c1"] = {"exposures_2025": int(g.exp_id.nunique()), "flagged_detector8": int(len(flag8)), "flagged_deviation_percent": [float(100 * (np.exp(v) - 1)) for v in flag8.dev],
             "jitter_percent": 100 * jitter, "detector8_unflagged_within_30_days": s8,
             "other_detectors": {"largest_abs_mean_over_error": float(max(abs(v["mean_percent"]) / v["error_percent"] for k, v in stat.items() if k != 8)),
                                 "means_percent": {k: round(v["mean_percent"], 3) for k, v in stat.items() if k != 8}},
             "verdict": "persistent" if np.sign(s8["mean_percent"]) == sign and abs(s8["mean_percent"]) >= 2 * s8["error_percent"] else "isolated"}
print("c1", json.dumps({k: v for k, v in out["c1"].items() if k != "other_detectors"}), "| others largest", out["c1"]["other_detectors"]["largest_abs_mean_over_error"])


def compare(o, p, flagged, group, k):
    """flagged minus unflagged bias, paired within the groups that hold both; error by resampling batches k."""
    def diff(i):
        d, w = [], []
        for m in np.unique(group[i]):
            a, b = i[(group[i] == m) & flagged[i]], i[(group[i] == m) & ~flagged[i]]
            if len(a) and len(b):
                d.append(100 * (o[a].sum() / p[a].sum() - o[b].sum() / p[b].sum())); w.append(p[a].sum())
        return float(np.average(d, weights=w)) if d else np.nan
    members = [np.flatnonzero(k == j) for j in range(k.max() + 1)]
    bs = [diff(np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])) for _ in range(500)]
    d, e = diff(np.arange(len(o))), float(np.nanstd(bs))
    return {"difference": d, "error": e, "moves": bool(np.isfinite(d) and abs(d) >= 2 * e and abs(d) >= 0.5)}


# c2, c4
flag_obs = {e[:11] for e in rel[rel.outlier.astype(bool)].exp_id}
out["c2"], out["c4"] = {"flagged_observations": len(flag_obs)}, {}
for name, run, limit in (("v1.0", "D:/NeuBacH/runs/0057-widths-v10", 0.21), ("refit, cross-predicted", "D:/NeuBacH/runs/0057-widths-r1cross", 0.18)):
    obs = json.load(open(Path(run) / "scorecard.json"))["suites"]["dry_raise_61"]["cases"]["product"]["observations"]
    start = np.array([r["start"] for r in obs]); mi = date(start).month.to_numpy()
    fl = np.array([r["obsid"] in flag_obs for r in obs]); k = batches(start)
    res = {"flagged_in_run": int(fl.sum())}
    for b in ("64-73", "50-64"):
        o = np.array([r["observed"][b] for r in obs]); p = np.array([r["predicted"][b] for r in obs])
        res[b] = compare(o, p, fl, mi, k)
        if b == "64-73":
            def slope(i):
                ms = np.unique(mi[i])
                y = np.array([100 * (o[i][mi[i] == m].sum() / p[i][mi[i] == m].sum() - 1) for m in ms]); w = np.array([o[i][mi[i] == m].sum() for m in ms])
                return float(np.polyfit(ms.astype(float), y, 1, w=np.sqrt(w))[0])
            keep = np.flatnonzero(~fl)
            res["slope_all"], res["slope_without_flagged"] = slope(np.arange(len(o))), slope(keep)
            res["flags_carry_the_trend"] = bool(res["slope_without_flagged"] <= limit)
            days = (date(start) - pd.Timestamp("2025-03-01")).days.to_numpy()
            out["c4"][name] = [{"month": int(m), "mean_days_since_2025-03-01": float(days[mi == m].mean()), "bias_64-73": float(100 * (o[mi == m].sum() / p[mi == m].sum() - 1)), "n": int((mi == m).sum())} for m in np.unique(mi)]
    out["c2"][name] = res
    print("c2", name, json.dumps(res))

# c3
f24 = dev_t[dev_t.outlier.astype(bool) & (date(dev_t.time).year == 2024)]
ids24 = {e[:11] for e in f24.exp_id}
card = json.load(open("D:/NeuBacH/runs/0056-xspec-form-reread/scorecard.json"))["suites"]
rows = {}
for s in ("blank", "blank_new"):
    for r in card[s]["cases"]["product"]["observations"]:
        rows.setdefault(r["obsid"], r)
rows = [r for r in rows.values() if date([r["start"]])[0].year == 2024]
start = np.array([r["start"] for r in rows]); fl = np.array([r["obsid"] in ids24 for r in rows]); k = batches(start)
out["c3"] = {"flagged_pairs_2024": int(len(f24)), "flagged_observations_2024": len(ids24), "observations_2024_in_run": len(rows), "flagged_in_run": int(fl.sum())}
for b in ("64-73", "50-64"):
    x = np.array([r["residual"][b] for r in rows])          # only residuals are stored in that run: counts taken as 1 + residual against 1
    out["c3"][b] = compare(1 + x, np.ones(len(x)), fl, k, k)
print("c3", json.dumps(out["c3"]))
print("c4", json.dumps(out["c4"]))
c2 = [out["c2"][n][b]["moves"] for n in ("v1.0", "refit, cross-predicted") for b in ("64-73", "50-64")]
c3 = [out["c3"][b]["moves"] for b in ("64-73", "50-64")]
out["verdict"] = {"c1": out["c1"]["verdict"], "c2 flags move the residual": bool(any(c2)), "c2 flags carry the trend": bool(all(out["c2"][n]["flags_carry_the_trend"] for n in ("v1.0", "refit, cross-predicted"))),
                  "c3 flags move the residual": bool(any(c3))}
out["verdict"]["outcome"] = "back to the mentor" if (out["verdict"]["c2 flags move the residual"] and out["c1"]["verdict"] == "persistent") or out["verdict"]["c3 flags move the residual"] else "closed for the trend; stated only"
print("verdict", out["verdict"])
(OUT / "readings.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
