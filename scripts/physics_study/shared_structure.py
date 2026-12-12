"""Reading H30 (a): gain-outlier flags and the low-energy biases by month on the released 61 observations.

    python -I scripts/physics_study/shared_structure.py [--out out/harness/shared_structure]

Registered in docs/readings/2026-12-12-shared-structure.json before the run (mentor review 27). Development data only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neubach.eval.scorecard import batches  # noqa: E402

BANDS = ["27-35", "35-50", "50-64", "64-73"]
T0 = pd.Timestamp("2012-01-01")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gain", default="E:/NeuBacH/fwd25/work/root/csi_gain.parquet")
    ap.add_argument("--runs", nargs=2, default=["D:/NeuBacH/runs/0057-widths-v10", "D:/NeuBacH/runs/0057-widths-r1cross"])
    ap.add_argument("--out", type=Path, default=Path("out/harness/shared_structure"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet(a.gain)
    g["month"] = (T0 + pd.to_timedelta(g.time, unit="s")).dt.strftime("%Y-%m")
    f = g[g.outlier.astype(bool)]
    per_det = f.groupby("det").size().sort_values(ascending=False)
    out = {"flags": {"exposures": int(g.exp_id.nunique()), "exposures_flagged": int(f.exp_id.nunique()), "pairs": int(len(f)),
                     "per_detector": {str(k): int(v) for k, v in per_det.items()}, "per_month": {k: int(v) for k, v in f.groupby("month").size().items()},
                     "exposures_per_month": {k: int(v) for k, v in g.groupby("month").exp_id.nunique().items()}}}
    top2 = int(per_det.iloc[:2].sum()) if len(per_det) else 0
    out["flags"]["verdict"] = "concentrated" if len(f) >= 5 and top2 >= 0.8 * len(f) else "spread"
    rng = np.random.default_rng(30)
    out["arms"] = {}
    for name, run in zip(("v1.0", "refit, cross-predicted"), a.runs):
        obs = json.load(open(Path(run) / "scorecard.json"))["suites"]["dry_raise_61"]["cases"]["product"]["observations"]
        start = np.array([r["start"] for r in obs])
        month = (T0 + pd.to_timedelta(start, unit="s")).strftime("%Y-%m").to_numpy()
        mi = (T0 + pd.to_timedelta(start, unit="s")).month.to_numpy().astype(float)
        k = batches(start)
        members = [np.flatnonzero(k == j) for j in range(k.max() + 1)]
        draws = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(500)]
        res = {}
        for b in BANDS:
            o = np.array([r["observed"][b] for r in obs]); p = np.array([r["predicted"][b] for r in obs])

            def slope(i):
                ms = np.unique(mi[i])
                if len(ms) < 3:
                    return np.nan
                y = np.array([100 * (o[i][mi[i] == m].sum() / p[i][mi[i] == m].sum() - 1) for m in ms])
                w = np.array([o[i][mi[i] == m].sum() for m in ms])
                return float(np.polyfit(ms, y, 1, w=np.sqrt(w))[0])

            by = {m: {"bias": float(100 * (o[month == m].sum() / p[month == m].sum() - 1)), "error": float(100 * np.sqrt(o[month == m].sum()) / p[month == m].sum()),
                      "n": int((month == m).sum())} for m in sorted(set(month))}
            early, late = np.isin(mi, (3, 4)), np.isin(mi, (7, 8))
            step = float(100 * (o[late].sum() / p[late].sum() - o[early].sum() / p[early].sum()))
            s, e = slope(np.arange(len(o))), float(np.nanstd([slope(i) for i in draws]))
            res[b] = {"by_month": by, "slope_per_month": s, "slope_error": e, "late_minus_early": step, "trend": bool(s >= 2 * e and step >= 0.3)}
        out["arms"][name] = res
    line = [out["arms"][n][b]["trend"] for n in out["arms"] for b in ("50-64", "64-73")]
    out["verdict"] = {"flags": out["flags"]["verdict"], "50-73 keV": "trend" if all(line) else "no trend"}
    print(json.dumps(out["flags"], indent=1))
    for n, res in out["arms"].items():
        for b, r in res.items():
            print(n, b, " ".join(f"{m[5:]}:{v['bias']:+.2f}" for m, v in r["by_month"].items()), f"| slope {r['slope_per_month']:+.3f} +/- {r['slope_error']:.3f} | late-early {r['late_minus_early']:+.2f} | trend {r['trend']}")
    print("verdict", out["verdict"])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


main()
