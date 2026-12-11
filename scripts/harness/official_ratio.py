"""Reading registered in docs/readings/2026-12-11-official-ratio.json (line L8, mentor review 20): can the mean over an
epoch of official background / our background measure our epoch offset above 100 keV?

    python -I scripts/harness/official_ratio.py [--out out/harness/official_ratio]

Inputs are the per-observation levels of the two assessments (scripts/report/stage_figures.py assess); nothing else is
read. L = observed / model - 1 in percent: positive means the model is too low.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def load(p, period):
    d = json.load(open(p, encoding="utf-8"))["per_observation"]
    f = pd.DataFrame.from_dict(d, orient="index")
    f["date"] = pd.to_datetime(f["date"])
    f["period"] = period
    return f.sort_values("date")


def epoch_stats(g, band):
    lo, lf = g[f"ours_{band}"].to_numpy() / 100, g[f"official_{band}"].to_numpy() / 100
    est = 100 * ((1 + lo) / (1 + lf) - 1)
    b = g["batch"].to_numpy()
    means = lambda v: np.array([v[b == k].mean() for k in np.unique(b)])  # noqa: E731
    nb = len(np.unique(b))
    err = lambda v: float(means(v).std(ddof=1) / np.sqrt(nb)) if nb > 1 else None  # noqa: E731
    diff = est - 100 * lo
    return {"observations": int(len(g)), "batches": int(nb), "estimate": float(est.mean()), "truth": float(100 * lo.mean()),
            "estimate_minus_truth": float(diff.mean()), "error": err(diff), "error_of_estimate": err(est), "official_mean": float(100 * lf.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, default=ROOT / "out/report/stage_full/assess.json")
    ap.add_argument("--after", type=Path, default=ROOT / "docs/delivery/forward_official.json")
    ap.add_argument("--out", type=Path, default=ROOT / "out/harness/official_ratio")
    a = ap.parse_args()
    f = pd.concat([load(a.fit, "fit"), load(a.after, "after")])
    day = f["date"].dt.normalize()
    f["batch"] = (day.diff().dt.days.fillna(0) > 1).cumsum()      # dates only: observations on the same or the next day
    f["epoch"] = np.where(f["period"] == "after", "after the raise", f["date"].dt.year.astype(str) + np.where(f["date"].dt.month <= 6, "H1", "H2"))
    out = {"registration": "docs/readings/2026-12-11-official-ratio.json", "batch_rule": "start dates more than one day apart open a new batch (the stored date has no time of day)", "bands": {}}
    for band in ("high", "low"):
        ep = {k: epoch_stats(g, band) for k, g in f.groupby("epoch", sort=False)}
        for v in ep.values():
            v["counted"] = bool(v["observations"] >= 8 and v["batches"] >= 3)
        fit = [v for k, v in ep.items() if k != "after the raise" and v["counted"]]
        d = np.array([v["estimate_minus_truth"] for v in fit]); e = np.array([v["error"] for v in fit])
        rms = float(np.sqrt(np.mean(d ** 2))) if len(d) else None
        floor = float(np.sqrt(max(np.mean(d ** 2) - np.mean(e ** 2), 0.0))) if len(d) else None
        thr = float(3 * np.sqrt(np.median(e) ** 2 + floor ** 2)) if len(d) else None
        g0 = f[f["epoch"] == next(k for k, v in ep.items() if k != "after the raise" and v["counted"])] if fit else None
        planted = {}
        if g0 is not None:
            for s in (1.012, 1.006):
                g1 = g0.copy()
                g1[f"ours_{band}"] = 100 * ((1 + g0[f"ours_{band}"] / 100) / s - 1)
                planted[str(s)] = epoch_stats(g1, band)["estimate"] - epoch_stats(g0, band)["estimate"]
        aft = ep.get("after the raise")
        res = {"epochs": ep, "counted_in_fit": len(fit), "rms_estimate_minus_truth": rms, "chi2": float(np.sum((d / e) ** 2)) if len(d) else None,
               "floor": floor, "median_epoch_error": float(np.median(e)) if len(d) else None, "detection_threshold_3sigma": thr,
               "detects": {"1.2": bool(thr is not None and 1.2 > thr), "0.6": bool(thr is not None and 0.6 > thr)},
               "planted_shift_of_estimate": planted, "after_estimate_minus_truth": aft["estimate_minus_truth"] if aft else None}
        if band == "high":
            if len(fit) < 4:
                o = "undecided"
            elif rms <= 0.5 and abs(aft["estimate_minus_truth"]) <= 0.5:
                o = "holds"
            elif rms > 0.7 or abs(aft["estimate_minus_truth"]) > 0.7:
                o = "does not hold"
            else:
                o = "undecided"
            out["outcome"] = o
        out["bands"][band] = res
    a.out.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out / "readings.json", "w", encoding="utf-8"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for q, band, name in ((ax[0], "high", "102-258 keV"), (ax[1], "low", "26-100 keV")):
        ep = out["bands"][band]["epochs"]
        ks = list(ep)
        x = np.arange(len(ks))
        q.errorbar(x - 0.08, [ep[k]["estimate"] for k in ks], [ep[k]["error_of_estimate"] or 0 for k in ks], fmt="o", color="#F97316", label="estimate: official / ours - 1")
        q.plot(x + 0.08, [ep[k]["truth"] for k in ks], "s", color="#1D4ED8", label="truth: observed / ours - 1")
        for i, k in enumerate(ks):
            if not ep[k]["counted"] and k != "after the raise":
                q.axvspan(i - 0.4, i + 0.4, color="#E5E7EB", zorder=0)
        q.axhline(0, color="#16A34A", lw=0.9); q.set_xticks(x, ks, rotation=35, fontsize=8); q.set_title(name, loc="left", fontsize=10.5)
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True); q.legend(fontsize=8.5)
    ax[0].set_ylabel("epoch mean (%)")
    fig.suptitle(f"Epoch offset of our model from the ratio to the official background: {out['outcome']} (grey: epochs not counted)", fontsize=11)
    fig.tight_layout(); fig.savefig(a.out / "official_ratio.png", dpi=150)
    print(out["outcome"]); print({b: {k: v for k, v in r.items() if k != "epochs"} for b, r in out["bands"].items()})


if __name__ == "__main__":
    main()
