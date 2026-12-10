"""Does the forward residual follow the recent dose against the dose history? (H18, the mechanism of the residual above 73 keV)

    python -I scripts/harness/forward_inertia.py [--out out/harness/forward-inertia.json] [--figure out/harness/forward-inertia.png]

Hypothesis: above 73 keV the unified model follows the recent dose (fast activation states) too closely; the true
background has more inertia. Then, after the end of a fit, the residual (observed over predicted minus one) of an
observation is the lower the higher the recent dose stands against the dose history, with one slope for every period.

For the development forward tests (fits that end with 2022 and with 2023; direct output of the model, good time) the
script takes the residual of every observation per band and regresses it on x = ln(s_19d / s_1y) at the start of the
observation, relative to the mean of x over the last year of that fit: the dose through the 19-day filter over the
dose through the one-year filter, from the continuous housekeeping. Errors of the slope by bootstrap over observations.
With the slope and intercept of the development runs it then predicts the mean residual of any other period from the
housekeeping alone (--predict FROM TO FIT_END), e.g. the half year after the fit that ends with 2025-02. Nothing sealed
is read: per-observation rows come from development scorecards only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2012-01-01")
RUNS = {"cut 2022": ("D:/NeuBacH/runs/0046-forward-unified-b", "2023-01-01"), "cut 2023": ("D:/NeuBacH/runs/0053-cut2023-reference", "2024-01-01")}
BANDS = ("27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258")
STATES = Path("D:/NeuBacH/m2_forward/states_launch_2025.npz")
FAST, SLOW = "19d", "1y"


def seconds(day):
    return (pd.Timestamp(day) - EPOCH).total_seconds()


class Ratio:
    def __init__(self, path=STATES, fast=FAST, slow=SLOW):
        z = np.load(path)
        self.t, self.x = z["time"], np.log(np.maximum(z[f"s_{fast}"], 1e-12) / np.maximum(z[f"s_{slow}"], 1e-12))

    def at(self, t):
        return np.interp(t, self.t, self.x)

    def mean(self, t0, t1):
        k = (self.t >= t0) & (self.t < t1)
        return float(self.x[k].mean())


def observations(run, suite="blank_forward", case="trees"):
    rows = json.loads(Path(run, "scorecard.json").read_text(encoding="utf-8"))["suites"][suite]["cases"][case]["observations"]
    d = pd.DataFrame([{"obsid": r["obsid"], "start": r["start"], "exposure": r["exposure"]} | {b: 100 * r["residual"][b] for b in BANDS} for r in rows])
    return d.sort_values("start").reset_index(drop=True)


def line(x, y, rng, n=400):
    """Slope and intercept of y on x with bootstrap errors over the observations."""
    fit = np.polyfit(x, y, 1)
    boot = np.array([np.polyfit(x[i], y[i], 1) for i in (rng.integers(0, len(x), len(x)) for _ in range(n))])
    return {"slope": float(fit[0]), "slope_se": float(boot[:, 0].std()), "intercept": float(fit[1]), "intercept_se": float(boot[:, 1].std()),
            "corr": float(np.corrcoef(x, y)[0, 1]), "n": int(len(x))}, boot


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out/harness/forward-inertia.json"))
    ap.add_argument("--figure", type=Path, default=Path("out/harness/forward-inertia.png"))
    ap.add_argument("--predict", nargs=3, default=["2025-03-01", "2025-09-01", "2025-03-01"], metavar=("FROM", "TO", "FIT_END"))
    args = ap.parse_args()
    rng, ratio = np.random.default_rng(1), Ratio()
    out, data, boots = {"x": f"ln(s_{FAST}/s_{SLOW}) minus its mean over the last year of the fit", "runs": {}}, {}, {}
    for name, (run, fit_end) in RUNS.items():
        d = observations(run)
        t1 = seconds(fit_end)
        d["x"] = ratio.at(d.start.to_numpy(float)) - ratio.mean(t1 - 365.25 * 86400, t1)
        data[name] = d
        out["runs"][name] = {"run": run, "fit_end": fit_end, "bands": {}}
        print(f"\n{name} ({run}), {len(d)} observations, x from {d.x.min():+.3f} to {d.x.max():+.3f}")
        for b in BANDS:
            r, boots[name, b] = line(d.x.to_numpy(float), d[b].to_numpy(float), rng)
            out["runs"][name]["bands"][b] = r
            print(f"  {b:8s} slope {r['slope']:+7.2f} +/- {r['slope_se']:.2f} % per unit of x   intercept {r['intercept']:+.2f} +/- {r['intercept_se']:.2f}   corr {r['corr']:+.2f}")
    t0, t1, fit_end = (seconds(v) for v in args.predict)
    months = pd.date_range(args.predict[0], args.predict[1], freq="MS")
    ref = ratio.mean(fit_end - 365.25 * 86400, fit_end)
    xm = np.array([ratio.mean(seconds(a), seconds(b)) - ref for a, b in zip(months[:-1], months[1:])])
    out["prediction"] = {"period": args.predict[:2], "fit_end": args.predict[2], "x_by_month": {m.strftime("%Y-%m"): float(v) for m, v in zip(months, xm)},
                         "x_mean": float(xm.mean()), "bands": {}}
    print(f"\nprediction for {args.predict[0]} to {args.predict[1]} (fit to {args.predict[2]}): x by month " + " ".join(f"{v:+.3f}" for v in xm))
    for b in BANDS:
        p = {}
        for name in RUNS:
            r, bt = out["runs"][name]["bands"][b], boots[name, b]
            p[name] = {"mean": float(r["intercept"] + r["slope"] * xm.mean()), "se": float((bt[:, 1] + bt[:, 0] * xm.mean()).std()),
                       "by_month": [float(r["intercept"] + r["slope"] * v) for v in xm]}
        out["prediction"]["bands"][b] = p
        print(f"  {b:8s} " + "   ".join(f"{name}: {p[name]['mean']:+.2f} +/- {p[name]['se']:.2f} %" for name in RUNS))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid = "#1f2430", "#6b7280", "#e5e7eb"
    colours = {"cut 2022": "#c2410c", "cut 2023": "#2563eb"}
    labels = {"cut 2022": "拟合到 2022 年底", "cut 2023": "拟合到 2023 年底"}
    show = ("50-64", "73-102", "102-154", "154-258")
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.9), sharey=True)
    for a, b in zip(ax, show):
        for name, d in data.items():
            r = out["runs"][name]["bands"][b]
            a.scatter(d.x, d[b], s=9, color=colours[name], alpha=0.35, lw=0)
            g = np.linspace(min(d.x.min(), xm.min()), max(d.x.max(), xm.max()), 20)
            a.plot(g, r["intercept"] + r["slope"] * g, color=colours[name], lw=2, label=f"{labels[name]}：斜率 {r['slope']:+.1f} ± {r['slope_se']:.1f}")
        a.axvspan(xm.min(), xm.max(), color="#7c3aed", alpha=0.10, lw=0)
        a.axhline(0, color=ink, lw=0.9)
        a.set_ylim(-8, 8)
        a.set_title(f"{b} keV", loc="left", fontsize=12.5, color=ink)
        a.set_xlabel("近期剂量 / 长期剂量（对数，相对拟合的最后一年）", color=muted)
        a.legend(frameon=False, fontsize=9.5, loc="upper right")
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=muted)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax[0].set_ylabel("每次观测的残差（%，直接输出）", color=muted)
    fig.suptitle("拟合结束之后，残差随“近期剂量比长期剂量”变化吗（紫色带：2025-03 到 08 的取值范围）", x=0.01, ha="left", fontsize=14, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(args.figure, dpi=150)
    print("written", args.out, args.figure)


if __name__ == "__main__":
    main()
