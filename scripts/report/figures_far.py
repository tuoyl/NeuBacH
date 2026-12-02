"""Figures of the occultation monitor with the state "outside the training" (docs/plan.md 8.29).

    python -I scripts/report/figures_far.py

    far_trend.png     chi2, photon index, flux at 50 keV and 64-73 keV of the Crab against the date: trees alone,
                      full products with the earlier monitor, full products with the new one
    far_spectra.png   net spectrum over the fitted power law for the last three observations (2023, 2024, 2025)

Inputs: products of scripts/cross_year/crab_products.py with the retrained models, the earlier monitor in
D:/NeuBacH/crab_r (inside the training) and D:/NeuBacH/crab_frozen (after it, NEUBACH_CRAB_EPOCH=after), the new
one in D:/NeuBacH/crab_r_far and D:/NeuBacH/crab_frozen_far.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from figures import GREY, OURS, ROOT, save  # noqa: E402
from figures_frozen import MID, MODELS, NB, RED, date, fitted  # noqa: E402

OLD = "#8fb3dc"
CASE = "products_usable_tied_occulted"
SIDE = [3, 4, 5, 6, 7, 17, 18, 19, 20]
RUNS = (("products_good", "old", GREY, "只用树，官方好时间"), (CASE, "old", OLD, "全套产品，原遮挡监测"), (CASE, "new", OURS, "全套产品，新遮挡监测"))


def directory(obsid_after: bool, which: str) -> Path:
    base = "crab_frozen" if obsid_after else "crab_r"
    return ROOT / (base + ("_far" if which == "new" else ""))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ref = json.load(open(MODELS / "reference.json"))
    end = ref["train_until"]
    start = pd.read_parquet(ROOT / "crab_r" / "predictions.parquet", columns=["time", "obsid"]).groupby("obsid").time.min().sort_values()
    rows = []
    for o, t0 in start.items():
        after = t0 > end
        if not (directory(after, "new") / CASE / f"{o}_he_bkg.pha").exists():
            continue
        row = {"obsid": o, "date": date(t0), "after": after}
        for case, which, _, _ in RUNS:
            r, e, f, p = fitted(directory(after, which) / case, o)
            chk = json.load(open(directory(after, which) / case / f"{o}_he_check.json"))
            row[case, which] = {"chi2": f.chi2 / f.dof, "index": f.x[1], "index_err": f.error[1], "flux50": f.x[0] * 50.0 ** -f.x[1],
                                "line": float(r[13:16].mean() - r[SIDE].mean()), "r": r, "e": e, "fit": f,
                                "outside": chk.get("occultation", {}).get("outside_training")}
        rows.append(row)
    inside_flux = np.mean([r[CASE, "new"]["flux50"] for r in rows if not r["after"]])

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6), sharex=True)
    x = [r["date"] for r in rows]
    for case, which, color, name in RUNS:
        v = [r[case, which] for r in rows]
        axes[0, 0].plot(x, [q["chi2"] for q in v], "o-", ms=3, lw=0.8, color=color, label=name)
        axes[0, 1].errorbar(x, [q["index"] for q in v], yerr=[q["index_err"] for q in v], fmt="o-", ms=3, lw=0.8, color=color, label=name)
        axes[1, 0].plot(x, [100 * (q["flux50"] / inside_flux - 1) for q in v], "o-", ms=3, lw=0.8, color=color, label=name)
        axes[1, 1].plot(x, [100 * q["line"] for q in v], "o-", ms=3, lw=0.8, color=color, label=name)
    axes[0, 0].set_yscale("log")
    axes[0, 0].axhline(1, color="0.6", lw=0.6)
    axes[0, 0].set_ylabel("幂律拟合 χ² / 自由度")
    axes[0, 1].set_ylabel("光子指数")
    axes[1, 0].set_ylabel("50 keV 流量相对训练期内平均（%）")
    axes[1, 1].set_ylabel("64–73 keV 相对两侧（%）")
    for a in axes[1]:
        a.axhline(0, color="0.6", lw=0.6)
    for a, t in zip(axes.flat, ("(a) 能谱拟合", "(b) 光子指数", "(c) 50 keV 流量", "(d) 64–73 keV 的残差")):
        a.axvline(date(end), color=RED, lw=0.8, ls="--")
        a.set_title(t, fontsize=9, loc="left")
        a.xaxis.set_major_locator(mdates.YearLocator(2))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0, 0].legend(frameon=False, fontsize=6.8, loc="upper left")
    axes[0, 0].annotate("训练期结束\n（2020-06）", (date(end), 0.03), xycoords=("data", "axes fraction"), fontsize=7, color=RED, ha="left", va="bottom", xytext=(3, 0), textcoords="offset points")
    fig.suptitle("Crab 全部观测：训练期内 16 次（虚线左）与冻结检验 9 次（右）。新遮挡监测：偏离远超训练期起伏时全额采信遮挡测量，联动只留时间变化", fontsize=8.5, x=0.01, ha="left")
    save(fig, "far_trend")

    late = [r for r in rows if r["after"]][-3:]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=False)
    for a, r, lim in zip(axes, late, (6, 10, 20)):
        for k, (case, which, color, name) in enumerate(RUNS):
            q = r[case, which]
            off = (0.98, 1.0, 1.02)[k]
            a.errorbar(MID[:NB] * off, 100 * q["r"][:NB], yerr=100 * q["e"][:NB], fmt="o", ms=2, lw=0.6, color=color)
            a.text(0.97, 0.97 - 0.08 * k, f"χ² = {q['fit'].chi2:.0f} / {q['fit'].dof}", transform=a.transAxes, ha="right", va="top", fontsize=6.8, color=color)
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xscale("log")
        a.set_ylim(-lim, lim)
        a.set_xticks([30, 50, 100, 150])
        a.set_xticklabels(["30", "50", "100", "150"])
        a.minorticks_off()
        a.set_xlabel("能量（keV）")
        out = r[CASE, "new"]["outside"]
        a.set_title(f"{r['date']:%Y-%m}" + (f"，判为训练期外的概率 {out:.2f}" if out is not None else ""), fontsize=8, loc="left")
    axes[0].set_ylabel("净谱 / 幂律 − 1（%）")
    fig.suptitle("最后三次观测的净谱（27–154 keV）。灰：只用树；浅蓝：原遮挡监测；蓝：新遮挡监测。纵轴逐幅放大", fontsize=8.5, x=0.01, ha="left")
    save(fig, "far_spectra")
    for r in rows:
        print(f"{r['date']:%Y-%m}  " + "  ".join(f"{name[:6]} chi2 {r[c, w]['chi2']:7.2f} idx {r[c, w]['index']:.3f} f50 {100 * (r[c, w]['flux50'] / inside_flux - 1):+5.2f}% line {100 * r[c, w]['line']:+5.2f}%"
                                               for c, w, _, name in RUNS) + f"  outside {r[CASE, 'new']['outside']}")


if __name__ == "__main__":
    main()
