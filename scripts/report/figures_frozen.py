"""Figures of the frozen test (docs/plan.md 8.26): Crab observations that begin after the training, nothing retuned.

    python -I scripts/report/figures_frozen.py

    frozen_spectra.png    net spectrum over the fitted power law, observation by observation: trees alone in the
                          official good time, and the full products (usable time, occultation monitor, tie)
    frozen_occulted.png   the background itself, without the source: observed over predicted while the Earth hides
                          the Crab, bin by bin, against the range of the blank sky inside the training period
    frozen_trend.png      chi2, photon index, 64-73 keV and the occulted background against the date

Inputs: the product files of scripts/cross_year/crab_products.py for the retrained models (D:/NeuBacH/crab_r, inside
the training) and with NEUBACH_CRAB_EPOCH=after (D:/NeuBacH/crab_frozen), and the spectra of occult_fit.py.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from figures import GREY, OURS, ROOT, save  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.products import background as PB  # noqa: E402
from neubach.products import fit as F  # noqa: E402
from neubach.products import response as R  # noqa: E402

RED = "#c0392b"
NB = 30                                  # bins up to 154 keV: above it the Crab is a tenth of the background
LIMITS = [6, 6, 6, 6, 6, 6, 8, 16, 32]
KEV = D.pi_to_kev(D.SPEC_EDGES)
MID = np.sqrt(KEV[:-1] * KEV[1:])
CANONICAL = (8.76, 2.11)
MODELS = ROOT / "y123r" / "models_live"
EPOCH = datetime(2012, 1, 1)
S, P = PB.S, PB.P


def date(t):
    return EPOCH + timedelta(seconds=float(t))


def fitted(directory: Path, obsid: str):
    """Net spectrum over the fitted power law minus one, its error, chi2 and the fit."""
    p = PB.read(directory / f"{obsid}_he_bkg.pha")
    source = lambda x: p["exposure"] * (R.powerlaw(p["energy"], x[0], x[1]) @ p["response"])  # noqa: E731
    f = F.fit_source(p["observed"], p["background"], source, CANONICAL, p["covariance"])
    m = source(f.x)
    net = p["observed"] - p["background"]
    err = np.sqrt(p["observed"] + np.diag(p["covariance"]) * p["background"] ** 2)
    return net / m - 1, err / m, f, p


def observations():
    ref = json.load(open(MODELS / "reference.json"))
    d = pd.read_parquet(ROOT / "crab_r" / "predictions_full.parquet", columns=["time", "obsid", "all_on", "mask_good", "live", "ang_dist", "elv", "cor", "t_saa", "tn_saa"] + S + P)
    start = d.groupby("obsid").time.min()
    return ref, d, start


def main():
    ref, d, start = observations()
    end = ref["train_until"]
    late = [o for o in start.sort_values().index if start[o] > end and (ROOT / "crab_frozen" / "products_good" / f"{o}_he_bkg.pha").exists()]
    early = [o for o in start.sort_values().index if start[o] <= end and (ROOT / "crab_r" / "products_good" / f"{o}_he_bkg.pha").exists()]
    months = {o: (start[o] - end) / 86400 / 30.44 for o in late}
    label = {o: f"{date(start[o]):%Y-%m}，训练期后 {months[o]:.0f} 个月" if months[o] < 24 else f"{date(start[o]):%Y-%m}，训练期后 {months[o] / 12:.1f} 年" for o in late}

    # 1. spectra
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 6.6), sharex=True)
    rows = []
    for j, (a, o) in enumerate(zip(axes.flat, late)):
        out = {}
        for k, (case, color, name, off) in enumerate((("products_good", GREY, "只用树", 0.985), ("products_usable_tied_occulted", OURS, "全套产品", 1.015))):
            r, e, f, p = fitted(ROOT / "crab_frozen" / case, o)
            a.errorbar(MID[:NB] * off, 100 * r[:NB], yerr=100 * e[:NB], fmt="o", ms=2.2, lw=0.7, color=color)
            a.text(0.97, 0.96 - 0.09 * k, f"{name}  χ² = {f.chi2:.0f} / {f.dof}", transform=a.transAxes, ha="right", va="top", fontsize=6.8, color=color)
            out[case] = (f, r)
        lim = LIMITS[j]
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xscale("log")
        a.set_ylim(-lim, lim)
        a.set_xticks([30, 50, 100, 150])
        a.set_xticklabels(["30", "50", "100", "150"])
        a.minorticks_off()
        a.set_title(label[o], fontsize=8.5, loc="left", color=RED if lim > 6 else "black")
        rows.append({"obsid": o, "date": date(start[o]), **{k: {"chi2": v[0].chi2 / v[0].dof, "index": v[0].x[1], "index_err": v[0].error[1], "line": float(v[1][13:16].mean() - v[1][[3, 4, 5, 6, 7, 17, 18, 19, 20]].mean())}
                                                        for k, v in out.items()}})
    for a in axes[-1]:
        a.set_xlabel("能量（keV）")
    for a in axes[:, 0]:
        a.set_ylabel("净谱 / 幂律 − 1（%）")
    fig.suptitle("冻结检验：训练期之后的 9 次 Crab 观测，模型与全部设置不变。灰：只用树、官方好时间；蓝：全套产品、可用时间。\n27–154 keV；纵轴前两行 ±6%，第三行（红色标题）逐幅放大", fontsize=8.5, x=0.01, ha="left")
    save(fig, "frozen_spectra")

    # 2. the background while the Earth hides the Crab
    z = np.load(ROOT / "y123r" / "occult_fit.npz")
    have = z["have"]
    blank = z["occ_o"][have] / z["occ_p"][have] - 1
    lo, mid, hi = (100 * np.percentile(blank, q, axis=0) for q in (16, 50, 84))
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 6.6), sharex=True)
    occ = {}
    for a, o in zip(axes.flat, late):
        g = d[d.obsid == o].sort_values("time").reset_index(drop=True)
        h = PB.hidden_normal(g)
        so, po = g.loc[h, S].sum().to_numpy(float), g.loc[h, P].sum().to_numpy(float)
        r, e = so / po - 1, np.sqrt(so) / po
        occ[o] = (float(so[:21].sum() / po[:21].sum() - 1), float(np.sqrt(so[:21].sum()) / po[:21].sum()), int(h.sum()))
        a.fill_between(MID, lo, hi, color="0.85", lw=0)
        a.plot(MID, mid, color="0.6", lw=0.8)
        a.errorbar(MID, 100 * r, yerr=100 * e, fmt="o", ms=2.2, lw=0.7, color=OURS)
        a.text(0.97, 0.05, f"遮挡 {h.sum() / 1e3:.1f} ks", transform=a.transAxes, ha="right", va="bottom", fontsize=6.8, color=OURS)
        lim = [6, 6, 6, 6, 8, 8, 12, 24, 32][list(late).index(o)]
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xscale("log")
        a.set_ylim(-lim, lim)
        a.set_xticks([30, 50, 100, 200])
        a.set_xticklabels(["30", "50", "100", "200"])
        a.minorticks_off()
        a.set_title(label[o], fontsize=8.5, loc="left", color=RED if lim > 6 else "black")
    for a in axes[-1]:
        a.set_xlabel("能量（keV）")
    for a in axes[:, 0]:
        a.set_ylabel("遮挡时：实测 / 预言 − 1（%）")
    fig.suptitle("本底本身（地球遮住 Crab 时，没有源）：实测与模型预言之比，未做任何修正。蓝点：这次观测；\n灰带：训练期内 215 次空天区观测的中间 68%（灰线为中位数）。红色标题的纵轴已放大", fontsize=8.5, x=0.01, ha="left")
    save(fig, "frozen_occulted")

    # 3. trends
    inside = []
    for o in early:
        out = {"date": date(start[o])}
        for case in ("products_good", "products_usable_tied_occulted"):
            r, e, f, p = fitted(ROOT / "crab_r" / case, o)
            out[case] = {"chi2": f.chi2 / f.dof, "index": f.x[1], "index_err": f.error[1], "line": float(r[13:16].mean() - r[[3, 4, 5, 6, 7, 17, 18, 19, 20]].mean())}
        g = d[d.obsid == o].sort_values("time").reset_index(drop=True)
        h = PB.hidden_normal(g)
        out["occ"] = (float(g.loc[h, S[:21]].to_numpy(float).sum() / g.loc[h, P[:21]].to_numpy(float).sum() - 1), int(h.sum())) if h.sum() >= 600 else None
        inside.append(out)
    for r in rows:
        r["occ"] = occ[r["obsid"]][:1] + (occ[r["obsid"]][2],)
    every = inside + rows
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), sharex=True)
    x = [r["date"] for r in every]
    for case, color, name in (("products_good", GREY, "只用树，官方好时间"), ("products_usable_tied_occulted", OURS, "全套产品，可用时间")):
        axes[0, 0].plot(x, [r[case]["chi2"] for r in every], "o-", ms=3, lw=0.8, color=color, label=name)
        axes[0, 1].errorbar(x, [r[case]["index"] for r in every], yerr=[r[case]["index_err"] for r in every], fmt="o-", ms=3, lw=0.8, color=color, label=name)
        axes[1, 0].plot(x, [100 * r[case]["line"] for r in every], "o-", ms=3, lw=0.8, color=color, label=name)
    k = [r for r in every if r["occ"] is not None and r["occ"][1] >= 600]
    axes[1, 1].plot([r["date"] for r in k], [100 * r["occ"][0] for r in k], "o-", ms=3, lw=0.8, color=OURS, label="Crab 观测，遮挡时 26–100 keV")
    b26 = 100 * (z["occ_o"][have][:, :21].sum(1) / z["occ_p"][have][:, :21].sum(1) - 1)
    axes[1, 1].axhspan(np.percentile(b26, 16), np.percentile(b26, 84), color="0.85", lw=0, label="训练期内空天区（中间 68%）")
    axes[0, 0].set_yscale("log")
    axes[0, 0].axhline(1, color="0.6", lw=0.6)
    axes[0, 0].set_ylabel("幂律拟合 χ² / 自由度")
    axes[0, 1].set_ylabel("光子指数")
    axes[1, 0].set_ylabel("64–73 keV 相对两侧（%）")
    axes[1, 1].set_ylabel("遮挡时本底：实测 / 预言 − 1（%）")
    axes[1, 0].axhline(0, color="0.6", lw=0.6)
    axes[1, 1].axhline(0, color="0.6", lw=0.6)
    for a, t in zip(axes.flat, ("(a) 能谱拟合", "(b) 光子指数", "(c) 64–73 keV 的残差", "(d) 本底本身（没有源）")):
        a.axvline(date(end), color=RED, lw=0.8, ls="--")
        a.set_title(t, fontsize=9, loc="left")
        a.xaxis.set_major_locator(mdates.YearLocator())
        a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        a.legend(frameon=False, fontsize=6.8, loc="best")
    axes[0, 0].annotate("训练期结束\n（2020-06）", (date(end), 0.97), xycoords=("data", "axes fraction"), fontsize=7, color=RED, ha="right", va="top", xytext=(-3, 0), textcoords="offset points")
    save(fig, "frozen_trend")
    for r in every:
        print(f"{r['date']:%Y-%m-%d}  chi2 {r['products_good']['chi2']:.2f} -> {r['products_usable_tied_occulted']['chi2']:.2f}  index {r['products_usable_tied_occulted']['index']:.3f}  occ {r['occ']}")


if __name__ == "__main__":
    main()
