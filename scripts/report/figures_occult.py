"""Figure of the occultation monitor (out/report/figs/occult.png).

    python -I scripts/report/figures_occult.py

Inputs: the spectra per observation written by scripts/cross_year/occult_fit.py (third argument,
D:/NeuBacH/official/occult_fit.npz), occult.json with the models, and crab_products.json with the product
files of scripts/cross_year/crab_products.py. Nothing is fitted here.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from figures import CRAB, GREY, MODEL_ROOT, OURS, ROOT, SUFFIX, save  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.products import background as PB  # noqa: E402

MODELS = MODEL_ROOT / "models_live"
KEV = D.pi_to_kev(D.SPEC_EDGES)
LINE = slice(13, 16)


def main():
    z = np.load(MODEL_ROOT / "occult_fit.npz" if SUFFIX else ROOT / "official" / "occult_fit.npz")
    cal = json.load(open(MODELS / "occult.json"))
    have = z["have"]
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.0))

    # (a) blank sky: the line bins in view against the same bins with the Earth in front
    a = ax[0, 0]
    vo, vp, oo, op = (z[k][have][:, LINE].sum(1) for k in ("view_o", "view_p", "occ_o", "occ_p"))
    x, y = 100 * (oo / op - 1), 100 * (vo / vp - 1)
    a.errorbar(x, y, xerr=100 / np.sqrt(oo), yerr=100 / np.sqrt(vo), fmt="o", ms=3, lw=0.6, color=OURS, ecolor="0.6")
    off, slope = 100 * np.mean(cal["offset"][LINE]), np.mean(cal["slope"][LINE])
    xx = np.array([x.min() - 0.3, x.max() + 0.3])
    a.plot(xx, off + slope * xx, color="k", lw=1, label=f"标定关系：{off:+.2f}% + {slope:.2f} x")
    a.axhline(0, color="0.7", lw=0.6)
    a.axvline(0, color="0.7", lw=0.6)
    a.set_xlabel("地球遮挡视场时：实测 / 预言 − 1（%）")
    a.set_ylabel("视场在天上（好时间）：实测 / 预言 − 1（%）")
    a.set_title(f"(a) 空天区 64–73 keV，{"交叉预言" if SUFFIX else "训练期后"}的 {have.sum()} 次观测", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper left")

    # (b) blank sky: error per bin beyond counting noise, usable time
    a = ax[0, 1]
    e = np.sqrt(KEV[:-1] * KEV[1:])
    for key, color, name in (("usable_off_as_predicted", GREY, "模型原样"), ("usable_off_monitor", OURS, "加遮挡监测量")):
        s, b = z[key]
        f = s / b - 1
        rms = np.sqrt(np.maximum((f ** 2).mean(0) - (1 / s).mean(0), 0))
        a.step(e, 100 * rms, where="mid", color=color, lw=1.3, label=name)
    a.set_xscale("log")
    a.set_xticks([30, 50, 70, 100, 150, 250])
    a.set_xticklabels(["30", "50", "70", "100", "150", "250"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylim(0, None)
    a.set_xlabel("能量（keV）")
    a.set_ylabel("逐观测的本底误差（%，泊松之外）")
    a.set_title("(b) 空天区：各能道的逐观测误差（可用时间）", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8)

    # (c), (d) the Crab through the products
    cp = json.load(open(CRAB / "crab_products.json"))["cases"]
    before, after = cp["usable, tied"]["fits"], cp["usable, tied, occulted"]["fits"]
    start = pd.read_parquet(CRAB / "predictions.parquet", columns=["time", "obsid"]).groupby("obsid").time.min()
    date = [(datetime(2012, 1, 1) + timedelta(seconds=float(start[r["obsid"]]))).strftime("%Y-%m") for r in before]
    k = np.arange(len(before))
    corrected = np.array([bool(r["occulted_seconds"]) and r["occulted_seconds"] >= 600 for r in after])
    err = []
    for r in after:
        p = PB.read(CRAB / "products_usable_tied_occulted" / f"{r['obsid']}_he_bkg.pha")
        err.append(100 * np.sqrt(p["observed"][LINE].sum()) / (p["observed"][LINE].sum() - p["background"][LINE].sum()))
    err = np.array(err)
    a = ax[1, 0]
    y0, y1 = (100 * np.array([r["line_residual"] for r in f]) for f in (before, after))
    a.errorbar(k - 0.12, y0, yerr=err, fmt="s", ms=3.5, lw=0.8, color=GREY, label="模型原样")
    a.errorbar(k[corrected] + 0.12, y1[corrected], yerr=err[corrected], fmt="o", ms=3.5, lw=0.8, color=OURS, label="加遮挡监测量")
    a.axhline(0, color="0.7", lw=0.6)
    a.set_ylim(-7.5, 4)
    a.set_xticks(k)
    a.set_xticklabels(date, rotation=60, fontsize=7)
    a.set_ylabel("64–73 keV 净谱 / 幂律 − 1，相对两侧（%）")
    a.set_title("(c) Crab 逐次观测：64–73 keV 相对幂律的偏离", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a = ax[1, 1]
    a.plot(k - 0.12, [r["chi2"] / r["dof"] for r in before], "s", ms=3.5, color=GREY, label="模型原样")
    a.plot(k[corrected] + 0.12, np.array([r["chi2"] / r["dof"] for r in after])[corrected], "o", ms=3.5, color=OURS, label="加遮挡监测量")
    a.axhline(1, color="0.7", lw=0.6)
    a.set_xticks(k)
    a.set_xticklabels(date, rotation=60, fontsize=7)
    a.set_ylabel("幂律拟合的 χ² / 自由度")
    a.set_title("(d) Crab 逐次观测：幂律拟合", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "occult")


if __name__ == "__main__":
    main()
