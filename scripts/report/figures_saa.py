"""Figure of the light-curve error against the time since the SAA (out/report/figs/after_saa.png).

    python -I scripts/report/figures_saa.py

Blank sky: the observations the models have not seen, usable time, background tied to 154-258 keV inside the
observation, bins of 128 s (as scripts/cross_year/tie_fit.py). Crab: the light curves written by
scripts/cross_year/crab_products.py (usable time, tied, occultation monitor). Nothing is fitted here.

The figure in the report (docs/plan.md 8.21) was made when the added time began 600 s after the SAA. Since
exposure.T_SAA_MIN is 1000 s (8.22) a new run has no added time in the first bin of 600-1000 s.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "cross_year"))
import tie_fit as TF  # noqa: E402
from figures import CRAB, GREY, MODEL_ROOT, OURS, ROOT, SUFFIX, save  # noqa: E402

from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.products import exposure as X  # noqa: E402
from neubach.products import lightcurve as LC  # noqa: E402
from neubach.products import tie as T  # noqa: E402

RED = "#c0392b"
STEP = 128
EDGES = [600, 1000, 1500, 2500, 4000, 8000, 40000]
BAND = slice(0, 21)


def blank():
    p = TF.load(MODEL_ROOT)
    slopes = T.load(MODEL_ROOT / "models_live" / "tie.json")
    rows = []
    for _, d in p.groupby("obsid", sort=False):
        gd, live, t = d.mask_good.to_numpy(), d.live.to_numpy(float), d.time.to_numpy(float)
        if live[gd].sum() < 500:
            continue
        s = d[[f"s_{i:02d}" for i in range(39)]].to_numpy(float)
        q = T.apply(t, s, d[[f"p_{i:02d}" for i in range(39)]].to_numpy(float), slopes, reference=gd, exposure=live)[0]
        g = T.groups(t, STEP)
        ok, n = g >= 0, g.max() + 1
        if n < 1:
            continue
        add = lambda v: np.bincount(g[ok], weights=np.asarray(v, float)[ok], minlength=n)  # noqa: E731
        level = s[gd][:, BAND].sum() / q[gd][:, BAND].sum()
        rows.append(pd.DataFrame({"s": add(s[:, BAND].sum(1)), "b": add(q[:, BAND].sum(1)) * level, "good": add(gd) / STEP > 0.5, "t_saa": add(d.t_saa) / STEP}))
    b = pd.concat(rows, ignore_index=True)
    b["r"], b["e"] = b.s / b.b - 1, np.sqrt(b.s) / b.b
    return b


def crab():
    ctx = pd.read_parquet(CRAB / "predictions.parquet", columns=["time", "obsid", "t_saa"]).sort_values("time")
    rows = []
    for f in sorted((CRAB / "products_usable_tied_occulted").glob("*_he_lc.fits")):
        d = LC.read(f)["26-100"]
        c = ctx[ctx.obsid == f.name[:11]]
        k = np.clip(np.searchsorted(c.time.to_numpy(), d["TIME"]), 0, len(c) - 1)
        mean = np.average(d["RATE"], weights=d["EXPOSURE"])
        rows.append(pd.DataFrame({"r": d["RATE"] / mean - 1, "e": np.sqrt(np.maximum(d["COUNTS"], 1.0)) / d["EXPOSURE"] / mean, "full": d["ERROR"] / mean,
                                  "good": d["GOOD"] > 0.5, "t_saa": c.t_saa.to_numpy()[k]}))
    return pd.concat(rows, ignore_index=True)


def profile(d):
    x, y, n = [], [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        k = d[(d.t_saa >= a) & (d.t_saa < b)]
        if len(k) > 20:
            x.append(np.sqrt(a * b))
            y.append(100 * intrinsic_dispersion(k.r.to_numpy(), k.e.to_numpy()).sigma_sys)
            n.append(len(k))
    return np.array(x), np.array(y)


def main():
    b, c = blank(), crab()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3))
    a = ax[0]
    for d, color, name in ((b, GREY, "空天区（占本底）"), (c, OURS, "Crab（占源）")):
        for good, ls, lab in ((True, "-", "官方好时间"), (False, "--", "新增时间")):
            x, y = profile(d[d.good == good])
            a.plot(x / 60, y, ls, marker="o", ms=3, color=color, lw=1.2, label=f"{name}，{lab}")
    a.axvline(X.AFTER_SAA / 60, color="0.7", lw=0.6)
    a.set_xscale("log")
    a.set_xticks([10, 20, 40, 80, 160, 320])
    a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_ylim(0, None)
    a.set_xlabel("出 SAA 后的时间（分钟）")
    a.set_ylabel("128 s 一点的弥散（%，泊松之外）")
    a.set_title("(a) 26–100 keV 光变的误差", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7)
    a = ax[1]
    for good, color, name in ((True, GREY, "官方好时间"), (False, OURS, "新增时间")):
        k = c[c.good == good]
        a.plot(k.t_saa / 60, 100 * k.r, ".", ms=2.5, color=color, alpha=0.6, label=name, rasterized=True)
    big = c[np.abs(c.r) > 0.025]
    a.errorbar(big.t_saa / 60, 100 * big.r, yerr=100 * big.full, fmt="o", ms=3.5, lw=0.8, color=RED, label="偏离超过 2.5%（误差含本底系统误差）")
    a.axvline(X.AFTER_SAA / 60, color="0.7", lw=0.6)
    a.axhline(0, color="0.7", lw=0.6)
    a.set_xscale("log")
    a.set_xticks([10, 20, 40, 80, 160, 320])
    a.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("出 SAA 后的时间（分钟）")
    a.set_ylabel("Crab 净计数率 / 平均 − 1（%）")
    a.set_title(f"(b) Crab 的 {len(c)} 个时间格", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "after_saa")
    for name, m in (("good", c.good), ("added, later", ~c.good & (c.t_saa >= X.AFTER_SAA)), ("added, after the SAA", ~c.good & (c.t_saa < X.AFTER_SAA))):
        k = c[m]
        print(f"Crab {name:22s}: {len(k):5d} bins, rms of the pulls with the errors as written {np.std(k.r / k.full):.2f}, beyond 3 sigma {(np.abs(k.r / k.full) > 3).sum()}")


if __name__ == "__main__":
    main()
