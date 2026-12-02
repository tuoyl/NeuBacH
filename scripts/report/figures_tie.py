"""Figures of the high-band tie and of the aperture monitor (out/report/figs).

    python -I scripts/report/figures_tie.py [name ...]

Inputs: the Crab predictions with shield rates and wide-detector counts, the models directory (tie.json,
aperture.json, exposure_loss.json), crab_products.json of scripts/cross_year/crab_products.py and, for the
detector-by-detector panel, the reduced exposure that holds the episode. Nothing is fitted here.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import figures as F  # noqa: E402
from figures import CRAB, GREY, MODEL_ROOT, OURS, ROOT, SUFFIX, save  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.products import aperture as A  # noqa: E402
from neubach.products import exposure as X  # noqa: E402
from neubach.products import tie as T  # noqa: E402

MODELS = MODEL_ROOT / "models_live"
RED = "#c0392b"
S, P = ([f"{k}_{i:02d}" for i in range(D.N_SPEC)] for k in "sp")
LO = slice(*A.BINS)
STEP = 128


def crab(obsid):
    pred = pd.read_parquet(CRAB / "predictions.parquet", filters=[("obsid", "==", obsid)])
    sec = pd.read_parquet(CRAB / "seconds.parquet", columns=["time", "obsid", "veto"], filters=[("obsid", "==", obsid)])
    w = pd.read_parquet(CRAB / "wide_band.parquet", columns=["time"] + [f"w_{i:02d}" for i in range(A.BINS[1])]).drop_duplicates("time")
    d = pred.merge(sec, on=["time", "obsid"]).merge(pd.DataFrame({"time": w.time.to_numpy(), "wide_lo": w.iloc[:, 1:].sum(axis=1).to_numpy()}), on="time")
    d = d.sort_values("time")
    return d[X.usable(d)].reset_index(drop=True)


def light_curve(obsid):
    """Bins of 128 s over the usable time: net rate of 26-100 keV relative to the good time without and with the
    tie, the error the monitor band shows, the significance of the aperture monitor and whether the bin is flagged."""
    d = crab(obsid)
    curves, slopes, cal = X.load(MODELS / "exposure_loss.json"), T.load(MODELS / "tie.json"), A.load(MODELS / "aperture.json")
    t, gd = d.time.to_numpy(float), d.mask_good.to_numpy()
    obs, prd = d[S].to_numpy(float), d[P].to_numpy(float)
    x = d.live.to_numpy()[:, None] * X.factor(d.veto, curves)
    tied, e = T.apply(t, obs, prd, slopes, reference=gd, exposure=x[:, T.MONITOR].mean(1))
    so, xl = obs[:, LO].sum(1), x[:, LO].mean(1)
    share = A.source_share(d.wide_lo, so, tied[:, LO].sum(1), d.live, cal, gd)
    z = A.monitor(t, d.wide_lo, so, tied[:, LO].sum(1), d.live, cal, share)[1]
    flag = A.flagged(t, z, cal["z_max"])
    g = T.groups(t, STEP)
    add = lambda v: np.bincount(g[g >= 0], weights=np.asarray(v, float)[g >= 0], minlength=g.max() + 1)  # noqa: E731
    out = {"time": add(t) / STEP, "good": add(gd) / STEP > 0.5, "flag": add(flag) > 0, "z": add(z) / STEP, "e": add(e) / STEP, "veto": add(d.veto) / STEP,
           "cor": add(d.cor) / STEP}
    for name, b in (("off", prd), ("tied", tied)):
        q = b[:, LO].sum(1)
        ref = (so[gd].sum() - q[gd].sum()) / xl[gd].sum()
        out[name], out[name + "_err"] = (add(so) - add(q)) / (add(xl) * ref) - 1, np.sqrt(add(so)) / (add(xl) * ref)
    return pd.DataFrame(out)


def per_detector(obsid, start, stop):
    """Excess of the counts of every detector in [start, stop) over the mean of the 500 s before and after, counts/s."""
    import h5py

    out = {}
    for f in sorted((ROOT / "reduced_crab" / obsid).glob("*_he.h5")):
        with h5py.File(f, "r") as h:
            t = h["time"][:]
            if t[0] > start - 700 or t[-1] < stop + 600:
                continue
            a, b = np.searchsorted(t, [start - 700, stop + 600])
            tt, cube, live = t[a:b], h["counts/nai"][a:b], h["live"][a:b]
            sel = {"in": (tt >= start) & (tt < stop), "before": (tt >= start - 700) & (tt < start - 200), "after": (tt >= stop + 100) & (tt < stop + 600)}
            for band, (lo, hi) in (("26–50 keV", (8, 24)), ("50–100 keV", (24, 59)), ("100–250 keV", (59, 163))):
                rate = {k: cube[m][:, :, lo:hi].sum((0, 2)) / live[m].sum(0) for k, m in sel.items()}
                out[band] = rate["in"] - 0.5 * (rate["before"] + rate["after"])
    return out


def tie_crab(obsid="P0111605063"):
    """One long Crab observation: the net light curve without and with the tie, what the two monitors see, and the
    episode of electrons detector by detector."""
    t = light_curve(obsid)
    cal = A.load(MODELS / "aperture.json")
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = fig.add_gridspec(5, 3, height_ratios=[1.25, 1.25, 0.9, 0.12, 1.35], hspace=0.55, wspace=0.35)
    k = np.arange(len(t))
    added = ~t.good.to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, added.astype(int), 0]))
    axes = [fig.add_subplot(gs[i, :]) for i in range(3)]
    for ax in axes:
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(a - 0.5, b - 0.5, color="0.93", lw=0)
        ax.set_xlim(-1, len(t))
    for ax, name, title, colour in ((axes[0], "off", "(a) 本底按模型原样", GREY), (axes[1], "tied", "(b) 本底随 154–258 keV 联动", OURS)):
        ok = ~t.flag.to_numpy()
        ax.errorbar(k[ok], 100 * t[name][ok], 100 * t[name + "_err"][ok], fmt="o", ms=2.2, lw=0.6, color=colour)
        ax.errorbar(k[~ok], 100 * t[name][~ok], 100 * t[name + "_err"][~ok], fmt="o", ms=2.6, lw=0.6, color=RED, label="宽视场监测标记的时段（不用）")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-6, 10)
        ax.set_ylabel("净计数率偏离 (%)")
        r = t[name][ok]
        ax.set_title(f"{title}：rms {100 * r[t.good[ok]].std():.2f}%（好时间），{100 * r[~t.good[ok]].std():.2f}%（新增时间，灰底）", loc="left")
        ax.tick_params(labelbottom=False)
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False)
    axes[2].plot(k, t.z, color=RED, lw=0.9, label="宽 − 窄视场的超出（σ，左轴）")
    axes[2].axhline(cal["z_max"], color=RED, lw=0.6, ls=":")
    axes[2].set_ylabel("超出 (σ)")
    axes[2].set_ylim(-5, 26)
    b = axes[2].twinx()
    b.spines["right"].set_visible(True)
    b.plot(k, 100 * t.e, color=OURS, lw=0.9, label="154–258 keV 读出的本底误差（%，右轴）")
    b.set_ylabel("本底误差 (%)")
    b.set_ylim(-4, 9)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7, frameon=False, ncol=2)
    axes[2].set_title("(c) 两个监测量", loc="left")
    axes[2].set_xlabel(f"{obsid}：可用时间内的第几个 {STEP} s 格子（按时间顺序，间断处相接）")
    hot = t[t.flag & (t.z > 8)]
    exc = per_detector(obsid, hot.time.min() - STEP / 2, hot.time.max() + STEP / 2)
    for i, (band, v) in enumerate(exc.items()):
        ax = fig.add_subplot(gs[4, i])
        colour = [RED if dd in A.WIDE_DET else ("0.75" if dd == 16 else OURS) for dd in range(18)]
        ax.bar(np.arange(18), v, color=colour, width=0.8)
        ax.set_title(("(d) " if i == 0 else "") + band + ("（红：宽视场；灰：盲）" if i == 0 else ""), loc="left", fontsize=8.5)
        ax.set_xticks([0, 2, 5, 9, 13, 16])
        ax.set_xlabel("探测器编号")
        if i == 0:
            ax.set_ylabel("事件中多出的计数率 (s$^{-1}$)")
    fig.savefig(F.OUT / f"tie_crab{SUFFIX}.png", bbox_inches="tight")
    plt.close(fig)
    print("tie_crab", flush=True)


def tie_stability():
    """Every Crab observation of the tested period through the products: index and flux density at 50 keV from the
    official good time and from the usable time with the tie, and the scatter of the net light curve."""
    r = json.load(open(CRAB / "crab_products.json"))["cases"]
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.2), sharex=True)
    n = len(r["good"]["fits"])
    x = np.arange(n)
    for case, colour, dx, label in (("good", GREY, -0.15, "官方好时间"), ("usable, tied", OURS, 0.15, "可用时间 + 联动")):
        f = pd.DataFrame(r[case]["fits"])
        ks = f.exposure.sum() / 1e3
        ax[0].errorbar(x + dx, f["index"], f.index_err, fmt="o", ms=3, lw=0.8, color=colour, label=f"{label}（共 {ks:.0f} ks）")
        ax[1].errorbar(x + dx, 1e3 * f.flux50, 1e3 * f.flux50_err, fmt="o", ms=3, lw=0.8, color=colour)
        ax[2].plot(x + dx, 100 * f.lc_scatter, "o", ms=3.5, color=colour)
    ax[0].set_ylabel("光子指数")
    ax[0].legend(loc="upper right", fontsize=7.5, frameon=False, ncol=2)
    ax[0].set_title("(a) 幂律拟合（26–258 keV，用本底的协方差）", loc="left")
    ax[1].set_ylabel("50 keV 流量密度\n($10^{-3}$ ph cm$^{-2}$ s$^{-1}$ keV$^{-1}$)")
    ax[1].set_title("(b) 同一拟合给出的 50 keV 处流量密度", loc="left")
    ax[2].set_ylabel("弥散 (%)")
    ax[2].set_ylim(0, 1.2)
    ax[2].set_title("(c) 净光变（26–100 keV，128 s 一点）在泊松涨落之外的弥散", loc="left")
    ax[2].set_xticks(x, [f["obsid"] for f in r["good"]["fits"]], rotation=60, ha="right", fontsize=6.5)
    fig.savefig(F.OUT / f"tie_stability{SUFFIX}.png", bbox_inches="tight")
    plt.close(fig)
    print("tie_stability", flush=True)


FIGURES = {f.__name__: f for f in (tie_crab, tie_stability)}

if __name__ == "__main__":
    F.OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
