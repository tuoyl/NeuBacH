"""Figures of the background lines over the solar cycle (docs/plan.md 8.28), from scripts/cross_year/lines_over_time.py.

    python -I scripts/report/figures_lines.py

    lines_scale.png      positions of the lines (the energy scale) and the high voltage, 2017-2025
    lines_strength.png   strengths of the lines and of the continuum; the altitude of the orbit; the late spectra over
                         those of 2019-2020; science against blind detector
    lines_inputs.png     inputs of the trees outside the training; the blind detector's miss against the science one

Blank sky (2017-2020) is drawn as the median per quarter (error 1.25 sd / sqrt(n), at least 3 observations): single
observations scatter by 20-30% with the orbits they sample. Crab observations (2017-2025) are drawn one by one.
"""

import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from figures import GREY, OURS, ROOT, save  # noqa: E402

RED, GREEN, ORANGE, PURPLE = "#c0392b", "#2e8b57", "#d1622b", "#7b4ea3"
L = ROOT / "official" / "lines"
SCI = [i for i in range(18) if i != 16]
EDGE = 15.0 + np.arange(257) * 370.0 / 256.0
MID = 0.5 * (EDGE[:-1] + EDGE[1:])
TRAIN = (datetime(2017, 11, 1), datetime(2020, 6, 15))
REF = (datetime(2019, 1, 1), datetime(2020, 7, 1))
NOTE = "圆点：空天区每季度中位数；方块：单次 Crab 观测（都取地球遮挡时）"


def years(a):
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.axvspan(*TRAIN, color="#e8eef7", lw=0, zorder=0)


def quarters(dates, values):
    """Median per quarter, its error and the middle of the quarter; quarters with fewer than 3 observations left out."""
    d = pd.DataFrame({"date": pd.to_datetime(np.asarray(dates)), "v": np.asarray(values, float)}).dropna()
    g = d.groupby(d.date.dt.to_period("Q")).v.agg(["median", "std", "count"])
    g = g[g["count"] >= 3]
    mid = pd.DatetimeIndex([p.start_time + (p.end_time - p.start_time) / 2 for p in g.index]).to_pydatetime()
    return mid, g["median"].to_numpy(), 1.25 * g["std"].to_numpy() / np.sqrt(g["count"].to_numpy())


def both(a, dates, values, sets, color, label=None, crab_ms=4.5, open_crab=False):
    """Blank sky per quarter (circles) and Crab one by one (squares)."""
    sets = np.asarray(sets)
    x, y, e = quarters(np.asarray(dates)[sets == "blank"], np.asarray(values)[sets == "blank"])
    a.errorbar(x, y, yerr=e, fmt="o", ms=3, lw=0.7, color=color, alpha=0.75)
    k = sets == "crab"
    a.plot(np.asarray(dates)[k], np.asarray(values)[k], "s", ms=crab_ms, color=color, mfc="white" if open_crab else color, label=label)


def scale():
    t = pd.read_parquet(L / "lines.parquet")
    t = t[t.spectrum == "occ"]
    ref = t[(t.date >= REF[0]) & (t.date < REF[1])]
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 5.4), sharex=True)
    a = ax[0]
    for col, color, name in (("57+67:mu1", OURS, "67 keV（I-125）"), ("191:mu0", ORANGE, "191 keV（I-123）"), ("31:mu0", GREEN, "31 keV（混合峰）")):
        k = t[t[f"{col}_err"] < 0.6]
        both(a, k.date, 100 * (k[col] / ref[col].median() - 1), k.set, color, name)
    a.axhspan(-0.3, 0.3, color="0.88", lw=0, zorder=0)
    a.axhline(0, color="0.6", lw=0.6)
    a.set_ylim(-1.6, 1.8)
    a.set_ylabel("谱线位置相对 2019–2020（%）")
    a.set_title("(a) 谱线位置（能标）：67 和 191 keV 八年都在 ±0.4% 内；灰带 ±0.3%", fontsize=9, loc="left")
    a.text(datetime(2024, 11, 1), 1.2, "31 keV 是几条线混成的峰，\n2025 年旁边谱形变了 20%，不作能标", fontsize=6.5, color=GREEN, ha="right", va="center")
    a.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower left")
    a.text(0.995, 0.98, NOTE, transform=a.transAxes, fontsize=6.5, color="0.4", ha="right", va="top")
    a = ax[1]
    for s, mk in (("blank", "o"), ("crab", "s")):
        k = t[t.set == s]
        a.plot(k.date, k.hv, mk, ms=2.6 if s == "blank" else 4, color=GREY, label="科学探测器（中位数）" if s == "crab" else None)
        a.plot(k.date, k.hv_blind, mk, ms=2.6 if s == "blank" else 4, color=ORANGE, label="盲探测器" if s == "crab" else None)
    a.set_ylabel("高压读数（V）")
    a.set_title("(b) 光电倍增管高压：八年里绝对值逐步减小约 2–3%，而谱线位置不动 → 增益靠调高压维持", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7.5)
    for x in ax:
        years(x)
    ax[0].text(TRAIN[0], 1.75, " 训练期", fontsize=7.5, color="#5a7bb0", va="top")
    save(fig, "lines_scale")


def strength():
    t = pd.read_parquet(L / "lines.parquet")
    t = t[t.spectrum == "occ"]
    b = pd.read_parquet(L / "blind_ratio.parquet")
    o = pd.read_parquet(L / "orbit.parquet")
    ref = t[(t.date >= REF[0]) & (t.date < REF[1])]
    bref = b[(b.date >= REF[0]) & (b.date < REF[1])]
    fig = plt.figure(figsize=(7.6, 10.2))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 0.5, 1, 1])
    # (a) strengths of the components
    a = fig.add_subplot(gs[0, :])
    for col, color, name in (("57+67:rate1", OURS, "67 keV 线（I-125，半衰期 59 天）"), ("191:rate0", ORANGE, "191 keV 线（I-123，半衰期 13 小时）"),
                             ("57+67:rate0", GREEN, "57 keV 成分")):
        both(a, t.date, t[col] / ref[col].median(), t.set, color, name)
    both(a, b.date, b["sci 80-150"] / bref["sci 80-150"].median(), b.set, "0.3", "连续谱 80–150 keV", open_crab=True)
    a.axhline(1, color="0.6", lw=0.6)
    a.set_ylim(0.4, 1.3)
    a.set_ylabel("相对 2019–2020")
    a.set_title("(a) 本底各成分的强度（地球遮挡时，科学探测器之和）：活化线 2025 年降一半，连续谱降三成", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    a.text(0.995, 0.98, NOTE, transform=a.transAxes, fontsize=6.5, color="0.4", ha="right", va="top")
    years(a)
    # (a') altitude of the orbit
    a2 = fig.add_subplot(gs[1, :])
    k = o.set == "blank"
    a2.plot(o.date[k], o.alt_km[k], "o", ms=1.8, color=GREY, alpha=0.5)
    c = o[o.set == "crab"]
    a2.errorbar(c.date, c.alt_km, yerr=[c.alt_km - c.alt_lo, c.alt_hi - c.alt_km], fmt="s", ms=4, lw=0.7, color=PURPLE)
    a2.set_ylabel("轨道高度（km）")
    a2.set_ylim(490, 560)
    a2.set_title("(a′) 轨道高度：2022 年后掉了约 40 km（竖线 5%–95%）→ 过 SAA 时遇到的质子少，活化少", fontsize=9, loc="left")
    years(a2)
    a2.set_xlim(a.get_xlim())
    # (b) late spectra over those of 2019-2020
    a = fig.add_subplot(gs[2, :])
    z = np.load(L / "spectra_crab.npz")
    dates = np.array([datetime(2012, 1, 1) + pd.Timedelta(seconds=float(x)) for x in z["t0"]])
    use = np.array([z["live_occ"][i][SCI].mean() > 3000 for i in range(len(dates))])
    rate = lambda i: z["occ"][i][SCI].sum(0) / z["live_occ"][i][SCI].sum()  # noqa: E731
    base = np.mean([rate(i) for i in np.flatnonzero(use & (dates >= REF[0]) & (dates < REF[1]))], axis=0)
    norm = (MID > 90) & (MID < 150)
    for i, color in zip(np.flatnonzero(use & (dates >= datetime(2022, 1, 1))), ("#8fb3dc", OURS, "#0b2e5a", RED)):
        q = rate(i) / base
        q = q / q[norm].mean()
        k = (MID > 24) & (MID < 260)
        sm = np.convolve(q, np.ones(3) / 3, mode="same")
        a.plot(MID[k], 100 * (sm[k] - 1), color=color, lw=1.1, label=f"{dates[i]:%Y-%m}")
    for e, n in ((31, "31"), (39.9, "40"), (57.5, "57"), (67.3, "67"), (191, "191")):
        a.axvline(e, color="0.8", lw=0.6)
        a.text(e, 23, n, ha="center", fontsize=7, color="0.5")
    a.axhline(0, color="0.6", lw=0.6)
    a.set_xscale("log")
    a.set_xticks([30, 50, 100, 200])
    a.set_xticklabels(["30", "50", "100", "200"])
    a.minorticks_off()
    a.set_ylim(-30, 25)
    a.set_xlabel("能量（keV）")
    a.set_ylabel("谱形变化（%）")
    a.set_title("(b) Crab 观测的遮挡谱 ÷ 2019–2020 年的平均，在 90–150 keV 归一：谱形在变，谱线处变得最多", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower left")
    # (c) science and blind detector, (d) their ratio
    a = fig.add_subplot(gs[3, 0])
    for band, color in (("26-50", OURS), ("80-150", ORANGE)):
        both(a, b.date, b[f"sci {band}"] / bref[f"sci {band}"].median(), b.set, color, f"科学探测器 {band} keV", crab_ms=4)
        both(a, b.date, b[f"blind {band}"] / bref[f"blind {band}"].median(), b.set, color, f"盲探测器 {band} keV（空心）", crab_ms=4, open_crab=True)
    a.axhline(1, color="0.6", lw=0.6)
    a.set_ylim(0.45, 1.35)
    a.set_ylabel("相对 2019–2020")
    a.set_title("(c) 两种探测器的本底一起降", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=6.3, loc="lower left")
    years(a)
    a.xaxis.set_major_locator(mdates.YearLocator(2))
    a = fig.add_subplot(gs[3, 1])
    for band, color in (("26-50", OURS), ("50-80", GREEN), ("80-150", ORANGE), ("150-250", "0.3")):
        both(a, b.date, b[f"ratio {band}"] / bref[f"ratio {band}"].median(), b.set, color, f"{band} keV", crab_ms=4)
    a.axhline(1, color="0.6", lw=0.6)
    a.set_ylim(0.9, 1.12)
    a.set_ylabel("科学 ÷ 盲，相对 2019–2020")
    a.set_title("(d) 两者之比：本底降 40% 时只变 3%–6%", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    years(a)
    a.xaxis.set_major_locator(mdates.YearLocator(2))
    save(fig, "lines_strength")


def inputs():
    r = pd.read_parquet(L / "inputs_range.parquet")
    m = pd.read_parquet(L / "blind_miss.parquet")
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
    a = ax[0]
    for feat, color, name in (("blind_30-50_s256", OURS, "盲探测器 30–50 keV"), ("blind_50-80_s256", GREEN, "盲探测器 50–80 keV"),
                              ("self_csi_s256", ORANGE, "CsI 事例"), ("self_short_s256", "0.35", "短脉冲事例"), ("alt", PURPLE, "轨道高度")):
        k = r[r.feature == feat].sort_values("date")
        a.plot(k.date, 100 * k.below, "o-", ms=3, lw=0.9, color=color, label=name)
    a.set_ylabel("低于训练期 0.5% 分位的秒数（%）")
    a.set_title("(a) 树模型的输入跑出训练范围（Crab 观测）", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=7)
    years(a)
    a = ax[1]
    b = m[m.set == "blank"]
    a.plot(100 * b.blind_lo, 100 * b.sci_lo, "o", ms=2.5, color=GREY, alpha=0.6, label=f"空天区，交叉预言（{len(b)} 次，相关 {np.corrcoef(b.blind_lo, b.sci_lo)[0, 1]:.2f}）")
    c = m[m.set == "crab"]
    early = c.date < datetime(2023, 1, 1)
    a.plot(100 * c.blind_lo[early], 100 * c.sci_lo[early], "s", ms=4, color=OURS, label="Crab 观测，2019–2022")
    a.plot(100 * c.blind_lo[~early], 100 * c.sci_lo[~early], "s", ms=5, color=RED, label="Crab 观测，2023–2025")
    for _, q in c[~early].iterrows():
        a.annotate(f"{q.date:%Y}", (100 * q.blind_lo, 100 * q.sci_lo), fontsize=7, color=RED, xytext=(4, -9), textcoords="offset points")
    lim = (-17, 8)
    a.plot(lim, lim, color="0.6", lw=0.6, ls="--")
    a.axhline(0, color="0.8", lw=0.5)
    a.axvline(0, color="0.8", lw=0.5)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("盲探测器：实测 / 预言 − 1（%）")
    a.set_ylabel("科学探测器：实测 / 预言 − 1（%）")
    a.set_title("(b) 遮挡时 26–100 keV：训练期不相关，2024–25 同偏", fontsize=9, loc="left")
    a.legend(frameon=False, fontsize=6.5, loc="upper left")
    save(fig, "lines_inputs")


if __name__ == "__main__":
    scale()
    strength()
    inputs()
