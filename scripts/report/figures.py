"""Figures of the status report (out/report/figs). Run from the repository root:

    python -I scripts/report/figures.py [name ...]

Without names every figure is drawn. Inputs are the outputs of the scripts in
scripts/cross_year (paths below); nothing is fitted here.
"""

import os
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.models import nuisance as N  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"], "axes.unicode_minus": False, "font.size": 9,
                     "axes.titlesize": 9.5, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 220})
ROOT = Path("D:/NeuBacH")
Y3 = ROOT / "y123"
# NEUBACH_SET=r: the retrained models (docs/plan.md 8.25); figures are then written with the suffix _r
RETRAINED = os.environ.get("NEUBACH_SET", "") == "r"
MODEL_ROOT = ROOT / ("y123r" if RETRAINED else "y123")
CRAB = ROOT / ("crab_r" if RETRAINED else "crab")
SUFFIX = "_r" if RETRAINED else ""
OUT = Path("out/report/figs")
EPOCH = pd.Timestamp("2012-01-01")
kev = D.pi_to_kev(D.SPEC_EDGES)
mid, width = 0.5 * (kev[:-1] + kev[1:]), np.diff(kev)
LO, HI = kev[1:] <= 102.5, kev[:-1] >= 102.5
S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
P = [f"p_{i:02d}" for i in range(D.N_SPEC)]
OURS, OFF, GREY = "#1f5fa8", "#d1622b", "0.45"
TRAIN_FROM, TRAIN_UNTIL = 184222860, 247283129


def date(t):
    return EPOCH + pd.to_timedelta(np.asarray(t, float), unit="s")


def energy_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([30, 40, 50, 70, 100, 150, 200, 250])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("能量 (keV)")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}{SUFFIX}.png")
    plt.close(fig)
    print(name, flush=True)


def disp(o, p):
    r = intrinsic_dispersion((o - p) / p, np.sqrt(np.maximum(p, 1.0)) / p)
    return 100 * r.bias, 100 * r.sigma_sys


def pred3():
    return pd.read_parquet(Y3 / "cross_live" / "test_predictions.parquet")


# ---------------------------------------------------------------------------------------------

def lightcurve(obsid="P0202041138", step=32):
    """Observed and predicted count rate of one blank-sky observation of the test year."""
    g = pred3()
    g = g[(g.obsid == obsid) & g.mask_wide].sort_values("time")
    o, p = g[np.array(S)[LO]].sum(axis=1).to_numpy(float), g[np.array(P)[LO]].sum(axis=1).to_numpy(float)
    t0 = g.time.min()
    k = ((g.time - t0) // step).to_numpy()
    b = pd.DataFrame({"k": k, "o": o, "p": p, "live": g.live.to_numpy(), "good": g.mask_good.to_numpy(), "t": (g.time - t0).to_numpy() / 3600})
    b = b.groupby("k").agg(o=("o", "sum"), p=("p", "sum"), live=("live", "sum"), good=("good", "mean"), t=("t", "mean"), n=("o", "size"))
    b = b[b.n >= step // 2]
    seg = np.cumsum(np.r_[0, np.diff(b.index.to_numpy()) > 1])
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.8), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.2]})
    ax[0].errorbar(b.t, b.o / b.live, yerr=np.sqrt(b.o) / b.live, fmt=".", ms=2.5, lw=0.5, color=GREY, label=f"实测（{step} s 一点）")
    for s in np.unique(seg):
        m = seg == s
        ax[0].plot(b.t[m], (b.p / b.live)[m], color=OURS, lw=1.3, label="模型预言" if s == 0 else None)
        ax[1].errorbar(b.t[m], ((b.o - b.p) / b.live)[m], yerr=(np.sqrt(b.o) / b.live)[m], fmt=".", ms=2.5, lw=0.45, color=OURS)
    ax[1].set_ylim(-24, 24)
    for a in ax:
        lo, hi = a.get_ylim()
        a.fill_between(b.t, lo, hi, where=(b.good.to_numpy() > 0.5), color="#e6efe0", step="mid", lw=0, zorder=0)
        a.set_ylim(lo, hi)
    ax[0].set_ylabel("26–100 keV 计数率\n(counts/s，17 个探测器)")
    ax[0].legend(loc="upper right", ncol=2)
    ax[0].set_title(f"空天区观测 {obsid}（检验年，模型没见过）；浅绿色为官方判据下的好时段", loc="left")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_ylabel("实测 − 模型\n(counts/s)")
    ax[1].set_xlabel("观测开始后的时间 (小时)")
    save(fig, "lightcurve")


def spectrum(obsid="P0202041138"):
    info, obs, prd = SP.observation_counts(pred3())
    i = list(info.index).index(obsid)
    expo = info.exposure.iloc[i]
    model = N.load(Y3 / "models_live" / "error_model.npz")
    sig = np.sqrt(np.diag(model.covariance))
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
    ax[0].errorbar(mid, obs[i] / expo / width, yerr=np.sqrt(obs[i]) / expo / width, fmt="o", ms=2.5, lw=0.8, color="k", label="实测")
    ax[0].step(kev, np.r_[prd[i], prd[i][-1]] / expo / np.r_[width, width[-1]], where="post", color=OURS, lw=1.2, label="模型预言")
    ax[0].set_yscale("log")
    ax[0].set_ylabel("counts / s / keV")
    ax[0].legend()
    ax[0].set_title(f"{obsid}：好时间 {expo / 1e3:.1f} ks 的本底能谱（39 道，17 个探测器之和）", loc="left")
    d = (obs[i] - prd[i]) / np.sqrt(obs[i] + (sig * prd[i]) ** 2)
    ax[1].errorbar(mid, d, yerr=1.0, fmt="o", ms=2.5, lw=0.8, color="k")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_ylabel("(实测 − 模型) / σ")
    ax[1].set_ylim(-4.5, 4.5)
    ax[1].text(0.99, 0.93, f"χ² = {(d ** 2).sum():.0f}（{len(d)} 道）；σ：实测的泊松误差与误差模型给出的本底误差合成", transform=ax[1].transAxes, ha="right", va="top", fontsize=7.5)
    energy_axis(ax[1])
    save(fig, "spectrum")


def level():
    """Residual of every test observation in two bands against the date."""
    info, obs, prd = SP.observation_counts(pred3())
    d = date(info.start.to_numpy())
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 4.4), sharey="row", gridspec_kw={"width_ratios": [3.4, 1]})
    for row, (name, m) in zip(ax, (("26–100 keV", LO), ("100–258 keV", HI))):
        o, p = obs[:, m].sum(1), prd[:, m].sum(1)
        r, e = 100 * (o - p) / p, 100 * np.sqrt(p) / p
        bias, sys_ = disp(o, p)
        row[0].errorbar(d, r, yerr=e, fmt="o", ms=3, lw=0.8, color=OURS)
        row[0].axhline(0, color="k", lw=0.6)
        row[0].axhspan(bias - sys_, bias + sys_, color=OURS, alpha=0.12, lw=0)
        row[0].set_ylabel(f"{name}\n残差 (%)")
        row[0].set_ylim(-5, 6.5)
        row[0].text(0.01, 0.96, f"偏差 {bias:+.2f}%，扣除泊松涨落后的弥散 {sys_:.2f}%", transform=row[0].transAxes, va="top", fontsize=8.5)
        row[1].hist(r, bins=np.arange(-5, 6.51, 0.5), orientation="horizontal", color=OURS, alpha=0.7)
        row[1].axhline(0, color="k", lw=0.6)
        row[1].set_xlabel("观测数")
    ax[0, 0].set_title("检验年（2019-11 至 2020-06）64 次空天区观测，每点一次观测；模型只用此前两年的数据训练", loc="left")
    ax[1, 0].set_xlabel("观测日期")
    save(fig, "level")


def bins():
    t = pd.read_csv(Y3 / "cross_live" / "bin_metrics.csv")
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.2), sharex=True)
    e = np.r_[t.e_lo, t.e_hi.iloc[-1]]
    ax[0].step(e, 100 * np.r_[t.obs_bias, t.obs_bias.iloc[-1]], where="post", color=OURS)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("偏差 (%)")
    ax[0].set_ylim(-2.5, 2.5)
    ax[0].set_title("检验年 64 次观测，逐能道：平均偏差，和逐观测的系统误差（扣除泊松涨落）", loc="left")
    ax[1].fill_between(e, 100 * np.r_[t.obs_sys_lo, t.obs_sys_lo.iloc[-1]], 100 * np.r_[t.obs_sys_hi, t.obs_sys_hi.iloc[-1]], step="post",
                       color=OURS, alpha=0.2, lw=0)
    ax[1].step(e, 100 * np.r_[t.obs_sys, t.obs_sys.iloc[-1]], where="post", color=OURS)
    ax[1].set_ylabel("系统误差 (%)")
    ax[1].set_ylim(0, 3)
    for x, name in ((67.3, "I-125 等\n67 keV"), (191, "191 keV"), (31, "31 keV")):
        ax[1].annotate(name, (x, 2.45), ha="center", fontsize=7.5, color="0.35")
    energy_axis(ax[1])
    save(fig, "bins")


def official():
    """The official model and ours on the same held-out observations of the first year."""
    comp = ROOT / "official" / "compare"
    summ = json.load(open(comp / "official_summary.json"))
    z = np.load(comp / "official_observation.npz", allow_pickle=True)
    obs, ours, off, var = z["obs"], z["ours"], z["official"], z["official_var"]
    d = date(z["start"])
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1])
    a = fig.add_subplot(gs[0, :])
    o = obs[:, LO].sum(1)
    for name, p, c, dx in (("官方模型（按 hebkgmap 算法）", off, OFF, 0.6), ("本模型", ours, OURS, -0.6)):
        q = p[:, LO].sum(1)
        b, s = disp(o, q)
        a.errorbar(d + pd.Timedelta(days=dx), 100 * (o - q) / q, yerr=100 * np.sqrt(q) / q, fmt="o", ms=3, lw=0.7, color=c,
                   label=f"{name}：偏差 {b:+.2f}%，弥散 {s:.2f}%")
    a.axhline(0, color="k", lw=0.6)
    a.set_ylabel("26–100 keV 残差 (%)")
    a.set_title(f"(a) 同一批 {len(o)} 次留出的空天区观测，逐观测残差（误差棒只含实测计数的泊松误差）", loc="left")
    a.set_ylim(-5.5, 6.5)
    a.legend(loc="upper left", ncol=2)
    # scatter against exposure
    b = fig.add_subplot(gs[1, 0])
    units = [u for u in ("1 ks", "2 ks", "4 ks", "observation") if u in summ and (u == "observation" or summ[u]["pieces"] >= 8)]
    x = np.arange(len(units))
    series = (("ours", "本模型", OURS), ("ours_level", "本模型，水平取自同一谱的 150–258 keV", "#8fb3dc"), ("official", "官方模型", OFF),
              ("official_intrinsic", "官方模型，扣除其自身的统计误差", "#e9b28f"))
    for k, (key, label, c) in enumerate(series):
        v = np.array([summ[u]["26-100 keV"][key] for u in units])
        b.bar(x + 0.2 * (k - 1.5), v[:, 1], 0.19, yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], color=c, label=label, error_kw={"lw": 0.7})
    published = {"1 ks": 3.6, "2 ks": 2.6, "4 ks": 2.0}
    px = [i + 0.1 for i, u in enumerate(units) if u in published]
    b.plot(px, [published[u] for u in units if u in published], "k_", ms=14, mew=1.5, label="官方模型的发表值（Liao et al. 2020）")
    b.set_xticks(x, [f"{u}\n({summ[u]['pieces']} 组)" if u != "observation" else
                     f"整次观测\n(中位 {summ['observation']['exposure_median'] / 1e3:.1f} ks)" for u in units])
    b.set_ylabel("26–100 keV 系统误差 (%)")
    b.set_title("(b) 按曝光分组", loc="left")
    b.legend(fontsize=6.3, loc="upper right")
    b.set_ylim(0, 5.2)
    c = fig.add_subplot(gs[1, 1])
    for key, label, col in (("ours", "本模型", OURS), ("official", "官方模型", OFF), ("official_intrinsic", "官方模型，扣除其自身的统计误差", "#e9b28f")):
        v = np.array([summ["observation"][band][key] for band in ("26-100 keV", "100-150 keV", "150-258 keV")])
        c.errorbar([0, 1, 2], v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt="o-", ms=3.5, lw=1, color=col, label=label)
    v = np.array([summ["observation"][band]["ours_level"] for band in ("26-100 keV", "100-150 keV")])
    c.errorbar([0.06, 1.06], v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt="o--", ms=3.5, lw=1, color="#8fb3dc", label="本模型，水平取自 150–258 keV")
    c.set_xticks([0, 1, 2], ["26–100", "100–150", "150–258 keV"])
    c.set_ylabel("逐观测系统误差 (%)")
    c.set_ylim(0, None)
    c.set_title("(c) 三个能段，整次观测", loc="left")
    c.legend(fontsize=6.3)
    c.set_xlim(-0.3, 2.3)
    c.set_ylim(0, 3.9)
    per = {k: np.array(v) for k, v in summ["observation"]["bins"].items()}
    for col, (idx, title, ylab) in enumerate(((1, "(d) 逐能道系统误差，整次观测", "系统误差 (%)"), (0, "(e) 逐能道平均偏差", "偏差 (%)"))):
        e = fig.add_subplot(gs[2, col])
        for key, label, colr in (("ours", "本模型", OURS), ("official", "官方模型", OFF)):
            e.step(kev, np.r_[per[key][:, idx], per[key][-1, idx]], where="post", color=colr, label=label)
        if idx == 0:
            e.axhline(0, color="k", lw=0.6)
        else:
            e.set_ylim(0, None)
        e.set_ylabel(ylab)
        e.set_title(title, loc="left")
        e.legend(fontsize=7)
        energy_axis(e)
    save(fig, "official")


def error_model():
    z = np.load("out/report/error_arrays.npz")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9))
    x = np.linspace(0, 160, 400)
    bins_ = np.arange(0, 161, 8)
    ax[0].hist(np.clip(z["chi2_counting"], 0, 159), bins=bins_, color=GREY, alpha=0.6, density=True, label="只用泊松误差")
    ax[0].hist(z["chi2_covariance"], bins=bins_, color=OURS, alpha=0.7, density=True, label="加本底协方差")
    ax[0].plot(x, stats.chi2(39).pdf(x), "k", lw=1, label="χ²(39) 分布")
    ax[0].set_xlabel("整谱 χ²（39 道）")
    ax[0].set_ylabel("概率密度")
    ax[0].set_title("(a) 空天区能谱对预言本底", loc="left")
    ax[0].legend(fontsize=7)
    u = np.linspace(-6, 6, 300)
    for a, flux, title in ((ax[1], "0", "(b) 没有源时拟合出的“源”"), (ax[2], "10", "(c) 注入 10 mCrab 的幂律源")):
        pc, pv = z[f"counting_{flux}"][:, 0], z[f"covariance_{flux}"][:, 0]
        b = np.arange(-6, 6.01, 0.5)
        a.hist(np.clip(pc, -5.99, 5.99), bins=b, color=GREY, alpha=0.6, density=True, label=f"只用泊松误差：均方根 {pc.std():.1f}")
        a.hist(np.clip(pv, -5.99, 5.99), bins=b, color=OURS, alpha=0.7, density=True, label=f"加本底协方差：均方根 {pv.std():.2f}")
        a.plot(u, stats.norm.pdf(u), "k", lw=1)
        a.set_xlabel("（拟合流量 − 真值）/ 标称误差")
        a.set_title(title, loc="left")
        a.legend(fontsize=6.5, loc="upper left")
        a.set_ylim(0, 0.62)
    save(fig, "error_model")


def crab():
    from neubach.products import background as PB
    from neubach.products import response as R

    t = pd.read_csv("out/crab/crab_fit.csv")
    t = t[t.period.isin(["trained", "tested"])].reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(t))
    for kind, c, dx, label in (("counting", GREY, -0.13, "只用泊松误差"), ("covariance", OURS, 0.13, "加本底协方差")):
        g, e = t[f"index 26-258 keV {kind}"], t[f"index_err 26-258 keV {kind}"]
        w = 1 / e ** 2
        m = (w * g).sum() / w.sum()
        ratio = np.sqrt(((g - m) ** 2 * w).sum() / (len(g) - 1))
        ax[0].errorbar(x + dx, g, yerr=e, fmt="o", ms=3, lw=0.9, capsize=1.5, color=c, label=f"{label}：弥散 / 标称误差 = {ratio:.1f}")
    ax[0].axhline(2.11, color="k", lw=0.7, ls="--", label="HE 有效面积定标所用的值 2.11")
    ax[0].axvline((t.period == "trained").sum() - 0.5, color="0.6", lw=0.8, ls=":")
    ax[0].set_xticks(x, t.date, rotation=60, ha="right", fontsize=6.5)
    ax[0].set_ylabel("光子指数（26–258 keV 单一幂律）")
    ax[0].set_ylim(2.085, 2.135)
    ax[0].set_title("(a) Crab 逐观测的幂律指数", loc="left")
    ax[0].legend(fontsize=6.8, loc="upper left")
    ax[0].text(0.99, 0.03, "虚线左：训练期内；右：训练后一年", transform=ax[0].transAxes, ha="right", fontsize=7, color="0.35")
    ratios, show = [], kev[1:] <= 154
    for obsid in t.obsid:
        p = PB.read(Path("D:/NeuBacH/crab/products") / f"{obsid}_he_bkg.pha")
        model = p["exposure"] * (R.powerlaw(p["energy"], 8.76, 2.11) @ p["response"])
        net = p["observed"] - p["background"]
        k = net[LO].sum() / model[LO].sum()
        ratios.append(net / (k * model))
        ax[1].plot(mid[show], ratios[-1][show], color="0.6", lw=0.6, alpha=0.7)
    ax[1].plot(mid[show], np.median(ratios, axis=0)[show], color=OURS, lw=1.6, label="各观测的中位")
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].set_ylim(0.9, 1.1)
    ax[1].set_ylabel("扣本底后的 Crab 谱 / 定标幂律")
    ax[1].set_title("(b) 净谱与定标谱之比（归一到 26–100 keV）", loc="left")
    ax[1].legend(fontsize=7)
    energy_axis(ax[1])
    ax[1].set_xticks([30, 40, 50, 70, 100, 150])
    save(fig, "crab")


def validity():
    """Crab spectra against their mean, by date: where the model holds without retraining."""
    t = pd.read_csv("out/crab/crab_stability.csv")
    d = pd.to_datetime(t.date)
    fig, ax = plt.subplots(1, 1, figsize=(7.4, 3.2))
    ax.axvspan(date(TRAIN_FROM), date(TRAIN_UNTIL), color="#dfe9f5", lw=0, label="训练用的空天区数据（两年）")
    ax.axvspan(date(TRAIN_UNTIL), date(TRAIN_UNTIL + 365 * 86400), color="#e6efe0", lw=0, label="用空天区检验过的一年")
    ax.semilogy(d, t.chi2, "o", color=OURS, ms=4, label="用本模型本底：加本底协方差的 χ²")
    ax.semilogy(d, t["chi2 counting only"], "s", color=GREY, ms=3, mfc="none", label="同上，只用泊松误差")
    ax.axhline(37, color="k", lw=0.7, ls="--")
    ax.text(pd.Timestamp("2025-03-01"), 31, "期望值 37", fontsize=7.5, ha="right", va="top")
    ax.set_ylabel("Crab 净谱相对平均谱的 χ²\n（37 个自由度）")
    ax.set_xlabel("Crab 观测日期")
    ax.set_title("同一个模型（训练到 2019-11，此后不重训）用到各年的 Crab 观测上", loc="left")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.set_ylim(8, 1e5)
    save(fig, "validity")


def coverage():
    """What is in hand along the mission, and what is missing."""
    df = pd.read_parquet(Y3 / "table.parquet", columns=["time", "obsid", "mask_good", "pm"])
    g = df.groupby("obsid").agg(a=("time", "min"), b=("time", "max"), good=("mask_good", "sum"))
    crab_t = pd.to_datetime(pd.read_csv("out/crab/crab_fit.csv").date)
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 3.6), gridspec_kw={"height_ratios": [1, 1.25]})
    a = ax[0]
    a.axvspan(pd.Timestamp("2017-06-15"), pd.Timestamp("2026-11-01"), ymin=0.55, ymax=0.9, color="0.9", lw=0)
    a.vlines(date(g.a.to_numpy()), 0.55, 0.9, color=OURS, lw=0.5)
    a.vlines(crab_t, 0.12, 0.42, color=OFF, lw=1.0)
    a.set_ylim(0, 1)
    a.set_yticks([0.27, 0.72], ["Crab（24 次）", "空天区（297 次）"])
    a.set_xlim(pd.Timestamp("2017-04-01"), pd.Timestamp("2026-12-01"))
    a.set_title("(a) 目前手里的数据在整个任务期间的位置（每条竖线一次观测）", loc="left")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    # one month in detail: seconds with any HE record
    b = ax[1]
    t0, t1 = pd.Timestamp("2019-12-01"), pd.Timestamp("2020-01-01")
    s0, s1 = (t0 - EPOCH).total_seconds(), (t1 - EPOCH).total_seconds()
    m = (df.time >= s0) & (df.time < s1)
    hours = np.floor((df.time[m] - s0) / 3600).astype(int)
    frac = np.bincount(hours, minlength=int((s1 - s0) / 3600)) / 3600.0
    good = np.bincount(hours, weights=df.mask_good[m].astype(float), minlength=len(frac)) / 3600.0
    hx = t0 + pd.to_timedelta(np.arange(len(frac)), unit="h")
    b.fill_between(hx, 0, frac, step="post", color=OURS, alpha=0.35, lw=0, label="有 HE 记录（事例、粒子监测器、工程参数）")
    b.fill_between(hx, 0, good, step="post", color=OURS, lw=0, label="其中的好时段")
    b.set_ylim(0, 1.05)
    b.set_ylabel("每小时内的占比")
    total = (df.time.max() - df.time.min())
    b.set_title(f"(b) 放大一个月（2019-12）：三年里有记录的时间只占 {100 * len(df) / total:.1f}%，其余时间的粒子剂量未知", loc="left")
    b.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.4, 1.0))
    b.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1, 6, 11, 16, 21, 26]))
    b.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
    b.set_xlim(t0, t1)
    save(fig, "coverage")


def physics():
    """Background level against the dose in the SAA, and the I-125 line excess, over three years."""
    t = pd.read_csv(Y3 / "physics_obs.csv").sort_values("day")
    t = t[t.sci_cont > -0.10]
    d = pd.Timestamp("2017-06-15") + pd.to_timedelta(t.day, unit="D")
    roll = lambda x: pd.Series(x).rolling(9, center=True, min_periods=3).median().to_numpy()  # noqa: E731
    fig, ax = plt.subplots(2, 1, figsize=(7.4, 4.3), sharex=True)
    ax[0].plot(d, 100 * t.sci_cont, ".", ms=3, color="0.7")
    ax[0].plot(d, roll(100 * t.sci_cont.to_numpy()), color=OURS, lw=1.5, label="26–100 keV 连续谱相对第一年参考的超出（左轴）")
    ax[0].set_ylabel("本底超出 (%)")
    ax[0].set_ylim(-8, 14)
    a2 = ax[0].twinx()
    a2.spines["right"].set_visible(True)
    a2.plot(d, 100 * (t.g30 - 1), color=OFF, lw=1.3, label="SAA 内粒子监测器剂量，30 天平均（右轴）")
    a2.set_ylabel("剂量相对第一年 (%)")
    a2.set_ylim(-12, 21)
    h1, l1 = ax[0].get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5)
    ax[0].set_title("(a) 全谱的慢变跟着 SAA 内的剂量走", loc="left")
    line = 100 * (t.sci_K - t.sci_cont)
    ax[1].plot(d, line, ".", ms=3, color="0.7")
    ax[1].plot(d, roll(line.to_numpy()), color=OURS, lw=1.5, label="64–73 keV 相对连续谱的额外超出")
    ax[1].set_ylabel("谱线超出 (%)")
    ax[1].set_ylim(-6, 8)
    ax[1].legend(loc="lower right", fontsize=7.5)
    ax[1].set_title("(b) I-125（半衰期 59.4 天）谱线：第一年积累，之后饱和", loc="left")
    ax[1].set_xlabel("观测日期")
    save(fig, "physics")


def learning():
    r = json.load(open(Y3 / "data_amount.json"))
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0))
    cols = {"26-100 keV": OURS, "100-258 keV": OFF, "64-73 keV": "#4a9d5b"}
    names = {"26-100 keV": "26–100 keV", "100-258 keV": "100–258 keV", "64-73 keV": "64–73 keV（I-125 线）"}
    a = ax[0]
    for target, c in cols.items():
        m = sorted(int(k) for k in r["A"])
        v = np.array([[r["A"][str(k)][target][q] for q in ("sys", "lo", "hi", "bias")] for k in m])
        a.errorbar(m, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", ms=3.5, lw=1, color=c, label=names[target])
    a.set_xscale("log")
    a.set_xticks([3, 6, 12, 24], ["3", "6", "12", "24"])
    a.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("训练数据的时间跨度（月）")
    a.set_ylabel("逐观测系统误差 (%)")
    a.set_title("(a) 训练期长度\n（预言之后一年）", loc="left")
    a.set_ylim(0, None)
    b = ax[1]
    for target, c in cols.items():
        k = sorted(int(x) for x in r["B"][target])
        v = np.array([[r["B"][target][str(x)][q] for q in ("sys", "bias")] for x in k])
        xs = np.array(k) * 6 + 3
        b.plot(xs, v[:, 0], "o-", ms=3.5, lw=1, color=c)
        b.plot(xs, np.abs(v[:, 1]), "s--", ms=3, lw=0.8, color=c, mfc="none")
    b.plot([], [], "o-", color="0.3", ms=3.5, lw=1, label="系统误差")
    b.plot([], [], "s--", color="0.3", ms=3, lw=0.8, mfc="none", label="|偏差|")
    b.set_xticks([3, 9, 15, 21], ["0–6", "6–12", "12–18", "18–24"])
    b.set_xlabel("距训练结束的时间（月）")
    b.set_title("(b) 外推距离\n（只用第一年训练）", loc="left")
    b.set_ylim(0, None)
    b.legend(fontsize=6.5)
    c_ = ax[2]
    for target, c in cols.items():
        k = sorted((float(x) for x in r["C"]))
        v = np.array([[r["C"][str(x)][target][q] for q in ("sys", "lo", "hi")] for x in k])
        c_.errorbar([100 * x for x in k], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", ms=3.5, lw=1, color=c, label=names[target])
    c_.set_xlabel("训练用的空天区观测占比 (%)")
    c_.set_xticks([25, 50, 100])
    c_.set_title("(c) 同期内插\n（留出的观测前后都有训练数据）", loc="left")
    c_.set_ylim(0, 4.2)
    c_.legend(fontsize=6.5, loc="upper right")
    save(fig, "learning")


FIGURES = {f.__name__: f for f in (lightcurve, spectrum, level, bins, official, error_model, crab, validity, coverage, physics, learning)}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGURES):
        FIGURES[name]()
