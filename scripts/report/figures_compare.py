"""Figures of the direct comparison with the official model and of the usable time (out/report/figs).

    python -I scripts/report/figures_compare.py [name ...]

Inputs: scripts/cross_year/official_bkg.py, official_lc.py, good_time.py, crab_exposure.py, crab_official.py
(outputs under D:/NeuBacH/official). Nothing is fitted here.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import figures as F  # noqa: E402
from figures import GREY, OFF, OURS, ROOT, energy_axis, kev, mid, save, width  # noqa: E402

DIRECT = ROOT / "official" / "direct"
COMPARE = ROOT / "official" / "compare"
NB = len(mid)


def step(ax, y, **kw):
    ax.step(kev, np.r_[y, y[-1]], where="post", **kw)


def held_out():
    z = np.load(COMPARE / "official_observation.npz", allow_pickle=True)
    order = np.argsort(-z["exposure"])
    out = {k: z[k][order] for k in ("obs", "ours", "official", "official_var", "official_stat", "official_sys", "exposure", "obsid", "start")}
    # error of each background as its own file states it: hebkgmap's STAT_ERR (statistical and its systematic
    # term, official_bkg.official_error); ours, the error model of the products (per bin, without the covariance)
    rel = np.sqrt(np.diag(F.N.load(ROOT / "y123" / "models_live" / "error_model.npz").covariance))
    out["err_ours"] = rel[None, :] * out["ours"]
    out["err_official"] = np.hypot(out["official_stat"], out["official_sys"])
    return out


def examples(z, n=6):
    """Every sixth of the observations sorted by exposure: chosen without looking at the result."""
    return list(range(0, len(z["obsid"]), 6))[:n]


def delchi(obs, model, err):
    """(data - model) / error as XSPEC draws it with a background file: Poisson error of the data and the
    error of the background in quadrature."""
    return (obs - model) / np.sqrt(obs + err ** 2)


def spectrum_pair(top, bot, z, i, label=True):
    """``plot ldata delchi``: the spectrum on a logarithmic axis, and (data - model) / error below."""
    obs, ours, off, expo = z["obs"][i], z["ours"][i], z["official"][i], z["exposure"][i]
    rate = lambda c: c / expo / width  # noqa: E731
    top.errorbar(mid, rate(obs), xerr=width / 2, yerr=rate(np.sqrt(obs)), fmt="k.", ms=1.5, lw=0.6, label="实测" if label else None, zorder=3)
    step(top, rate(off), color=OFF, lw=1.0, label="官方模型" if label else None)
    step(top, rate(ours), color=OURS, lw=1.0, label="本模型" if label else None)
    top.set_yscale("log")
    top.set_xscale("log")
    top.tick_params(labelbottom=False, which="both")
    chi = []
    for model, err, c, dx in ((off, z["err_official"][i], OFF, 1.012), (ours, z["err_ours"][i], OURS, 0.988)):
        d = delchi(obs, model, err)
        bot.errorbar(mid * dx, d, yerr=1.0, fmt=".", ms=2.5, lw=0.5, color=c)
        chi.append(float((d ** 2).sum()))
    bot.axhline(0, color="k", lw=0.6)
    bot.set_ylim(-5.5, 5.5)
    energy_axis(bot)
    bot.set_xticks([30, 50, 100, 200])
    for ax in (top, bot):
        ax.set_xlim(kev[0] * 0.95, kev[-1] * 1.05)
    return chi[1], chi[0]


def cmp_spectra():
    """Spectra of six held-out blank-sky observations as ``plot ldata delchi``: observed, ours, official."""
    z = held_out()
    idx = examples(z)
    fig = plt.figure(figsize=(7.4, 8.6))
    gs = fig.add_gridspec(6, 3, height_ratios=[2.1, 1.25, 0.95, 2.1, 1.25, 0.01], hspace=0.08, wspace=0.28)
    for k, i in enumerate(idx):
        r, c = 3 * (k // 3), k % 3
        top, bot = fig.add_subplot(gs[r, c]), fig.add_subplot(gs[r + 1, c])
        ca, cf = spectrum_pair(top, bot, z, i, label=(k == 0))
        top.set_title(f"{z['obsid'][i]}，{z['exposure'][i] / 1e3:.1f} ks", loc="left", fontsize=8.5)
        top.text(0.97, 0.95, f"χ²（{NB} 道）\n本模型 {ca:.0f}\n官方 {cf:.0f}", transform=top.transAxes, ha="right", va="top", fontsize=7.2)
        if c == 0:
            top.set_ylabel("计数率 (s$^{-1}$ keV$^{-1}$)")
            bot.set_ylabel("(实测 − 模型) / σ")
        if k == 0:
            top.legend(loc="lower left", fontsize=7)
    fig.savefig(F.OUT / "cmp_spectra.png", bbox_inches="tight")
    plt.close(fig)
    print("cmp_spectra", flush=True)


def cmp_residuals():
    """All held-out observations: (data - model) / error of both models, and what each model's error is."""
    z = held_out()
    ok = z["exposure"] >= 1000
    obs = z["obs"][ok]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    summary = {}
    for a, key, c, name in ((ax[0], "ours", OURS, "本模型"), (ax[1], "official", OFF, "官方模型")):
        model, err = z[key][ok], z[f"err_{key}"][ok]
        d = delchi(obs, model, err)
        for row in d:
            step(a, row, color=c, lw=0.45, alpha=0.45)
        step(a, np.median(d, axis=0), color="k", lw=1.1, label="中位数")
        a.axhline(0, color="k", lw=0.5, ls=":")
        a.set_ylim(-5.5, 5.5)
        a.set_title(f"{name}：{ok.sum()} 次观测", loc="left")
        a.legend(loc="lower left", fontsize=7)
        energy_axis(a)
        a.set_xticks([30, 50, 100, 200])
        step(ax[2], 100 * np.median(err / model, axis=0), color=c, label=f"{name}的本底误差")
        step(ax[2], np.sqrt(np.mean((100 * (obs - model) / model) ** 2, axis=0)), color=c, ls=":", lw=1.0, label=f"{name}的实际残差")
        summary[key] = {"delchi_rms": float(np.sqrt(np.mean(d ** 2))), "chi2_median": float(np.median((d ** 2).sum(1))),
                        "err_low": float(100 * np.median((err / model)[:, F.LO])), "err_high": float(100 * np.median((err / model)[:, ~F.LO])),
                        "rms_low": float(np.median(np.sqrt(np.mean((100 * (obs - model) / model) ** 2, axis=0))[F.LO])),
                        "rms_high": float(np.median(np.sqrt(np.mean((100 * (obs - model) / model) ** 2, axis=0))[~F.LO]))}
    summary["official"]["stat_low"] = float(100 * np.median((z["official_stat"][ok] / z["official"][ok])[:, F.LO]))
    summary["official"]["sys_low"] = float(100 * np.median((z["official_sys"][ok] / z["official"][ok])[:, F.LO]))
    summary["poisson_low"] = float(100 * np.median(np.sqrt(np.mean(1 / obs, axis=0))[F.LO]))
    ax[0].set_ylabel("(实测 − 模型) / σ")
    ax[2].set_ylim(0, 7.5)
    ax[2].set_title("每个能道：误差与残差 (%)", loc="left")
    ax[2].legend(fontsize=6.2, loc="upper left")
    energy_axis(ax[2])
    ax[2].set_xticks([30, 50, 100, 200])
    json.dump(summary, open(DIRECT / "delchi_summary.json", "w"), indent=1)
    print(summary, flush=True)
    save(fig, "cmp_residuals")


def runs(time, step):
    """Indices [bin, step] of whole bins inside runs of consecutive seconds."""
    run = np.cumsum(np.r_[0, np.diff(time) > 1])
    out = []
    for r in np.unique(run):
        i = np.flatnonzero(run == r)
        n = len(i) // step
        if n:
            out.append(i[: n * step].reshape(n, step))
    return np.concatenate(out) if out else np.zeros((0, step), int)


def lc_data(name="lc_good.npz"):
    z = np.load(DIRECT / name, allow_pickle=False)
    return {k: z[k] for k in z.files}


def gaps(ax_top, ax_bot, t, scale=1e3):
    """Mark where stretches of good time were joined: a dashed line, and how long the cut was."""
    last, level = -np.inf, 0
    for g in np.flatnonzero(np.diff(t) > 1) + 1:
        for ax in (ax_top, ax_bot):
            ax.axvline(g / scale, color="0.55", lw=0.6, ls="--", zorder=0)
        minutes = (t[g] - t[g - 1]) / 60
        level = (level + 1) % 2 if g - last < 0.09 * len(t) else 0
        last = g
        ax_top.annotate(f"隔 {minutes:.0f} 分" if minutes < 600 else f"隔 {minutes / 60:.0f} 时", (g / scale, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 1 + 6.5 * level), textcoords="offset points", ha="center", va="bottom", fontsize=5.8, color="0.35")


def lc_panel(top, bot, z, obsid, band=0, step=64, sel=None, legend=False):
    """Light curve and residual (data - model, counts/s) with errors: Poisson of the data and, for the official
    curve, its own statistical error (blind detector and high channels drawn again) in quadrature."""
    m = (z["obsid"] == obsid) & z["covered"] & (z["good"] if sel is None else sel)
    t = z["time"][m]
    i = runs(t, step)
    x = (np.arange(len(t))[i]).mean(1) / 1e3
    o, a, f = (z[k][m][i, band].sum(1) / step for k in ("obs", "ours", "official"))
    ef = z["official_err"][m][i, band].mean(1)
    eo = np.sqrt(o / step)
    top.errorbar(x, o, yerr=eo, fmt="k.", ms=2.5, lw=0.5, label="实测" if legend else None, zorder=1)
    top.plot(x, f, color=OFF, lw=1.0, label="官方模型" if legend else None, zorder=2)
    top.plot(x, a, color=OURS, lw=1.0, label="本模型" if legend else None, zorder=3)
    dx = 0.18 * step / 1e3
    bot.errorbar(x + dx, o - f, yerr=np.hypot(eo, ef), fmt=".", ms=2.5, lw=0.45, color=OFF)
    bot.errorbar(x - dx, o - a, yerr=eo, fmt=".", ms=2.5, lw=0.45, color=OURS)
    bot.axhline(0, color="k", lw=0.5)
    gaps(top, bot, t)
    top.tick_params(labelbottom=False)
    chi = lambda d, e: float(np.mean((d / e) ** 2))  # noqa: E731
    return {"rms_ours": float(100 * np.std((o - a) / a)), "rms_official": float(100 * np.std((o - f) / f)), "mean_ours": float(100 * np.mean((o - a) / a)),
            "mean_official": float(100 * np.mean((o - f) / f)), "chi_ours": chi(o - a, eo), "chi_official": chi(o - f, np.hypot(eo, ef)),
            "stat_official": float(100 * np.mean(ef / f))}


def cmp_lightcurves():
    """Light curves of three held-out observations, 26-100 keV, with the residual as points with errors."""
    z = lc_data()
    h = held_out()
    idx = examples(h)[:3]
    fig = plt.figure(figsize=(7.4, 8.9))
    gs = fig.add_gridspec(9, 1, height_ratios=[2, 1.4, 0.95, 2, 1.4, 0.95, 2, 1.4, 0.01], hspace=0.07)
    out = {}
    for k, i in enumerate(idx):
        top, bot = fig.add_subplot(gs[3 * k]), fig.add_subplot(gs[3 * k + 1])
        r = lc_panel(top, bot, z, h["obsid"][i], legend=(k == 0))
        out[str(h["obsid"][i])] = r
        top.set_title(f"{h['obsid'][i]}，26–100 keV，64 s 一点；平均残差：本模型 {r['mean_ours']:+.1f}%，官方 {r['mean_official']:+.1f}%", loc="left", fontsize=8.5, pad=17)
        top.set_ylabel("计数率 (s$^{-1}$)")
        bot.set_ylabel("实测 − 模型 (s$^{-1}$)")
        bot.set_ylim(-24, 24)
        if k == 0:
            top.legend(ncol=3, loc="upper right", fontsize=7.5)
    bot.set_xlabel("各段好时间首尾相接后的时间 (ks)")
    json.dump(out, open(DIRECT / "lc_examples.json", "w"), indent=1)
    print(out, flush=True)
    fig.savefig(F.OUT / "cmp_lightcurves.png", bbox_inches="tight")
    plt.close(fig)
    print("cmp_lightcurves", flush=True)


def lc_scatter(z, sel, steps=(16, 64, 256, 1024)):
    """Scatter beyond counting noise of the binned residuals of every band, ours and official."""
    sys.path.insert(0, "scripts/cross_year")
    from official_bkg import dispersion
    out = {}
    for b, band in enumerate(z["bands"]):
        rows = []
        for step_ in steps:
            O, A, Fo = [], [], []
            for o in np.unique(z["obsid"]):
                m = (z["obsid"] == o) & sel
                i = runs(z["time"][m], step_)
                if len(i):
                    O.append(z["obs"][m][i, b].sum(1)), A.append(z["ours"][m][i, b].sum(1)), Fo.append(z["official"][m][i, b].sum(1))
            O, A, Fo = map(np.concatenate, (O, A, Fo))
            rows.append((step_, len(O)) + dispersion(O, A)[:4] + dispersion(O, Fo)[:4])
        out[str(band)] = np.array(rows)
    return out


def cmp_lc_scatter():
    """Scatter of the light-curve residuals against the bin length, three bands."""
    z = lc_data()
    res = lc_scatter(z, z["covered"] & z["good"])
    json.dump({k: v.tolist() for k, v in res.items()}, open(DIRECT / "lc_scatter.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for a, (band, v) in zip(ax, res.items()):
        x = np.arange(len(v))
        a.errorbar(x - 0.05, v[:, 7], yerr=[v[:, 7] - v[:, 8], v[:, 9] - v[:, 7]], fmt="o-", ms=3.5, lw=1, color=OFF, label="官方模型")
        a.errorbar(x + 0.05, v[:, 3], yerr=[v[:, 3] - v[:, 4], v[:, 5] - v[:, 3]], fmt="o-", ms=3.5, lw=1, color=OURS, label="本模型")
        a.set_xticks(x, [f"{int(s)} s" for s in v[:, 0]])
        a.set_title(f"{band} keV", loc="left")
        a.set_xlabel("每个点的时间长度")
        a.set_ylim(0, 5.4)
    ax[0].set_ylabel("光变残差的系统误差 (%)")
    ax[0].legend(fontsize=7.5)
    save(fig, "cmp_lc_scatter")
    for band, v in res.items():
        print(band, " ".join(f"{int(r[0])}s: {r[3]:.2f} / {r[7]:.2f}" for r in v))


def eaxis(ax):
    energy_axis(ax)
    ax.set_xticks([30, 50, 100, 200])
    ax.set_xlim(kev[0] * 0.95, kev[-1] * 1.05)


def shade(ax, t, flag, **kw):
    """Shade the stretches of the time axis ``t`` where ``flag`` holds."""
    edge = np.flatnonzero(np.diff(np.r_[0, flag.astype(int), 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], **kw)


def binned(t, step, *cols):
    """Means of the columns in bins of ``step`` s of elapsed time; bins with less than 3/4 of the seconds dropped."""
    k = np.floor((t - t[0]) / step).astype(int)
    n = np.bincount(k)
    ok = n >= 0.75 * step
    return [(np.bincount(k, weights=c) / np.maximum(n, 1))[ok] for c in (t,) + cols] + [n[ok]]


def good_time(obsid="P0101293085"):
    """What the wide selection adds to the official good time: a stretch of one observation, all observations, the error by condition."""
    summ = json.load(open(DIRECT / "good_time.json"))["blank_sky"]
    lo = np.flatnonzero(F.LO)
    cols = [F.S[i] for i in lo] + [F.P[i] for i in lo]
    g = pd.read_parquet(ROOT / "y123" / "holdout_live" / "test_predictions.parquet", columns=["time", "obsid", "live", "mask_good", "mask_wide"] + cols)
    g = g[g.obsid == obsid].sort_values("time")
    lc = lc_data()
    m = (lc["obsid"] == obsid) & lc["covered"]
    fig = plt.figure(figsize=(7.4, 8.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.9, 1.2], hspace=0.3, wspace=0.25)
    sub = gs[0, :].subgridspec(2, 1, height_ratios=[1.9, 1.15], hspace=0.06)
    a, r = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    t0 = g.time.iloc[0]
    hours = lambda t: (np.asarray(t, float) - t0) / 3600  # noqa: E731
    w = g[g.mask_wide]
    w = w[(hours(w.time) >= 0) & (hours(w.time) <= 7.5)]
    end = float(hours(w.time.iloc[-1])) + 0.15
    for ax in (a, r):
        shade(ax, hours(g.time.to_numpy()), g.mask_good.to_numpy(), color="#d9ead3", lw=0, zorder=0)
    run = np.cumsum(np.r_[0, np.diff(w.time.to_numpy()) > 1])
    first = True
    for k in np.unique(run):
        x = w[run == k]
        if len(x) < 96:
            continue
        t, o, pr, n = binned(x.time.to_numpy(float), 64, x[cols[:len(lo)]].sum(1).to_numpy(float), x[cols[len(lo):]].sum(1).to_numpy(float))
        a.errorbar(hours(t), o, yerr=np.sqrt(o / n), fmt="k.", ms=2.2, lw=0.5, label="实测" if first else None, zorder=2)
        a.plot(hours(t), pr, color=OURS, lw=1.1, label="本模型" if first else None, zorder=3)
        r.errorbar(hours(t) - 0.004, o - pr, yerr=np.sqrt(o / n), fmt=".", ms=2.2, lw=0.4, color=OURS, zorder=3)
        first = False
    tm = lc["time"][m]
    runm = np.cumsum(np.r_[0, np.diff(tm) > 1])
    first = True
    for k in np.unique(runm):
        j = np.flatnonzero(runm == k)
        if len(j) < 96 or hours(tm[j[0]]) > 7.5:
            continue
        t, o, f, ef, n = binned(tm[j], 64, lc["obs"][m][j, 0], lc["official"][m][j, 0], lc["official_err"][m][j, 0])
        a.plot(hours(t), f, color=OFF, lw=1.1, label="官方模型，好时间内" if first else None, zorder=3)
        r.errorbar(hours(t) + 0.004, o - f, yerr=np.hypot(np.sqrt(o / n), ef), fmt=".", ms=2.2, lw=0.4, color=OFF, zorder=2)
        first = False
    # the official algorithm given the wide selection: drawn where the time is not official good time
    lw_ = lc_data("lc_wide.npz")
    mw = (lw_["obsid"] == obsid) & lw_["covered"]
    tw = lw_["time"][mw]
    runw = np.cumsum(np.r_[0, np.diff(tw) > 1])
    first = True
    for k in np.unique(runw):
        j = np.flatnonzero(runw == k)
        if len(j) < 96 or hours(tw[j[0]]) > 7.5:
            continue
        t, o, f, ef, gd, n = binned(tw[j], 64, lw_["obs"][mw][j, 0], lw_["official"][mw][j, 0], lw_["official_err"][mw][j, 0], lw_["good"][mw][j].astype(float))
        f = np.where(gd > 0.5, np.nan, f)
        a.plot(hours(t), f, color=OFF, lw=1.0, ls="--", label="官方算法，用于新增时段" if first else None, zorder=3)
        r.errorbar(hours(t) + 0.004, o - f, yerr=np.hypot(np.sqrt(o / n), ef), fmt=".", ms=2.2, lw=0.4, color=OFF, mfc="w", mew=0.5, zorder=2)
        first = False
    a.plot([], [], color="#d9ead3", lw=6, label="官方好时间")
    a.set_ylabel("26–100 keV 计数率 (s$^{-1}$)")
    a.set_xlim(0, end)
    r.set_xlim(0, end)
    a.set_ylim(a.get_ylim()[0], a.get_ylim()[1] + 0.16 * np.diff(a.get_ylim())[0])
    a.tick_params(labelbottom=False)
    a.legend(ncol=5, loc="upper center", fontsize=6.8, columnspacing=1.0, handlelength=1.6)
    a.set_title(f"(a) 空天区观测 {obsid}（{end:.1f} 小时）：阴影外是放宽条件后新增的可用时间，64 s 一点", loc="left")
    r.axhline(0, color="k", lw=0.5)
    r.set_ylim(-34, 34)
    r.set_ylabel("实测 − 模型 (s$^{-1}$)")
    r.set_xlabel("从观测开始算起的时间 (小时)")
    # (b) per observation
    z = np.load(DIRECT / "good_time_spectra.npz")
    order = np.argsort(-z["wide_s"])
    b = fig.add_subplot(gs[1, 0])
    x = np.arange(len(order))
    b.bar(x, z["wide_s"][order] / 1e3, color="#9ec3e6", label="放宽后可用")
    b.bar(x, z["good_s"][order] / 1e3, color="#6aa84f", label="官方好时间")
    b.set_xlabel(f"{len(order)} 次留出的空天区观测（按可用时间排序）")
    b.set_ylabel("时间 (ks)")
    gain = summ["gain"]
    b.set_title(f"(b) 每次观测：中位 {gain['median']:.1f} 倍；合计 {gain['good_ks']:.0f} → {gain['wide_ks']:.0f} ks", loc="left")
    b.legend(fontsize=7.5)
    # (c) error by condition
    c = fig.add_subplot(gs[1, 1])
    names = (("good", "官方\n好时间"), ("cor", "COR≤8"), ("saa", "距 SAA\n300 s 内"), ("map", "高本底\n地理区"), ("wide", "全部\n可用时间"))
    x = np.arange(len(names))
    for k, (band, col) in enumerate((("26-100 keV", OURS), ("100-150 keV", "#8fb3dc"))):
        v = np.array([summ["1000"][n][band] for n, _ in names])
        c.bar(x + 0.2 * (2 * k - 1), v[:, 1], 0.38, yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], color=col, label=band.replace("-", "–"), error_kw={"lw": 0.7})
    off = json.load(open(DIRECT / "good_time.json")).get("official_added")
    for i, (n, _) in enumerate(names):
        c.text(i, 0.08, f"{summ['1000'][n]['live_ks']:.0f} ks", ha="center", fontsize=7, color="w")
    c.set_xticks(x, [lab for _, lab in names], fontsize=7.5)
    c.set_ylabel("系统误差，1 ks 分组 (%)")
    c.set_title("(c) 本模型在各类时段的误差", loc="left")
    c.legend(fontsize=7.5, loc="upper left")
    fig.savefig(F.OUT / "good_time.png", bbox_inches="tight")
    plt.close(fig)
    print("good_time", flush=True)


def good_time_crab(obsid="P0202041253"):
    """The added time on a real source: net rate of the Crab against the shield rate, and with the exposure corrected."""
    ce = json.load(open(DIRECT / "crab_exposure.json"))
    gt = json.load(open(DIRECT / "good_time.json"))["crab"]
    k = ce["k"]["all"]
    loss = lambda v: 1e-5 * k[0] * v + 1e-9 * k[1] * v ** 2  # noqa: E731
    fig = plt.figure(figsize=(7.4, 8.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 1.0], hspace=0.45, wspace=0.3)
    # (a) one observation in time
    lo = np.flatnonzero(F.LO)
    cols = [F.S[i] for i in lo] + [F.P[i] for i in lo]
    g = pd.read_parquet(ROOT / "crab" / "predictions.parquet", columns=["time", "obsid", "live", "mask_good", "mask_wide"] + cols,
                        filters=[("obsid", "==", obsid)]).sort_values("time")
    sec = pd.read_parquet(ROOT / "crab" / "seconds.parquet", columns=["time", "obsid", "veto"])
    g = g.merge(sec[sec.obsid == obsid], on=["time", "obsid"], how="left")
    t0 = g.time.iloc[0]
    hours = lambda t: (np.asarray(t, float) - t0) / 3600  # noqa: E731
    a = fig.add_subplot(gs[0, :])
    shade(a, hours(g.time.to_numpy()), g.mask_good.to_numpy(), color="#d9ead3", lw=0, zorder=0)
    w = g[g.mask_wide & (hours(g.time) <= 8)]
    wg = w[w.mask_good]
    ref = (wg[cols[:len(lo)]].to_numpy(float).sum() - wg[cols[len(lo):]].to_numpy(float).sum()) / (wg.live * (1 - loss(wg.veto))).sum()
    run = np.cumsum(np.r_[0, np.diff(w.time.to_numpy()) > 1])
    first = True
    for r_ in np.unique(run):
        x = w[run == r_]
        if len(x) < 192:
            continue
        s_, p_ = x[cols[:len(lo)]].sum(1).to_numpy(float), x[cols[len(lo):]].sum(1).to_numpy(float)
        t, raw, cor, tot, n = binned(x.time.to_numpy(float), 128, (s_ - p_) / x.live.to_numpy(), (s_ - p_) / (x.live * (1 - loss(x.veto))).to_numpy(), s_)
        err = np.sqrt(tot / n) / ref
        a.plot(hours(t), raw / ref / (1 - loss(wg.veto.mean())), ".", color=GREY, ms=3, label="净计数率，只做死时间修正" if first else None)
        a.errorbar(hours(t), cor / ref, yerr=err, fmt=".", color=OURS, ms=3.5, lw=0.5, label="再做曝光损失修正" if first else None)
        first = False
    a.plot([], [], color="#d9ead3", lw=6, label="官方好时间")
    a.axhline(1, color="k", lw=0.5)
    a.set_ylim(0.80, 1.07)
    a.set_xlim(0, 8)
    a.set_xlabel("从观测开始算起的时间 (小时)")
    a.set_ylabel("净计数率 / 好时间内的平均")
    a.set_title(f"(a) Crab 观测 {obsid} 的前 8 小时，26–100 keV，128 s 一点（本底为本模型）", loc="left")
    a.legend(ncol=3, loc="lower center", fontsize=7.5)
    # (b) against the shield rate
    b = fig.add_subplot(gs[1, 0])
    v = np.linspace(300, 2900, 100)
    tb0 = np.array(ce["by_veto"]["26-100 keV"])
    v0 = tb0[0, 0]
    for band, col, mk in (("26-100 keV", OURS, "o"), ("100-150 keV", "#8fb3dc", "s")):
        tb = np.array(ce["by_veto"][band])
        b.errorbar(tb[:, 0], tb[:, 1], yerr=tb[:, 2], fmt=mk, ms=3.5, lw=0.6, color=col, label=band.replace("-", "–"))
    b.plot(v, (1 - loss(v)) / (1 - loss(v0)) * tb0[0, 1], color="k", lw=0.9, label="拟合的曝光损失曲线")
    b.plot(v, tb0[0, 1] - ce["tagged"]["slope"] * (v - v0), color=OFF, lw=0.9, ls="--", label="只计带否决标记的源光子（直接测得）")
    b.set_xscale("log")
    b.set_xticks([300, 500, 1000, 2000, 3000])
    b.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    b.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel("反符合屏蔽探测器计数率 (s$^{-1}$)")
    b.set_ylabel("净计数率 / 好时间内的值")
    b.set_title("(b) 17 次 Crab 观测合计", loc="left")
    b.legend(fontsize=6.6, loc="lower left")
    # (c) per observation, added against good
    c = fig.add_subplot(gs[1, 1])
    cr = ce["corrected"]["26-100 keV"]
    x = np.arange(len(cr["raw"]))
    c.plot(x, 100 * (np.array(cr["raw"]) - 1), "o", color=GREY, ms=3.5, label=f"只做死时间修正：平均 {cr['raw_bias']:+.1f}%")
    c.plot(x, 100 * (np.array(cr["corrected"]) - 1), "o", color=OURS, ms=3.5, label=f"曝光损失修正后：平均 {cr['bias']:+.2f}%，弥散 {cr['scatter']:.2f}%")
    c.axhline(0, color="k", lw=0.5)
    c.set_ylim(-11, 4.5)
    c.set_xlabel("Crab 观测（修正曲线取自另一半观测）")
    c.set_ylabel("新增时段 / 好时间 − 1 (%)")
    c.set_title("(c) 26–100 keV，逐观测", loc="left")
    c.legend(fontsize=6.8, loc="lower left")
    # (d) time gained
    d = fig.add_subplot(gs[2, 0])
    order = np.argsort(gt["start"])
    x = np.arange(len(order))
    d.bar(x, np.array(gt["wide_s"])[order] / 1e3, color="#9ec3e6", label="放宽后可用")
    d.bar(x, np.array(gt["good_s"])[order] / 1e3, color="#6aa84f", label="官方好时间")
    d.set_xlabel(f"{len(order)} 次 Crab 观测（按时间排序）")
    d.set_ylabel("时间 (ks)")
    d.set_title(f"(d) 可用时间 {gt['good_ks']:.0f} → {gt['wide_ks']:.0f} ks，中位 {gt['gain_median']:.1f} 倍", loc="left")
    d.legend(fontsize=7.5)
    # (e) net spectrum at low rigidity against good time
    e = fig.add_subplot(gs[2, 1])
    rb = np.array(ce["by_bin_lowcor"])
    e.errorbar(mid, rb[:, 0], yerr=rb[:, 1], fmt="o", ms=3, lw=0.6, color=OURS)
    e.axhline(np.median(rb[(mid > 35) & (mid < 136), 0]), color="k", lw=0.6, ls="--")
    e.set_ylim(0.8, 1.02)
    eaxis(e)
    e.set_ylabel("净谱之比：COR≤5 / 好时间")
    e.set_title("(e) 亏缺的比例与能量无关", loc="left")
    fig.savefig(F.OUT / "good_time_crab.png", bbox_inches="tight")
    plt.close(fig)
    print("good_time_crab", flush=True)


def crab_lc(obsid, z, df, curves, step=128):
    """Net rate of the Crab, 26-100 keV, per second of exposure, against elapsed time: with our background over the
    usable time and with the official one in the official good time. The exposure of every band is the live time
    less the loss at the shield rate (crab_probe.py), relative to the mean of the good time. Returns two tables
    (t, net, error, in good time) and the seconds of the usable time."""
    import crab_probe as CP
    g = df[df.obsid == obsid].sort_values("time")
    v, live, good = g.veto.to_numpy(), g.live.to_numpy(), g.mask_good.to_numpy()
    low = CP.COARSE["26-100"]
    v_ref = (v[good] * live[good]).sum() / live[good].sum()
    x = {f: live * (1 - CP.loss(v, curves[CP.GROUP[f]])) / (1 - CP.loss(v_ref, curves[CP.GROUP[f]])) for f in low}
    ref = {f: (g[f"S|{f}"].to_numpy()[good].sum() - g[f"P|{f}"].to_numpy()[good].sum()) / x[f][good].sum() for f in low}
    w = sum(ref[f] * x[f] for f in low) / sum(ref.values())            # exposure of the band, second by second
    weight = pd.Series(w, index=g.time.to_numpy().astype(np.int64))

    def table(t, obs, bkg, w_, bkg_err, good_):
        rows = []
        run = np.cumsum(np.r_[0, np.diff(t) > 1])
        for r_ in np.unique(run):
            j = np.flatnonzero(run == r_)
            n = len(j) // step
            if n == 0:
                continue
            j = j[: n * step].reshape(n, step)
            o, b, e = obs[j].sum(1), bkg[j].sum(1), w_[j].sum(1)
            rows.append(np.c_[t[j].mean(1), (o - b) / e, np.hypot(np.sqrt(o), bkg_err[j].sum(1)) / e, good_[j].mean(1)])
        return np.concatenate(rows)

    ours = table(g.time.to_numpy(float), sum(g[f"S|{f}"].to_numpy() for f in low), sum(g[f"P|{f}"].to_numpy() for f in low), w, np.zeros(len(g)), good.astype(float))
    m = (z["obsid"] == obsid) & z["covered"] & z["good"]
    wo = weight.reindex(z["time"][m].astype(np.int64)).to_numpy()
    ok = np.isfinite(wo)
    off = table(z["time"][m][ok], z["obs"][m][ok, 0], z["official"][m][ok, 0], wo[ok], z["official_err"][m][ok, 0], np.ones(ok.sum()))
    return ours, off, g


def cmp_crab():
    """Crab: net spectrum and net light curve, the official background in the official good time and ours in the usable time."""
    from neubach.eval.systematics import intrinsic_dispersion
    fits_ = json.load(open(DIRECT / "crab_fit_compare.json"))
    z = lc_data("lc_crab_good.npz")
    sys.path.insert(0, "scripts/cross_year")
    import crab_probe as CP
    curves = json.load(open(DIRECT / "exposure_loss.json"))["k"]
    df = CP.load(ROOT / "crab" / "predictions.parquet", ROOT / "crab" / "seconds.parquet")
    order = sorted(fits_, key=lambda o: fits_[o]["start"])
    n = len(order)
    fig = plt.figure(figsize=(7.4, 3.25 * n))
    gs = fig.add_gridspec(n, 2, width_ratios=[1, 1.3], hspace=0.42, wspace=0.3)
    summary = {}
    for row, obsid in enumerate(order):
        d = fits_[obsid]
        sub = gs[row, 0].subgridspec(2, 1, height_ratios=[2, 1.1], hspace=0.06)
        top, bot = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        for key, c, dx, name in (("official", OFF, 1.012, "官方本底，官方好时间"), ("ours_wide", OURS, 0.988, "本模型本底，可用时间")):
            x = d[key]
            obs, bkg, err, expo = (np.array(x[q], float) for q in ("observed", "background", "bkg_err", "exposure"))
            live = d["live_wide"] if key == "ours_wide" else d["live_good"]
            f = x["fit"]["26-258 keV"]
            net, sig = obs - bkg, np.hypot(np.sqrt(obs), err)
            top.errorbar(mid * dx, net / expo / width, yerr=sig / expo / width, fmt=".", ms=2.5, lw=0.5, color=c, label=f"{name} {live / 1e3:.1f} ks")
            step(top, np.array(f["model"]) / expo / width, color=c, lw=0.8)
            bot.errorbar(mid * dx, (net - np.array(f["model"])) / np.array(f["sigma"]), yerr=1.0, fmt=".", ms=2.5, lw=0.5, color=c)
        top.set_yscale("log")
        top.set_xscale("log")
        top.tick_params(labelbottom=False, which="both")
        top.set_ylabel("净谱 (s$^{-1}$ keV$^{-1}$)")
        top.set_title(f"{obsid}（{F.date(d['start']).strftime('%Y-%m-%d')}）", loc="left", fontsize=8.5)
        top.legend(fontsize=6.4, loc="lower left")
        bot.axhline(0, color="k", lw=0.5)
        bot.set_ylim(-5.5, 5.5)
        bot.set_ylabel("(净谱 − 模型) / σ", fontsize=7.5)
        eaxis(bot)
        top.set_xlim(bot.get_xlim())
        if row < n - 1:
            bot.set_xlabel("")
        # light curve against elapsed time
        lc = fig.add_subplot(gs[row, 1])
        ours, off, g = crab_lc(obsid, z, df, curves)
        t0 = g.time.min()
        hours = lambda t: (np.asarray(t, float) - t0) / 3600  # noqa: E731
        gall = pd.read_parquet(ROOT / "crab" / "predictions.parquet", columns=["time", "obsid", "mask_good"], filters=[("obsid", "==", obsid)]).sort_values("time")
        shade(lc, hours(gall.time.to_numpy()), gall.mask_good.to_numpy(), color="#d9ead3", lw=0, zorder=0)
        ra, rf = intrinsic_dispersion(ours[:, 1] / ours[:, 1].mean() - 1, ours[:, 2] / ours[:, 1].mean()), intrinsic_dispersion(off[:, 1] / off[:, 1].mean() - 1, off[:, 2] / off[:, 1].mean())
        lc.errorbar(hours(ours[:, 0]), ours[:, 1], yerr=ours[:, 2], fmt=".", ms=3, lw=0.4, color=OURS, label=f"本模型，可用时间内 {len(ours)} 点")
        lc.errorbar(hours(off[:, 0]) + 0.01, off[:, 1], yerr=off[:, 2], fmt=".", ms=3, lw=0.4, color=OFF, label=f"官方，好时间内 {len(off)} 点")
        lc.plot([], [], color="#d9ead3", lw=6, label="官方好时间")
        mean = ours[:, 1].mean()
        lc.axhline(mean, color=OURS, lw=0.6)
        lc.axhline(off[:, 1].mean(), color=OFF, lw=0.6, ls="--")
        lc.set_ylim(mean * 0.94, mean * 1.085)
        lc.set_ylabel("净计数率 (s$^{-1}$)")
        lc.set_title("26–100 keV 净光变，128 s 一点", loc="left", fontsize=8.5)
        lc.legend(fontsize=6.2, ncol=3, loc="upper center", columnspacing=0.7, handlelength=1.2, handletextpad=0.4)
        if row == n - 1:
            lc.set_xlabel("从观测开始算起的时间 (小时)")
        summary[obsid] = {"points_ours": int(len(ours)), "points_official": int(len(off)), "mean_ours": float(mean), "mean_official": float(off[:, 1].mean()),
                          "mean_ours_good": float(ours[ours[:, 3] > 0.5, 1].mean()), "mean_ours_added": float(ours[ours[:, 3] <= 0.5, 1].mean()),
                          "err_ours": float(np.median(ours[:, 2])), "err_official": float(np.median(off[:, 2])),
                          "scatter_ours": float(100 * ra.sigma_sys), "scatter_ours_ci": [float(100 * ra.sigma_sys_lo), float(100 * ra.sigma_sys_hi)],
                          "scatter_official": float(100 * rf.sigma_sys), "scatter_official_ci": [float(100 * rf.sigma_sys_lo), float(100 * rf.sigma_sys_hi)]}
        print(obsid, summary[obsid], flush=True)
    json.dump(summary, open(DIRECT / "crab_lc_compare.json", "w"), indent=1)
    fig.savefig(F.OUT / "cmp_crab.png", bbox_inches="tight")
    plt.close(fig)
    print("cmp_crab", flush=True)


def supplement(out="docs/report/NeuBacH_compare_all.pdf"):
    """Every held-out blank-sky observation on one page: spectrum (ldata, delchi) and light curve with residuals."""
    h = held_out()
    z = lc_data()
    order = np.argsort(h["start"])
    with PdfPages(out) as pdf:
        for n, i in enumerate(order):
            obsid = str(h["obsid"][i])
            fig = plt.figure(figsize=(8.27, 11.2))
            gs = fig.add_gridspec(4, 1, height_ratios=[2.1, 1.2, 2.1, 1.4], hspace=0.34, left=0.1, right=0.96, top=0.93, bottom=0.06)
            top, bot = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
            ca, cf = spectrum_pair(top, bot, h, i)
            lo = F.LO
            ra, rf = (100 * (h["obs"][i][lo].sum() / m[i][lo].sum() - 1) for m in (h["ours"], h["official"]))
            top.set_ylabel("计数率 (s$^{-1}$ keV$^{-1}$)")
            bot.set_ylabel("(实测 − 模型) / σ")
            top.legend(loc="lower left", fontsize=8)
            top.set_title(f"能谱（好时间合计）；26–100 keV 残差：本模型 {ra:+.2f}%，官方 {rf:+.2f}%；χ²（{NB} 道）：本模型 {ca:.0f}，官方 {cf:.0f}", loc="left", fontsize=9)
            lt, lb = fig.add_subplot(gs[2]), fig.add_subplot(gs[3])
            if ((z["obsid"] == obsid) & z["covered"] & z["good"]).sum() >= 128:
                r = lc_panel(lt, lb, z, obsid, legend=True)
                lt.set_title(f"26–100 keV 光变，64 s 一点；平均残差：本模型 {r['mean_ours']:+.2f}%，官方 {r['mean_official']:+.2f}%；"
                             f"残差的标准差：{r['rms_ours']:.2f}%，{r['rms_official']:.2f}%", loc="left", fontsize=9, pad=12)
                lt.legend(ncol=3, fontsize=8, loc="best")
            lt.set_ylabel("计数率 (s$^{-1}$)")
            lb.set_ylabel("实测 − 模型 (s$^{-1}$)")
            lb.set_ylim(-26, 26)
            lb.set_xlabel("各段好时间首尾相接后的时间 (ks)；虚线处是被剔除的时间，数字为其长度")
            fig.suptitle(f"{obsid}　{F.date(h['start'][i]).strftime('%Y-%m-%d')}　好时间 {h['exposure'][i] / 1e3:.2f} ks　（第 {n + 1} / {len(order)} 次留出的空天区观测）", fontsize=11, x=0.1, ha="left")
            pdf.savefig(fig)
            plt.close(fig)
    print("supplement", out, flush=True)


FIGURES = {f.__name__: f for f in (cmp_spectra, cmp_residuals, cmp_lightcurves, cmp_lc_scatter, good_time, good_time_crab, cmp_crab, supplement)}

if __name__ == "__main__":
    for name in (sys.argv[1:] or [f for f in FIGURES if f != "supplement"]):
        FIGURES[name]()
