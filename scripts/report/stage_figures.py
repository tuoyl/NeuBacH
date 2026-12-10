"""Figures of the stage report of 2026-12 (slides, 16:9): the unified model next to the official background.

    python -I scripts/report/stage_figures.py <name> [<name> ...] [--run <baseline run dir>] [--official <dir>] [--out out/report/stage]

    time      usable time next to the official good time, observation by observation (per-observation rows of the
              baseline scorecard: exposure of the default product and official good time)
    spectra   blank-sky spectra in the official good time: observed, the official background, ours (--official)
    curves    blank-sky light curves, 26-100 keV, in the official good time (--official)
    summary   the residual of every observation, official and ours (--official)

--official is a directory of the outputs of the official software itself (scripts/server/official_job.sh on the
server, copied back): <dir>/<ObsID>/<exposure id>/he_gti.fits, he_spec_g*.pha, he_bkg_spec*.pha, he_lc_g*.lc,
he_bkg_lc*.lc. Ours are the cross-predictions of the baseline's blank sky (every observation predicted by the fit that
left its fold out), the direct output of the model summed over the same seconds. Nothing is fitted here. The numbers a
figure shows are also written to <out>/<name>.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OURS, OFF, INK, GREY = "#0D59A7", "#ED7D31", "#1F2937", "#9CA3AF"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#6B7280", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "legend.frameon": False, "savefig.dpi": 200})
EPOCH = pd.Timestamp("2012-01-01")


def save(fig, out, name, numbers):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (out / f"{name}.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written {out / name}.png")


def time(a):
    """Usable time and official good time of every blank-sky observation of the baseline scorecard."""
    card = json.loads((a.run / "scorecard.json").read_text(encoding="utf-8"))
    rows = pd.concat([pd.DataFrame(card["suites"][s]["cases"]["product"]["observations"]).assign(suite=s) for s in ("blank", "blank_new")], ignore_index=True)
    rows["year"] = (EPOCH + pd.to_timedelta(rows.start, unit="s")).dt.year
    by = rows.groupby("year")[["good_time", "exposure"]].sum() / 1e3
    numbers = {"run": str(a.run), "observations": int(len(rows)), "good_ks": float(rows.good_time.sum() / 1e3), "usable_ks": float(rows.exposure.sum() / 1e3),
               "ratio_of_sums": float(rows.exposure.sum() / rows.good_time.sum()),
               "metrics": {k: card["metrics"][k]["value"] for k in ("blank.product.time_ratio", "blank_new.product.time_ratio")},
               "by_year": {int(y): {"good_ks": float(r.good_time), "usable_ks": float(r.exposure)} for y, r in by.iterrows()}}
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    x = np.arange(len(by))
    ax.bar(x - 0.2, by.good_time, 0.38, color=OFF, label="官方好时间")
    ax.bar(x + 0.2, by.exposure, 0.38, color=OURS, label="本模型可用时间")
    for i, (g, u) in enumerate(zip(by.good_time, by.exposure)):
        ax.text(i + 0.2, u + by.exposure.max() * 0.015, f"×{u / g:.1f}", ha="center", va="bottom", fontsize=10, color=OURS, fontweight="bold")
    ax.set_xticks(x, [str(y) for y in by.index])
    ax.set_ylabel("空天区观测的累计时间 (ks)")
    ax.legend(loc="upper right", ncol=2)
    ax.set_ylim(0, by.exposure.max() * 1.18)
    ax.grid(axis="y", color="#E5E7EB", lw=0.8)
    ax.set_axisbelow(True)
    save(fig, a.out, "time", numbers)


def bins():
    from neubach.data import dataset as D
    kev = D.pi_to_kev(D.SPEC_EDGES)
    return kev, 0.5 * (kev[:-1] + kev[1:]), np.diff(kev), kev[1:] <= 102.5


def seconds(a):
    """Per second of the official good time: observed and official counts of 26-100 keV, and ours on the same seconds.

    Two sources of the official numbers. --official <dir>: the outputs of the official software on the server
    (official_server). Without it: the stored re-computation of hebkgmap from its source (scripts/cross_year/
    official_lc.py, D:/NeuBacH/official/direct/lc_good.npz), kept as a stand-in until the server run is there."""
    import pyarrow.parquet as pq
    kev, mid, width, lo = bins()
    if a.official:
        raise SystemExit("--official: the reader of the server outputs is written when the first of them is copied back")
    z = np.load("D:/NeuBacH/official/direct/lc_good.npz", allow_pickle=True)
    band = list(z["bands"]).index(z["bands"][0])
    sec = pd.DataFrame({"obsid": z["obsid"].astype(str), "time": z["time"].astype("int64"), "live": z["live"], "use": z["good"].astype(bool) & z["covered"].astype(bool),
                        "obs": z["obs"][:, band], "official": z["official"][:, band], "official_err": z["official_err"][:, band]})
    sec = sec[sec.use]
    S, P = [f"s_{i:02d}" for i in range(len(mid))], [f"p_{i:02d}" for i in range(len(mid))]
    ours = pq.read_table(a.predictions, columns=["obsid", "time", "live"] + S + P, filters=[("obsid", "in", sorted(sec.obsid.unique()))]).to_pandas()
    ours["obsid"], ours["time"] = ours.obsid.astype(str), ours.time.astype("int64")
    ours["s_lo"], ours["ours"] = ours[np.array(S)[lo]].sum(axis=1), ours[np.array(P)[lo]].sum(axis=1)
    m = sec.merge(ours, on=["obsid", "time"], how="inner", suffixes=("", "_p"))
    # seconds the products of the model flag and leave out (frozen position, box faults, the short-pulse state)
    flags = pd.read_parquet(a.flags, columns=["obsid", "time", "frozen", "box_fault", "box_doubled", "short_state"])
    flags = flags[flags.obsid.astype(str).isin(set(m.obsid))]
    bad = flags[flags[["frozen", "box_fault", "box_doubled", "short_state"]].astype(bool).any(axis=1)]
    key = set(zip(bad.obsid.astype(str), bad.time.astype("int64")))
    out_ = np.fromiter(((o, t_) in key for o, t_ in zip(m.obsid, m.time)), bool, len(m))
    a.flagged = {"seconds": int(out_.sum()), "observations": sorted(set(m.obsid[out_]))}
    print(f"flagged by the model's products and left out for both models: {a.flagged['seconds']} s in {a.flagged['observations']}")
    m = m[~out_]
    print(f"official good seconds {len(sec)}, with our prediction {len(m)} ({m.obsid.nunique()} observations); observed counts of the two tables differ in "
          f"{int((np.abs(m.obs - m.s_lo) > 0.5).sum())} s; source of the official numbers: {'server' if a.official else 're-computation from the source of hebkgmap'}")
    return m, S, P, (kev, mid, width, lo)


def blocks(g, step=64):
    """Sums over blocks of ``step`` consecutive seconds (a gap starts a new block); blocks shorter than half are dropped."""
    t = g.time.to_numpy()
    run = np.cumsum(np.r_[True, np.diff(t) > 1.5])
    key = pd.Series(run).astype(str) + "_" + pd.Series((t - pd.Series(t).groupby(run).transform("min").to_numpy()) // step).astype(str)
    b = g.assign(key=key.to_numpy(), n=1).groupby("key", sort=False).agg(time=("time", "mean"), n=("n", "sum"), obs=("obs", "sum"), official=("official", "sum"),
                                                                           ours=("ours", "sum"), run=("time", "min"))
    return b[b.n >= step // 2].sort_values("time")


def curves(a):
    """Light curves of three blank-sky observations, 26-100 keV, 64 s: observed, the official background, ours."""
    m, S, P, _ = seconds(a)
    expo = m.groupby("obsid").size().sort_values(ascending=False)
    pick = list(expo.index[::6][:3])                       # every sixth by exposure: chosen without looking at the result
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.0), gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08, "wspace": 0.2}, sharex="col")
    numbers = {"source_of_official": "server" if a.official else "re-computation", "observations": {}}
    for j, o in enumerate(pick):
        b = blocks(m[m.obsid == o].sort_values("time"))
        x = np.arange(len(b)) * 64 / 1e3
        top, bot = axes[0, j], axes[1, j]
        top.errorbar(x, b.obs / b.n, np.sqrt(b.obs) / b.n, fmt="o", ms=2.5, lw=0.7, color=INK, label="实测", zorder=3)
        top.plot(x, b.official / b.n, color=OFF, lw=1.8, label="官方模型")
        top.plot(x, b.ours / b.n, color=OURS, lw=1.8, label="本模型")
        for k, c, dx in (("official", OFF, 0.012), ("ours", OURS, -0.012)):
            bot.errorbar(x + dx, 100 * (b.obs / b[k] - 1), 100 * np.sqrt(b.obs) / b[k], fmt="o", ms=2.2, lw=0.6, color=c)
        bot.axhline(0, color=INK, lw=0.7)
        bot.set_ylim(-9, 9)
        bot.set_xlabel("好时间首尾相接后的时间 (ks)")
        r = {k: 100 * (b.obs / b[k] - 1) for k in ("official", "ours")}
        numbers["observations"][o] = {"blocks": int(len(b)), "mean_official": float(100 * (b.obs.sum() / b.official.sum() - 1)), "mean_ours": float(100 * (b.obs.sum() / b.ours.sum() - 1)),
                                      "rms_official": float(np.sqrt(np.mean(r["official"] ** 2))), "rms_ours": float(np.sqrt(np.mean(r["ours"] ** 2))),
                                      "poisson": float(100 * np.mean(np.sqrt(b.obs) / b.obs))}
        n = numbers["observations"][o]
        top.set_title(f"{o}\n64 s 残差：官方 {n['rms_official']:.1f}%，本模型 {n['rms_ours']:.1f}%", fontsize=10.5, loc="left")
        if j == 0:
            top.set_ylabel("26–100 keV 计数率 (s$^{-1}$)")
            bot.set_ylabel("实测/模型 − 1 (%)")
            top.legend(loc="upper right", ncol=3, fontsize=9.5, handlelength=1.4, columnspacing=1.0)
    # every observation: the 64 s residuals pooled, and what counting noise alone gives
    allb = pd.concat([blocks(g.sort_values("time")) for _, g in m.groupby("obsid")])
    numbers["pooled"] = {"observations": int(m.obsid.nunique()), "blocks": int(len(allb)), "poisson": float(100 * np.sqrt(np.mean(1 / allb.obs))),
                         **{f"rms_{k}": float(100 * np.sqrt(np.mean((allb.obs / allb[k] - 1) ** 2))) for k in ("official", "ours")},
                         "left_out": a.flagged}
    for k in ("official", "ours"):
        numbers["pooled"][f"beyond_noise_{k}"] = float(np.sqrt(max(numbers["pooled"][f"rms_{k}"] ** 2 - numbers["pooled"]["poisson"] ** 2, 0)))
    print(numbers["pooled"])
    save(fig, a.out, "curves", numbers)


def spectra(a):
    """Spectra of three blank-sky observations in the official good time and the residual of every observation."""
    m, S, P, (kev, mid, width, lo) = seconds(a)
    z = np.load("D:/NeuBacH/official/compare/official_observation.npz", allow_pickle=True)
    if a.official:
        raise SystemExit("--official: the reader of the server spectra is written when the first of them is copied back")
    off = {str(o): (z["obs"][i], z["official"][i], z["exposure"][i]) for i, o in enumerate(z["obsid"])}
    # ours on the seconds of the official spectrum is not stored per bin for the official; the two are compared on the
    # official good seconds that have a map (the same selection as the stored official spectrum)
    g = m.groupby("obsid")
    obs_o, ours_o = g[S].sum(), g[P].sum()
    ids = [o for o in obs_o.index if o in off and o not in a.flagged["observations"]]
    scale = {o: off[o][0].sum() / obs_o.loc[o].to_numpy().sum() for o in ids}
    print("observed counts, stored official spectrum / our table on the same observation: " + ", ".join(f"{v:.3f}" for v in sorted(scale.values())[:3]) + " ... "
          + ", ".join(f"{v:.3f}" for v in sorted(scale.values())[-3:]))
    expo = pd.Series({o: off[o][2] for o in ids}).sort_values(ascending=False)
    pick = list(expo.index[::6][:3])
    fig = plt.figure(figsize=(13.2, 5.0))
    gs = fig.add_gridspec(2, 4, height_ratios=[2.2, 1], hspace=0.08, wspace=0.28, width_ratios=[1, 1, 1, 1.05])
    numbers = {"source_of_official": "server" if a.official else "re-computation", "observations": int(len(ids)), "examples": {}}
    for j, o in enumerate(pick):
        top, bot = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        ob, of, ex = off[o]
        ou = ours_o.loc[o].to_numpy() * scale[o]            # our prediction on the same seconds, at the counts of the official selection
        top.errorbar(mid, ob / ex / width, np.sqrt(ob) / ex / width, fmt="o", ms=2.2, lw=0.6, color=INK, label="实测", zorder=3)
        top.step(kev, np.r_[of, of[-1]] / ex / np.r_[width, width[-1]], where="post", color=OFF, lw=1.5, label="官方模型")
        top.step(kev, np.r_[ou, ou[-1]] / ex / np.r_[width, width[-1]], where="post", color=OURS, lw=1.5, label="本模型")
        top.set_xscale("log")
        top.set_yscale("log")
        top.tick_params(labelbottom=False, which="both")
        for model, c, dx in ((of, OFF, 1.012), (ou, OURS, 0.988)):
            bot.errorbar(mid * dx, 100 * (ob / model - 1), 100 * np.sqrt(ob) / model, fmt="o", ms=2.2, lw=0.6, color=c)
        bot.axhline(0, color=INK, lw=0.7)
        bot.set_xscale("log")
        bot.set_ylim(-9, 9)
        bot.set_xticks([30, 50, 100, 200], ["30", "50", "100", "200"])
        bot.set_xlabel("能量 (keV)")
        rms = {k: float(np.sqrt(np.mean((100 * (ob / mo - 1)) ** 2))) for k, mo in (("official", of), ("ours", ou))}
        numbers["examples"][o] = {"exposure_s": float(ex), **{f"rms_{k}": v for k, v in rms.items()}}
        top.set_title(f"{o}，{ex / 1e3:.1f} ks\n各道残差：官方 {rms['official']:.1f}%，本模型 {rms['ours']:.1f}%", fontsize=10.5, loc="left")
        for ax_ in (top, bot):
            ax_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if j == 0:
            top.set_ylabel("计数率 (s$^{-1}$ keV$^{-1}$)")
            bot.set_ylabel("实测/模型 − 1 (%)")
            top.legend(loc="lower left", fontsize=9.5)
    # every observation: the residual of the 26-100 keV level
    ax = fig.add_subplot(gs[:, 3])
    lev = {"official": np.array([100 * (off[o][0][lo].sum() / off[o][1][lo].sum() - 1) for o in ids]),
           "ours": np.array([100 * (obs_o.loc[o].to_numpy()[lo].sum() / ours_o.loc[o].to_numpy()[lo].sum() - 1) for o in ids])}
    edges = np.linspace(-5, 5, 11)
    ax.hist([np.clip(lev["official"], -4.99, 4.99), np.clip(lev["ours"], -4.99, 4.99)], edges, color=[OFF, OURS], rwidth=0.86,
            label=[f"官方模型：标准差 {lev['official'].std(ddof=1):.1f}%", f"本模型：标准差 {lev['ours'].std(ddof=1):.1f}%"])
    for k in ("official", "ours"):
        numbers[f"level_{k}"] = {"mean": float(lev[k].mean()), "sd": float(lev[k].std(ddof=1)), "largest": float(np.abs(lev[k]).max())}
    numbers["left_out"] = a.flagged
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlabel("每次观测 26–100 keV 的残差 (%)")
    ax.set_ylabel("观测数")
    ax.set_title(f"{len(ids)} 次空天区观测\n每次观测的本底水平偏差", fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    save(fig, a.out, "spectra", numbers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=Path("E:/NeuBacH/m2_allm1/cross_live/test_predictions.parquet"))
    ap.add_argument("names", nargs="+")
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/0052-unified-against-trees"))
    ap.add_argument("--official", type=Path)
    ap.add_argument("--flags", type=Path, default=Path("E:/NeuBacH/inputs_v1/cache_all_lcs2/meta.parquet"))
    ap.add_argument("--out", type=Path, default=Path("out/report/stage"))
    a = ap.parse_args()
    for name in a.names:
        globals()[name](a)


if __name__ == "__main__":
    main()
