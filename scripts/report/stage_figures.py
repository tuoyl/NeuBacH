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
from astropy.io import fits  # noqa: E402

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
    if a.official:      # the same ratio with the official side read from the server: live exposure of the spectrum hpipeline made
        live = {}
        for d in sorted(a.official.glob("*/*/DONE")):
            e = d.parent
            live[e.parent.name] = live.get(e.parent.name, 0.0) + float(fits.getheader(product(e, "spec"), "SPECTRUM")["EXPOSURE"])
        m = rows[rows.obsid.isin(live)]
        off = m.obsid.map(live)
        dif = (m.good_time / off - 1) * 100
        numbers["server"] = {"source": str(a.official), "observations": int(len(m)), "years": [int(m.year.min()), int(m.year.max())],
                             "official_live_ks": float(off.sum() / 1e3), "our_criteria_ks": float(m.good_time.sum() / 1e3), "usable_ks": float(m.exposure.sum() / 1e3),
                             "ratio": float(m.exposure.sum() / off.sum()), "ratio_with_our_criteria": float(m.exposure.sum() / m.good_time.sum()),
                             "criteria_difference_percent": float((m.good_time.sum() / off.sum() - 1) * 100),
                             "criteria_difference_median_percent": float(dif.median()), "criteria_difference_worst_percent": float(dif.abs().max()),
                             "not_in_scorecard": sorted(set(live) - set(m.obsid))}
        print("server:", {k: v for k, v in numbers["server"].items() if k != "not_in_scorecard"})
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


def flagged_seconds(a, obsids):
    """(obsid, second) the products of the model flag and leave out: frozen position, box faults, the short-pulse state."""
    flags = pd.read_parquet(a.flags, columns=["obsid", "time", "frozen", "box_fault", "box_doubled", "short_state"])
    flags = flags[flags.obsid.astype(str).isin(set(obsids))]
    bad = flags[flags[["frozen", "box_fault", "box_doubled", "short_state"]].astype(bool).any(axis=1)]
    return set(zip(bad.obsid.astype(str), bad.time.astype("int64")))


def rebin(pi):
    """256 PI channels to the 39 bins of the model."""
    from neubach.data import dataset as D
    e = np.asarray(D.SPEC_EDGES)
    c = np.r_[0.0, np.cumsum(np.asarray(pi, float))]
    return c[e[1:]] - c[e[:-1]]


NAMES = {"gti": ("*_HE_gti.fits", "he_gti.fits"), "spec": ("*_HE_spec_g0.pha", "he_spec_g0.pha"), "bkg_spec": ("*_HE_specbkg.pha", "he_bkg_spec.pha"),
         "lc": ("*_HE_lc_27*-101*keV_*_g0.lc", "he_lc_g0.lc"), "bkg_lc": ("*_HE_lcbkg_27*-101*keV_*_all.lc", "he_bkg_lc_all.lc")}


def product(e, kind):
    """A file of an exposure directory: as hpipeline names it (hpipeline_job.sh), or as official_job.sh named it."""
    for pattern in NAMES[kind]:
        f = sorted(e.glob(pattern))
        if f:
            return f[0]
    raise FileNotFoundError(f"no {kind} in {e}")


def server(a):
    """The outputs of the official software on the server (scripts/server/official_job.sh), next to ours.

    Observed and official, as a user of the official software has them: the spectrum of hespecgen (counts, live
    exposure) and the background spectrum of hebkgmap (rate per live second), the 1 s light curve of helcgen without
    dead-time correction and the background light curve of hebkgmap (counts per clock second; its mean is the rate of
    the background spectrum times the live fraction). Ours: the cross-predictions, counts per clock second of [t, t + 1).
    The official 1 s bins are [T - 0.5, T + 0.5): a bin gets the mean of our two seconds it covers; the spectrum gets
    our seconds weighted by their overlap with the official good time (he_gti.fits), as a rate per live second (the
    official spectrum leaves out a little of its good time, up to 0.5 %: per-detector gaps and partial bins).

    Left out for both models, and listed: an observation of which more than 1 % of the official good time has no
    prediction of ours, or is flagged by the products of the model (the seconds they would not use)."""
    import pyarrow.parquet as pq
    from astropy.io import fits
    kev, mid, width, lo = bins()
    P = [f"p_{i:02d}" for i in range(len(mid))]
    exps = sorted(p.parent for p in a.official.glob("*/*/DONE"))
    ours = pq.read_table(a.predictions, columns=["obsid", "exp_id", "time", "live"] + P, filters=[("obsid", "in", sorted({p.parent.name for p in exps}))]).to_pandas()
    ours["obsid"], ours["exp_id"] = ours.obsid.astype(str), ours.exp_id.astype(str)
    key = flagged_seconds(a, set(ours.obsid))
    by_exp = {x: g.sort_values("time") for x, g in ours.groupby("exp_id")}
    spec, rows = {}, []
    prod = {}                      # --product: ours is the default product made inside the official good time (product_in_gti.py)
    if a.product:
        for f in sorted(a.product.glob("*_he_bkg.pha")):
            o = f.name.split("_")[0]
            lc = fits.getdata(a.product / f"{o}_he_lc.fits", "LC_26_100")
            sp_, tt = fits.getdata(f, "SPECTRUM"), np.asarray(lc["TIME"], float).round().astype("int64")
            prod[o] = (np.asarray(sp_["RATE"], float), pd.Series(np.asarray(lc["BKG"], float), index=tt), np.asarray(sp_["SYS_ERR"], float), pd.Series(np.asarray(lc["BKG_SYS"], float), index=tt),
                       np.asarray(fits.getdata(f, "COVAR"), float), json.loads((a.product / f"{o}_he_check.json").read_text(encoding="utf-8")))
    for e in exps:
        o, x = e.parent.name, e.name
        if x not in by_exp:
            continue
        t = by_exp[x].time.to_numpy("int64")
        p = by_exp[x][P].to_numpy(float)
        live_ = by_exp[x].live.to_numpy(float)
        ok = np.isfinite(p).all(axis=1) & np.isfinite(live_)
        bad = np.fromiter(((o, int(v)) in key for v in t), bool, len(t))
        g = fits.getdata(product(e, "gti"), "GTI0")
        w = np.zeros(len(t))
        for s0, s1 in zip(np.asarray(g["START"], float), np.asarray(g["STOP"], float)):
            w += np.clip(np.minimum(t + 1.0, s1) - np.maximum(t, s0), 0, 1)
        with fits.open(product(e, "spec")) as h:
            counts, live = np.asarray(h["SPECTRUM"].data["COUNTS"], float), float(h["SPECTRUM"].header["EXPOSURE"])
        bk = fits.getdata(product(e, "bkg_spec"), "SPECTRUM")
        rate, stat = np.asarray(bk["RATE"], float), np.asarray(bk["STAT_ERR"], float)
        r = spec.setdefault(o, {"obs": np.zeros(len(mid)), "official": np.zeros(len(mid)), "ours": np.zeros(len(mid)), "official_var": np.zeros(len(mid)), "exposure": 0.0, "gti": 0.0,
                                "covered": 0.0, "flagged": 0.0, "live_ours": 0.0, "start": float(np.min(g["START"]))})
        r["obs"] += rebin(counts); r["official"] += rebin(rate) * live; r["official_var"] += rebin(stat ** 2) * live ** 2; r["ours"] += (w[ok, None] * p[ok]).sum(axis=0)
        r["exposure"] += live; r["gti"] += float(np.sum(np.asarray(g["STOP"], float) - np.asarray(g["START"], float)))
        r["covered"] += float(w[ok].sum()); r["flagged"] += float(w[bad].sum()); r["live_ours"] += float((w[ok] * live_[ok]).sum())
        lc = fits.getdata(product(e, "lc"), 1)
        bl = fits.getdata(product(e, "bkg_lc"), 1)
        T = np.asarray(lc["TIME"], float)
        if not np.array_equal(T, np.asarray(bl["Time"], float)):
            raise SystemExit(f"{x}: the light curve and its background have different times")
        band, sys_ = np.where(ok, p[:, lo].sum(axis=1), np.nan), np.zeros(len(t))
        if a.product:
            band = prod[o][1].reindex(t).to_numpy() if o in prod else np.full(len(t), np.nan)
            sys_ = prod[o][3].reindex(t).to_numpy() if o in prod else np.full(len(t), np.nan)
        first = np.floor(T - 0.5 + 1e-6).astype("int64")
        frac = (T - 0.5) - first                                   # the part of the bin that lies in the second after ``first``
        pos = pd.Series(np.arange(len(t)), index=t)
        i0, i1 = pos.reindex(first).to_numpy(), pos.reindex(first + 1).to_numpy()
        def at(v):                                                 # a series of our whole seconds on the official bins
            v0 = np.where(np.isnan(i0), np.nan, v[np.nan_to_num(i0).astype(int)])
            v1 = np.where(np.isnan(i1), np.nan, v[np.nan_to_num(i1).astype(int)])
            return np.where(frac < 1e-6, v0, (1 - frac) * v0 + frac * v1)
        mine = at(band)
        whole = np.asarray(lc["FRACEXP"], float) > 0.999          # a bin at the edge of the good time that is only partly exposed is not used
        rows.append(pd.DataFrame({"obsid": o, "time": T, "obs": np.asarray(lc["COUNTS"], float), "official": np.asarray(bl["Rate"], float), "ours": mine,
                                  "official_err": np.asarray(bl["Error"], float), "ours_sys": at(sys_)})[whole])
    out_ = sorted(o for o, r in spec.items() if r["covered"] < 0.99 * r["gti"] or r["flagged"] > 0.01 * r["gti"] or (a.product and o not in prod))
    a.flagged = {"rule": "more than 1 % of the official good time without our prediction, or flagged by the model's products, or (with --product) no product",
                 "observations": {o: {"good_s": spec[o]["gti"], "with_prediction_s": spec[o]["covered"], "flagged_s": spec[o]["flagged"]} for o in out_}}
    spec = {o: r for o, r in spec.items() if o not in out_}
    for o, r in spec.items():      # as a rate per live second on the exposure of the official spectrum: the two do not cover exactly the same seconds
        r["ours"] = prod[o][0] * r["exposure"] if a.product else r["ours"] * r["exposure"] / r["live_ours"]
        r["official_err"] = np.sqrt(r["official_var"])
        r["ours_err"] = prod[o][2] * r["ours"] if a.product else np.zeros(len(mid))      # the direct output states no error
        if a.product:
            r["ours_cov"], r["check"] = prod[o][4], prod[o][5]
    m = pd.concat(rows, ignore_index=True)
    m = m[m.obsid.isin(spec) & np.isfinite(m.ours)]
    year = (EPOCH + pd.to_timedelta([r["start"] for r in spec.values()], unit="s")).year
    a.sample = {"source_of_official": "server", "software": "hxmtsoft v2.07 with its CALDB, as deployed on the server, run by its hpipeline (scripts/server/hpipeline_job.sh)",
                "observations": len(spec), "years": [int(year.min()), int(year.max())], "official_good_ks": float(sum(r["gti"] for r in spec.values()) / 1e3),
                "ours": f"the default product (tie on the changes, corrected by the occultations) made inside the official good time: {a.product}" if a.product
                else f"the direct output of the model: {a.predictions}",
                "left_out": a.flagged}
    print(f"server outputs: {len(spec)} observations of {int(year.min())}-{int(year.max())}, {a.sample['official_good_ks']:.0f} ks of official good time; left out {out_}")
    return m, spec, (kev, mid, width, lo)


def seconds(a):
    """The official good time second by second (26-100 keV) and observation by observation (39 bins): observed, the
    official background, ours. With --official <dir> from the outputs of the official software on the server
    (``server``); without it from the stored re-computation of hebkgmap (scripts/cross_year/official_lc.py), which
    is not a result until it has been checked against the server (docs/decisions.md, 2026-12-10)."""
    import pyarrow.parquet as pq
    if a.official:
        return server(a)
    kev, mid, width, lo = bins()
    z = np.load("D:/NeuBacH/official/direct/lc_good.npz", allow_pickle=True)
    sec = pd.DataFrame({"obsid": z["obsid"].astype(str), "time": z["time"].astype("int64"), "use": z["good"].astype(bool) & z["covered"].astype(bool),
                        "obs": z["obs"][:, 0], "official": z["official"][:, 0]})
    sec = sec[sec.use]
    S, P = [f"s_{i:02d}" for i in range(len(mid))], [f"p_{i:02d}" for i in range(len(mid))]
    ours = pq.read_table(a.predictions, columns=["obsid", "time"] + S + P, filters=[("obsid", "in", sorted(sec.obsid.unique()))]).to_pandas()
    ours["obsid"], ours["time"] = ours.obsid.astype(str), ours.time.astype("int64")
    ours["ours"] = ours[np.array(P)[lo]].sum(axis=1)
    m = sec.merge(ours, on=["obsid", "time"], how="inner")
    key = flagged_seconds(a, set(m.obsid))
    out_ = np.fromiter(((o, t_) in key for o, t_ in zip(m.obsid, m.time)), bool, len(m))
    a.flagged = {"rule": "seconds flagged by the model's products, left out for both models", "seconds": int(out_.sum()), "observations": sorted(set(m.obsid[out_]))}
    m = m[~out_]
    zs = np.load("D:/NeuBacH/official/compare/official_observation.npz", allow_pickle=True)
    g = m.groupby("obsid")
    obs_o, ours_o = g[S].sum(), g[P].sum()
    spec = {}
    for i, o in enumerate(zs["obsid"].astype(str)):
        if o in obs_o.index and o not in a.flagged["observations"]:
            k = zs["obs"][i].sum() / obs_o.loc[o].to_numpy().sum()       # our prediction at the counts of the stored official selection
            spec[o] = {"obs": zs["obs"][i], "official": zs["official"][i], "ours": ours_o.loc[o].to_numpy() * k, "exposure": float(zs["exposure"][i]),
                       "official_err": np.zeros(len(mid)), "ours_err": np.zeros(len(mid))}
    a.sample = {"source_of_official": "re-computation", "observations": len(spec), "left_out": a.flagged}
    print("official numbers: the re-computation from the source of hebkgmap, NOT checked against the server")
    return m[["obsid", "time", "obs", "official", "ours"]].assign(official_err=0.0, ours_sys=0.0), spec, (kev, mid, width, lo)


TYPICAL_TAGS = ["两个模型差别较小的一次（下四分位）", "差别居中的一次（中位）", "差别较大的一次（上四分位）"]
TYPICAL_RULE = ("of the observations with at least 2 ks of official good time, ranked by |level of the official background| - |level of ours| "
                "(26-100 keV), those at the lower quartile, the median and the upper quartile of that difference")


def typical(per):
    """Three typical observations (the user, 2026-12-14: a few typical ones): TYPICAL_RULE. ``per``: obsid -> official,
    ours (levels in per cent) and exposure_s."""
    ids = [o for o in sorted(per) if per[o]["exposure_s"] >= 2000.0]
    d = np.array([abs(per[o]["official"]) - abs(per[o]["ours"]) for o in ids])
    order = np.argsort(d, kind="stable")
    return [ids[order[int(round(q * (len(ids) - 1)))]] for q in (0.25, 0.5, 0.75)]


MAP_STEP = 16      # s: hebkgmap gives the error of its light curve at the points of its map, 16 s apart, and interpolates between them


def blocks(g, step=64):
    """Sums over blocks of ``step`` consecutive seconds (a gap starts a new block); blocks shorter than half are dropped.
    Errors of the block sums as the two models state them: ``official_err``, the Error column of hebkgmap taken as
    independent between the points of its map (MAP_STEP) and common to the seconds between them; ``ours_err``, BKG_SYS
    of the product, a fraction of the background common to the seconds of a bin."""
    t = g.time.to_numpy()
    run = np.cumsum(np.r_[True, np.diff(t) > 1.5])
    key = pd.Series(run).astype(str) + "_" + pd.Series((t - pd.Series(t).groupby(run).transform("min").to_numpy()) // step).astype(str)
    b = g.assign(key=key.to_numpy(), n=1).groupby("key", sort=False).agg(time=("time", "mean"), n=("n", "sum"), obs=("obs", "sum"), official=("official", "sum"),
                                                                           ours=("ours", "sum"), run=("time", "min"), e_off=("official_err", "mean"), ours_err=("ours_sys", "sum"))
    b["official_err"] = b.e_off * b.n / np.sqrt(np.maximum(b.n / MAP_STEP, 1.0))
    return b[b.n >= step // 2].sort_values("time")


def panels(mid_, bot, x, ob, er, models, shift):
    """The lower panels of XSPEC's ``plot ldata ratio delchi`` for two backgrounds: data / model - 1 in per cent and
    (data - model) / error, the error being that of the data and that the model states, in quadrature (what XSPEC does
    with the STAT_ERR of a background file). Returns chi2 per point of each model, with that error and with the
    counting error of the data alone."""
    out, top, span = {}, 0.0, 0.0
    for (k, mo, c, em), d in zip(models, shift):
        s = np.sqrt(er ** 2 + em ** 2)
        z = (ob - mo) / s
        mid_.errorbar(d(x), 100 * (ob / mo - 1), 100 * s / mo, fmt="o", ms=2.2, lw=0.7, color=c, zorder=3)
        bot.errorbar(d(x), z, 1.0, fmt="o", ms=2.2, lw=0.7, color=c, zorder=3)
        out[k], out[k + "_counting"] = float(np.mean(z ** 2)), float(np.mean(((ob - mo) / er) ** 2))
        top, span = max(top, float(np.abs(z).max())), max(span, float(np.percentile(100 * (np.abs(ob / mo - 1) + s / mo), 97)))
    for ax_ in (mid_, bot):
        ax_.axhline(0, color="#16A34A", lw=0.9, zorder=2)
    lim = max(3.0, np.ceil(top + 1.2))
    bot.set_ylim(-lim, lim)
    span = min(max(np.ceil(span + 0.5), 3.0), 15.0)
    mid_.set_ylim(-span, span)
    return out


def curves(a):
    """Light curves of three blank-sky observations, 26-100 keV, 64 s, as XSPEC would show a spectrum (ldata, ratio,
    delchi): the observed one with the two backgrounds over it, observed / model - 1, and (observed - model) / error."""
    m, spec, _ = seconds(a)
    expo = m.groupby("obsid").size().sort_values(ascending=False)
    pick = list(expo.index[::max(len(expo) // 6, 1)][:3]) if a.official else list(expo.index[::6][:3])     # by rank of exposure: chosen without looking at the result
    if a.official and a.examples:                                # the rule frozen with assess: our median, our worst, the official's worst
        ex_ = json.loads(a.examples.read_text(encoding="utf-8"))["examples"]
        pick = [ex_["median_of_ours"], ex_["worst_of_ours"], ex_["worst_of_official"]]
        tag = {pick[0]: "本模型水平居中的一次", pick[1]: "本模型水平最差的一次", pick[2]: "官方模型水平最差的一次"}
    else:
        tag = {}
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 6.1), gridspec_kw={"height_ratios": [2.0, 1, 1], "hspace": 0.07, "wspace": 0.2}, sharex="col")
    numbers = {**a.sample, "examples": {}, "errors": "data: counting; official: Error of hebkgmap, independent between the 16 s points of its map; ours: BKG_SYS of the product; in quadrature"}
    for j, o in enumerate(pick):
        b = blocks(m[m.obsid == o].sort_values("time"))
        x = np.arange(len(b)) * 64 / 1e3
        top, mid_, bot = axes[0, j], axes[1, j], axes[2, j]
        n = b.n.to_numpy()
        ob, er = b.obs.to_numpy() / n, np.sqrt(b.obs.to_numpy()) / n
        models = [("official", b.official.to_numpy() / n, OFF, b.official_err.to_numpy() / n), ("ours", b.ours.to_numpy() / n, OURS, b.ours_err.to_numpy() / n)]
        top.errorbar(x, ob, er, fmt="o", ms=2.6, lw=0.7, color=INK, label="实测", zorder=3)
        for (k, mo, c, em), name in zip(models, ("官方模型 (hebkgmap)", "本模型")):
            top.fill_between(x, mo - em, mo + em, color=c, alpha=0.16, lw=0)
            top.plot(x, mo, color=c, lw=1.8, label=name)
        chi = panels(mid_, bot, x, ob, er, models, (lambda v: v + 0.012, lambda v: v - 0.012))
        bot.set_xlabel("好时间首尾相接后的时间 (ks)")
        r = {k: 100 * (b.obs / b[k] - 1) for k in ("official", "ours")}
        numbers["examples"][o] = {"blocks": int(len(b)), "mean_official": float(100 * (b.obs.sum() / b.official.sum() - 1)), "mean_ours": float(100 * (b.obs.sum() / b.ours.sum() - 1)),
                                      "rms_official": float(np.sqrt(np.mean(r["official"] ** 2))), "rms_ours": float(np.sqrt(np.mean(r["ours"] ** 2))),
                                      "poisson": float(100 * np.mean(np.sqrt(b.obs) / b.obs)), **{f"chi2_{k}": v for k, v in chi.items()},
                                      "stated_error_official": float(100 * np.mean(b.official_err / b.official)), "stated_error_ours": float(100 * np.mean(b.ours_err / b.ours))}
        e = numbers["examples"][o]
        top.set_title(f"{o}{'，' + tag[o] if o in tag else ''}\n残差均方根 官方 {e['rms_official']:.1f}% 本模型 {e['rms_ours']:.1f}%｜$\\chi^2$/点 {chi['official']:.1f}，{chi['ours']:.1f}", fontsize=9.5, loc="left")
        top.set_ylim(top.get_ylim()[0], top.get_ylim()[1] + 0.16 * np.ptp(top.get_ylim()))
        if j == 0:
            top.set_ylabel("26–100 keV 计数率 (s$^{-1}$)")
            mid_.set_ylabel("比值 − 1 (%)")
            bot.set_ylabel("残差/误差 ($\\sigma$)")
            top.legend(loc="upper right", ncol=3, fontsize=9, handlelength=1.4, columnspacing=1.0)
    # every observation: the 64 s residuals pooled, and what counting noise alone gives
    allb = pd.concat([blocks(g.sort_values("time")) for _, g in m.groupby("obsid")])
    numbers["pooled"] = {"observations": int(m.obsid.nunique()), "blocks": int(len(allb)), "poisson": float(100 * np.sqrt(np.mean(1 / allb.obs))),
                         **{f"rms_{k}": float(100 * np.sqrt(np.mean((allb.obs / allb[k] - 1) ** 2))) for k in ("official", "ours")},
                         **{f"chi2_{k}": float(np.mean((allb.obs - allb[k]) ** 2 / (allb.obs + allb[f"{k}_err"] ** 2))) for k in ("official", "ours")},
                         **{f"chi2_counting_{k}": float(np.mean((allb.obs - allb[k]) ** 2 / allb.obs)) for k in ("official", "ours")},
                         **{f"stated_error_{k}": float(100 * np.mean(allb[f"{k}_err"] / allb[k])) for k in ("official", "ours")}}
    for k in ("official", "ours"):
        numbers["pooled"][f"beyond_noise_{k}"] = float(np.sqrt(max(numbers["pooled"][f"rms_{k}"] ** 2 - numbers["pooled"]["poisson"] ** 2, 0)))
    print(numbers["pooled"])
    save(fig, a.out, "curves", numbers)


def curves_time(a):
    """Light curves of the three example observations on the real time axis, 26-100 keV, one point a second, the good
    times not joined (the user, 2026-12-11): what each side gives its user, where it gives it.

    Official: the 1 s light curve of helcgen and the background light curve of hebkgmap, both in the good time of
    hpipeline. Ours: the default product in its own usable time with a light curve of 1 s (--usable: the directory
    of ``product_in_gti.py --usable``). Observed counts are drawn for every second either side has; the two bars under
    the curves are the seconds each background covers. Nothing is fitted or averaged."""
    from astropy.io import fits
    if a.typical:                                       # the examples of the spectra figure (TYPICAL_RULE), with a residual panel
        pick = json.loads((a.out / "spectra.json").read_text(encoding="utf-8"))["typical"]
        tag = dict(zip(pick, TYPICAL_TAGS))
    else:
        ex_ = json.loads(a.examples.read_text(encoding="utf-8"))["examples"]
        pick = [ex_["median_of_ours"], ex_["worst_of_ours"], ex_["worst_of_official"]]
        tag = {pick[0]: "本模型水平居中的一次", pick[1]: "本模型水平最差的一次", pick[2]: "官方模型水平最差的一次"}

    def residual(t, c, b, e, official, step=64):
        """Observed / model - 1 in per cent in blocks of ``step`` s of consecutive seconds (shorter than half: dropped),
        with the counting error and the error the model states in quadrature (as ``blocks``)."""
        out = []
        for g in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 1.5) + 1):
            for k in range(0, len(g), step):
                q = g[k:k + step]
                if len(q) < step // 2:
                    continue
                C, B = c[q].sum(), b[q].sum()
                em = e[q].mean() * len(q) / np.sqrt(max(len(q) / MAP_STEP, 1.0)) if official else e[q].sum()
                out.append((t[q].mean(), 100 * (C / B - 1), 100 * np.sqrt(C + em ** 2) / B))
        return np.array(out).T

    def broken(t, y):                                   # a line that stops where the seconds stop
        gap = np.flatnonzero(np.diff(t) > 1.5) + 1
        return np.insert(t, gap, np.nan), np.insert(y, gap, np.nan)

    def spans(t):                                       # the stretches of consecutive seconds, as (start, length)
        cut = np.flatnonzero(np.diff(t) > 1.5) + 1
        return [(g[0], g[-1] - g[0] + 1.0) for g in np.split(t, cut) if len(g)]

    if a.typical:
        fig = plt.figure(figsize=(13.2, 6.6))
        gs = fig.add_gridspec(8, 1, height_ratios=[2, 1, 0.55, 2, 1, 0.55, 2, 1], hspace=0.08, left=0.055, right=0.855, top=0.935, bottom=0.08)
        axes = [fig.add_subplot(gs[k]) for k in (0, 3, 6)]
        lower = [fig.add_subplot(gs[k + 1], sharex=axes[n]) for n, k in enumerate((0, 3, 6))]
    else:
        fig, axes = plt.subplots(3, 1, figsize=(13.2, 5.5), gridspec_kw={"hspace": 0.62})
        fig.subplots_adjust(left=0.055, right=0.855, top=0.93, bottom=0.095)
    numbers = {"what": "1 s points on the real time axis; observed counts where either side has them", "official": str(a.official), "ours": str(a.usable), "examples": {}}
    for j, (ax, o) in enumerate(zip(axes, pick)):
        lc = fits.getdata(a.usable / f"{o}_he_lc.fits", "LC_26_100")
        tu, cu, bu = np.asarray(lc["TIME"], float), np.asarray(lc["COUNTS"], float), np.asarray(lc["BKG"], float)
        to, co, bo, eo = [], [], [], []
        for e in sorted(d.parent for d in a.official.glob(f"{o}/*/DONE")):
            l, b = fits.getdata(product(e, "lc"), 1), fits.getdata(product(e, "bkg_lc"), 1)
            to.append(np.asarray(l["TIME"], float)); co.append(np.asarray(l["COUNTS"], float)); bo.append(np.asarray(b["Rate"], float)); eo.append(np.asarray(b["Error"], float))
        to, co, bo, eo = np.concatenate(to), np.concatenate(co), np.concatenate(bo), np.concatenate(eo)
        k = np.argsort(to); to, co, bo, eo = to[k], co[k], bo[k], eo[k]
        su = np.asarray(lc["BKG_SYS"], float)
        k = np.argsort(tu); tu, cu, bu, su = tu[k], cu[k], bu[k], su[k]
        t0 = min(tu[0], to[0])
        x = lambda t: (t - t0) / 1e3                    # noqa: E731
        ax.plot(x(to), co, ".", ms=1.6, color=GREY, alpha=0.55, rasterized=True, zorder=1)
        ax.plot(x(tu), cu, ".", ms=1.6, color=GREY, alpha=0.55, rasterized=True, zorder=1, label="实测（1 s 一点）")
        for t, y, c, z, name in ((to, bo, OFF, 3, "官方模型 (hebkgmap)"), (tu, bu, OURS, 4, "本模型")):
            tb, yb = broken(t, y)                       # broken in seconds, drawn in ks
            ax.plot(x(tb), yb, color=c, lw=1.7, zorder=z, label=name)
        every = np.concatenate([co, cu])
        lo_, hi_ = np.percentile(every, [0.3, 99.7])
        h = hi_ - lo_
        ax.set_ylim(lo_ - 0.40 * h, hi_ + 0.06 * h)
        for row, (t, c, name) in enumerate(((to, OFF, "官方好时间"), (tu, OURS, "本模型可用时间"))):
            y = lo_ - (0.12 + 0.17 * row) * h
            ax.broken_barh([(x(a_), w / 1e3) for a_, w in spans(t)], (y - 0.045 * h, 0.09 * h), color=c, lw=0)
            ax.text(1.008, y, f"{name} {len(t) / 1e3:.1f} ks", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9, color=c, fontweight="bold")
        numbers["examples"][o] = {"official_good_s": int(len(to)), "usable_s": int(len(tu)), "ratio": float(len(tu) / len(to)), "span_s": float(max(tu[-1], to[-1]) - t0),
                                  "mean_official": float(100 * (co.sum() / bo.sum() - 1)), "mean_ours": float(100 * (cu.sum() / bu.sum() - 1))}
        ax.set_title(f"{o}，{tag[o]}", fontsize=10, loc="left", pad=3)
        if a.typical:
            lo2, top_ = lower[j], 3.0
            for (t, c, b, e, off, col, name, dx) in ((to, co, bo, eo, True, OFF, "official", -6.0), (tu, cu, bu, su, False, OURS, "ours", 6.0)):
                r = residual(t, c, b, e, off)
                lo2.errorbar(x(r[0] + dx), r[1], r[2], fmt="o", ms=2.4, lw=0.8, color=col, zorder=3 if off else 4)
                numbers["examples"][o][f"rms_64s_{name}"] = float(np.sqrt(np.mean(r[1] ** 2)))
                numbers["examples"][o][f"chi2_64s_{name}"] = float(np.mean((r[1] / r[2]) ** 2))
                top_ = max(top_, float(np.percentile(np.abs(r[1]) + r[2], 97)))
            lo2.axhline(0, color="#16A34A", lw=0.9, zorder=2)
            top_ = min(np.ceil(top_ + 0.5), 12.0)
            lo2.set_ylim(-top_, top_)
            lo2.set_ylabel("残差 (%)", fontsize=9)
            lo2.tick_params(labelsize=9)
            ex2 = numbers["examples"][o]
            lo2.text(1.008, 0.5, f"64 s 残差均方根\n官方 {ex2['rms_64s_official']:.1f}%\n本模型 {ex2['rms_64s_ours']:.1f}%", transform=lo2.transAxes, va="center", ha="left", fontsize=9, color=INK)
            plt.setp(ax.get_xticklabels(), visible=False)
        ax.set_xlim(-0.01 * x(max(tu[-1], to[-1])), 1.01 * x(max(tu[-1], to[-1])))
        ax.set_ylabel("计数率 (s$^{-1}$)")
        ax.tick_params(labelsize=9)
        if j == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.62, 1.33), ncol=3, fontsize=9.5, frameon=False, handlelength=1.6, markerscale=5)
    (lower[-1] if a.typical else axes[-1]).set_xlabel("从这次观测开始算起的时间 (ks)，真实时间轴，好时间不拼接；上：1 s 一点；下：实测/模型 − 1，64 s 一点，误差含模型自带的误差")
    print(numbers["examples"])
    save(fig, a.out, "curves_time", numbers)


def spectra(a):
    """Spectra of three blank-sky observations in the official good time, as XSPEC shows them (plot ldata ratio delchi):
    the observed spectrum with the two backgrounds over it, observed / model - 1, and (observed - model) / error. The
    error is that of the observed counts and that each background file states (STAT_ERR of hebkgmap, which holds its
    statistics and its systematic term; SYS_ERR of our product), in quadrature; channels of a bin add in quadrature, as
    XSPEC does when it groups. A second figure, ``levels``: the 26-100 keV level of every observation."""
    m, spec, (kev, mid, width, lo) = seconds(a)
    ids = sorted(spec)
    expo = pd.Series({o: spec[o]["exposure"] for o in ids}).sort_values(ascending=False)
    pick = list(expo.index[::max(len(expo) // 6, 1)][:3]) if a.official else list(expo.index[::6][:3])     # by rank of exposure: chosen without looking at the result
    if a.official and a.examples:                                # the rule frozen with assess: our median, our worst, the official's worst
        ex_ = json.loads(a.examples.read_text(encoding="utf-8"))["examples"]
        pick = [ex_["median_of_ours"], ex_["worst_of_ours"], ex_["worst_of_official"]]
        tag = {pick[0]: "本模型水平居中的一次", pick[1]: "本模型水平最差的一次", pick[2]: "官方模型水平最差的一次"}
    else:
        tag = {}
    if a.typical:
        per0 = {o: {"official": 100 * (spec[o]["obs"][lo].sum() / spec[o]["official"][lo].sum() - 1), "ours": 100 * (spec[o]["obs"][lo].sum() / spec[o]["ours"][lo].sum() - 1),
                    "exposure_s": float(spec[o]["exposure"])} for o in ids}
        pick = typical(per0)
        tag = dict(zip(pick, TYPICAL_TAGS))
    if a.typical:                                        # the spectrum and delchi only (the user, 2026-12-14)
        fig, ax2 = plt.subplots(2, 3, figsize=(13.2, 5.6), gridspec_kw={"height_ratios": [1.7, 1], "hspace": 0.07, "wspace": 0.2}, sharex="col")
        hidden = plt.figure().subplots(1, 3)
        axes = np.array([ax2[0], hidden, ax2[1]])
    else:
        fig, axes = plt.subplots(3, 3, figsize=(13.2, 6.1), gridspec_kw={"height_ratios": [2.0, 1, 1], "hspace": 0.07, "wspace": 0.2}, sharex="col")
    numbers = {**a.sample, "examples": {}, "errors": "data: counting; official: STAT_ERR of hebkgmap (statistics and its systematic term), channels of a bin in quadrature; ours: SYS_ERR of the product; in quadrature"}
    chi_of = lambda o, k: float(np.mean((spec[o]["obs"] - spec[o][k]) ** 2 / (spec[o]["obs"] + spec[o][f"{k}_err"] ** 2)))  # noqa: E731
    for j, o in enumerate(pick):
        top, mid_, bot = axes[0, j], axes[1, j], axes[2, j]
        ob, of, ou, ex = spec[o]["obs"], spec[o]["official"], spec[o]["ours"], spec[o]["exposure"]
        top.errorbar(mid, ob / ex / width, np.sqrt(ob) / ex / width, xerr=width / 2, fmt="none", lw=0.9, color=INK, label="实测", zorder=3)
        top.step(kev, np.r_[of, of[-1]] / ex / np.r_[width, width[-1]], where="post", color=OFF, lw=1.5, label="官方模型 (hebkgmap)")
        top.step(kev, np.r_[ou, ou[-1]] / ex / np.r_[width, width[-1]], where="post", color=OURS, lw=1.5, label="本模型")
        for ax_ in (top, mid_, bot):
            ax_.set_xscale("log")
        top.set_yscale("log")
        chi = panels(mid_, bot, mid, ob, np.sqrt(ob), [("official", of, OFF, spec[o]["official_err"]), ("ours", ou, OURS, spec[o]["ours_err"])], (lambda v: v * 1.012, lambda v: v * 0.988))
        bot.set_xticks([30, 50, 100, 200], ["30", "50", "100", "200"])
        bot.set_xlabel("能量 (keV)")
        rms = {k: float(np.sqrt(np.mean((100 * (ob / mo - 1)) ** 2))) for k, mo in (("official", of), ("ours", ou))}
        numbers["examples"][o] = {"exposure_s": float(ex), **{f"rms_{k}": v for k, v in rms.items()}, **{f"chi2_{k}": v for k, v in chi.items()},
                                  **{f"level_{k}": float(100 * (ob[lo].sum() / mo[lo].sum() - 1)) for k, mo in (("official", of), ("ours", ou))}}
        if a.typical:
            lv = numbers["examples"][o]
            top.set_title(f"{o}，{ex / 1e3:.1f} ks，{tag[o].split('（')[0]}\n26–100 keV 水平偏差：官方 {lv['level_official']:+.1f}%，本模型 {lv['level_ours']:+.1f}%", fontsize=9.5, loc="left")
            for ax_ in (top, mid_, bot):
                ax_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if j == 0:
                top.set_ylabel("计数率 (s$^{-1}$ keV$^{-1}$)"); bot.set_ylabel("del：(实测 − 模型)/误差")
                top.legend(loc="upper right", fontsize=9.5)
            continue
        top.set_title(f"{o}，{ex / 1e3:.1f} ks{'，' + tag[o] if o in tag else ''}\n残差均方根 官方 {rms['official']:.1f}% 本模型 {rms['ours']:.1f}%｜$\\chi^2$/道 {chi['official']:.1f}，{chi['ours']:.1f}", fontsize=9.5, loc="left")
        for ax_ in (top, mid_, bot):
            ax_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if j == 0:
            top.set_ylabel("计数率 (s$^{-1}$ keV$^{-1}$)")
            mid_.set_ylabel("比值 − 1 (%)")
            bot.set_ylabel("残差/误差 ($\\sigma$)")
            top.legend(loc="upper right", fontsize=9.5)
    # every observation: chi2 per bin of its spectrum, the residual of the 26-100 keV level, and of each of the 39 bins
    lev = {k: np.array([100 * (spec[o]["obs"][lo].sum() / spec[o][k][lo].sum() - 1) for o in ids]) for k in ("official", "ours")}
    span = 5 if max(np.percentile(np.abs(lev["official"]), 90), np.percentile(np.abs(lev["ours"]), 90)) < 5 else 10
    edges = np.linspace(-span, span, 11)
    fig2, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.hist([np.clip(lev["official"], -span + 0.01, span - 0.01), np.clip(lev["ours"], -span + 0.01, span - 0.01)], edges, color=[OFF, OURS], rwidth=0.86,
            label=[f"官方模型：均值 {lev['official'].mean():+.1f}%，标准差 {lev['official'].std(ddof=1):.1f}%", f"本模型：均值 {lev['ours'].mean():+.1f}%，标准差 {lev['ours'].std(ddof=1):.1f}%"])
    for k in ("official", "ours"):
        numbers[f"level_{k}"] = {"mean": float(lev[k].mean()), "sd": float(lev[k].std(ddof=1)), "largest": float(np.abs(lev[k]).max()),
                                 "rms": float(np.sqrt(np.mean(lev[k] ** 2))), "beyond_range": int((np.abs(lev[k]) >= span).sum())}
        per_bin = np.array([100 * (spec[o]["obs"] / spec[o][k] - 1) for o in ids])
        chi2 = np.array([chi_of(o, k) for o in ids])
        stated = np.array([100 * spec[o][f"{k}_err"] / spec[o][k] for o in ids])
        numbers[f"bins_{k}"] = {"rms_all": float(np.sqrt(np.nanmean(per_bin ** 2))), "mean_by_bin": [float(v) for v in np.nanmean(per_bin, axis=0)],
                                "chi2_median": float(np.median(chi2)), "chi2_mean": float(chi2.mean()), "stated_error_median": float(np.median(stated)),
                                "chi2_counting_median": float(np.median([np.mean((spec[o]["obs"] - spec[o][k]) ** 2 / spec[o]["obs"]) for o in ids]))}
    numbers["rms_smaller_with_ours"] = int(sum(np.mean((spec[o]["obs"] / spec[o]["ours"] - 1) ** 2) < np.mean((spec[o]["obs"] / spec[o]["official"] - 1) ** 2) for o in ids))
    numbers["per_observation"] = {o: {"official": float(lev["official"][i]), "ours": float(lev["ours"][i]), "exposure_s": float(spec[o]["exposure"])} for i, o in enumerate(ids)}
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlabel("每次观测 26–100 keV 的残差 (%)")
    ax.set_ylabel("观测数")
    ax.set_title(f"{len(ids)} 次空天区观测：每次观测的本底水平偏差", fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig2.tight_layout()
    save(fig2, a.out, "levels", {k: numbers[k] for k in numbers if k not in ("examples", "per_observation")})
    if a.typical:
        numbers["typical"], numbers["typical_rule"] = pick, TYPICAL_RULE
    save(fig, a.out, "spectra", numbers)


def assess(a):
    """Where the residual of each background is, on the blank sky inside the official good time: the level of an
    observation (26-100 keV and 100-250 keV), the structure in energy that stays when all observations are averaged,
    the scatter of a bin once the level of the observation is taken out, and the level against the error each
    background states. With --product our level error comes from the covariance of the product."""
    m, spec, (kev, mid, width, lo) = seconds(a)
    ids = sorted(spec, key=lambda o: spec[o].get("start", 0.0))
    hi = slice(21, len(mid))
    date = EPOCH + pd.to_timedelta([spec[o].get("start", 0.0) for o in ids], unit="s")
    num = {**a.sample, "bands": {"low": "26-100 keV (bins 0-20)", "high": "100-250 keV (bins 21-38)", "h1": "102-154 keV (bins 21-29)", "h2": "154-258 keV (bins 30-38)"}}
    R, L, E, P = {}, {}, {}, {}
    for k in ("official", "ours"):
        R[k] = np.array([spec[o]["obs"] / spec[o][k] - 1 for o in ids])
        for band, sl in (("low", lo), ("high", hi), ("h1", slice(21, 30)), ("h2", slice(30, len(mid)))):
            ob = np.array([spec[o]["obs"][sl].sum() for o in ids])
            mo = np.array([spec[o][k][sl].sum() for o in ids])
            if k == "ours" and all("ours_cov" in spec[o] for o in ids):
                ix = np.arange(len(mid))[sl]
                em = np.array([np.sqrt(spec[o][k][ix] @ spec[o]["ours_cov"][np.ix_(ix, ix)] @ spec[o][k][ix]) for o in ids])
            else:
                em = np.array([np.sqrt((spec[o][f"{k}_err"][sl] ** 2).sum()) for o in ids])
            L[k, band], E[k, band] = 100 * (ob / mo - 1), 100 * np.sqrt(ob + em ** 2) / mo
            full = 100 * np.sqrt(ob + np.array([spec[o][f"{k}_err"][sl].sum() for o in ids]) ** 2) / mo      # the channels' errors taken as one common error
            P[k, band] = L[k, band] / E[k, band]
            num[f"{k}_{band}"] = {"mean": float(L[k, band].mean()), "error_of_mean": float(L[k, band].std(ddof=1) / np.sqrt(len(ids))), "sd": float(L[k, band].std(ddof=1)),
                                  "rms": float(np.sqrt(np.mean(L[k, band] ** 2))), "largest": float(np.abs(L[k, band]).max()),
                                  "median_abs": float(np.median(np.abs(L[k, band]))), "p90_abs": float(np.percentile(np.abs(L[k, band]), 90)),
                                  "share_beyond_1": float((np.abs(L[k, band]) > 1.0).mean()),
                                  "stated_error_median": float(np.median(E[k, band])), "pull_rms": float(np.sqrt(np.mean(P[k, band] ** 2))),
                                  "stated_error_if_common_median": float(np.median(full)), "pull_rms_if_common": float(np.sqrt(np.mean((L[k, band] / full) ** 2)))}
        w = np.array([spec[o]["obs"] for o in ids])
        mean_bin = 100 * (w.sum(0) / np.array([spec[o][k] for o in ids]).sum(0) - 1)             # all observations summed
        shape = 100 * R[k] - np.array([100 * (spec[o]["obs"].sum() / spec[o][k].sum() - 1) for o in ids])[:, None]   # the level of the observation taken out
        noise = 100 * np.sqrt(np.mean(1 / w, axis=0))
        num[f"{k}_structure"] = {"summed_residual_by_bin": [float(v) for v in mean_bin], "rms": float(np.sqrt(np.mean(mean_bin ** 2))), "largest": float(np.abs(mean_bin).max()),
                                 "shape_scatter_by_bin": [float(v) for v in shape.std(0, ddof=1)], "shape_scatter_median": float(np.median(shape.std(0, ddof=1))),
                                 "shape_beyond_counting_median": float(np.median(np.sqrt(np.maximum(shape.std(0, ddof=1) ** 2 - noise ** 2, 0)))),
                                 "counting_median": float(np.median(noise))}
        R[k, "mean"], R[k, "shape"], R[k, "sem"] = mean_bin, shape.std(0, ddof=1), 100 * R[k].std(0, ddof=1) / np.sqrt(len(ids))
    num["observations_where_ours_is_nearer"] = {band: int((np.abs(L["ours", band]) < np.abs(L["official", band])).sum()) for band in ("low", "high")}
    occ = np.array([bool(spec[o].get("check", {}).get("occultation", {}).get("applied", False)) for o in ids])
    if any("check" in spec[o] for o in ids):
        num["ours_by_occultation"] = {name: {"observations": int(s_.sum()), "mean": float(L["ours", "low"][s_].mean()) if s_.any() else None,
                                             "sd": float(L["ours", "low"][s_].std(ddof=1)) if s_.sum() > 1 else None, "rms": float(np.sqrt(np.mean(L["ours", "low"][s_] ** 2))) if s_.any() else None}
                                      for name, s_ in (("corrected by its occultations", occ), ("no occulted seconds", ~occ))}
    start = np.array([spec[o].get("start", 0.0) for o in ids])
    batch = np.cumsum(np.r_[0, np.diff(start) > 86400.0])                                 # ids are in order of start
    num["batches"] = {"count": int(batch.max() + 1), "rule": "observations that follow each other within one day",
                      **{f"{k}_sd_of_batch_means": float(np.std([L[k, "low"][batch == b].mean() for b in range(batch.max() + 1)], ddof=1)) for k in ("official", "ours")}}
    num["frozen"] = ("quantities to be quoted from the full sample, fixed in a commit before the observations beyond the first 41 were read: for each background the "
                     "26-100 keV level per observation (mean and its error, sd, median and 90th percentile of the absolute value, share beyond 1 %, largest), the number of "
                     "observations in which ours is nearer, the scatter of a bin with the level taken out against counting, the number of batches. Examples for figures: "
                     "the observation at the median and the one at the maximum of our absolute level.")
    order = np.argsort(np.abs(L["ours", "low"]))
    num["examples"] = {"median_of_ours": ids[order[len(ids) // 2]], "worst_of_ours": ids[order[-1]], "worst_of_official": ids[int(np.argmax(np.abs(L["official", "low"])))]}
    num["by_year"] = {int(y): {"observations": int((date.year == y).sum()), **{f"{k}_{band}_mean": float(L[k, band][date.year == y].mean()) for k in ("official", "ours") for band in ("low", "high")},
                               **{f"{k}_low_sd": float(L[k, "low"][date.year == y].std(ddof=1)) if (date.year == y).sum() > 1 else None for k in ("official", "ours")}} for y in sorted(set(date.year))}
    num["per_observation"] = {o: {"date": str(date[i].date()), "official_low": float(L["official", "low"][i]), "ours_low": float(L["ours", "low"][i]),
                                  "official_high": float(L["official", "high"][i]), "ours_high": float(L["ours", "high"][i]), "occultation_applied": bool(occ[i])} for i, o in enumerate(ids)}
    fig, ax = plt.subplots(2, 2, figsize=(13.2, 7.4), gridspec_kw={"hspace": 0.32, "wspace": 0.2})
    name = {"official": "官方模型", "ours": "本模型"}
    x = np.arange(len(ids))
    for k, c, dx in (("official", OFF, -0.15), ("ours", OURS, 0.15)):
        n = num[f"{k}_low"]
        ax[0, 0].errorbar(x + dx, L[k, "low"], E[k, "low"], fmt="o", ms=3, lw=0.8, color=c, label=f"{name[k]}：均值 {n['mean']:+.2f}%，弥散 {n['sd']:.2f}%，自带误差 {n['stated_error_median']:.2f}%" + (f"–{n['stated_error_if_common_median']:.1f}%" if k == "official" else ""))
        ax[0, 1].errorbar(mid * (1 + dx / 12), R[k, "mean"], R[k, "sem"], fmt="o", ms=3, lw=0.8, color=c, label=f"{name[k]}：均方根 {num[f'{k}_structure']['rms']:.2f}%，最大 {num[f'{k}_structure']['largest']:.1f}%")
        ax[1, 0].step(kev, np.r_[R[k, "shape"], R[k, "shape"][-1]], where="post", color=c, lw=1.6, label=f"{name[k]}：中位数 {num[f'{k}_structure']['shape_scatter_median']:.2f}%")
        ax[1, 1].hist(np.clip(P[k, "low"], -5.9, 5.9), np.linspace(-6, 6, 25), histtype="stepfilled", alpha=0.35, color=c, label=f"{name[k]}：均方根 {num[f'{k}_low']['pull_rms']:.2f}" + (f"（各道误差独立）；同向时 {num[f'{k}_low']['pull_rms_if_common']:.2f}" if k == "official" else ""))
    if (~occ).any() and occ.any():
        ax[0, 0].plot(x[~occ] + 0.15, L["ours", "low"][~occ], "o", ms=8, mfc="none", mec=OURS, mew=1.0, label="本模型：没有地球遮挡时段可用的观测")
    ax[1, 0].step(kev, np.r_[100 * np.sqrt(np.mean(1 / w, axis=0)), 0], where="post", color=GREY, lw=1.0, ls="--", label="计数涨落")
    ax[0, 0].axhline(0, color="#16A34A", lw=0.9); ax[0, 1].axhline(0, color="#16A34A", lw=0.9)
    step = max(len(ids) // 8, 1)
    ax[0, 0].set_xticks(x[::step], [str(d.date())[:7] for d in date[::step]], fontsize=8.5)
    ax[0, 0].set_ylabel("26–100 keV 实测/模型 − 1 (%)"); ax[0, 0].set_title(f"(a) 每次观测的整体水平（{len(ids)} 次，按时间排序）", fontsize=10.5, loc="left")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_xticks([30, 50, 100, 200], ["30", "50", "100", "200"]); ax[0, 1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0, 1].set_xlabel("能量 (keV)"); ax[0, 1].set_ylabel("全部观测合并后 实测/模型 − 1 (%)"); ax[0, 1].set_title("(b) 全部观测合并后的残差（误差棒：各次观测之间弥散给出的均值误差）", fontsize=10.5, loc="left")
    ax[1, 0].set_xscale("log"); ax[1, 0].set_xticks([30, 50, 100, 200], ["30", "50", "100", "200"]); ax[1, 0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1, 0].set_xlabel("能量 (keV)"); ax[1, 0].set_ylabel("各道残差在观测之间的弥散 (%)"); ax[1, 0].set_title("(c) 扣掉每次观测的整体水平后，谱形的涨落", fontsize=10.5, loc="left")
    ax[1, 1].set_xlabel("26–100 keV 水平残差 / 误差"); ax[1, 1].set_ylabel("观测数"); ax[1, 1].set_title("(d) 水平残差与各自给出的误差是否相符（相符时均方根为 1）", fontsize=10.5, loc="left")
    for q in ax.ravel():
        q.legend(fontsize=8.5, loc="best")
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
    save(fig, a.out, "assess", num)
    print({k: num[k] for k in ("official_low", "ours_low", "official_high", "ours_high", "observations_where_ours_is_nearer")})
    print({k: {a_: b_ for a_, b_ in num[k].items() if "by_bin" not in a_} for k in ("official_structure", "ours_structure")})
    print(num.get("ours_by_occultation")); print(num["by_year"])


def level_bands(a):
    """The level of each observation in the two bands of assess.json (26-100 and 100-250 keV), the official background
    and ours side by side: the numbers are those of assess, this is only their figure."""
    A = json.loads((a.out / "assess.json").read_text(encoding="utf-8"))
    per = A["per_observation"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), sharey=True, gridspec_kw={"wspace": 0.06})
    edges = np.arange(-5.5, 5.51, 1.0)
    for ax, band, label in zip(axes, ("low", "high"), ("26–100 keV", "100–250 keV")):
        for k, (who, col, name) in enumerate((("official", OFF, "官方模型"), ("ours", OURS, "本模型"))):
            v = np.clip([per[o][f"{who}_{band}"] for o in per], -5.4, 5.4)
            h, _ = np.histogram(v, edges)
            st = A[f"{who}_{band}"]
            ax.bar(edges[:-1] + 0.5 - 0.21 + 0.42 * k, h, 0.4, color=col,
                   label=f"{name}：弥散 {st['sd']:.1f}%，超过 1% 的 {100 * st['share_beyond_1']:.0f}%，平均 {st['mean']:+.1f}%")
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(label, fontsize=12, loc="left")
        ax.set_xlabel("每次观测的水平偏差：实测/模型 − 1 (%)")
        ax.legend(loc="upper left", fontsize=9.5, frameon=False)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[0].set_ylabel("观测数")
    axes[0].set_ylim(0, 1.3 * axes[0].get_ylim()[1])
    save(fig, a.out, "level_bands", {k: A[k] for k in ("observations", "years", "bands", "official_low", "ours_low", "official_high", "ours_high", "observations_where_ours_is_nearer")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, default=Path("E:/NeuBacH/m2_allm1/cross_live/test_predictions.parquet"))
    ap.add_argument("names", nargs="+")
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/0052-unified-against-trees"))
    ap.add_argument("--official", type=Path)
    ap.add_argument("--examples", type=Path, help="assess.json: take the example observations by its frozen rule (our median, our worst, the official's worst)")
    ap.add_argument("--product", type=Path, help="with --official: ours from the products of product_in_gti.py instead of the direct output")
    ap.add_argument("--flags", type=Path, default=Path("E:/NeuBacH/inputs_v1/cache_all_lcs2/meta.parquet"))
    ap.add_argument("--usable", type=Path, help="for curves_time: ours as the default product in its own usable time, 1 s (product_in_gti.py --usable)")
    ap.add_argument("--typical", action="store_true", help="examples by TYPICAL_RULE instead of the frozen rule; spectra with delchi only, curves_time with a residual panel")
    ap.add_argument("--out", type=Path, default=Path("out/report/stage"))
    a = ap.parse_args()
    for name in a.names:
        globals()[name](a)


if __name__ == "__main__":
    main()
