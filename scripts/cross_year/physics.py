"""Two years at the level of observations: does the physical picture of the first year
(I-125 saturating with 59.4 d, production of activation following the dose in the SAA)
carry into the second, and does it predict the second year's background?

    python scripts/cross_year/physics.py

References of science and blind detector come from the place in the orbit only and
are fitted on the first year; everything is then summed per observation.
Output: D:/NeuBacH/y12/physics_obs.npz and printed tables.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, YEAR2, make_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.models import slow as S  # noqa: E402

np.set_printoptions(linewidth=250, suppress=True, precision=2)
pd.set_option("display.width", 250)
LAUNCH = 172_108_800.0
TAU125 = 59.4 / np.log(2)
GEO = ["cor", "lat", "lon", "t_saa", "tn_saa", "ascending"]
SC = [f"s_{i:02d}" for i in range(D.N_SPEC)]
log = lambda s: print(s, flush=True)  # noqa: E731


def smooth(t, w, v, at, sigma):
    """Gaussian-weighted mean of v (weights w) around the days ``at``."""
    k = np.exp(-0.5 * ((t[None, :] - at[:, None]) / sigma) ** 2) * w[None, :]
    return (k * v[None, :]).sum(1) / k.sum(1)


def main():
    cols = ["time", "obsid", "live", "live_blind", "blind_on", "mask_wide", "mask_good", "pm", "alt"] + GEO + SC + S.BLIND_BINS
    df = pd.read_parquet(ROOT / "table.parquet", columns=cols)
    split = make_split(df, "cross")
    kev = D.pi_to_kev(D.SPEC_EDGES)

    # ---- references from the place in the orbit, fitted on the first year -------------
    S.REFERENCE_FEATURES = GEO
    pb, ps = ROOT / "geo_ref_blind.npy", ROOT / "geo_ref_sci.npy"
    if pb.exists() and ps.exists():
        fb, fs = np.load(pb).astype(float), np.load(ps).astype(float)
    else:
        fb = S.reference(df, split, S.BLIND_BINS)
        np.save(pb, fb.astype(np.float32))
        log("blind reference done")
        fs = S.reference(df, split, SC, live="live", on="mask_wide")
        np.save(ps, fs.astype(np.float32))
        log("science reference done")

    # ---- sums per observation --------------------------------------------------------
    live, live_b = df.live.to_numpy(float), df.live_blind.to_numpy(float)
    wide = (df.mask_wide & df.blind_on).to_numpy()
    good = (df.mask_good & df.blind_on).to_numpy()
    ids, tm, Xb, Cb, Eb = S.observation_sums(df, df[S.BLIND_BINS].to_numpy(), fb, live_b, wide)
    ids2, _, Xs, Cs, Es = S.observation_sums(df, df[SC].to_numpy(), fs, live, wide)
    assert (ids == ids2).all()
    gi, _, Xg, Cg, Eg = S.observation_sums(df, df[SC].to_numpy(), fs, live, good)
    day = (tm - LAUNCH) / 86400
    part = pd.Series(split.to_numpy(), index=df.obsid.to_numpy()).groupby(level=0).first().loc[ids].to_numpy()
    tr, te = part == "train", part == "test"

    # ---- dose in the SAA relative to a map of the first year ---------------------------
    lon = (df.lon.to_numpy(float) + 180) % 360 - 180
    lat, pm = df.lat.to_numpy(float), df.pm.to_numpy(float)
    in_box = np.isfinite(pm) & (lon > -100) & (lon < 40) & (lat < 5)
    ilat, ilon = np.floor(lat / 2).astype(int), np.floor(lon / 3).astype(int)
    saa = pd.DataFrame({"obsid": df.obsid.to_numpy()[in_box], "pm": pm[in_box], "alt": df.alt.to_numpy(float)[in_box],
                        "cell": ilat[in_box] * 1000 + ilon[in_box], "first": (df.time.to_numpy(float) < YEAR2)[in_box]})
    cell = saa[saa["first"]].groupby("cell").pm.agg(["mean", "size"])
    saa = saa.join(cell, on="cell")
    saa = saa[(saa["size"] >= 300) & (saa["mean"] > 100)]
    g = saa.groupby("obsid")
    dose = pd.DataFrame({"pm": g.pm.sum(), "map": g["mean"].sum(), "n": g.size(), "alt": g.alt.mean()}).reindex(ids)
    ok = (dose.n > 100).to_numpy()
    ratio = (dose.pm / dose["map"]).to_numpy()
    log(f"observations with more than 100 s inside the mapped SAA: {ok.sum()} of {len(ids)}")
    g30 = smooth(day[ok], dose["map"].to_numpy()[ok], ratio[ok], day, 30.0)
    # I-125 state: production rate g folded with the mean life of 85.7 d, on a daily grid from launch
    grid = np.arange(0.0, day.max() + 1)
    g_grid = smooth(day[ok], dose["map"].to_numpy()[ok], ratio[ok], grid, 30.0)
    a = np.zeros(len(grid))
    for i in range(1, len(grid)):
        a[i] = a[i - 1] * np.exp(-1 / TAU125) + g_grid[i - 1] * (1 - np.exp(-1 / TAU125))
    a125 = np.interp(day, grid, a)
    a125_plain = 1 - np.exp(-day / TAU125)

    # ---- amplitudes -----------------------------------------------------------------
    def template(mu):
        s = 0.585 * np.sqrt(mu)
        return np.diff(0.5 * (1 + erf((kev - mu) / (s * np.sqrt(2)))))

    tK, tL = template(67.3), template(39.9)
    line_bins = (tK + tL) >= 0.02
    low, high = (kev[1:] <= 102.5), (kev[:-1] >= 102.5)
    b191 = (kev[:-1] >= 178) & (kev[1:] <= 205)
    es, eb = (Cs - Es) / Xs[:, None], (Cb - Eb) / Xb[:, None]           # excess rate [obs, bin]
    base_s, base_b = Es[tr].sum(0) / Xs[tr].sum(), Eb[tr].sum(0) / Xb[tr].sum()

    def frac(e, base, m):
        return e[:, m].sum(1) / base[m].sum()

    cont = low & ~line_bins
    k_bins = tK >= 0.1
    tab = pd.DataFrame({"day": day, "part": part, "dose": np.where(ok, ratio, np.nan), "g30": g30, "a125": a125,
                        "alt": dose.alt.to_numpy(),
                        "sci_cont": frac(es, base_s, cont), "sci_K": frac(es, base_s, k_bins), "sci_high": frac(es, base_s, high & ~b191),
                        "sci_191": frac(es, base_s, b191), "blind_cont": frac(eb, base_b, cont), "blind_K": frac(eb, base_b, k_bins),
                        "blind_high": frac(eb, base_b, high & ~b191)}, index=ids)
    edges = np.linspace(day.min(), day.max() + 1e-6, 17)
    tab["tb"] = np.digitize(day, edges)
    w = pd.Series(Xs, index=ids)
    agg = tab.groupby("tb").apply(lambda q: pd.Series(
        {"day": q.day.mean(), "n": len(q), **{c: 100 * np.average(q[c].fillna(q[c].mean()), weights=w[q.index])
                                               for c in ("dose", "g30", "a125", "sci_cont", "sci_K", "sci_high", "sci_191", "blind_cont", "blind_K", "blind_high")},
         "alt": q.alt.mean()}))
    log("excess over the first-year reference in % of it, by time (16 bins over the whole period); dose, g30, a125 in % of the first-year map")
    log(agg.round(1).to_string())

    # ---- the I-125 line: saturation fitted on the first year, read in the second ---------
    line = tab.sci_K - tab.sci_cont * 1.0
    for name, curve in (("plain 59.4 d curve", a125_plain), ("production-weighted", a125)):
        A = np.stack([np.ones(tr.sum()), curve[tr]], axis=1)
        co, *_ = np.linalg.lstsq(A * np.sqrt(Xs[tr])[:, None], line[tr] * np.sqrt(Xs[tr]), rcond=None)
        pred = co[0] + co[1] * curve
        log(f"I-125 band (K line bins minus continuum), {name}: amplitude {100 * co[1]:.1f}% of the band; second year "
            f"measured {100 * np.average(line[te], weights=Xs[te]):+.2f}%, predicted {100 * np.average(pred[te], weights=Xs[te]):+.2f}%; "
            f"first/second half of the test year measured {100 * np.average(line[te & (day < np.median(day[te]))], weights=Xs[te & (day < np.median(day[te]))]):+.2f}"
            f" / {100 * np.average(line[te & (day >= np.median(day[te]))], weights=Xs[te & (day >= np.median(day[te]))]):+.2f}%")

    # ---- predicting the second year, per observation ------------------------------------
    eg_ids = pd.Index(ids).get_indexer(gi)
    use = Xg >= 300
    Ls, _ = S.slow_level(tm, Xb, Cb, Eb, sigma_days=10.0)               # blind level per bin, blind units
    d_own = frac(eb, base_b, cont)
    d10 = S.slow_level(tm, Xb, (d_own * Xb)[:, None], np.zeros((len(tm), 1)), sigma_days=10.0)[0][:, 0]
    l_own = frac(eb, base_b, k_bins) - d_own
    l10 = S.slow_level(tm, Xb, (l_own * Xb)[:, None], np.zeros((len(tm), 1)), sigma_days=10.0)[0][:, 0]
    gc = g30 - np.average(g30[tr], weights=Xs[tr])

    def fitted(regs):
        """Excess of the science detectors [obs, bin] as a constant plus the regressors, per bin, fitted on the training observations."""
        out = np.zeros_like(es)
        A = np.stack([np.ones(len(day))] + list(regs), axis=1)
        for k in range(D.N_SPEC):
            wt = Xs[tr] / np.sqrt(np.maximum(Cs[tr, k], 25.0))
            co, *_ = np.linalg.lstsq(A[tr] * wt[:, None], es[tr, k] * wt, rcond=None)
            out[:, k] = A @ co
        return out

    variants = {
        "reference only": np.zeros_like(es),
        "blind level per bin, 10 d (current)": Ls * (base_s / base_b),
        "blind amplitudes: broadband + line, 10 d, fitted response": fitted([d10, l10]),
        "blind amplitudes at the first-year ratio": np.outer(d10, base_s) + np.outer(l10, np.where(k_bins, base_s, 0)),
        "physics, no blind: I-125 curve + dose in the SAA": fitted([a125, gc]),
        "physics, no blind: plain I-125 curve + dose": fitted([a125_plain, gc]),
        "physics, no blind: dose only": fitted([gc]),
        "physics, no blind: plain I-125 curve + line in time": fitted([a125_plain, day - day[tr].mean()]),
    }
    log("\nsecond year, observations with at least 300 s of good time: 26-100 keV sum, bias / systematic error per observation (%);"
        " then the same above 100 keV; then per-bin bias range below 100 keV")
    res = {}
    for name, lev in variants.items():
        prd = Eg + lev[eg_ids] * Xg[:, None]
        line_out = f"{name:58s}"
        for sel in ("train", "valid", "test"):
            m = use & (part[eg_ids] == sel)
            for band in (low, high):
                o, q = Cg[m][:, band].sum(1), prd[m][:, band].sum(1)
                r = intrinsic_dispersion((o - q) / q, np.sqrt(q) / q)
                line_out += f" {100 * r.bias:+6.2f}/{100 * r.sigma_sys:4.2f}"
            line_out += " |"
        m = use & (part[eg_ids] == "test")
        bias = 100 * ((Cg[m] - prd[m]).sum(0) / prd[m].sum(0))[low]
        res[name] = (Cg[m] - prd[m]) / prd[m]
        log(line_out + f" {bias.min():+.1f}..{bias.max():+.1f}")
    log("columns: train <100, train >100 | valid | test | per-bin bias range of the test year")
    # how the residual of the test year moves with time, for the main variants
    m = use & (part[eg_ids] == "test")
    dd = day[eg_ids][m]
    for name in list(variants)[:5]:
        lev = variants[name]
        prd = Eg + lev[eg_ids] * Xg[:, None]
        r = (Cg[m][:, low].sum(1) - prd[m][:, low].sum(1)) / prd[m][:, low].sum(1)
        q = np.digitize(dd, np.quantile(dd, [0.25, 0.5, 0.75]))
        log(f"{name:58s} residual by quarter of the test year: " + " ".join(f"{100 * r[q == i].mean():+.2f}" for i in range(4)))
    np.savez(ROOT / "physics_obs.npz", ids=ids, day=day, part=part, Xs=Xs, Cs=Cs, Es=Es, Xb=Xb, Cb=Cb, Eb=Eb, dose=np.where(ok, ratio, np.nan),
             g30=g30, a125=a125, a125_plain=a125_plain, alt=dose.alt.to_numpy(), kev=kev, good_ids=gi, Xg=Xg, Cg=Cg, Eg=Eg)
    tab.to_csv(ROOT / "physics_obs.csv")


if __name__ == "__main__":
    main()
