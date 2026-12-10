"""Does the background model hold in observations of a bright source (the Crab)?

    python -I scripts/cross_year/crab_check.py <source root> <reduced directory> <blank root> <blank reduced directory> <figure directory>

<source root>/predictions.parquet comes from apply_source.py; <blank root> holds the
blank-sky table and the saved model (models_live). Three checks, each with the truth known:

1. the blind detector, which no source reaches: predicted without its own counts, on the
   good time of the source observations; a source that leaks into the inputs (CsI of the
   science detectors) shows as a prediction above the observed counts;
2. the seconds in which the Earth hides the source: the science detectors see background
   alone, in the same observation; the blank-sky observations of the test year, treated
   the same way, give the offset the Earth itself and the extrapolation in elevation cause;
3. the spectrum of the source after the background is subtracted, observation by
   observation: its changes from one observation to the next against the error model.
"""

import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402

log = lambda s="": print(s, flush=True)  # noqa: E731
EPOCH = pd.Timestamp("2012-01-01")
YEAR3 = 215_740_800.0 + 365 * 86400
kev = D.pi_to_kev(D.SPEC_EDGES)
mid, width = 0.5 * (kev[:-1] + kev[1:]), np.diff(kev)
BANDS = {"26-100": np.flatnonzero(kev[1:] <= 102.5), "100-150": np.flatnonzero((kev[:-1] >= 102.5) & (kev[1:] <= 152)),
         "150-258": np.flatnonzero(kev[:-1] >= 148)}
S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
P = [f"p_{i:02d}" for i in range(D.N_SPEC)]
OCCULTED_ELV = -3.0   # degrees: the source is behind the solid Earth
MIN_S = 300


def all_on(reduced: Path, exp_ids) -> pd.DataFrame:
    """Seconds in which every science detector was on, by exposure (not kept in the tables)."""
    parts = []
    for e in exp_ids:
        path = reduced / e[:11] / f"{e}_he.h5"
        if not path.exists():
            continue
        with h5py.File(path) as f:
            on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
            ok = on[:, D.SCIENCE_DET].all(axis=1) & np.isfinite(f["live"][:][:, D.SCIENCE_DET]).all(axis=1)
            parts.append(pd.DataFrame({"time": f["time"][:], "all_on": ok}))
    return pd.concat(parts, ignore_index=True).drop_duplicates("time")


def predict_blank(blank_root: Path) -> pd.DataFrame:
    """Blank-sky rows of the test year at any elevation, predicted with the saved model."""
    import lightgbm as lgb

    cache = blank_root / "predictions_any_elevation.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    meta = json.load(open(blank_root / "models_live" / "features.json"))
    cols = sorted(set(meta["science"]) | set(S) | {f"sb_{i:02d}" for i in range(D.N_SPEC)}
                  | {"time", "exp_id", "obsid", "live", "live_blind", "blind_on", "mask_good", "mask_wide", "ang_dist", "elv", "cor", "t_saa", "tn_saa", "saa_flag"})
    df = pd.read_parquet(blank_root / "table.parquet", columns=cols)
    df = df[df.time >= YEAR3].reset_index(drop=True)
    keep = df[["time", "exp_id", "obsid", "live", "live_blind", "blind_on", "mask_good", "mask_wide", "ang_dist", "elv", "cor", "t_saa", "tn_saa", "saa_flag"]].copy()
    live = np.log(np.clip(df.live.to_numpy(float), 1e-6, None))
    for i in range(D.N_SPEC):
        b = lgb.Booster(model_file=str(blank_root / "models_live" / f"s_{i:02d}.txt"))
        keep[S[i]] = df[S[i]].to_numpy()
        keep[P[i]] = np.exp(b.predict(df[meta["science"]], raw_score=True) + live)
    live_b = np.log(np.clip(np.where(df.blind_on, df.live_blind.to_numpy(float), 0.0), 1e-6, None))
    for band, bins in meta["bands"].items():
        b = lgb.Booster(model_file=str(blank_root / "models_live" / f"blind_{band}.txt"))
        keep[f"blind_{band}"] = df[[f"sb_{i:02d}" for i in bins]].sum(axis=1).to_numpy()
        keep[f"blind_{band}_pred"] = np.exp(b.predict(df[meta["blind"]], raw_score=True) + live_b)
    keep.to_parquet(cache, index=False)
    return keep


def periods(df):
    """Source observations by their start against the period the model knows from blank sky."""
    start = df.groupby("obsid").time.transform("min").to_numpy()
    first = (pd.Timestamp("2017-11-02") - EPOCH).total_seconds()
    label = np.where(start < first, "before the blank sky", np.where(start < YEAR3 + 365 * 86400, "training and test years", "later years"))
    return [(f"source, {k}", df[label == k]) for k in ("before the blank sky", "training and test years", "later years") if (label == k).any()]


def dispersion(obs, prd):
    """Bias and intrinsic dispersion (%) of observed against predicted counts of a set of observations."""
    obs, prd = np.asarray(obs, float), np.asarray(prd, float)
    r = obs / prd - 1
    if len(r) < 3:
        return 100 * (obs.sum() / prd.sum() - 1), float("nan")
    m = intrinsic_dispersion(r, np.sqrt(obs) / prd)
    return 100 * m.bias, 100 * m.sigma_sys


def per_observation(df, rows, bands=BANDS):
    """Sums over the chosen rows of each observation: counts observed and predicted in the bands, blind detector."""
    d = df[rows]
    g = d.groupby("obsid")
    out = pd.DataFrame({"start": g.time.min(), "seconds": g.time.size(), "exposure": g.live.sum(), "offset": g.ang_dist.mean(),
                        "elv": g.elv.mean(), "cor": g.cor.mean()})
    for name, bins in bands.items():
        out[f"o_{name}"] = g[[S[i] for i in bins]].sum().sum(axis=1)
        out[f"p_{name}"] = g[[P[i] for i in bins]].sum().sum(axis=1)
    b = d[d.blind_on].groupby("obsid")
    for band in ("lo", "hi"):
        out[f"bo_{band}"] = b[f"blind_{band}"].sum()
        out[f"bp_{band}"] = b[f"blind_{band}_pred"].sum()
    return out[out.seconds >= MIN_S]


def show(name, t):
    log(f"  {name}: {len(t)} observations, {t.seconds.sum() / 1e3:.0f} ks")
    for band in BANDS:
        b, s = dispersion(t[f"o_{band}"], t[f"p_{band}"])
        log(f"    science {band:>8} keV: observed / predicted - 1 = {b:+.2f}%, intrinsic scatter {s:.2f}%")
    for band, label in (("lo", "26-100"), ("hi", "100-250")):
        ok = t[f"bp_{band}"] > 0
        b, s = dispersion(t[f"bo_{band}"][ok], t[f"bp_{band}"][ok])
        log(f"    blind   {label:>8} keV: observed / predicted - 1 = {b:+.2f}%, intrinsic scatter {s:.2f}%")


def main():
    src_root, src_reduced, blank_root, blank_reduced, out = (Path(a) for a in sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    crab = pd.read_parquet(src_root / "predictions.parquet")
    crab = crab.merge(all_on(src_reduced, crab.exp_id.unique()), on="time", how="left")
    blank = predict_blank(blank_root)
    blank = blank.merge(all_on(blank_reduced, blank.exp_id.unique()), on="time", how="left")
    for d in (crab, blank):
        d["all_on"] = d.all_on.fillna(False).astype(bool)
        # no SAA, no first minutes after it, pointed: the cuts of the good time that do not involve the Earth
        d["quiet"] = d.all_on & (d.ang_dist <= 0.04) & (d.t_saa > 300) & (d.tn_saa > 300) & (d.cor > 8) & np.isfinite(d[P[0]])
        d["hidden"] = d.quiet & (d.elv < OCCULTED_ELV)

    t = per_observation(crab, crab.mask_good)
    t["date"] = (EPOCH + pd.to_timedelta(t.start, unit="s")).dt.strftime("%Y-%m-%d")
    t["net_26-100"] = (t["o_26-100"] - t["p_26-100"]) / t.exposure
    log("source observations, good time")
    cols = ["date", "exposure", "offset"]
    tab = t[cols].copy()
    for band in BANDS:
        tab[f"obs {band}"] = t[f"o_{band}"] / t.exposure
        tab[f"bkg {band}"] = t[f"p_{band}"] / t.exposure
    tab["blind lo o/p-1 %"] = 100 * (t.bo_lo / t.bp_lo - 1)
    tab["blind hi o/p-1 %"] = 100 * (t.bo_hi / t.bp_hi - 1)
    log(tab.round(3).to_string())
    t.to_csv(out / "crab_observations.csv")

    sets = [("blank sky, test year", blank)] + periods(crab)
    log("\n1. blind detector on the good time")
    for name, d in sets:
        tt = per_observation(d, d.mask_good)
        log(f"  {name}: {len(tt)} observations")
        for band, label in (("lo", "26-100"), ("hi", "100-250")):
            b, s = dispersion(tt[f"bo_{band}"], tt[f"bp_{band}"])
            log(f"    blind {label:>8} keV: observed / predicted - 1 = {b:+.2f}%, intrinsic scatter {s:.2f}%")

    log(f"\n2. source behind the Earth (elevation < {OCCULTED_ELV:.0f} deg), other cuts of the good time kept")
    hid = {}
    for name, d in sets:
        hid[name] = per_observation(d, d.hidden)
        show(name, hid[name])
    log("  good time of the blank sky with the same cuts, for reference")
    show("blank sky, elevation > 10", per_observation(blank, blank.quiet & (blank.elv > 10)))
    per_observation(crab, crab.hidden).to_csv(out / "crab_hidden.csv")

    # spectra: hidden seconds, source and blank sky
    sets = [(name, d) for name, d in sets if len(hid[name])]
    fig, ax = plt.subplots(1, len(sets), figsize=(7 * len(sets), 5), squeeze=False)
    for a, (name, d) in zip(ax[0], sets):
        ids = hid[name].index
        rows = d.hidden & d.obsid.isin(ids)
        g = d[rows].groupby("obsid")
        o, p = g[S].sum().to_numpy(float), g[P].sum().to_numpy(float)
        a.plot(mid, 100 * (o / p - 1).T, color="0.5", lw=0.6, alpha=0.6)
        a.errorbar(mid, 100 * (o.sum(0) / p.sum(0) - 1), yerr=100 * np.sqrt(o.sum(0)) / p.sum(0), fmt="o-", ms=3, color="C3", label="all observations together")
        a.axhline(0, color="k", lw=0.8)
        a.set_xscale("log")
        a.set_xticks([30, 40, 50, 70, 100, 150, 200, 250])
        a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a.set_ylim(-10, 10)
        a.set_xlabel("energy (keV)")
        a.set_ylabel("(observed - background) / background (%)")
        a.set_title(f"{name}: target behind the Earth, {len(ids)} observations, {rows.sum() / 1e3:.0f} ks", fontsize=10)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "crab_hidden.png", dpi=130)
    plt.close(fig)

    # 3. net spectrum of the source, observation by observation
    log("\n3. spectrum of the source after subtraction")
    g = crab[crab.mask_good & crab.obsid.isin(t.index)].groupby("obsid")
    o, p = g[S].sum().to_numpy(float), g[P].sum().to_numpy(float)
    expo = g.live.sum().to_numpy(float)
    ids = np.array(g.live.sum().index)
    np.savez(out / "crab_spectra.npz", ids=ids, obs=o, prd=p, exposure=expo, start=g.time.min().to_numpy(float), offset=g.ang_dist.mean().to_numpy(float))
    net = (o - p) / expo[:, None]
    log(f"  net rate 26-100 keV per observation (counts/s): {np.round(net[:, BANDS['26-100']].sum(1), 1)}")
    log(f"  source / background by band: " + ", ".join(f"{k} {((o - p)[:, b].sum() / p[:, b].sum()):.2f}" for k, b in BANDS.items()))


if __name__ == "__main__":
    main()
