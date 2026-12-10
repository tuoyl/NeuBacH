"""Why the net rate of the Crab falls where the particle flux is high: a loss of exposure, not a background error.

    python -I scripts/cross_year/crab_exposure.py <Crab predictions> <reduced Crab directory> <per-second table (made if absent)> <output directory>

In the time added to the official good time (scripts/cross_year/good_time.py) the net rate of the
Crab is lower than in the good time of the same observation. Checks made here:

  1  the deficit is the same fraction of the source in every band (a background error would be a
     fixed number of counts and so a larger fraction where the source is weak);
  2  it follows the rate of the anticoincidence shield, inside the official good time as well;
  3  part of it is measured directly: source photons that carry a veto tag by chance. Their share
     is the difference of the tagged rate between the Crab visible and behind the Earth, at the same
     rigidity, over the same difference of all NaI events;
  4  a correction of the exposure, a curve in the shield rate fitted on half of the observations,
     is applied to the other half.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import good_time as G  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402

warnings.simplefilter("ignore")
log = G.log
TAG_BANDS = ["26-30", "30-50", "50-80", "80-100"]
VETO_EDGES = np.array([0, 350, 420, 500, 600, 720, 860, 1030, 1250, 1600, 2200, 1e6])


def seconds(reduced: Path, file: Path) -> pd.DataFrame:
    if file.exists():
        return pd.read_parquet(file)
    keep = ["time", "obsid", "cor", "elv", "ang_dist", "all_on", "live", "pm", "veto", "large_evt", "lat", "lon", "alt", "ascending", "sunshine", "t_saa", "tn_saa"] + [f"{k}_{b}" for k in ("y", "acd") for b in TAG_BANDS + ["100-150"]]
    parts = []
    for obs in sorted(p for p in reduced.iterdir() if p.is_dir()):
        for h in sorted(obs.glob("*_he.h5")):
            df = D.load_exposure(h)
            if df.time.min() < G.VALID_UNTIL:
                parts.append(df.loc[df.all_on, keep])
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(file)
    return df


def tagged_share(sec):
    """Share of the source photons that carry a veto tag, by rigidity: Crab visible minus Crab behind the Earth."""
    sec = sec[sec.ang_dist <= 0.04].copy()
    sec["y"], sec["a"] = sec[[f"y_{b}" for b in TAG_BANDS]].sum(1), sec[[f"acd_{b}" for b in TAG_BANDS]].sum(1)
    vis, occ = sec[sec.elv > 10], sec[sec.elv < -5]
    rows = []
    for lo, hi in zip([0, 3, 4, 5, 6, 7, 8, 10, 12, 14], [3, 4, 5, 6, 7, 8, 10, 12, 14, 20]):
        v, o = vis[(vis.cor > lo) & (vis.cor <= hi)], occ[(occ.cor > lo) & (occ.cor <= hi)]
        r = lambda d, c: d[c].sum() / d.live.sum()  # noqa: E731
        dy, da = r(v, "y") - r(o, "y"), r(v, "a") - r(o, "a")
        # error: counting noise, and 2% of the tagged background for the difference between the two sets of seconds
        err = np.hypot(np.sqrt(v.a.sum()) / v.live.sum(), 0.02 * r(o, "a")) / (da + dy)
        rows.append({"cor": f"{lo}-{hi}", "veto": float(v.veto.mean()), "share": float(da / (da + dy)), "err": float(err),
                     "visible_ks": float(v.live.sum() / 1e3), "occulted_ks": float(o.live.sum() / 1e3)})
    t = pd.DataFrame(rows)
    w = 1 / t.err ** 2
    slope = float((w * t.veto * t.share).sum() / (w * t.veto ** 2).sum())
    log("share of the Crab photons with a veto tag (26-100 keV), by rigidity:")
    log(t.round(4).to_string(index=False))
    log(f"  share = {1e5 * slope:.2f}e-5 x shield rate (+- {1e5 / np.sqrt((w * t.veto ** 2).sum()):.2f}e-5)")
    return t, slope


def main():
    pred_file, reduced, sec_file, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    sec = seconds(reduced, sec_file)
    cols = [f"{k}_{i:02d}" for k in "sp" for i in range(G.NB)]
    df = pd.read_parquet(pred_file, columns=["time", "obsid", "live", "mask_good", "mask_wide", "cor", "t_saa", "tn_saa"] + cols)
    df = df[df.mask_wide & (df.time < G.VALID_UNTIL)].merge(sec[["time", "obsid", "veto", "pm", "large_evt"]], on=["time", "obsid"], how="inner")
    df["cls"] = G.classify(df)
    good_live = df[df.cls == "good"].groupby("obsid").live.sum()
    df = df[df.obsid.isin(good_live.index[good_live >= 1000])].reset_index(drop=True)
    s, p = df[G.S].to_numpy(float), df[G.P].to_numpy(float)
    net = {band: (s[:, b].sum(1) - p[:, b].sum(1)) for band, b in G.BANDS.items()}
    tot = {band: s[:, b].sum(1) for band, b in G.BANDS.items()}
    live, veto, obs = df.live.to_numpy(), df.veto.to_numpy(), df.obsid.to_numpy()
    obsids = np.unique(obs)
    good = (df.cls == "good").to_numpy()
    res = {"observations": len(obsids)}

    # 1, 2: net rate against the shield rate, relative to the good time of the same observation
    kbin = np.digitize(veto, VETO_EDGES) - 1
    table = {}
    for band in ("26-100 keV", "100-150 keV"):
        ref = {o: net[band][good & (obs == o)].sum() / live[good & (obs == o)].sum() for o in obsids}
        expect = np.array([ref[o] for o in obs]) * live
        rows = []
        for k in range(len(VETO_EDGES) - 1):
            m = kbin == k
            if live[m].sum() < 5000:
                continue
            rows.append((veto[m].mean(), net[band][m].sum() / expect[m].sum(), np.sqrt(tot[band][m].sum()) / expect[m].sum(), live[m].sum() / 1e3,
                         live[m & good].sum() / live[m].sum()))
        table[band] = np.array(rows)
        log(f"\nnet rate / net rate in the good time of the same observation, {band}, by shield rate:")
        log("  " + "  ".join(f"{v:.0f}: {r:.3f}" for v, r, *_ in rows))
    res["by_veto"] = {b: t.tolist() for b, t in table.items()}
    # the two bands agree?
    a, b = table["26-100 keV"], table["100-150 keV"]
    log(f"  difference of the two bands, rms {100 * np.std(a[:, 1] - b[:, 1]):.2f}% (counting noise of the upper band {100 * np.median(b[:, 2]):.2f}%)")

    # per bin of the spectrum: the seconds with COR <= 5 against the good time
    lowcor = (df.cor <= 5).to_numpy() & ~good
    ratio = []
    for i in range(G.NB):
        n = s[:, i] - p[:, i]
        ref = {o: n[good & (obs == o)].sum() / live[good & (obs == o)].sum() for o in obsids}
        expect = (np.array([ref[o] for o in obs]) * live)[lowcor].sum()
        ratio.append((n[lowcor].sum() / expect, np.sqrt(s[lowcor, i].sum()) / abs(expect), p[lowcor, i].sum() / expect))
    ratio = np.array(ratio)
    res["by_bin_lowcor"] = ratio.tolist()
    log("\nnet spectrum at COR <= 5 / in the good time, bin by bin (ratio, counting noise, background / source):")
    log("  " + "  ".join(f"{G.kev[i]:.0f}: {r:.3f}+-{e:.3f} ({q:.1f})" for i, (r, e, q) in enumerate(ratio)))

    # 3: tagged photons
    t, slope_tag = tagged_share(sec)
    res["tagged"] = {"table": t.to_dict("list"), "slope": slope_tag}

    # 4: correction with k from half of the observations, on the other half
    band = "26-100 keV"
    cells = []
    for i, o in enumerate(obsids):
        for k in range(len(VETO_EDGES) - 1):
            m = (obs == o) & (kbin == k)
            if live[m].sum() >= 300:
                cells.append((i, veto[m].mean(), net[band][m].sum() / live[m].sum(), np.sqrt(tot[band][m].sum()) / live[m].sum()))
    cells = np.array(cells)

    def fit(use):
        """Loss of exposure 1e-5 k1 v + 1e-9 k2 v^2 at the shield rate v, the level of every observation free."""
        c = cells[np.isin(cells[:, 0], use)]
        idx = np.searchsorted(use, c[:, 0])
        f = lambda x: (c[:, 2] - x[idx] * (1 - loss(c[:, 1], x[-2:]))) / np.hypot(c[:, 3], 0.003 * c[:, 2])  # noqa: E731
        return least_squares(f, np.r_[np.full(len(use), c[:, 2].mean()), 4.0, 5.0]).x[-2:]

    loss = lambda v, k: 1e-5 * k[0] * v + 1e-9 * k[1] * v ** 2  # noqa: E731
    halves = (np.arange(len(obsids))[::2], np.arange(len(obsids))[1::2])
    ks = [fit(h) for h in halves]
    k_all = fit(np.arange(len(obsids)))
    log()
    log(f"loss of exposure ={k_all[0]:.2f}e-5 v + {k_all[1]:.2f}e-9 v^2 (halves: {ks[0][0]:.2f}, {ks[0][1]:.2f}; {ks[1][0]:.2f}, {ks[1][1]:.2f}); "
        f"at v = 350 / 600 / 1000 / 2000: " + " / ".join(f"{100 * loss(v, k_all):.1f}%" for v in (350, 600, 1000, 2000))
        + f"; photons with a tag: {1e5 * slope_tag:.2f}e-5 v")
    res["k"] = {"all": k_all.tolist(), "halves": [k.tolist() for k in ks]}
    added = ~good
    out_rows = {}
    for band in G.BANDS:
        raw, cor, err = [], [], []
        for train, test in (halves, halves[::-1]):
            k = fit(train)
            for i in test:
                o = obsids[i]
                g, a = good & (obs == o), added & (obs == o)
                if live[a].sum() < 300:
                    continue
                ng, na = net[band][g].sum() / live[g].sum(), net[band][a].sum() / live[a].sum()
                cg, ca = net[band][g].sum() / (live[g] * (1 - loss(veto[g], k))).sum(), net[band][a].sum() / (live[a] * (1 - loss(veto[a], k))).sum()
                raw.append(na / ng), cor.append(ca / cg)
                err.append(raw[-1] * np.hypot(np.sqrt(tot[band][a].sum()) / net[band][a].sum(), np.sqrt(tot[band][g].sum()) / net[band][g].sum()))
        raw, cor, err = np.array(raw), np.array(cor), np.array(err)
        r0, r1 = intrinsic_dispersion(raw - 1, err), intrinsic_dispersion(cor - 1, err)
        log(f"  {band:>12}: net added / net good - 1: as it is {100 * r0.bias:+.2f}%, scatter {100 * r0.sigma_sys:.2f}%;  "
            f"exposure corrected (curve from the other half) {100 * r1.bias:+.2f}%, scatter {100 * r1.sigma_sys:.2f}% "
            f"({100 * r1.sigma_sys_lo:.2f}-{100 * r1.sigma_sys_hi:.2f}); counting noise {100 * np.median(err):.2f}%")
        out_rows[band] = {"raw": raw.tolist(), "corrected": cor.tolist(), "err": err.tolist(),
                          "raw_bias": float(100 * r0.bias), "raw_scatter": float(100 * r0.sigma_sys),
                          "bias": float(100 * r1.bias), "scatter": float(100 * r1.sigma_sys), "scatter_lo": float(100 * r1.sigma_sys_lo), "scatter_hi": float(100 * r1.sigma_sys_hi)}
    res["corrected"] = out_rows
    # by class, with the curve of all observations
    eff = live * (1 - loss(veto, k_all))
    res["by_class"] = {}
    for name in ("cor", "saa", "map", "added"):
        m = ~good if name == "added" else (df.cls == name).to_numpy()
        before = np.array([net["26-100 keV"][good & (obs == o)].sum() / live[good & (obs == o)].sum() for o in obsids])[np.searchsorted(obsids, obs)] * live
        after = np.array([net["26-100 keV"][good & (obs == o)].sum() / eff[good & (obs == o)].sum() for o in obsids])[np.searchsorted(obsids, obs)] * eff
        res["by_class"][name] = (float(net["26-100 keV"][m].sum() / before[m].sum()), float(net["26-100 keV"][m].sum() / after[m].sum()))
        log(f"  class {name}: 26-100 keV net / expected from the good time {res['by_class'][name][0]:.4f}, with the exposure corrected {res['by_class'][name][1]:.4f}")
    # the same inside the official good time: upper against lower half of the shield rate
    half = np.zeros(len(df), bool)
    for o in obsids:
        m = good & (obs == o)
        half[m] = veto[m] > np.median(veto[m])
    lo, hi = good & ~half, good & half
    r = [(net["26-100 keV"][hi].sum() / e[hi].sum()) / (net["26-100 keV"][lo].sum() / e[lo].sum()) for e in (live, eff)]
    log(f"  inside the official good time, half with the higher shield rate ({veto[hi].mean():.0f}) against the lower ({veto[lo].mean():.0f}): "
        f"net rate {100 * (r[0] - 1):+.2f}%, with the exposure corrected {100 * (r[1] - 1):+.2f}%")
    res["inside_good"] = {"veto_hi": float(veto[hi].mean()), "veto_lo": float(veto[lo].mean()), "raw": float(r[0]), "corrected": float(r[1])}
    json.dump(res, open(out / "crab_exposure.json", "w"), indent=1)


if __name__ == "__main__":
    main()
