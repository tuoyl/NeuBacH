"""Calibration of the aperture monitor (neubach.products.aperture) and what it finds.

    python -I scripts/cross_year/aperture_fit.py <root (D:/NeuBacH/y123)> <blank wide_band.parquet> <Crab predictions>
           <Crab per-second table> <Crab wide_band.parquet> <models directory (writes aperture.json)>

Blank sky (observations the 39-bin models have not seen, usable time): c0 and cb of the difference
D = wide - 2/15 narrow at 26-100 keV (seconds more than 3.5 sigma off left out, three rounds), the distribution of the significance of the
excess of D in the good time and in the time added to it, and the threshold: the significance that
1 second in 2000 of the blank-sky good time exceeds, but at least 4.5; observations with a real event inside
their good time (10 s or more above 5 sigma) take no part in it.

The Crab: the share of the net counts of a source on the axis that turns up in D (per observation from its
good time; the median is the value kept for sources too weak to measure it), and what the flag does to
the net light curve of 26-100 keV in bins of 128 s (background tied to 154-258 keV as in the products).
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import tie_fit as TF  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.data import frames as FR  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.products import aperture as A  # noqa: E402
from neubach.products import exposure as X  # noqa: E402
from neubach.products import tie as T  # noqa: E402

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
LO = slice(*A.BINS)
S, P, W = ([f"{k}_{i:02d}" for i in range(D.N_SPEC)] for k in "spw")
STEP = 128


def sc(x, e):
    return 100 * intrinsic_dispersion(np.asarray(x), np.asarray(e)).sigma_sys


def wide_lo(file: Path) -> pd.DataFrame:
    w = pd.read_parquet(file, columns=["time"] + W[LO]).drop_duplicates("time")
    return pd.DataFrame({"time": w.time.to_numpy(), "wide_lo": w[W[LO]].sum(axis=1).to_numpy()})


def per_observation(p: pd.DataFrame):
    for obsid, d in p.groupby("obsid", sort=False):
        yield obsid, d, d[S[LO]].sum(axis=1).to_numpy(float), d[P[LO]].sum(axis=1).to_numpy(float)


def bins(time, step):
    g = T.groups(time, step)
    return g, (lambda v: np.bincount(g[g >= 0], weights=np.asarray(v, float)[g >= 0], minlength=g.max() + 1))


def main():
    root, blank_wide, crab_pred, crab_sec, crab_wide, models = (Path(a) for a in sys.argv[1:7])
    # blank sky
    p = FR.attach(TF.load(root), wide_lo(blank_wide), ["time"])
    log(f"blank sky: {p.obsid.nunique()} observations, {len(p)} usable seconds, {int(p.wide_lo.isna().sum())} without wide counts")
    p = p[p.wide_lo.notna()]
    good = p.mask_good.to_numpy()
    s, q = p[S[LO]].sum(axis=1).to_numpy(float), p[P[LO]].sum(axis=1).to_numpy(float)
    keep = np.ones(len(p), bool)
    for _ in range(3):                                   # the seconds with electrons, or anything else far off, take no part
        c0, cb = A.fit(p.wide_lo[keep], s[keep], q[keep], p.live[keep])
        cal = {"c0": c0, "cb": cb, "source": 0.0}
        z = np.zeros(len(p))
        for obsid, d, so, qo in per_observation(p):
            z[p.obsid.to_numpy() == obsid] = A.monitor(d.time.to_numpy(), d.wide_lo, so, qo, d.live, cal)[1]
        keep = np.abs(z) < 3.5
    log(f"D = {c0:.3f} live + {cb:.4f} predicted background (usable time; D is {100 * A.difference(p.wide_lo[good], s[good]).sum() / q[good].sum():.2f}% of the background in the good time)")
    for name, sel in (("good", good), ("added", ~good)):
        v = z[sel]
        log(f"  {name:>5} time: significance of the excess mean {v.mean():+.2f}, rms {v.std():.2f}; above 3 / 4 / 5 sigma: "
            + " / ".join(f"{100 * (v > k).mean():.2f}%" for k in (3, 4, 5)) + f"; below -4: {100 * (v < -4).mean():.2f}%")
    # A few observations have a real event inside the good time (electrons at the edge of the outer belt, tens to
    # hundreds of seconds above 5 sigma, background 3-7% high): what the monitor is for. They must not set its threshold.
    obs_id = p.obsid.to_numpy()
    high = pd.Series(good & (z > 5)).groupby(obs_id).sum()
    events = high.index[high >= 10].tolist()
    quiet = good & ~np.isin(obs_id, events)
    log(f"  observations with an event inside the good time (10 s or more above 5 sigma): {', '.join(f'{o} ({int(high[o])} s)' for o in events) or 'none'}")
    z_max = float(max(4.5, np.quantile(z[quiet], 1 - 1 / 2000)))
    log(f"  threshold: {z_max:.1f} sigma")
    rows = []
    for obsid, d, so, qo in per_observation(p):
        gd = d.mask_good.to_numpy()
        if d.live[gd].sum() < 500:
            continue
        t = d.time.to_numpy()
        tied = T.apply(t, d[S].to_numpy(float), d[P].to_numpy(float), T.load(models / "tie.json"), reference=gd, exposure=d.live.to_numpy())[0][:, LO].sum(1)
        flag = A.flagged(t, z[p.obsid.to_numpy() == obsid], z_max)
        level = so[gd].sum() / tied[gd].sum()
        g, add = bins(t, STEP)
        rows.append(pd.DataFrame({"good": add(gd) / STEP > 0.5, "flag": add(flag) > 0, "s": add(so), "b": add(tied) * level}))
    t = pd.concat(rows, ignore_index=True)
    r, e = t.s / t.b - 1, np.sqrt(t.s) / t.b
    blank = {}
    for name, sel in (("good", t.good), ("added", ~t.good)):
        keep = sel & ~t.flag
        blank[name] = {"bins": int(sel.sum()), "flagged": int((sel & t.flag).sum()), "scatter": sc(r[sel], e[sel]), "scatter_kept": sc(r[keep], e[keep]),
                       "above_3": int((r[sel].abs() > 0.03).sum()), "above_3_kept": int((r[keep].abs() > 0.03).sum())}
        log(f"  {name:>5} time, bins of {STEP} s inside an observation: {blank[name]['flagged']} of {blank[name]['bins']} flagged; scatter {blank[name]['scatter']:.2f}% -> "
            f"{blank[name]['scatter_kept']:.2f}%; beyond 3%: {blank[name]['above_3']} -> {blank[name]['above_3_kept']}; mean residual of the flagged {100 * r[sel & t.flag].mean():+.2f}%")

    # the Crab
    pred = pd.read_parquet(crab_pred)
    pred = pred.drop(columns=[c for c in ("veto", "wide_lo") if c in pred])          # newer predictions carry them already
    sec = pd.read_parquet(crab_sec, columns=["time", "obsid", "veto"])
    c = pred.merge(sec, on=["time", "obsid"], how="inner").merge(wide_lo(crab_wide), on="time", how="left").sort_values("time").reset_index(drop=True)
    c = c[X.usable(c) & c.wide_lo.notna()]
    curves = X.load(models / "exposure_loss.json")
    slopes = T.load(models / "tie.json")
    shares, rows = {}, []
    for obsid, d, so, qo in per_observation(c):
        gd = d.mask_good.to_numpy()
        if d.live[gd].sum() < 1000:
            continue
        t = d.time.to_numpy()
        x = d.live.to_numpy()[:, None] * X.factor(d.veto, curves)
        tied = T.apply(t, d[S].to_numpy(float), d[P].to_numpy(float), slopes, reference=gd, exposure=x[:, T.MONITOR].mean(1))[0][:, LO].sum(1)
        shares[obsid] = A.source_share(d.wide_lo, so, tied, d.live, cal, gd)
        zz = A.monitor(t, d.wide_lo, so, tied, d.live, cal, shares[obsid])[1]
        flag = A.flagged(t, zz, z_max)
        xl = x[:, LO].mean(1)
        ref = (so[gd].sum() - tied[gd].sum()) / xl[gd].sum()
        g, add = bins(t, STEP)
        rows.append(pd.DataFrame({"obsid": obsid, "time": add(t) / STEP, "good": add(gd) / STEP > 0.5, "flag": add(flag) > 0, "z": add(zz) / STEP,
                                  "r": (add(so) - add(tied)) / (add(xl) * ref) - 1, "e": np.sqrt(add(so)) / (add(xl) * ref), "seconds_flagged": add(flag)}))
    t = pd.concat(rows, ignore_index=True)
    share = float(np.median(list(shares.values())))
    log(f"\nthe Crab: share of the net counts in D per observation: median {share:.4f}, range {min(shares.values()):.4f} to {max(shares.values()):.4f}")
    crab = {}
    for name, sel in (("good", t.good), ("added", ~t.good), ("usable", np.ones(len(t), bool))):
        keep = sel & ~t.flag
        crab[name] = {"bins": int(sel.sum()), "flagged": int((sel & t.flag).sum()), "scatter": sc(t.r[sel], t.e[sel]), "scatter_kept": sc(t.r[keep], t.e[keep]),
                      "above_3": int((t.r[sel].abs() > 0.03).sum()), "above_3_kept": int((t.r[keep].abs() > 0.03).sum()),
                      "worst": float(t.r[sel].abs().max()), "worst_kept": float(t.r[keep].abs().max())}
        log(f"  {name:>6}: {crab[name]['flagged']} of {crab[name]['bins']} bins flagged; scatter of the net rate beyond counting noise {crab[name]['scatter']:.2f}% -> "
            f"{crab[name]['scatter_kept']:.2f}%; beyond 3%: {crab[name]['above_3']} -> {crab[name]['above_3_kept']}; largest {100 * crab[name]['worst']:.1f}% -> {100 * crab[name]['worst_kept']:.1f}%")
    f = t[t.flag]
    log("  flagged bins: " + "; ".join(f"{o} {len(x)} bins, net {100 * x.r.mean():+.1f}%, z up to {x.z.max():.0f}" for o, x in f.groupby("obsid")))
    A.save(models / "aperture.json", c0, cb, share, z_max, blank_sky=blank, crab=crab, crab_share={k: float(v) for k, v in shares.items()})
    t.to_parquet(models.parent / "aperture_crab.parquet", index=False)        # the diagnostic table stays with its root


if __name__ == "__main__":
    main()
