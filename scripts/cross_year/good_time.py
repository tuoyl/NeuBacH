"""How much more time can be used than the official good time.

    python -I scripts/cross_year/good_time.py <hold-out predictions> <table.parquet> <Crab predictions> <output directory>
           [<reduced directory> <raw-channel spectra of the wide selection> <CALDB>/data/hxmt/bkg/hebkg [<forward predictions>]]

The official good time (hegtigen) asks for ELV > 10, COR > 8, 300 s away from the SAA on both
sides, a position outside the geographic high-background map, and a stable pointing. The model
is trained on everything the detectors recorded while pointed and above the Earth limb
(``mask_wide``). Here its error is measured in the seconds between the two selections:

  A  held-out blank sky: error in pieces of 1 ks, by the condition that failed
  B  the same seconds with the official model (needs the raw-channel spectra), where it has a map
  C  Crab: the net rate in the added time against the net rate in the official good time of
     the same observation. The Crab is steady, so the ratio is 1 if the background is right.
  D  the same as A on predictions of a later year by a model trained before it (forward test)
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
log = O.log
kev = D.pi_to_kev(D.SPEC_EDGES)
NB = D.N_SPEC
S, P = O.S, O.P
BANDS = {"26-100 keV": kev[1:] <= 102.5, "100-150 keV": (kev[:-1] >= 102.5) & (kev[1:] <= 154), "150-258 keV": kev[:-1] >= 150}
VALID_UNTIL = 278_812_800.0          # 2020-11-01, end of the period the model holds for
CLASSES = {"good": "official good time", "cor": "COR <= 8", "saa": "within 300 s of the SAA", "map": "high-background map and short runs"}


def classify(df):
    """Which official condition a second of the wide selection fails; the SAA timers first."""
    cls = np.full(len(df), "none", object)
    wide, good = df.mask_wide.to_numpy(), df.mask_good.to_numpy()
    ext = wide & ~good
    saa = ext & ((df.t_saa <= 300) | (df.tn_saa <= 300)).to_numpy()
    cor = ext & ~saa & (df.cor <= 8).to_numpy()
    cls[wide & good], cls[saa], cls[cor], cls[ext & ~saa & ~cor] = "good", "saa", "cor", "map"
    return cls


def by_pieces(df, sel, texp=1000.0):
    """Observed and predicted spectra and exposure of pieces of ``texp`` s of the selected seconds."""
    obs, prd, live = [], [], []
    for _, g in df[sel].groupby("obsid", sort=False):
        k = O.pieces(g.live.to_numpy(), texp)
        s, p, e = g[S].to_numpy(float), g[P].to_numpy(float), g.live.to_numpy()
        for j in np.unique(k[k >= 0]):
            obs.append(s[k == j].sum(0)), prd.append(p[k == j].sum(0)), live.append(e[k == j].sum())
    return np.array(obs).reshape(-1, NB), np.array(prd).reshape(-1, NB), np.array(live)


def blank_sky(pred, out):
    summary = {}
    wide = pred[pred.mask_wide]
    tot = wide.groupby("cls").live.sum()
    log("held-out blank sky, live time by class (ks): " + ", ".join(f"{c} {tot.get(c, 0) / 1e3:.1f}" for c in CLASSES))
    selections = {"good": pred.cls == "good", "cor": pred.cls == "cor", "saa": pred.cls == "saa", "map": pred.cls == "map",
                  "good+cor": pred.cls.isin(["good", "cor"]), "added": pred.cls.isin(["cor", "saa", "map"]), "wide": pred.mask_wide,
                  "saa_before": (pred.cls == "saa") & (pred.t_saa > 300), "saa_after": (pred.cls == "saa") & (pred.t_saa <= 300)}
    for texp in (1000.0, 300.0):
        log(f"\npieces of {texp:.0f} s: bias / scatter beyond counting noise, per cent of the background")
        summary[f"{texp:.0f}"] = {}
        for name, sel in selections.items():
            obs, prd, live = by_pieces(pred, sel, texp)
            if len(obs) < 8:
                continue
            row = {"pieces": len(obs), "live_ks": float(pred.live[sel].sum() / 1e3), "rate": float(obs[:, BANDS["26-100 keV"]].sum() / live.sum())}
            txt = []
            for band, b in BANDS.items():
                r = O.dispersion(obs[:, b].sum(1), prd[:, b].sum(1))
                row[band] = r
                txt.append(f"{band} {r[0]:+.2f} / {r[1]:.2f} ({r[2]:.2f}-{r[3]:.2f})")
            per = np.array([O.dispersion(obs[:, i], prd[:, i])[:2] for i in range(NB)])
            row["bins"] = per.tolist()
            log(f"  {name:>10}: {len(obs):4d} pieces, {row['live_ks']:6.1f} ks, {row['rate']:6.1f} /s;  " + ";  ".join(txt)
                + f";  single bins median {np.median(per[kev[1:] <= 102.5, 1]):.2f} / {np.median(per[kev[1:] > 102.5, 1]):.2f}")
            summary[f"{texp:.0f}"][name] = row
    # whole observations: the spectrum of the good time and of everything usable
    rows = []
    for obsid, g in pred[pred.mask_wide].groupby("obsid", sort=False):
        gd = g.cls == "good"
        rows.append({"obsid": obsid, "good_s": float(g.live[gd].sum()), "wide_s": float(g.live.sum()),
                     "good+cor_s": float(g.live[g.cls.isin(["good", "cor"])].sum()),
                     "obs_good": g.loc[gd, S].to_numpy(float).sum(0), "ours_good": g.loc[gd, P].to_numpy(float).sum(0),
                     "obs_wide": g[S].to_numpy(float).sum(0), "ours_wide": g[P].to_numpy(float).sum(0)})
    t = pd.DataFrame(rows)
    gain = (t.wide_s / t.good_s)[t.good_s >= 300]
    gain2 = (t["good+cor_s"] / t.good_s)[t.good_s >= 300]
    log(f"\nper observation ({len(gain)} with 300 s of good time): usable / official good time median {gain.median():.2f} "
        f"(quartiles {gain.quantile(.25):.2f}-{gain.quantile(.75):.2f}), with COR relaxed only {gain2.median():.2f}; "
        f"totals {t.good_s.sum() / 1e3:.0f} ks -> {t.wide_s.sum() / 1e3:.0f} ks ({t.wide_s.sum() / t.good_s.sum():.2f} x)")
    summary["gain"] = {"median": float(gain.median()), "q25": float(gain.quantile(.25)), "q75": float(gain.quantile(.75)), "cor_only": float(gain2.median()),
                       "good_ks": float(t.good_s.sum() / 1e3), "wide_ks": float(t.wide_s.sum() / 1e3), "no_good_time": int((t.good_s < 300).sum())}
    ok = (t.good_s >= 300).to_numpy()
    for kind in ("good", "wide"):
        o, a = np.stack(t[f"obs_{kind}"])[ok], np.stack(t[f"ours_{kind}"])[ok]
        r = {band: O.dispersion(o[:, b].sum(1), a[:, b].sum(1)) for band, b in BANDS.items()}
        log(f"  whole observation, {kind}: " + ";  ".join(f"{band} {v[0]:+.2f} / {v[1]:.2f} ({v[2]:.2f}-{v[3]:.2f})" for band, v in r.items()))
        summary[f"observation_{kind}"] = r
    np.savez(out / "good_time_spectra.npz", obsid=t.obsid.to_numpy(str), good_s=t.good_s.to_numpy(), wide_s=t.wide_s.to_numpy(),
             **{k: np.stack(t[k]) for k in ("obs_good", "ours_good", "obs_wide", "ours_wide")})
    return summary


def official_added(pred, reduced, pha_dir, refdir):
    """The official model in the added seconds, pieces of 1 ks, where the map has a model."""
    ref = O.Reference(refdir)
    obs, ours, off, var = [], [], [], []
    total = no_map = 0
    add = pred[pred.cls.isin(["cor", "saa", "map"])]
    for obsid, g in add.groupby("obsid", sort=False):
        t, pha = O.gather(obsid, g, reduced, pha_dir, S + P)
        if t is None:
            continue
        _, empty = ref.model(float(t.time.mean()))
        cell, kind = O.cells(t.lon.to_numpy(), t.lat.to_numpy(), t.desc.to_numpy())
        keep = ~empty[kind, cell]
        total, no_map = total + len(t), no_map + int((~keep).sum())
        t, pha = t[keep].reset_index(drop=True), pha[keep]
        if not len(t):
            continue
        k = O.pieces(t.live.to_numpy(), 1000.0)
        for j in np.unique(k[k >= 0]):
            m = k == j
            x = t[m]
            b = O.rebin(O.official(ref, x.time.to_numpy(), x.lon.to_numpy(), x.lat.to_numpy(), x.desc.to_numpy(), x.dead.to_numpy(), pha[m],
                                   np.random.default_rng(int(x.time.iloc[0])), 20))
            obs.append(x[S].to_numpy(float).sum(0)), ours.append(x[P].to_numpy(float).sum(0)), off.append(b[0]), var.append(b[1:].var(axis=0))
    obs, ours, off, var = (np.array(v) for v in (obs, ours, off, var))
    log(f"\nofficial model in the added time: {no_map} of {total} s ({100 * no_map / total:.0f}%) in cells without a map; {len(obs)} pieces of 1 ks in the rest")
    res = {"seconds": total, "no_map": no_map, "pieces": len(obs)}
    for band, b in BANDS.items():
        o = obs[:, b].sum(1)
        ra, rf = O.dispersion(o, ours[:, b].sum(1)), O.dispersion(o, off[:, b].sum(1))
        log(f"  {band}: ours {ra[0]:+.2f} / {ra[1]:.2f} ({ra[2]:.2f}-{ra[3]:.2f});  official {rf[0]:+.2f} / {rf[1]:.2f} ({rf[2]:.2f}-{rf[3]:.2f})")
        res[band] = {"ours": ra, "official": rf}
    return res


def crab(file):
    lo = [f"s_{i:02d}" for i in range(NB)] + [f"p_{i:02d}" for i in range(NB)]
    df = pd.read_parquet(file, columns=["time", "obsid", "live", "mask_good", "mask_wide", "cor", "t_saa", "tn_saa"] + lo)
    df = df[df.mask_wide & (df.time < VALID_UNTIL)].sort_values("time")
    df["cls"] = classify(df)
    rows = []
    for obsid, g in df.groupby("obsid", sort=False):
        live = g.groupby("cls").live.sum()
        if live.get("good", 0) < 1000:
            continue
        row = {"obsid": obsid, "start": float(g.time.min()), "good_s": float(live.get("good", 0)), "wide_s": float(g.live.sum())}
        for band, b in BANDS.items():
            sc, pc = [S[i] for i in np.flatnonzero(b)], [P[i] for i in np.flatnonzero(b)]
            for name, sel in (("good", g.cls == "good"), ("added", g.cls != "good"), ("cor", g.cls == "cor"), ("saa", g.cls == "saa"), ("map", g.cls == "map")):
                x = g[sel]
                e = x.live.sum()
                if e < 300:
                    row[f"{band}|{name}"] = (np.nan, np.nan, np.nan)
                    continue
                s, p = x[sc].to_numpy(float).sum(), x[pc].to_numpy(float).sum()
                row[f"{band}|{name}"] = ((s - p) / e, np.sqrt(s) / e, p / e)
        rows.append(row)
    t = pd.DataFrame(rows)
    log(f"\nCrab, {len(t)} observations until 2020-11 with 1 ks of good time: good {t.good_s.sum() / 1e3:.0f} ks, usable {t.wide_s.sum() / 1e3:.0f} ks "
        f"({t.wide_s.sum() / t.good_s.sum():.2f} x; per observation median {(t.wide_s / t.good_s).median():.2f})")
    res = {"observations": len(t), "good_ks": float(t.good_s.sum() / 1e3), "wide_ks": float(t.wide_s.sum() / 1e3),
           "gain_median": float((t.wide_s / t.good_s).median()), "obsid": t.obsid.tolist(), "start": t.start.tolist(),
           "good_s": t.good_s.tolist(), "wide_s": t.wide_s.tolist()}
    for band in BANDS:
        for name in ("added", "cor", "saa", "map"):
            g, a = np.array(t[f"{band}|good"].tolist()), np.array(t[f"{band}|{name}"].tolist())
            ok = np.isfinite(a[:, 0])
            ratio = a[ok, 0] / g[ok, 0]
            err = ratio * np.hypot(a[ok, 1] / a[ok, 0], g[ok, 1] / g[ok, 0])
            r = intrinsic_dispersion(ratio - 1, err)
            log(f"  {band:>12}, {name:>5}: net rate {np.mean(g[ok, 0]):7.1f} /s on a background of {np.mean(g[ok, 2]):6.1f} (good) and {np.mean(a[ok, 2]):6.1f} (added); "
                f"net added / net good - 1 = {100 * r.bias:+.2f}%, scatter beyond counting noise {100 * r.sigma_sys:.2f}% "
                f"({100 * r.sigma_sys_lo:.2f}-{100 * r.sigma_sys_hi:.2f}), counting noise {100 * np.median(err):.2f}%, {int(ok.sum())} observations")
            res[f"{band}|{name}"] = {"ratio": ratio.tolist(), "err": err.tolist(), "ok": ok.tolist(), "bias": float(100 * r.bias), "scatter": float(100 * r.sigma_sys),
                                     "scatter_lo": float(100 * r.sigma_sys_lo), "scatter_hi": float(100 * r.sigma_sys_hi),
                                     "net": float(np.mean(g[ok, 0])), "bkg_good": float(np.mean(g[ok, 2])), "bkg_added": float(np.mean(a[ok, 2]))}
    return res


def main():
    pred_file, table, crab_file, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(pred_file)
    extra = pd.read_parquet(table, columns=["time", "obsid", "exp_id", "cor", "t_saa", "tn_saa"])
    pred = pred.merge(extra, on=["time", "obsid"], how="left").sort_values("time").reset_index(drop=True)
    pred["cls"] = classify(pred)
    summary = {"blank_sky": blank_sky(pred, out)}
    if len(sys.argv) > 5:
        summary["official_added"] = official_added(pred, *(Path(a) for a in sys.argv[5:8]))
    summary["crab"] = crab(crab_file)
    if len(sys.argv) > 8:
        log()
        log("forward test:")
        fwd = pd.read_parquet(sys.argv[8]).merge(extra.drop(columns="exp_id"), on=["time", "obsid"], how="left").sort_values("time").reset_index(drop=True)
        fwd["cls"] = classify(fwd)
        (out / "forward").mkdir(exist_ok=True)
        summary["forward"] = blank_sky(fwd, out / "forward")
    json.dump(summary, open(out / "good_time.json", "w"), indent=1)


if __name__ == "__main__":
    main()
