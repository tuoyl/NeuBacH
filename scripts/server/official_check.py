"""The outputs of the official software deployed on the server next to what this project computes itself.

    python -I scripts/server/official_check.py <official dir> <predictions .parquet> [<predictions .parquet> ...]
           [--recomputed D:/NeuBacH/official/hebkgmap_run] [--out out/official_check]

<official dir> holds what scripts/server/official_job.sh kept, copied back (official_copy.sh): <ObsID>/<exposure id>/
he_gti.fits, he_spec_g0.pha, he_lc_g0.lc, he_bkg_spec.pha, he_bkg_lc_all.lc. The predictions give our side second by
second (time, exp_id, obsid, live, mask_good, s_00..: the observed counts of our reduction in the 39 bins); several
files may be given (blank sky, Crab), an exposure is looked up by its id. --recomputed is the directory of
scripts/cross_year/hebkgmap_run.py: per exposure the re-implementation of hebkgmap (mine_pi, mine_lc) and the run of
the real script on inputs made by this project (heb_rate, heb_lc), both on the seconds of mask_good.

Three layers, the server's output being the reference; the quantities and their tolerances were written into
docs/decisions.md on 2026-12-10, before any server output existed, and are not changed after the result:

  1 good time   hegtigen's GTI against mask_good: per observation <= 1 %, in total <= 0.5 %, seconds in one only <= 1 %
  2 observed    helcgen's 1 s light curve (PI 8-59) against our counts in the same time: total <= 0.1 %, seconds that
                differ <= 1 %; hespecgen's spectrum in our 39 bins: rate per bin <= 0.5 %, exposure <= 0.5 %
  3 background  hebkgmap on the server against the re-computation: level of 26-100 keV per observation <= 0.2 %, each
                of the 39 bins <= 1 %; light curve, rms of the relative difference at 64 s <= 0.3 %; the residual of an
                observation (observed / official - 1) <= 0.15 points, its scatter over the observations <= 0.1 points

What the real files made necessary (2026-12-11; the reading, not the quantities):

- The official good time starts and stops on half seconds and helcgen's bins are [T - 0.5, T + 0.5); ours are whole
  seconds [t, t + 1). "Our counts in the same time" are therefore our seconds weighted by their overlap with the
  official good time (the first and the last second of an interval count half; what is in which half is not known,
  which adds counting noise of a quarter of a second per edge). "Seconds that differ" cannot be read at all with bins
  that are half a second apart: it is reported as not evaluated, not as passed.
- hebkgmap's background light curve is in counts per clock second (its mean is the rate of its background spectrum
  times the live fraction, on the server and in the run of the script here alike); the re-computation is in the same
  unit and is compared as it is, each official bin with the mean of the two seconds it covers.
- Layer 3 needs the re-computation on the same exposure. It exists for the two Crab exposures of hebkgmap_run.py only
  (the blank sky it was made for, 2017-2018, cannot be read on the server). On a source the residual
  observed / official - 1 is the source itself, so the last two quantities are not evaluated there.

Written: <out>/check.json (every quantity, its tolerance, pass, fail or not evaluated; per observation the numbers).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits

from neubach.data import dataset as D

EDGES = np.asarray(D.SPEC_EDGES)                      # PI edges of the 39 bins
LO = int(np.searchsorted(EDGES, 60))                  # bins below PI 60: the band the reports call 26-100 keV
TOL = {"gti_obs": 1.0, "gti_total": 0.5, "gti_one_only": 1.0, "lc_total": 0.1, "lc_seconds": 1.0, "spec_bin": 0.5, "exposure": 0.5,
       "bkg_level": 0.2, "bkg_bin": 1.0, "bkg_lc_64s": 0.3, "residual": 0.15, "scatter": 0.1}


NAMES = {"gti": ("*_HE_gti.fits", "he_gti.fits"), "spec": ("*_HE_spec_g0.pha", "he_spec_g0.pha"), "bkg_spec": ("*_HE_specbkg.pha", "he_bkg_spec.pha"),
         "lc": ("*_HE_lc_27*-101*keV_*_g0.lc", "he_lc_g0.lc"), "bkg_lc": ("*_HE_lcbkg_27*-101*keV_*_all.lc", "he_bkg_lc_all.lc")}


def product(e, kind):
    """A file of an exposure directory: as hpipeline names it (hpipeline_job.sh), or as official_job.sh named it."""
    for pattern in NAMES[kind]:
        f = sorted(e.glob(pattern))
        if f:
            return f[0]
    raise FileNotFoundError(f"no {kind} in {e}")


def rebin(pi):
    c = np.r_[0.0, np.cumsum(np.asarray(pi, float))]
    return c[EDGES[1:]] - c[EDGES[:-1]]


def pct(a, b):
    return float(100 * (a / b - 1)) if b else float("nan")


def on_bins(T, t, v):
    """``v`` given for the whole seconds ``t`` on the bins [T - 0.5, T + 0.5): the mean of the seconds a bin covers."""
    first = np.floor(T - 0.5 + 1e-6).astype("int64")
    frac = (T - 0.5) - first
    pos = pd.Series(np.arange(len(t)), index=t)
    i0, i1 = pos.reindex(first).to_numpy(), pos.reindex(first + 1).to_numpy()
    v0 = np.where(np.isnan(i0), np.nan, v[np.nan_to_num(i0).astype(int)])
    v1 = np.where(np.isnan(i1), np.nan, v[np.nan_to_num(i1).astype(int)])
    return np.where(frac < 1e-6, v0, (1 - frac) * v0 + frac * v1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("official", type=Path)
    ap.add_argument("predictions", type=Path, nargs="+")
    ap.add_argument("--recomputed", type=Path, default=Path("D:/NeuBacH/official/hebkgmap_run"))
    ap.add_argument("--out", type=Path, default=Path("out/official_check"))
    a = ap.parse_args()
    S = [f"s_{i:02d}" for i in range(len(EDGES) - 1)]
    exps = sorted(p.parent for p in a.official.glob("*/*/DONE"))
    obsids = sorted({p.parent.name for p in exps})
    ours = pd.concat([pq.read_table(p, columns=["time", "exp_id", "obsid", "live", "mask_good"] + S, filters=[("obsid", "in", obsids)]).to_pandas()
                      for p in a.predictions], ignore_index=True)
    ours["exp_id"] = ours.exp_id.astype(str)
    by_exp = {x: g.sort_values("time") for x, g in ours.groupby("exp_id")}

    rows, blocks, missing = {}, [], []
    for e in exps:
        o, x = e.parent.name, e.name
        if x not in by_exp:
            missing.append(x)
            continue
        mine = by_exp[x]
        t, live, good = mine.time.to_numpy("int64"), mine.live.to_numpy(float), mine.mask_good.to_numpy(bool)
        counts = np.nan_to_num(mine[S].to_numpy(float))
        r = rows.setdefault(o, {"exposures": 0, "gti_server": 0.0, "gti_ours": 0.0, "only_server": 0.0, "only_ours": 0.0, "lc_server": 0.0, "lc_ours": 0.0,
                                "spec_server": np.zeros(len(S)), "expo_server": 0.0, "spec_ours": np.zeros(len(S)), "expo_ours": 0.0,
                                "bkg_server": np.zeros(len(S)), "re": None})
        r["exposures"] += 1
        g = fits.getdata(product(e, "gti"), "GTI0")
        s0, s1 = np.asarray(g["START"], float), np.asarray(g["STOP"], float)
        w = np.zeros(len(t))
        for u, v in zip(s0, s1):
            w += np.clip(np.minimum(t + 1.0, v) - np.maximum(t, u), 0, 1)
        gti = float((s1 - s0).sum())
        r["gti_server"] += gti; r["gti_ours"] += float(good.sum()); r["only_server"] += gti - float(w[good].sum()); r["only_ours"] += float((1 - w[good]).sum())
        lc = fits.getdata(product(e, "lc"), 1)
        r["lc_server"] += float(np.sum(lc["COUNTS"])); r["lc_ours"] += float((w[:, None] * counts[:, :LO]).sum())
        with fits.open(product(e, "spec")) as h:
            r["spec_server"] += rebin(h["SPECTRUM"].data["COUNTS"]); expo = float(h["SPECTRUM"].header["EXPOSURE"])
        r["expo_server"] += expo
        r["spec_ours"] += (w[:, None] * counts).sum(axis=0); r["expo_ours"] += float((w * np.nan_to_num(live)).sum())
        rate = np.asarray(fits.getdata(product(e, "bkg_spec"), "SPECTRUM")["RATE"], float)
        r["bkg_server"] += rebin(rate) * expo
        z = a.recomputed / f"{x}.npz"
        if z.exists():
            z = np.load(z, allow_pickle=True)
            zt, zlive = z["seconds"].astype("int64"), z["live"].astype(float)
            # the re-implementation and the real script run here, both as rates per live second of their own seconds
            r["re"] = {"mine": rebin(z["mine_pi"]) / zlive.sum(), "heb": rebin(z["heb_rate"]), "server": rebin(rate),
                       "seconds_recomputed": int(len(zt)), "live_recomputed": float(zlive.sum())}
            bl = fits.getdata(product(e, "bkg_lc"), 1)
            T = np.asarray(bl["Time"], float)
            k = pd.DataFrame({"time": T, "server": np.asarray(bl["Rate"], float), "mine": on_bins(T, zt, z["mine_lc"].astype(float)),
                              "heb": on_bins(T, zt, z["heb_lc"].astype(float))}).dropna().sort_values("time")
            k["block"] = np.cumsum(np.r_[True, np.diff(k.time.to_numpy()) > 1.5])
            k["block"] = k.block.astype(str) + "_" + (k.groupby("block").cumcount() // 64).astype(str)
            full = k.groupby("block").size() == 64
            blocks.append(k.groupby("block")[["server", "mine", "heb"]].sum()[full])

    out, per = {}, {}
    tot = {k: sum(r[k] for r in rows.values()) for k in ("gti_server", "gti_ours", "only_server", "only_ours", "lc_server", "lc_ours")}
    for o, r in rows.items():
        p = per[o] = {"exposures": r["exposures"], "gti_server_s": r["gti_server"], "gti": pct(r["gti_ours"], r["gti_server"]), "exposure": pct(r["expo_ours"], r["expo_server"]),
                      "lc": pct(r["lc_ours"], r["lc_server"]),
                      "spec_bin": float(np.nanmax(np.abs(100 * ((r["spec_ours"] / r["expo_ours"]) / (r["spec_server"] / r["expo_server"]) - 1))))}
        if r["re"] is not None and r["exposures"] == 1:
            for k in ("mine", "heb"):
                p[f"bkg_level_{k}"] = pct(r["re"][k][:LO].sum(), r["re"]["server"][:LO].sum())
                p[f"bkg_bin_{k}"] = float(np.nanmax(np.abs(100 * (r["re"][k] / r["re"]["server"] - 1))))
    b = pd.concat(blocks) if blocks else pd.DataFrame({"server": [], "mine": [], "heb": []})

    def put(name, value, tol, why=None):
        if why:
            out[name] = {"value": None, "tolerance": TOL[tol], "pass": None, "not_evaluated": why}
        else:
            out[name] = {"value": value, "tolerance": TOL[tol], "pass": bool(np.isfinite(value) and abs(value) <= TOL[tol])}

    def worst(key):
        v = [abs(p[key]) for p in per.values() if key in p]
        return max(v) if v else float("nan")

    put("1 good time, worst observation (%)", worst("gti"), "gti_obs")
    put("1 good time, total (%)", pct(tot["gti_ours"], tot["gti_server"]), "gti_total")
    put("1 seconds in one only (%)", 100 * (tot["only_server"] + tot["only_ours"]) / max(tot["gti_server"], 1), "gti_one_only")
    put("2 light curve, total counts (%)", pct(tot["lc_ours"], tot["lc_server"]), "lc_total")
    put("2 light curve, seconds that differ (%)", None, "lc_seconds", "the official 1 s bins are half a second off ours")
    put("2 spectrum, worst bin of an observation (%)", worst("spec_bin"), "spec_bin")
    put("2 exposure, worst observation (%)", worst("exposure"), "exposure")
    n_re = sum("bkg_level_mine" in p for p in per.values())
    for k, label in (("mine", "re-implementation"), ("heb", "the real script run here")):
        put(f"3 background level, {label}, worst observation (%)", worst(f"bkg_level_{k}"), "bkg_level")
        put(f"3 background, {label}, worst bin of an observation (%)", worst(f"bkg_bin_{k}"), "bkg_bin")
        put(f"3 background light curve, {label}, rms at 64 s (%)", float(100 * np.sqrt(np.mean((b[k] / b.server - 1) ** 2))) if len(b) else float("nan"), "bkg_lc_64s")
    put("3 residual of an observation, worst difference (points)", None, "residual", "the re-computation exists on Crab exposures only; there the residual is the source")
    put("3 scatter of the residual, difference (points)", None, "scatter", "the re-computation exists on Crab exposures only; there the residual is the source")
    a.out.mkdir(parents=True, exist_ok=True)
    judged = [v["pass"] for v in out.values() if v["pass"] is not None]
    result = {"official": str(a.official), "observations": len(rows), "exposures": int(sum(r["exposures"] for r in rows.values())), "exposures_without_our_seconds": missing,
              "observations_with_recomputation": n_re, "blocks_64s": int(len(b)), "all_evaluated_pass": bool(all(judged)),
              "not_evaluated": [k for k, v in out.items() if v["pass"] is None], "checks": out, "per_observation": per}
    (a.out / "check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for k, v in out.items():
        if v["pass"] is None:
            print(f"----  {k:72s} not evaluated: {v['not_evaluated']}")
        else:
            print(f"{'pass' if v['pass'] else 'FAIL'}  {k:72s} {v['value']:+9.3f}   (tolerance {v['tolerance']})")
    print(f"{len(rows)} observations, {n_re} with a re-computation;", "all evaluated pass" if result["all_evaluated_pass"] else "NOT all pass", "->", a.out / "check.json")


if __name__ == "__main__":
    main()
