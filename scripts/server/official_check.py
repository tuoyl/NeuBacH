"""The outputs of the official software deployed on the server next to what this project computes itself.

    python -I scripts/server/official_check.py <official dir> <predictions .parquet> [--lc <re-computed .npz>]
           [--spec <re-computed .npz>] [--out out/official_check]

<official dir> holds what scripts/server/official_job.sh kept, copied back: <ObsID>/<exposure id>/he_gti.fits,
he_spec_g0.pha, he_lc_g0.lc, he_bkg_spec*.pha, he_bkg_lc*_all.lc. The predictions give our side second by second
(time, exp_id, obsid, live, mask_good, s_00..: the observed counts of the reduction in the 39 bins). The two .npz are
the re-computation of the official background (scripts/cross_year/official_lc.py, official_bkg.py).

Three layers, the server's output being the reference; the quantities and their tolerances were written into
docs/decisions.md on 2026-12-10, before any server output existed, and are not changed after the result:

  1 good time   hegtigen's GTI against mask_good: per observation <= 1 %, in total <= 0.5 %, seconds in one only <= 1 %
  2 observed    helcgen's 1 s light curve (PI 8-59) against our counts on the seconds good in both: total <= 0.1 %,
                seconds that differ <= 1 %; hespecgen's spectrum in our 39 bins: rate per bin <= 0.5 %, exposure <= 0.5 %
  3 background  hebkgmap on the server against the re-computation: level of 26-100 keV per observation <= 0.2 %, each
                of the 39 bins <= 1 %; light curve, rms of the relative difference at 64 s <= 0.3 %; the residual of an
                observation (observed / official - 1) <= 0.15 points, its scatter over the observations <= 0.1 points

Written: <out>/check.json (every quantity, its tolerance, pass or fail; per observation the numbers behind them).
The code that reads the files was written before a real output was seen and may have to follow the files; the
quantities above may not.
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


def col(data, *names):
    have = {n.lower(): n for n in data.names}
    for n in names:
        if n.lower() in have:
            return np.asarray(data[have[n.lower()]], float)
    raise KeyError(f"none of {names} in {data.names}")


def table(path, need):
    """The first table of a FITS file that has the column ``need``."""
    with fits.open(path) as h:
        for x in h[1:]:
            if x.data is not None and need.lower() in [n.lower() for n in x.data.names]:
                return x.data.copy(), dict(x.header)
    raise KeyError(f"no table with {need} in {path}")


def gti_seconds(path):
    """Whole seconds [t, t + 1) that lie inside the good time, and the sum of the intervals."""
    g, _ = table(path, "START")
    a, b = col(g, "START"), col(g, "STOP")
    s = [np.arange(np.ceil(x - 1e-6), np.floor(y + 1e-6)) for x, y in zip(a, b) if y > x]
    return (np.unique(np.concatenate(s)).astype("int64") if s else np.zeros(0, "int64")), float((b - a).sum())


def rebin(pi):
    c = np.r_[0.0, np.cumsum(np.asarray(pi, float))]
    return c[EDGES[1:]] - c[EDGES[:-1]]


def curve(path, value):
    d, h = table(path, value)
    t = col(d, "TIME")
    return np.floor(t - float(h.get("TIMEDEL", 1.0)) * float(h.get("TIMEPIXR", 0.5)) + 1e-3).astype("int64"), col(d, value)      # the second a bin starts at


def pct(a, b):
    return float(100 * (a / b - 1)) if b else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("official", type=Path)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--lc", type=Path, default=Path("D:/NeuBacH/official/direct/lc_good.npz"))
    ap.add_argument("--spec", type=Path, default=Path("D:/NeuBacH/official/compare/official_observation.npz"))
    ap.add_argument("--out", type=Path, default=Path("out/official_check"))
    a = ap.parse_args()
    S = [f"s_{i:02d}" for i in range(len(EDGES) - 1)]
    exps = sorted(p.parent for p in a.official.glob("*/*/DONE"))
    obsids = sorted({p.parent.name for p in exps})
    ours = pq.read_table(a.predictions, columns=["time", "exp_id", "obsid", "live", "mask_good"] + S, filters=[("obsid", "in", obsids)]).to_pandas()
    ours["time"] = ours.time.astype("int64")
    zl = np.load(a.lc, allow_pickle=True)
    re_lc = pd.DataFrame({"obsid": zl["obsid"].astype(str), "time": zl["time"].astype("int64"), "re": zl["official"][:, 0], "use": zl["good"] & zl["covered"]})
    zs = np.load(a.spec, allow_pickle=True)
    re_spec = {o: (zs["official"][i], zs["obs"][i], float(zs["exposure"][i])) for i, o in enumerate(zs["obsid"].astype(str))}

    rows, blocks = {}, []
    for e in exps:
        o, x = e.parent.name, e.name
        mine = ours[ours.exp_id == x]
        r = rows.setdefault(o, {"exposures": 0, "gti_server": 0, "gti_ours": 0, "only_server": 0, "only_ours": 0, "lc_server": 0.0, "lc_ours": 0.0, "lc_seconds": 0,
                                "lc_differ": 0, "spec_server": np.zeros(len(S)), "expo_server": 0.0, "spec_ours": np.zeros(len(S)), "expo_ours": 0.0,
                                "bkg_server": np.zeros(len(S))})
        r["exposures"] += 1
        sec, _ = gti_seconds(e / "he_gti.fits")
        good = mine.time[mine.mask_good.to_numpy(bool)].to_numpy()
        both = np.intersect1d(sec, good)
        r["gti_server"] += len(sec); r["gti_ours"] += len(good); r["only_server"] += len(sec) - len(both); r["only_ours"] += len(good) - len(both)
        t, c = curve(e / "he_lc_g0.lc", "COUNTS")
        m = mine[mine.time.isin(both)].merge(pd.DataFrame({"time": t, "server": c}), on="time")
        mc = m[S[:LO]].sum(axis=1).to_numpy()
        r["lc_server"] += float(m.server.sum()); r["lc_ours"] += float(mc.sum()); r["lc_seconds"] += len(m); r["lc_differ"] += int((np.abs(m.server.to_numpy() - mc) > 0.5).sum())
        d, h = table(e / "he_spec_g0.pha", "COUNTS")
        r["spec_server"] += rebin(col(d, "COUNTS")); r["expo_server"] += float(h["EXPOSURE"])
        g = mine[mine.mask_good.to_numpy(bool)]
        r["spec_ours"] += g[S].sum().to_numpy(); r["expo_ours"] += float(g.live.sum())
        d, hb = table(next(iter(sorted(e.glob("he_bkg_spec*.pha")))), "RATE")
        r["bkg_server"] += rebin(col(d, "RATE")) * float(hb.get("EXPOSURE", h["EXPOSURE"]))
        tb, b = curve(next(iter(sorted(e.glob("he_bkg_lc*_all.lc")))), "RATE")
        k = pd.DataFrame({"obsid": o, "time": tb, "server": b}).merge(re_lc[re_lc.use], on=["obsid", "time"]).sort_values("time")
        k["block"] = np.arange(len(k)) // 64
        full = k.groupby("block").size() == 64
        blocks.append(k.groupby("block")[["server", "re"]].sum()[full])

    out, per = {}, {}
    tot = {k: sum(r[k] for r in rows.values()) for k in ("gti_server", "gti_ours", "only_server", "only_ours", "lc_server", "lc_ours", "lc_seconds", "lc_differ")}
    res_s, res_r = [], []
    for o, r in rows.items():
        p = per[o] = {"exposures": r["exposures"], "gti": pct(r["gti_ours"], r["gti_server"]), "exposure": pct(r["expo_ours"], r["expo_server"]),
                      "spec_bin": float(np.nanmax(np.abs(100 * ((r["spec_ours"] / r["expo_ours"]) / (r["spec_server"] / r["expo_server"]) - 1))))}
        if o in re_spec:
            off, obs, ex = re_spec[o]
            p["bkg_level"] = pct(off[:LO].sum() / ex, r["bkg_server"][:LO].sum() / r["expo_server"])
            p["bkg_bin"] = float(np.nanmax(np.abs(100 * ((off / ex) / (r["bkg_server"] / r["expo_server"]) - 1))))
            p["residual_server"], p["residual_recomputed"] = pct(r["spec_server"][:LO].sum(), r["bkg_server"][:LO].sum()), pct(obs[:LO].sum(), off[:LO].sum())
            res_s.append(p["residual_server"]); res_r.append(p["residual_recomputed"])
    b = pd.concat(blocks) if blocks else pd.DataFrame({"server": [], "re": []})

    def put(name, value, tol):
        out[name] = {"value": value, "tolerance": TOL[tol], "pass": bool(np.isfinite(value) and abs(value) <= TOL[tol])}

    put("1 good time, worst observation (%)", max((abs(p["gti"]) for p in per.values()), default=float("nan")), "gti_obs")
    put("1 good time, total (%)", pct(tot["gti_ours"], tot["gti_server"]), "gti_total")
    put("1 seconds in one only (%)", 100 * (tot["only_server"] + tot["only_ours"]) / max(tot["gti_server"], 1), "gti_one_only")
    put("2 light curve, total counts (%)", pct(tot["lc_ours"], tot["lc_server"]), "lc_total")
    put("2 light curve, seconds that differ (%)", 100 * tot["lc_differ"] / max(tot["lc_seconds"], 1), "lc_seconds")
    put("2 spectrum, worst bin of an observation (%)", max((p["spec_bin"] for p in per.values()), default=float("nan")), "spec_bin")
    put("2 exposure, worst observation (%)", max((abs(p["exposure"]) for p in per.values()), default=float("nan")), "exposure")
    put("3 background level, worst observation (%)", max((abs(p["bkg_level"]) for p in per.values() if "bkg_level" in p), default=float("nan")), "bkg_level")
    put("3 background, worst bin of an observation (%)", max((p["bkg_bin"] for p in per.values() if "bkg_bin" in p), default=float("nan")), "bkg_bin")
    put("3 background light curve, rms at 64 s (%)", float(100 * np.sqrt(np.mean((b.re / b.server - 1) ** 2))) if len(b) else float("nan"), "bkg_lc_64s")
    put("3 residual of an observation, worst difference (points)", float(np.max(np.abs(np.array(res_s) - np.array(res_r)))) if res_s else float("nan"), "residual")
    put("3 scatter of the residual, difference (points)", float(np.std(res_s, ddof=1) - np.std(res_r, ddof=1)) if len(res_s) > 2 else float("nan"), "scatter")
    a.out.mkdir(parents=True, exist_ok=True)
    result = {"official": str(a.official), "observations": len(rows), "exposures": len(exps), "all_pass": all(v["pass"] for v in out.values()), "checks": out,
              "scatter_server": float(np.std(res_s, ddof=1)) if len(res_s) > 2 else None, "scatter_recomputed": float(np.std(res_r, ddof=1)) if len(res_r) > 2 else None,
              "per_observation": per}
    (a.out / "check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(f"{'pass' if v['pass'] else 'FAIL'}  {k:58s} {v['value']:+9.3f}   (tolerance {v['tolerance']})")
    print("all pass" if result["all_pass"] else "NOT all pass", "->", a.out / "check.json")


if __name__ == "__main__":
    main()
