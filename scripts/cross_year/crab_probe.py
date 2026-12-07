"""The net light curve of the Crab as a probe of the background and of the exposure.

    python -I scripts/cross_year/crab_probe.py <Crab predictions> <per-second table of crab_exposure.py>
           <output directory> [bin length in seconds [tie.json]]

The Crab is steady, so in every energy band the net rate (observed minus predicted background, per
second of exposure) must be the same in every stretch of an observation. What is left over has two
possible origins, told apart by the energy dependence:

  an error of the exposure (dead time, photons vetoed by chance, pointing) takes the same fraction
  of the source in every band above the threshold region;
  an error of the background, a fraction e of it, changes the net rate by e times background / source,
  which grows from 0.3 at 40 keV to more than 10 above 200 keV.

For every bin of time, relative to the good time of the same observation,

    net / expected - 1 = a + e * (background / source)     over the bands above 35 keV,

gives a (exposure-like) and e (background-like).

The loss of exposure with the rate v of the anticoincidence shield is fitted here per energy band,
loss = k1 v + k2 v^2 (the lowest bins lose more), on half of the observations and applied to the other
half; the curves of all observations are written to exposure_loss.json for use on other data.

Figures of merit (crab_probe.json): bias and scatter beyond counting noise of the net rate, of a and of
e, in the official good time and in the time added to it; for three treatments of the exposure: dead
time only, one curve for all energies (crab_exposure.py), one curve per band. With the slopes of the
high-band tie (neubach.products.tie, a fourth argument) the same is given with the background tied to
154-258 keV in a running window; a and e mean nothing then, the top band being used up.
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

from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.products import exposure as X  # noqa: E402
from neubach.products import tie as TIE_  # noqa: E402

warnings.simplefilter("ignore")
log = G.log
# fine bands (bins of the spectrum) and the group whose loss curve each uses
FINE = {"27-29": (0, 1), "30-32": (1, 2), "32-35": (2, 3), "35-50": (3, 8), "50-73": (8, 16), "73-102": (16, 21), "102-154": (21, 30), "154-258": (30, 39)}
GROUP = {"27-29": "27-29", "30-32": "30-32", "32-35": "32-35", "35-50": "35-50", "50-73": "50-73", "73-102": "73-102", "102-154": "73-102", "154-258": "73-102"}      # above 100 keV the Crab is weak: the curve of 73-102 keV is used
COARSE = {"27-35": ["27-29", "30-32", "32-35"], "35-50": ["35-50"], "50-73": ["50-73"], "73-102": ["73-102"], "102-154": ["102-154"], "154-258": ["154-258"],
          "26-100": ["27-29", "30-32", "32-35", "35-50", "50-73", "73-102"]}
FIT = ["35-50", "50-73", "73-102", "102-154", "154-258"]
V_MAX = 2500.0
VETO_EDGES = np.array([0, 350, 420, 500, 600, 720, 860, 1030, 1250, 1600, 2000, V_MAX])
COVARIATES = ["veto", "pm", "large_evt", "cor", "elv", "ang_dist", "t_saa", "tn_saa", "self_csi", "dead", "lat", "lon", "risky"]


def load(pred_file: Path, sec_file: Path, slopes=None) -> pd.DataFrame:
    """Per second: counts observed (S|band) and predicted (P|band) in the fine bands and what the probe looks at.
    With ``slopes`` of the high-band tie also T|band, the predicted counts weighted with the slope of their bin."""
    cols = [f"{k}_{i:02d}" for k in "sp" for i in range(G.NB)]
    df = pd.read_parquet(pred_file, columns=["time", "obsid", "live", "mask_good", "mask_wide", "cor", "t_saa", "tn_saa", "elv", "ang_dist", "self_csi"] + cols)
    df = df[df.mask_wide & (df.time < G.VALID_UNTIL)]
    df = df.merge(pd.read_parquet(sec_file, columns=["time", "obsid", "veto", "pm", "large_evt", "lat", "lon"]), on=["time", "obsid"], how="inner")
    df = df[~X.frozen(df.time.to_numpy(float), df.veto.to_numpy(float))]        # repeated values of the telemetry (plan 8.23)
    df["dead"] = 1 - df.live
    df["risky"] = risky(df).astype(float)
    for band, (a, b) in FINE.items():
        df[f"S|{band}"] = df[[f"s_{i:02d}" for i in range(a, b)]].sum(1)
        df[f"P|{band}"] = df[[f"p_{i:02d}" for i in range(a, b)]].sum(1)
        if slopes is not None:
            df[f"T|{band}"] = df[[f"p_{i:02d}" for i in range(a, b)]].to_numpy(float) @ np.asarray(slopes)[a:b]
    df = df.drop(columns=cols).sort_values("time").reset_index(drop=True)
    df = df[np.isfinite(df[[f"P|{band}" for band in FINE]].to_numpy(float)).all(1)].reset_index(drop=True)      # seconds without a prediction (an input unknown) are not used
    keep = df.groupby("obsid").apply(lambda g: g.live[g.mask_good].sum() >= 1000)
    return df[df.obsid.isin(keep.index[keep]) & (df.veto <= V_MAX)].reset_index(drop=True)


def risky(df) -> np.ndarray:
    """Where the background model is least certain on blank sky (docs/plan.md 8.17): the 300 s after the SAA,
    and the southern high latitudes on both sides of the SAA (outer-belt electrons)."""
    south = (df.lat < -35) & ((df.lon < 60) | (df.lon > 240))
    return ((df.t_saa <= 300) | south).to_numpy()


def loss(v, k):
    return 1e-5 * k[0] * v + 1e-9 * k[1] * v ** 2


def fit_loss(df: pd.DataFrame, obsids) -> dict:
    """k1, k2 of every group of bands from the net rate in cells of observation and shield rate."""
    d = df[df.obsid.isin(obsids)]
    kb = np.digitize(d.veto.to_numpy(), VETO_EDGES) - 1
    obs = pd.factorize(d.obsid)[0]
    out = {}
    for group in dict.fromkeys(GROUP.values()):
        fine = [group]                       # the group is named after the band it is fitted on; weaker bands borrow its curve
        net = sum(d[f"S|{f}"].to_numpy() - d[f"P|{f}"].to_numpy() for f in fine)
        tot = sum(d[f"S|{f}"].to_numpy() for f in fine)
        cell = pd.DataFrame({"o": obs, "k": kb, "net": net, "tot": tot, "live": d.live.to_numpy(), "v": d.veto.to_numpy() * d.live.to_numpy()}).groupby(["o", "k"]).sum()
        cell = cell[cell.live >= 300].reset_index()
        rate, err, v, o = cell.net / cell.live, np.sqrt(cell.tot) / cell.live, cell.v / cell.live, cell.o.to_numpy()
        f = lambda x: (rate - x[o] * (1 - loss(v, x[-2:]))) / np.hypot(err, 0.003 * rate)  # noqa: E731
        out[group] = least_squares(f, np.r_[np.full(obs.max() + 1, rate.mean()), 4.0, 5.0]).x[-2:].tolist()
    return out


def bins(df: pd.DataFrame, curves, step: int, tie: bool = False) -> pd.DataFrame:
    """One row per bin of ``step`` consecutive seconds. ``curves``: None (dead time only), k of one curve for all
    bands, or the curves per group; a dictionary of observation -> curves applies to each observation its own.
    ``tie``: the background of every second follows the error seen at 154-258 keV around it (needs T| columns)."""
    from neubach.products import tie as TIE

    rows = []
    for obsid, g in df.groupby("obsid", sort=False):
        c = curves.get(obsid, curves) if isinstance(curves, dict) else curves
        v = g.veto.to_numpy()
        x = {f: g.live.to_numpy() * (1.0 if c is None else 1 - loss(v, c[GROUP[f]] if isinstance(c, dict) else c)) for f in FINE}
        good = g.mask_good.to_numpy()
        if tie:
            m = "154-258"
            sm, pm = g[f"S|{m}"].to_numpy(float), g[f"P|{m}"].to_numpy(float)
            source = (sm[good].sum() - pm[good].sum()) / x[m][good].sum() * x[m]      # the Crab itself in the monitor band: steady
            e = TIE.running_error(g.time.to_numpy(), sm, pm, source)
            g = g.copy()
            for f in FINE:
                g[f"P|{f}"] = g[f"P|{f}"].to_numpy(float) + g[f"T|{f}"].to_numpy(float) * e
        ref = {f: (g[f"S|{f}"].to_numpy()[good].sum() - g[f"P|{f}"].to_numpy()[good].sum()) / x[f][good].sum() for f in FINE}
        run = np.cumsum(np.r_[0, np.diff(g.time.to_numpy()) > 1])
        for r in np.unique(run):
            j = np.flatnonzero(run == r)
            n = len(j) // step
            if n == 0:
                continue
            j = j[: n * step].reshape(n, step)
            row = {"obsid": obsid, "time": g.time.to_numpy()[j].mean(1), "good": good[j].mean(1), "first": np.arange(n) == 0, "last": np.arange(n) == n - 1}
            for cv in COVARIATES:
                row[cv] = g[cv].to_numpy()[j].mean(1)
            for band, fine in COARSE.items():
                s = sum(g[f"S|{f}"].to_numpy()[j].sum(1) for f in fine)
                p = sum(g[f"P|{f}"].to_numpy()[j].sum(1) for f in fine)
                expect = sum(x[f][j].sum(1) * ref[f] for f in fine)
                row[f"r|{band}"], row[f"e|{band}"], row[f"q|{band}"] = (s - p) / expect - 1, np.sqrt(s) / expect, p / expect
            rows.append(pd.DataFrame(row))
    t = pd.concat(rows, ignore_index=True)
    R, E, Q = (t[[f"{k}|{b}" for b in FIT]].to_numpy() for k in "req")
    w = 1 / E ** 2
    sw, sq, sqq, sr, sqr = w.sum(1), (w * Q).sum(1), (w * Q * Q).sum(1), (w * R).sum(1), (w * Q * R).sum(1)
    det = sw * sqq - sq ** 2
    t["a"], t["b"] = (sqq * sr - sq * sqr) / det, (sw * sqr - sq * sr) / det
    t["a_err"], t["b_err"] = np.sqrt(sqq / det), np.sqrt(sw / det)
    return t


def stat(x, e):
    r = intrinsic_dispersion(np.asarray(x), np.asarray(e))
    return [float(100 * r.bias), float(100 * r.sigma_sys), float(100 * r.sigma_sys_lo), float(100 * r.sigma_sys_hi)]


def report(t: pd.DataFrame, title: str) -> dict:
    out = {}
    log(f"\n{title}: bias / scatter beyond counting noise, per cent")
    add = t.good <= 0.5
    usable = (t.cor > X.COR_MIN) & (t.t_saa > X.T_SAA_MIN) & (t.tn_saa > X.TN_SAA_MIN)
    sets = (("good", t.good > 0.5), ("added", add), ("added, v < 1250", add & (t.veto < 1250)), ("added, v > 1250", add & (t.veto >= 1250)),
            ("added, quiet", add & (t.risky < 0.5)), ("added, risky", add & (t.risky >= 0.5)),
            ("usable", (t.good > 0.5) | usable), ("usable, added", add & usable))
    for name, sel in sets:
        x = t[sel]
        res = {b: stat(x[f"r|{b}"], x[f"e|{b}"]) for b in ("26-100", "27-35", "35-50", "50-73", "73-102", "102-154")}
        res["a"], res["e"] = stat(x.a, x.a_err), stat(x.b, x.b_err)
        res["bins"] = int(len(x))
        res["above 3%"] = int((x["r|26-100"].abs() > 0.03).sum())
        log(f"  {name:>16} ({len(x):4d} bins): " + ";  ".join(f"{b} {v[0]:+.2f} / {v[1]:.2f}" for b, v in res.items() if isinstance(v, list)) + f";  above 3%: {res['above 3%']}")
        out[name] = res
    return out


def main():
    pred_file, sec_file, out = (Path(a) for a in sys.argv[1:4])
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    out.mkdir(parents=True, exist_ok=True)
    slopes = TIE_.load(sys.argv[5]) if len(sys.argv) > 5 else None
    df = load(pred_file, sec_file, slopes)
    obsids = np.array(sorted(df.obsid.unique(), key=lambda o: df.time[df.obsid == o].min()))
    log(f"{len(obsids)} observations, {len(df)} usable seconds with a shield rate up to {V_MAX:.0f}, {int(df.mask_good.sum())} of them good time")
    summary = {"step": step, "dead time only": report(bins(df, None, step), "dead time only")}
    old = out / "crab_exposure.json"
    if old.exists():
        summary["one curve"] = report(bins(df, json.load(open(old))["k"]["all"], step), "one curve for all energies (crab_exposure.py)")
    halves = (obsids[::2], obsids[1::2])
    cross = {}
    for train, test in (halves, halves[::-1]):
        c = fit_loss(df, train)
        cross |= {o: c for o in test}
    t = bins(df, cross, step)
    summary["curve per band"] = report(t, "one curve per band, fitted on the other half of the observations")
    t.to_parquet(out / "crab_probe.parquet", index=False)
    if slopes is not None:
        t = bins(df, cross, step, tie=True)
        summary["curve per band, tied"] = report(t, "one curve per band and the background tied to 154-258 keV")
        t.to_parquet(out / "crab_probe_tied.parquet", index=False)
    curves = fit_loss(df, obsids)
    log("\nloss of exposure = k1 e-5 v + k2 e-9 v^2 (all observations); at v = 400 / 1000 / 2000:")
    for g, k in curves.items():
        log(f"  {g:>8} keV: k1 {k[0]:5.2f}, k2 {k[1]:5.2f};  " + " / ".join(f"{100 * loss(v, k):.1f}%" for v in (400, 1000, 2000)))
    json.dump({"v_max": V_MAX, "bins": {f: list(FINE[f]) for f in FINE}, "group": GROUP, "k": curves}, open(out / "exposure_loss.json", "w"), indent=1)
    json.dump(summary, open(out / "crab_probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
