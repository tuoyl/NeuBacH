"""Slopes of the high-band tie from blank sky, what the tie gains there, and its error model.

    python -I scripts/cross_year/tie_fit.py <root (D:/NeuBacH/y123)> <models directory (writes tie.json, error_model_tied.npz)>

On the blank-sky observations the 39-bin models have not seen (held-out blocks and forward year), in the
usable time (neubach.products.exposure.usable): the slope of the residual of every bin on the residual of
154-258 keV in stretches of 256 s (neubach.products.tie.fit). The file written holds the slopes of all
observations; everything measured below uses, for an observation, the slopes of the other half.

Measured, for the background as the trees give it ("off"), with the tie keeping the level of the good
time ("changes") and with the tie setting the level as well ("level"), as the products apply it
(neubach.products.tie.apply, running window):

  light curve   error of bins of 128 s beyond counting noise, in the good time, in the time added to it,
                and of the added time in the first exposure.AFTER_SAA seconds after the SAA ("after", kept
                apart from "added"): as it stands, and inside an observation (its level, taken from the good
                time, removed).
                These go into tie.json; the light curves of the products quote them.
  spectrum      per observation over the usable time: error of bands, and chi2 against the error model of
                the products (built on the good time, without tie).

error_model_tied.npz: the error model (neubach.models.nuisance) of the spectra tied in level, over the usable time.

    python -I scripts/cross_year/tie_fit.py <root> <models directory> --product-lightcurve

run after occult_fit.py and aperture_fit.py, adds to tie.json the light-curve errors of blank sky on the seconds
the products of the usable time keep (``lightcurve_error_cut``: less the stretches of the aperture monitor;
``lightcurve_error_occulted``: the same with the occultation correction), which the products quote in those cases.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.data import frames as F
from neubach.eval.systematics import intrinsic_dispersion
from neubach.models import nuisance as N
from neubach.products import exposure as X
from neubach.products import tie as T

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
NB = D.N_SPEC
KEV = D.pi_to_kev(D.SPEC_EDGES)
BANDS = {"26-100": slice(0, 21), "27-35": slice(0, 3), "35-50": slice(3, 8), "50-73": slice(8, 16), "73-102": slice(16, 21), "102-154": slice(21, 30)}
MODES = ("off", "changes", "level")
STEP = 128
MIN_GOOD_S = 500


def sc(x, e):
    return 100 * intrinsic_dispersion(np.asarray(x), np.asarray(e)).sigma_sys


def load(root: Path) -> pd.DataFrame:
    """Usable seconds of the cross-predicted blank sky in order of time, with the shield rate and the orbit of the table."""
    tab = F.read(root / "table.parquet", ["time", "obsid", "cor", "t_saa", "tn_saa", "veto"])
    files = [root / f / "test_predictions.parquet" for f in ("holdout_live", "cross_live") if (root / f / "test_predictions.parquet").exists()]
    if len(files) == 1:
        # a retrained root (retrain.py) has all its cross-predictions in cross_live, several gigabytes: the usable
        # seconds are found from a few columns and only they are read, without the bins of the blind detector,
        # which nothing that calls this uses (the same rows and values as the lines below give)
        # short_state with them: usable() leaves the seconds of the short-pulse state out, as the products do (0044)
        keys = F.read(files[0], ["time", "obsid", "mask_good", "mask_wide"] + [c for c in ("short_state",) if c in F.columns(files[0])])
        if not keys.duplicated(["time", "obsid"]).any() and keys.time.is_monotonic_increasing:
            use = X.usable(F.attach(keys, tab, ["time", "obsid"]))
            cols = [c for c in F.columns(files[0]) if not c.startswith("sb_") and c not in ("cor", "t_saa", "tn_saa", "veto")]
            return F.attach(F.read(files[0], cols, rows=use), tab, ["time", "obsid"])
    p = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates(["time", "obsid"])
    p = p.drop(columns=[c for c in tab.columns if c in p and c not in ("time", "obsid")]).merge(tab, on=["time", "obsid"], how="left").sort_values("time")
    return p[X.usable(p)].reset_index(drop=True)


def window(argv=None) -> tuple[float, float]:
    """The options ``--from`` and ``--until`` (mission seconds): a calibration of one era takes the observations
    that start in this window (experiment 0007). Without them every observation."""
    argv = sys.argv if argv is None else argv
    value = lambda name, default: float(argv[argv.index(name) + 1]) if name in argv else default  # noqa: E731
    return value("--from", -np.inf), value("--until", np.inf)


def sample(p: pd.DataFrame, models: Path) -> pd.DataFrame:
    """``p`` without the observations the calibrations of this models directory leave out (calibration_sample.py)
    and without those that start outside the window of the command line; ``p`` itself where neither applies."""
    file = Path(models) / "calibration_sample.json"
    left = set(json.load(open(file))["left_out"]) if file.exists() else set()
    lo, hi = window()
    keep = np.ones(len(p), bool)
    if left:
        log(f"{len(left)} observations of calibration_sample.json take no part")
        keep &= ~p.obsid.isin(left).to_numpy()
    if np.isfinite(lo) or np.isfinite(hi):
        start = p.groupby("obsid").time.transform("min").to_numpy(float)
        keep &= (start >= lo) & (start < hi)
        log(f"observations that start in [{lo}, {hi}): {p.obsid[keep].nunique()} of {p.obsid.nunique()}")
    return p if keep.all() else p[keep].reset_index(drop=True)


def arrays(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Observed and predicted counts [second, bin] as floats, and the frame without them (they are not held twice)."""
    out = []
    for kind in "sp":
        cols = [f"{kind}_{i:02d}" for i in range(NB)]
        out.append(p[cols].to_numpy(float))
        p = p.drop(columns=cols)
    return out[0], out[1], p


def stretches(time: np.ndarray, obs: np.ndarray, step: int) -> np.ndarray:
    """Number of the stretch of ``step`` consecutive seconds every second is in; stretches never run over two observations."""
    out, k = np.full(len(time), -1), 0
    for o in range(obs.max() + 1):
        m = np.flatnonzero(obs == o)
        g = T.groups(time[m], step)
        out[m] = np.where(g >= 0, g + k, -1)
        k += g.max() + 1
    return out


def backgrounds(t, s, q, gd, live, slopes) -> dict:
    """The background of an observation per second for every mode of the tie."""
    return {"off": q, "changes": T.apply(t, s, q, slopes, reference=gd, exposure=live)[0], "level": T.apply(t, s, q, slopes)[0]}


def collect(lc: dict, s, tied: dict, t, gd, soon) -> None:
    """Adds the bins of ``STEP`` seconds of an observation to ``lc``: (observed, background, background with the
    level of the good time removed) for every mode and kind of time."""
    g = T.groups(t, STEP)
    n = g.max() + 1
    add = lambda v: np.stack([np.bincount(g[g >= 0], weights=v[g >= 0, i], minlength=n) for i in range(NB)], axis=1)  # noqa: E731
    is_good = np.bincount(g[g >= 0], weights=gd[g >= 0], minlength=n) / STEP > 0.5
    is_after = ~is_good & (np.bincount(g[g >= 0], weights=soon[g >= 0], minlength=n) / STEP > 0.5)
    sb = add(s)
    for mode, b in tied.items():
        level = s[gd].sum(0) / b[gd].sum(0)
        bb = add(b)
        for name, sel in (("good", is_good), ("added", ~is_good & ~is_after), ("after", is_after)):
            lc[mode][name].append((sb[sel], bb[sel], bb[sel] * level))


def lightcurve_error(lc: dict) -> dict:
    """{mode: {kind: {band: [error beyond counting noise in per cent, the same inside an observation]}}}"""
    out = {}
    log(f"\nlight curve, bins of {STEP} s: error beyond counting noise, per cent (inside an observation in brackets)")
    for mode in MODES:
        out[mode] = {}
        for name in ("good", "added", "after"):
            s, b, bl = (np.concatenate([x[i] for x in lc[mode][name]]) for i in range(3))
            row = {}
            for band, w in BANDS.items():
                so, a, c = s[:, w].sum(1), b[:, w].sum(1), bl[:, w].sum(1)
                row[band] = [sc(so / a - 1, np.sqrt(so) / a), sc(so / c - 1, np.sqrt(so) / c)]
            out[mode][name] = row
            log(f"  {mode:>8}, {name:>5} ({len(s):5d}): " + ";  ".join(f"{b} {v[0]:.2f} ({v[1]:.2f})" for b, v in row.items()))
    return out


def occultation_factors(root: Path, models: Path) -> dict:
    """Factor [bin] of the occultation monitor on the prediction of every observation it corrects and does not take
    as outside the training, as the products apply it (occult.json of ``models``)."""
    from neubach.products import background as PB
    from neubach.products import occultation as OC

    tab = F.read(root / "table.parquet", ["time", "obsid", "cor", "t_saa", "tn_saa", "elv", "ang_dist"])
    file = root / "cross_live" / "test_predictions.parquet"
    occulted = lambda p: (np.isfinite(p[PB.P[0]]) & (p.live > 0) & (p.elv < PB.OCCULTED_ELV) & (p.ang_dist <= 0.04) & (p.t_saa > 300) & (p.tn_saa > 300) & (p.cor > 8)).to_numpy()  # noqa: E731
    keys = F.read(file, ["time", "obsid", "live", PB.P[0]])
    if not keys.duplicated(["time", "obsid"]).any():
        # only the occulted seconds are read (the same rows as the lines below give)
        rows = occulted(F.attach(keys, tab, ["time", "obsid"]))
        p = F.attach(F.read(file, ["time", "obsid", "live"] + PB.S + PB.P, rows=rows), tab, ["time", "obsid"])
    else:
        p = pd.read_parquet(file).drop_duplicates(["time", "obsid"])
        p = p.drop(columns=[c for c in tab.columns if c in p and c not in ("time", "obsid")]).merge(tab, on=["time", "obsid"], how="left")
    occ = occulted(p)
    cal, out = OC.load(models / "occult.json"), {}
    for obsid, d in p[occ].sort_values("time").groupby("obsid"):
        s, q = d[PB.S].to_numpy(float), d[PB.P].to_numpy(float)
        ok = OC.normal(d.time.to_numpy(float), s, q)
        factor, _, info = OC.correction(s[ok].sum(0), q[ok].sum(0), cal, int(ok.sum()))
        if info["applied"] and info.get("outside_training", 0.0) <= 0.5:
            out[obsid] = factor
    return out


def product_lightcurve(root: Path, models: Path) -> None:
    """Adds to tie.json the error of light-curve bins on blank sky as the products of the usable time see them:
    ``lightcurve_error_cut`` on the seconds the aperture monitor leaves, and ``lightcurve_error_occulted`` on the
    same seconds with the occultation correction of the observation on its prediction (observations corrected and
    not outside the training). The slopes of the tie are those of the other half of the observations, as in
    ``main``; nothing else in the file changes (docs/experiments/0001-lightcurve-error.md, 0002-lightcurve-error-cut.md)."""
    from neubach.products import aperture as AP
    from neubach.products import background as PB

    w = pd.read_parquet(root / "wide_band.parquet", columns=["time"] + [f"w_{i:02d}" for i in range(AP.BINS[1])]).drop_duplicates("time")
    p = F.attach(sample(load(root), models), pd.DataFrame({"time": w.time.to_numpy(), "wide_lo": w.iloc[:, 1:].sum(axis=1).to_numpy()}), ["time"])
    del w
    S, P, p = arrays(p)
    obs, names = pd.factorize(p.obsid)
    good, time, live, wide = p.mask_good.to_numpy(), p.time.to_numpy(), p.live.to_numpy(float), p.wide_lo.to_numpy(float)
    soon = ~good & (p.t_saa.to_numpy(float) < X.AFTER_SAA)
    g256 = stretches(time, obs, 256)
    slopes_half = [T.fit(S[obs % 2 != h], P[obs % 2 != h], g256[obs % 2 != h]) for h in (0, 1)]
    factors = occultation_factors(root, models)
    ap = AP.load(models / "aperture.json")
    lo = slice(*ap["bins"])
    blocks = {k: {m: {"good": [], "added": [], "after": []} for m in MODES} for k in ("cut", "occulted")}
    used, left = {"cut": 0, "occulted": 0}, 0
    for o in range(obs.max() + 1):
        m = np.flatnonzero(obs == o)
        gd = good[m]
        if live[m][gd].sum() < MIN_GOOD_S:
            continue
        for name, f in (("cut", None), ("occulted", factors.get(names[o]))):
            if name == "occulted" and f is None:
                continue
            s, q, t = S[m], P[m] if f is None else P[m] * f, time[m]
            so, po = s[:, lo].sum(1), q[:, lo].sum(1)                    # the aperture monitor, called as the products call it
            share = AP.source_share(wide[m], so, po, live[m], ap, gd if live[m][gd].sum() >= PB.MIN_CHECK_S else None)
            keep = ~AP.flagged(t, AP.monitor(t, wide[m], so, po, live[m], ap, share, ap["window"])[1], ap["z_max"], ap["pad"])
            left += int((~keep).sum()) if name == "cut" else 0
            collect(blocks[name], s[keep], backgrounds(t[keep], s[keep], q[keep], gd[keep], live[m][keep], slopes_half[o % 2]), t[keep], gd[keep], soon[m][keep])
            used[name] += 1
    log(f"{used['cut']} blank-sky observations, {left} s left out by the aperture monitor; {used['occulted']} carry an occultation correction")
    cal = json.load(open(models / "tie.json"))
    for name in ("cut", "occulted"):
        log(f"\n{name}:")
        cal[f"lightcurve_error_{name}"] = lightcurve_error(blocks[name])
    cal["lightcurve_error_cut_from"] = f"{used['cut']} blank-sky observations, usable time less the stretches of the aperture monitor, bins of {STEP} s"
    cal["lightcurve_error_occulted_from"] = f"{used['occulted']} of them, corrected by the occultation monitor"
    json.dump(cal, open(models / "tie.json", "w"), indent=1)


def main():
    root, models = Path(sys.argv[1]), Path(sys.argv[2])
    S, P, p = arrays(sample(load(root), models))
    obs, good, time, live = pd.factorize(p.obsid)[0], p.mask_good.to_numpy(), p.time.to_numpy(), p.live.to_numpy(float)
    soon = ~good & (p.t_saa.to_numpy(float) < X.AFTER_SAA)
    g256 = stretches(time, obs, 256)
    slopes_half = [T.fit(S[obs % 2 != h], P[obs % 2 != h], g256[obs % 2 != h]) for h in (0, 1)]
    slopes = T.fit(S, P, g256)
    log(f"{obs.max() + 1} observations, {len(p)} usable seconds; slopes of the 30 bins below the monitor: "
        + " ".join(f"{x:.2f}" for x in slopes[:30]) + f"; halves differ by rms {np.std(slopes_half[0][:30] - slopes_half[1][:30]):.2f}")

    lc = {m: {"good": [], "added": [], "after": []} for m in MODES}            # (observed, background, background with the level removed) per bin of 128 s
    spec = {m: [] for m in MODES} | {"good time, off": []}        # (observed, background, exposure, start) per observation
    for o in range(obs.max() + 1):
        m = np.flatnonzero(obs == o)
        gd = good[m]
        if live[m][gd].sum() < MIN_GOOD_S:
            continue
        s, q, t = S[m], P[m], time[m]
        tied = backgrounds(t, s, q, gd, live[m], slopes_half[o % 2])
        spec["good time, off"].append((s[gd].sum(0), q[gd].sum(0), live[m][gd].sum(), t[0]))
        for mode, b in tied.items():
            spec[mode].append((s.sum(0), b.sum(0), live[m].sum(), t[0]))
        collect(lc, s, tied, t, gd, soon[m])

    result = {"lightcurve_error": lightcurve_error(lc), "spectrum_error": {}}

    model = N.load(models / "error_model.npz")
    log("\nspectrum per observation: error of bands beyond counting noise, per cent; chi2 of the 39 bins against the error model of the products")
    stacked = {}
    for name, rows in spec.items():
        order = np.argsort([r[3] for r in rows])
        s, b, x = (np.array([rows[i][k] for i in order]) for k in range(3))
        stacked[name] = (s, b, x)
        row = {band: sc(s[:, w].sum(1) / b[:, w].sum(1) - 1, np.sqrt(s[:, w].sum(1)) / b[:, w].sum(1)) for band, w in BANDS.items()}
        chi = np.array([N.chi2(si, bi, model) for si, bi in zip(s, b)])
        result["spectrum_error"][name] = row | {"chi2": float(chi.mean()), "chi2_median": float(np.median(chi)), "exposure": float(x.sum())}
        log(f"  {name:>14} ({len(s)} spectra, {x.sum() / 1e3:.0f} ks): " + ";  ".join(f"{b} {v:.2f}" for b, v in row.items())
            + f";  chi2 mean {chi.mean():.1f}, median {np.median(chi):.1f}")

    s, b, x = stacked["level"]
    tied_model = N.build(s, b, x, KEV, blocks=8)
    N.save(tied_model, models / "error_model_tied.npz", spectra=len(s), source="tie_fit.py: usable time, tied in level", blocks=8)
    sd, sd0 = np.sqrt(np.diag(tied_model.covariance)), np.sqrt(np.diag(model.covariance))
    chi = np.array([N.chi2(si, bi, tied_model) for si, bi in zip(s, b)])
    log(f"\nerror model of the spectra tied in level: covariance x{tied_model.inflation:.2f}; 1 sigma per bin, median below 150 keV "
        f"{100 * np.median(sd[:30]):.2f}% (without tie {100 * np.median(sd0[:30]):.2f}%); chi2 of its own spectra {chi.mean():.1f}")
    log("amplitudes, 1 sigma: " + "; ".join(f"{n} {v:.3g}" for n, v in zip(tied_model.names, np.sqrt(np.diag(tied_model.C)))))
    T.save(models / "tie.json", slopes, window=T.WINDOW, step=STEP,
           fitted_on=f"{obs.max() + 1} blank-sky observations not seen in training, usable time, stretches of 256 s", **result)


if __name__ == "__main__":
    if "--product-lightcurve" in sys.argv:
        product_lightcurve(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        main()
