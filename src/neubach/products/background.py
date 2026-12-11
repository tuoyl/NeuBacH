"""Background spectrum of an observation with its error model, as files for a spectral fit.

    python -m neubach.products.background --reduced <reduced>/<ObsID> --model <model root> \
        --caldb <CALDB>/data/hxmt/he --out <directory> [--gti <GTI file>] [--time good|usable]
        [--occult] [--tie off|changes|level] [--line] [--lc <seconds>]

``<model root>`` holds what the training left: ``models_live`` (one model per spectral bin
of the science detectors, two for the blind detector, ``error_model.npz`` and
``reference.json``) and the CsI gain tables of the training exposures. ``--reduced`` names
the reduced exposures of the observation (``neubach.data.prepare``); several are allowed.

Written per observation, 39 channels (the bins of ``dataset.SPEC_EDGES``, 26.6 - 258 keV),
counts of the 17 science detectors together:

    <ObsID>_he_src.pha     observed counts
    <ObsID>_he_bkg.pha     predicted background: RATE, STAT_ERR (0), SYS_ERR (fraction, 1 sigma per
                           channel); extensions COVAR (covariance of the fractional error between
                           channels), NUISANCE and NUISCOV (the shapes behind it and the covariance
                           of their amplitudes)
    <ObsID>_he.rsp         response of the 17 detectors in the same channels
    <ObsID>_he_check.json  what the observation itself says about the background (below)
    <ObsID>_he_bkg_xspec.pha, <ObsID>_he_bkg_xspec.mod, <ObsID>_he_xspec.xcm and he_diag.rsp
                           the same error in the form XSPEC can fit (``neubach.products.xspec``)
    <ObsID>_he_lc.fits     with ``--lc``: light curves in six bands with their background
                           (``neubach.products.lightcurve``)

Time and exposure (``neubach.products.exposure``). ``--time good`` (the default) uses the
official good time; ``--time usable`` adds the time the official cuts on rigidity, SAA
timers and geographic position drop, where the model still holds: two to three times as
much. Source photons are lost in proportion to the rate of the anticoincidence shield, more
so outside the good time and below 35 keV; when the models carry ``exposure_loss.json`` the
response written for the observation is scaled, bin by bin, by the exposure a source really
had (column EFFEXPO of the source spectrum), relative to the conditions of the calibration.
In the usable time, stretches in which electrons come down the collimators are left out: the
two wide-field detectors show them (``neubach.products.aperture``; needs ``aperture.json``
with the models and the column ``wide_lo``).

The occultations (``neubach.products.occultation``). While the Earth hides the target the science
detectors count background alone. ``--occult`` compares those seconds of the observation with their
prediction, bin by bin, and corrects the prediction of the time in view by what blank sky says follows
from it (``occult.json``): the level of the day, the strength of the 67 keV line, the slow change of the
spectrum after the training period. It needs nothing from the source and holds for any target. The error
model is then the one of corrected spectra (``error_model_occult.npz``). Seconds in the low-gain mode are
left out; an observation without occulted seconds in the normal mode stays as predicted and says so in
its check file. Applied before the tie.

The tie (``neubach.products.tie``). What the model gets wrong it gets wrong at all energies
together, and the counts of the same detectors at 154 - 258 keV show it while it happens.
``--tie changes`` lets the background follow them inside the observation and keeps its mean
over the good time: for a target that is steady above 150 keV, or absent there. ``--tie level``
corrects the level of the observation as well: only for a target without flux above 150 keV;
the error model is then the one of tied spectra (``error_model_tied.npz``), half as wide below
150 keV, and the channels above 150 keV have been used up. Never for a target that varies
above 150 keV.

The line (``neubach.products.line``). The strength of the I-125 line at 56 - 73 keV follows the dose of
the last months and differs from observation to observation by a percent of these bins; the tie does not
see it. ``--line`` sets it from the dose history (the table in ``line.json``) and from the blind detector
of this observation, which a source does not reach. An experiment, off by default and superseded by
``--occult`` (docs/plan.md 8.19, 8.20).

The diagonal error (SYS_ERR) is what XSPEC can use and it is not enough: most of the error
is common to many channels (level, slope, gain, lines). A fit that tests for a component
has to use COVAR -- ``neubach.products.fit.fit_source`` does.

Checks an observation carries with it (docs/plan.md 8.13). The blind detector sees no
source; its counts are predicted by a model that has none of them among its inputs. In
the seconds in which the Earth hides the target the science detectors see background
alone. Both are compared with the same quantities on blank sky; an observation in which
they are off is flagged, as is one outside the period the model was tested for.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import csi_gain as CG
from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.products import aperture as AP
from neubach.products import exposure as X
from neubach.products import lightcurve as LC
from neubach.products import line as LN
from neubach.products import occultation as OC
from neubach.products import response as R
from neubach.products import tie as T
from neubach.products import xspec as XS

KEEP = ["time", "exp_id", "obsid", "live", "live_blind", "blind_on", "all_on", "mask_good", "mask_wide",
        "ang_dist", "elv", "cor", "t_saa", "tn_saa", "pm", "veto", "self_csi", "wide_lo",
        "csi_filled", "box_doubled", "box_fault", "short_state"]
S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
P = [f"p_{i:02d}" for i in range(D.N_SPEC)]
SB = [f"sb_{i:02d}" for i in range(D.N_SPEC)]
KEV = D.pi_to_kev(D.SPEC_EDGES)
BANDS = {"26-100": np.flatnonzero(KEV[1:] <= 102.5), "100-150": np.flatnonzero((KEV[:-1] >= 102.5) & (KEV[1:] <= 152)),
         "150-258": np.flatnonzero(KEV[:-1] >= 148)}
OCCULTED_ELV = -3.0     # degrees: the target is behind the solid Earth
MIN_CHECK_S = 300       # fewer seconds: no check
FLAG_SIGMA = 3.0
TESTED_AFTER_TRAINING = 365 * 86400.0     # the forward test covers one year after the training


def exposure_files(reduced_dirs) -> list[Path]:
    """Reduced exposures of the observations given (directories that were finished)."""
    return sorted(p for d in map(Path, reduced_dirs) if (d / "DONE").exists() for p in d.glob("*_he.h5"))


def table(files, model_root: Path, peaks_cache: Path | None = None, processes: int = 8) -> pd.DataFrame:
    """Per-second table of the exposures, with the CsI gains on the scale of the training data
    (the peaks of the training exposures are used for the trend).

    The two repairs of neubach.data.dataset.load_exposure are made as for the table of the unified model: events a
    box of detectors delivers twice are counted once, and where a box delivers no CsI events the CsI monitors are
    completed by the shares of the exposures before (``box_shares.parquet`` of the model root; without that file
    such seconds are flagged box_fault and left out of the products)."""
    from multiprocessing import Pool

    model_root = Path(model_root)
    have = pd.read_parquet(peaks_cache) if peaks_cache is not None and Path(peaks_cache).exists() else pd.DataFrame({"exp_id": []})
    todo = [p for p in files if p.name.split("_he.h5")[0] not in set(have.exp_id)]
    with Pool(min(processes, max(len(files), 1))) as pool:
        if todo:
            rows = [r for part in pool.imap_unordered(CG._measure_exposure_safe, todo) for r in part]
            have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True) if len(have) else pd.DataFrame(rows)
            if peaks_cache is not None:
                have.to_parquet(peaks_cache, index=False)
        gain = CG.gain_table(pd.concat([pd.read_parquet(model_root / "csi_peaks.parquet"), have], ignore_index=True))
        gain["hv_coefficient"] = float(pd.read_parquet(model_root / "csi_gain.parquet").hv_coefficient.iloc[0])
        shares = pd.read_parquet(model_root / "box_shares.parquet") if (model_root / "box_shares.parquet").exists() else None
        parts = pool.map(D._load, [(p, gain, shares, True) for p in files], chunksize=1)
    df = pd.concat([p for p in parts if "csi_b0" in p], ignore_index=True)
    return df.sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)


MONITOR_BANDS = ((30.0, "blind_26-30_s256"), (50.0, "blind_30-50_s256"), (80.0, "blind_50-80_s256"), (100.0, "blind_80-100_s256"),
                 (np.inf, "blind_100-150_s256"))


def monitor_columns() -> list[str]:
    """For every spectral bin the column of the monitor a ratio model is tied to: the rate of the blind detector,
    smoothed over 256 s, in the band the centre of the bin falls in (above 150 keV the band of 100-150 keV).
    The blind detector sees the same particle background and the same activation lines and no sky, so the ratio
    of a science bin to it moves by a few per cent where the rates themselves fall by a third (plan 8.28)."""
    kev = D.pi_to_kev(D.SPEC_EDGES)
    centre = 0.5 * (kev[:-1] + kev[1:])
    return [next(name for top, name in MONITOR_BANDS if c < top) for c in centre]


def monitor_offset(df: pd.DataFrame, column: str) -> np.ndarray:
    """Logarithm of the monitor of a ratio model; NaN where the monitor is missing or not positive (no prediction)."""
    m = df[column].to_numpy(float)
    return np.log(np.where(m > 0, m, np.nan))


def predict(df: pd.DataFrame, model_root: Path) -> pd.DataFrame:
    """Observed (``s_##``) and predicted (``p_##``) counts of the science detectors per second,
    and the blind detector observed and predicted in two bands."""
    import lightgbm as lgb

    models = Path(model_root) / "models_live"
    meta = json.load(open(models / "features.json"))
    keep = df[[c for c in KEEP if c in df]].copy()
    live = np.log(np.clip(df.live.to_numpy(float), 1e-6, None))
    monitor = meta.get("monitor")                # ratio models (features.json): the trees give counts per unit of the monitor,
    shift = meta.get("monitor_shift")            # after a constant that the fit put into the offset (retrain.fit_family)
    for i in range(D.N_SPEC):
        b = lgb.Booster(model_file=str(models / f"s_{i:02d}.txt"))
        keep[S[i]] = df[S[i]].to_numpy()
        keep[P[i]] = np.exp(b.predict(df[meta["science"]], raw_score=True) + live + (0.0 if monitor is None else monitor_offset(df, monitor[i]) + shift[i]))
    live_b = np.log(np.clip(np.where(df.blind_on, df.live_blind.to_numpy(float), 0.0), 1e-6, None))
    for band, bins in meta["bands"].items():
        b = lgb.Booster(model_file=str(models / f"blind_{band}.txt"))
        keep[f"blind_{band}"] = df[[f"sb_{i:02d}" for i in bins]].sum(axis=1).to_numpy()
        keep[f"blind_{band}_pred"] = np.exp(b.predict(df[meta["blind"]], raw_score=True) + live_b)
    keep[SB] = df[SB].to_numpy()                 # the blind detector bin by bin, for the line monitor
    return keep


def hidden(pred: pd.DataFrame) -> np.ndarray:
    """Seconds in which the Earth hides the target and the other cuts of the good time hold."""
    return (pred.all_on & (pred.ang_dist <= 0.04) & (pred.t_saa > 300) & (pred.tn_saa > 300) & (pred.cor > 8)
            & np.isfinite(pred[P[0]]) & (pred.elv < OCCULTED_ELV)).to_numpy()


def hidden_normal(pred: pd.DataFrame) -> np.ndarray:
    """``hidden`` without the seconds in the low-gain mode (``occultation.normal``)."""
    h = np.array(hidden(pred), bool)
    k = np.flatnonzero(h)
    h[k] = OC.normal(pred.time.to_numpy(float)[k], pred[S].iloc[k].to_numpy(float), pred[P].iloc[k].to_numpy(float))
    return h


def in_gti(time: np.ndarray, gti_file: Path) -> np.ndarray:
    """Seconds inside the intervals of a GTI file (first extension with START and STOP)."""
    from astropy.io import fits

    with fits.open(gti_file) as f:
        ext = next(h for h in f[1:] if {"START", "STOP"} <= set(getattr(h, "columns", fits.ColDefs([])).names))
        start, stop = np.asarray(ext.data["START"], float), np.asarray(ext.data["STOP"], float)
    k = np.searchsorted(start, time, side="right") - 1
    return (k >= 0) & (time < stop[np.clip(k, 0, len(stop) - 1)])


def _ratio(obs: float, prd: float, ref: dict) -> dict:
    """Observed over predicted - 1 against the same quantity on blank sky."""
    value, stat = obs / prd - 1, np.sqrt(max(obs, 1.0)) / prd
    z = (value - ref["bias"]) / np.hypot(ref["scatter"], stat)
    return {"value": float(value), "stat": float(stat), "blank_sky": ref["bias"], "blank_sky_scatter": ref["scatter"],
            "sigma": float(z), "flag": bool(abs(z) > FLAG_SIGMA)}


def check(pred: pd.DataFrame, rows: np.ndarray, reference: dict) -> dict:
    """What the observation itself says about the background (see the module text)."""
    out = {"flags": []}
    start = float(pred.time[rows].min())
    out["period"] = {"start": start, "tested_from": reference["train_from"], "tested_until": reference["train_until"] + TESTED_AFTER_TRAINING}
    if not reference["train_from"] <= start <= out["period"]["tested_until"]:
        out["flags"].append("outside the period the model was tested for")
    live = pred.live.to_numpy(float)
    out["outside_training_conditions"] = float(live[rows & ~pred.mask_wide.to_numpy()].sum() / live[rows].sum())
    if out["outside_training_conditions"] > 0.01:
        out["flags"].append("seconds outside the conditions of the training data (pointing, elevation > 10 deg)")
    b = rows & pred.blind_on.to_numpy()
    if b.sum() >= MIN_CHECK_S:
        out["blind"] = {band: _ratio(pred[f"blind_{band}"][b].sum(), pred[f"blind_{band}_pred"][b].sum(), reference["blind"][band]) for band in ("lo", "hi")}
        if any(v["flag"] for v in out["blind"].values()):
            out["flags"].append("blind detector off its prediction")
    h = hidden_normal(pred)
    if h.sum() >= MIN_CHECK_S:
        o, p = pred.loc[h, S].sum().to_numpy(float), pred.loc[h, P].sum().to_numpy(float)
        out["hidden"] = {"seconds": int(h.sum())} | {name: _ratio(o[bins].sum(), p[bins].sum(), reference["hidden"][name]) for name, bins in BANDS.items()}
        if any(v["flag"] for k, v in out["hidden"].items() if k != "seconds"):
            out["flags"].append("science detectors off their prediction while the Earth hides the target")
    return out


def blind_flagged(pred: pd.DataFrame, reference: dict) -> list[str]:
    """Observations of ``pred`` (the seconds a product keeps, any number of observations) whose blind detector is off
    its prediction by the rule of ``check``: the observations the products mark with "blind detector off its
    prediction". A calibration that describes the unmarked products leaves them out (experiment 0006)."""
    b = pred[pred.blind_on.to_numpy()]
    g = b.groupby("obsid", sort=True)
    n = g.time.size()
    sums = {c: g[c].sum() for c in ("blind_lo", "blind_lo_pred", "blind_hi", "blind_hi_pred")}
    out = []
    for obsid in n.index[n >= MIN_CHECK_S]:
        if any(_ratio(float(sums[f"blind_{band}"][obsid]), float(sums[f"blind_{band}_pred"][obsid]), reference["blind"][band])["flag"] for band in ("lo", "hi")):
            out.append(str(obsid))
    return out


def reference(blank: pd.DataFrame, train_from: float, train_until: float) -> dict:
    """The checks of ``check`` on blank-sky observations the model has not seen: mean and scatter
    from observation to observation beyond counting noise. ``blank``: their per-second predictions."""
    from neubach.eval.systematics import intrinsic_dispersion

    def stats(obs, prd):
        obs, prd = np.asarray(obs, float), np.asarray(prd, float)
        m = intrinsic_dispersion(obs / prd - 1, np.sqrt(obs) / prd)
        return {"bias": float(m.bias), "scatter": float(m.sigma_sys), "observations": int(len(obs))}

    out = {"train_from": float(train_from), "train_until": float(train_until), "blind": {}, "hidden": {}}
    g = blank[blank.mask_good & blank.blind_on].groupby("obsid")
    ok = g.time.size() >= MIN_CHECK_S
    for band in ("lo", "hi"):
        out["blind"][band] = stats(g[f"blind_{band}"].sum()[ok], g[f"blind_{band}_pred"].sum()[ok])
    g = blank[hidden_normal(blank)].groupby("obsid")
    ok = (g.time.size() >= MIN_CHECK_S).to_numpy()
    o, p = g[S].sum().to_numpy(float)[ok], g[P].sum().to_numpy(float)[ok]
    for name, bins in BANDS.items():
        out["hidden"][name] = stats(o[:, bins].sum(1), p[:, bins].sum(1))
    return out


def _pha(counts, rate, exposure: float, extra_columns=(), **keys):
    from astropy.io import fits

    cols = [fits.Column("CHANNEL", "I", array=np.arange(D.N_SPEC))]
    if counts is not None:
        cols.append(fits.Column("COUNTS", "J", "count", array=np.round(counts).astype(np.int64)))
    else:
        cols.append(fits.Column("RATE", "E", "count/s", array=rate))
    h = fits.BinTableHDU.from_columns(cols + list(extra_columns), name="SPECTRUM")
    h.header.update({"TELESCOP": "HXMT", "INSTRUME": "HE", "FILTER": "NONE", "EXPOSURE": float(exposure), "AREASCAL": 1.0, "BACKSCAL": 1.0,
                     "CORRSCAL": 1.0, "CORRFILE": "NONE", "ANCRFILE": "NONE", "HDUCLASS": "OGIP", "HDUCLAS1": "SPECTRUM", "HDUVERS": "1.2.1",
                     "CHANTYPE": "PI", "DETCHANS": D.N_SPEC, "TLMIN1": 0, "TLMAX1": D.N_SPEC - 1, "GROUPING": 0, "QUALITY": 0,
                     "POISSERR": counts is not None} | keys)
    return h


def write(out_dir: Path, stem: str, observed: np.ndarray, predicted: np.ndarray, exposure: float, model: N.ErrorModel,
          rsp: tuple[np.ndarray, np.ndarray] | None, checks: dict, effective: np.ndarray | None = None) -> dict[str, Path]:
    """The files of one observation (see the module text). ``observed``, ``predicted``: counts per bin.
    ``effective``: exposure of a source in every bin; the response is scaled by its ratio to ``exposure``."""
    from astropy.io import fits

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {k: out_dir / f"{stem}_he{s}" for k, s in (("src", "_src.pha"), ("bkg", "_bkg.pha"), ("rsp", ".rsp"), ("check", "_check.json"))}
    cov = model.covariance
    extra = [] if effective is None else [fits.Column("EFFEXPO", "E", "s", array=effective)]
    src = _pha(observed, None, exposure, HDUCLAS2="TOTAL", HDUCLAS3="COUNT", BACKFILE=names["bkg"].name,
               RESPFILE=names["rsp"].name if rsp is not None else "NONE", extra_columns=extra)
    src.header["EXPCORR"] = (effective is not None, "response scaled by EFFEXPO / EXPOSURE")
    if rsp is not None and effective is not None:
        rsp = (rsp[0], rsp[1] * (np.asarray(effective, float) / exposure)[None, :])
    fits.HDUList([fits.PrimaryHDU(), src]).writeto(names["src"], overwrite=True)
    bkg = _pha(None, predicted / exposure, exposure, HDUCLAS2="BKG", HDUCLAS3="RATE", BACKFILE="NONE", RESPFILE="NONE", extra_columns=[
        fits.Column("STAT_ERR", "E", "count/s", array=np.zeros(D.N_SPEC)), fits.Column("SYS_ERR", "E", array=np.sqrt(np.diag(cov))),
        fits.Column("REST_ERR", "E", array=model.rest)])
    bkg.header["NFLAGS"] = (len(checks["flags"]), "checks of the observation that failed")
    for k, text in enumerate(checks["flags"]):
        bkg.header[f"FLAG{k + 1}"] = text[:68]
    covar = fits.ImageHDU(cov, name="COVAR")
    covar.header["COMMENT"] = "covariance of the fractional error of the background between channels"
    shapes = fits.BinTableHDU.from_columns([fits.Column("NAME", "20A", array=np.array(model.names)),
                                            fits.Column("SHAPE", f"{D.N_SPEC}E", array=model.A.T)], name="NUISANCE")
    shapes.header["COMMENT"] = "fractional change of the background per unit amplitude of every shape"
    fits.HDUList([fits.PrimaryHDU(), bkg, covar, shapes, fits.ImageHDU(model.C, name="NUISCOV")]).writeto(names["bkg"], overwrite=True)
    if rsp is not None:
        R.write_rsp(names["rsp"], *rsp)
    names["check"].write_text(json.dumps(checks, indent=1))
    if XS.WRITE:
        XS.write(out_dir, stem, predicted / exposure, exposure, model.A, model.C, model.rest)  # the error in the form XSPEC can fit
    return names


def read(bkg_file: Path) -> dict:
    """Observed and predicted counts, exposure, covariance and response of an observation from its files."""
    from astropy.io import fits

    bkg_file = Path(bkg_file)
    out = {}
    with fits.open(bkg_file) as f:
        out["exposure"] = float(f["SPECTRUM"].header["EXPOSURE"])
        out["background"] = np.asarray(f["SPECTRUM"].data["RATE"], float) * out["exposure"]
        out["covariance"] = np.asarray(f["COVAR"].data, float)
        out["flags"] = [f["SPECTRUM"].header[f"FLAG{k + 1}"] for k in range(f["SPECTRUM"].header["NFLAGS"])]
    with fits.open(str(bkg_file).replace("_bkg.pha", "_src.pha")) as f:
        out["observed"] = np.asarray(f["SPECTRUM"].data["COUNTS"], float)
        if "EFFEXPO" in f["SPECTRUM"].columns.names:
            out["effective"] = np.asarray(f["SPECTRUM"].data["EFFEXPO"], float)
    rsp = Path(str(bkg_file).replace("_bkg.pha", ".rsp"))
    if rsp.exists():
        with fits.open(rsp) as f:
            m = f["MATRIX"].data
            out["energy"] = np.append(np.asarray(m["ENERG_LO"], float), float(m["ENERG_HI"][-1]))
            out["response"] = np.asarray(m["MATRIX"], float)
    return out


def with_shape(model: N.ErrorModel, name: str, shape: np.ndarray, variance: float) -> N.ErrorModel:
    """The error model with one more shape of the given variance of its amplitude."""
    n = len(model.names)
    c = np.zeros((n + 1, n + 1))
    c[:n, :n], c[n, n] = model.C, variance
    return N.ErrorModel(model.names + [name], np.column_stack([model.A, shape]), np.append(model.mean, 0.0), c, model.rest, model.rest_mean, model.inflation)


def lightcurve_sys(tied: dict | None, tie: str, occulted: bool = False, cut: bool = False) -> dict | None:
    """BKG_SYS of light-curve bins as fractions of the background, {"good": {band: fraction}, "added": ..., "after": ...},
    for a tie mode, from ``tie.json``. When the file holds them (scripts/cross_year/tie_fit.py --product-lightcurve):
    ``occulted``, the values measured on predictions corrected by the occultation monitor, which has taken out half
    of the error of the level; ``cut``, those measured on the seconds the aperture monitor leaves, without the
    stretches where electrons come down the collimators (docs/experiments/0001-..., 0002-...)."""
    if tied is None:
        return None
    key = "lightcurve_error"
    if occulted and "lightcurve_error_occulted" in tied:
        key = "lightcurve_error_occulted"
    elif cut and "lightcurve_error_cut" in tied:
        key = "lightcurve_error_cut"
    if key not in tied:
        return None
    return {k: {b: v[0] / 100 for b, v in bands.items()} for k, bands in tied[key][tie].items()}


def products(pred: pd.DataFrame, model_root: Path, out_dir: Path, rsp=None, gti: Path | None = None, log=print,
             time: str = "good", tie: str = "off", lightcurve: int | None = None, line: bool = False, occult: bool = False,
             calibration: str | None = None) -> pd.DataFrame:
    """Write the files of every observation in ``pred`` (output of ``predict``); returns a summary.
    ``time``: "good" for the official good time, "usable" for the wider selection of ``exposure.usable``.
    ``tie``: "off", "changes" or "level" (see the module text). ``lightcurve``: bin length in seconds.
    ``line``: set the strength of the I-125 line from the dose history and the blind detector.
    ``occult``: correct the prediction by the occulted seconds of the observation (see the module text).
    Calibrations by era: when ``models_live/eras.json`` exists ({"eras": [{"name", "from", "until"}, ...], mission
    seconds, null for an open side), an observation takes the calibrations of ``<model root>/eras/<name>/models_live``
    of the era its first second falls in, and its check file names the era (``calibration`` is that name)."""
    models = Path(model_root) / "models_live"
    if tie not in ("off", "changes", "level"):
        raise ValueError(f"tie {tie!r}")
    if (models / "eras.json").exists():
        start = pred.groupby("obsid").time.transform("min").to_numpy(float)
        parts, done = [], np.zeros(len(pred), bool)
        for era in json.load(open(models / "eras.json"))["eras"]:
            lo, hi = (-np.inf if era.get("from") is None else era["from"]), (np.inf if era.get("until") is None else era["until"])
            m = (start >= lo) & (start < hi) & ~done
            done |= m
            if m.any():
                parts.append(products(pred[m].reset_index(drop=True), Path(model_root) / "eras" / era["name"], out_dir, rsp, gti, log,
                                      time, tie, lightcurve, line, occult, calibration=era["name"]))
        if not done.all():
            raise ValueError(f"observations outside every era of {models / 'eras.json'}: {sorted(set(pred.obsid[~done]))[:5]}")
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    tied = json.load(open(models / "tie.json")) if (models / "tie.json").exists() else None
    if tie != "off" and tied is None:
        raise ValueError("the tie needs tie.json with the models")
    model, ref = N.load(models / ("error_model_tied.npz" if tie == "level" else "error_model.npz")), json.load(open(models / "reference.json"))
    slopes = None if tied is None else np.asarray(tied["slope"], float)
    line_cal = LN.load(models / "line.json") if line else None
    occ_cal = OC.load(models / "occult.json") if occult else None
    occ_model = N.load(models / ("error_model_occult_tied.npz" if tie == "level" else "error_model_occult.npz")) if occult else None
    curves = X.load(models / "exposure_loss.json") if (models / "exposure_loss.json").exists() and "veto" in pred else None
    aperture = AP.load(models / "aperture.json") if (models / "aperture.json").exists() and "wide_lo" in pred and gti is None else None
    finite = np.isfinite(pred[P[0]].to_numpy())
    good_all = pred.mask_good.to_numpy() & finite
    if gti is not None:
        rows_all = in_gti(pred.time.to_numpy(float), gti) & pred.all_on.to_numpy() & finite
    elif time == "usable":
        if curves is None:
            raise ValueError("the usable time needs the shield rate (veto) and exposure_loss.json with the models")
        rows_all = X.usable(pred) & finite
    elif time == "good":
        rows_all = good_all
    else:
        raise ValueError(f"time selection {time!r}")
    stuck = X.frozen(pred.time.to_numpy(float), pred.veto.to_numpy(float)) if "veto" in pred else np.zeros(len(pred), bool)
    if time == "usable" and gti is None:
        stuck_in = stuck & pred.mask_wide.to_numpy() & finite          # usable() has dropped them already
    else:
        stuck_in = stuck & rows_all
    rows_all = rows_all & ~stuck
    # the boxes of detectors (neubach.data.dataset.load_exposure): seconds that could not be repaired are left out
    box = {c: pred[c].to_numpy().astype(bool) & rows_all for c in ("box_fault", "csi_filled", "box_doubled", "short_state") if c in pred}
    if "box_fault" in box:
        rows_all = rows_all & ~box["box_fault"]
    if "short_state" in box:
        rows_all = rows_all & ~box["short_state"]
    summary = []
    for obsid, d in pred.groupby("obsid", sort=True):
        d = d.reset_index(drop=True)
        rows = rows_all[pred.obsid.to_numpy() == obsid]
        exposure = float(d.live[rows].sum())
        if exposure < MIN_CHECK_S:
            log(f"{obsid}: {exposure:.0f} s of good time, no spectrum")
            continue
        o, p = d.loc[rows, S].sum().to_numpy(float), d.loc[rows, P].sum().to_numpy(float)
        checks = check(d, rows, ref)
        if calibration is not None:
            checks["calibration"] = calibration
        n_stuck = int(stuck_in[pred.obsid.to_numpy() == obsid].sum())
        if n_stuck:
            checks["frozen_shield_rate_seconds"] = n_stuck
            checks["flags"].append(f"the shield rate of the telemetry is a repeated value in {n_stuck} s: left out (inputs and exposure correction are wrong there)")
        for name, text in (("box_fault", "a box of six detectors delivered no events, or not what the other boxes did, in {} s: left out"),
                           ("csi_filled", "a box of six detectors delivered no CsI events in {} s: the CsI monitors were completed from the other boxes"),
                           ("box_doubled", "a box of six detectors delivered every event twice in {} s: counted once"),
                           ("short_state", "the instrument was in its state of many short pulses in {} s: left out (fewer counts below 35 keV, monitors too high)")):
            n_box = int(box[name][pred.obsid.to_numpy() == obsid].sum()) if name in box else 0
            if n_box:
                checks[f"{name}_seconds"] = n_box
                checks["flags"].append(text.format(n_box))
        base = model
        if occ_cal is not None:
            h = hidden_normal(d)
            factor, _, info = OC.correction(d.loc[h, S].sum().to_numpy(float), d.loc[h, P].sum().to_numpy(float), occ_cal, int(h.sum()))
            checks["occultation"] = info | {"seconds": int(h.sum()), "occulted_seconds": int(hidden(d).sum())}
            if info["applied"]:
                d[P] = d[P].to_numpy(float) * factor            # every second of the observation, bin by bin
                p, base = p * factor, occ_model
            else:
                checks["flags"].append("no occulted seconds in the normal mode: the background is as predicted")
        effective = None
        if curves is not None:
            rows &= (d.veto <= X.V_MAX).to_numpy() | ~np.isfinite(d.veto.to_numpy(float))
            exposure = float(d.live[rows].sum())
            o, p = d.loc[rows, S].sum().to_numpy(float), d.loc[rows, P].sum().to_numpy(float)
            effective = X.effective_exposure(d.live[rows], d.veto[rows].fillna(X.V_REF), curves)
        good_rows = good_all[pred.obsid.to_numpy() == obsid]
        good = float(d.live[good_rows].sum())
        if aperture is not None and time == "usable":
            lo = slice(*aperture["bins"])
            so, po = d.loc[rows, S[lo]].sum(axis=1).to_numpy(float), d.loc[rows, P[lo]].sum(axis=1).to_numpy(float)
            wide, lv, tt = d.wide_lo[rows].to_numpy(float), d.live[rows].to_numpy(float), d.time[rows].to_numpy(float)
            share = AP.source_share(wide, so, po, lv, aperture, good_rows[rows] if d.live[good_rows & rows].sum() >= MIN_CHECK_S else None)
            z = AP.monitor(tt, wide, so, po, lv, aperture, share, aperture["window"])[1]
            out_ = AP.flagged(tt, z, aperture["z_max"], aperture["pad"])
            checks["aperture"] = {"seconds_left_out": int(out_.sum()), "largest_excess_sigma": float(z.max()) if len(z) else 0.0, "share_of_the_source": share}
            rows[np.flatnonzero(rows)[out_]] = False
            exposure = float(d.live[rows].sum())
            o, p = d.loc[rows, S].sum().to_numpy(float), d.loc[rows, P].sum().to_numpy(float)
            if effective is not None:
                effective = X.effective_exposure(d.live[rows], d.veto[rows].fillna(X.V_REF), curves)
        sec_t, sec_live = d.time[rows].to_numpy(float), d.live[rows].to_numpy(float)
        sec_o, sec_p = d.loc[rows, S].to_numpy(float), d.loc[rows, P].to_numpy(float)
        share = None if curves is None else X.factor(d.veto[rows].fillna(X.V_REF), curves)
        this = base
        far = checks.get("occultation", {}).get("outside_training", 0.0) > 0.5
        if tie != "off":
            keep = good_rows[rows] if tie == "changes" else None
            if keep is not None and sec_live[keep].sum() < MIN_CHECK_S:
                keep = np.ones(len(sec_t), bool)                    # no good time to speak of: the mean over all of it is kept
            x = sec_live if share is None else sec_live * share[:, T.MONITOR].mean(1)
            untied = p
            sec_p, e = T.apply(sec_t, sec_o, sec_p, slopes, reference=keep, exposure=x)
            if far:                                                 # outside the training the occultations set the level of every bin
                sec_p = sec_p * (untied / np.maximum(sec_p.sum(0), 1e-12))   # and the tie only how it moves within the observation
                checks["flags"].append("outside the training: the level of the background is set by the occultations, the high-band tie keeps only its changes in time")
            p = sec_p.sum(0)
            if tie == "changes":                                    # the tied error model holds the noise of the monitor already
                this = with_shape(base, "tie", slopes, T.noise(sec_t, sec_o, d.loc[rows, P].to_numpy(float), slopes, reference=keep, exposure=x))
            checks["tie"] = {"mode": tie, "window": T.WINDOW, "seconds_not_tied": int((e == 0).sum()), "level_from_the_occultations": bool(far),
                             "change_of_the_background": {name: float(p[bins].sum() / untied[bins].sum() - 1) for name, bins in BANDS.items()}}
        if line_cal is not None:
            on = d.blind_on[rows].to_numpy() if SB[0] in d else np.zeros(len(sec_t), bool)
            blind = d.loc[rows, SB].to_numpy(float)[on].sum(0) if on.sum() >= MIN_CHECK_S else None
            factor, left, info = LN.correction(blind, sec_p[on].sum(0), line_cal, LN.state_at(sec_t, line_cal))
            sec_p, p = sec_p * factor, p * factor
            this = with_shape(this, "line", np.asarray(line_cal["q"], float), left)
            checks["line"] = info | {"change_of_the_background_64_73_keV": float(factor[13:16].mean() - 1)}
            if info["state"] is None:
                checks["flags"].append("no dose history for this date: the line is set by the blind detector alone")
        if lightcurve:
            after = ~good_rows[rows] & (d.t_saa[rows].to_numpy(float) < X.AFTER_SAA)
            # corrected by its occultations and inside the training: the smaller errors measured for that case on blank sky
            corrected = bool(checks.get("occultation", {}).get("applied", False)) and not far
            cut = aperture is not None and time == "usable"            # the aperture monitor has taken its stretches out
            sys_here = lightcurve_sys(tied, tie, occulted=corrected, cut=cut)
            lc = LC.curves(sec_t, sec_live, good_rows[rows], sec_o, sec_p, lightcurve, share, sys_here, after)
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            LC.write(Path(out_dir) / f"{obsid}_he_lc.fits", lc, sys_here, OBS_ID=obsid, TIESEL=tie, TIMESEL="gti file" if gti is not None else time,
                     SYSOCC=bool(corrected and tied is not None and "lightcurve_error_occulted" in tied),
                     SYSCUT=bool(cut and tied is not None and "lightcurve_error_cut" in tied))
        checks["time"] = {"selection": "gti file" if gti is not None else time, "exposure": exposure, "official_good_time": good,
                          "exposure_of_a_source": None if effective is None else
                          {"26-35 keV": float(effective[:3].mean()), "35-100 keV": float(effective[3:21].mean())}}
        write(out_dir, obsid, o, p, exposure, this, rsp, checks, effective)
        summary.append({"obsid": obsid, "exposure": exposure, "good_time": good, "observed": o.sum() / exposure, "background": p.sum() / exposure,
                        "flags": "; ".join(checks["flags"]) or "none"})
        log(f"{obsid}: {exposure:.0f} s, observed {o.sum() / exposure:.1f}, background {p.sum() / exposure:.1f} counts/s; flags: {summary[-1]['flags']}")
    return pd.DataFrame(summary)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reduced", type=Path, nargs="+", required=True, help="reduced directories of the observations (one per ObsID)")
    ap.add_argument("--model", type=Path, required=True, help="model root (models_live, csi_peaks.parquet, csi_gain.parquet)")
    ap.add_argument("--caldb", type=Path, help="CALDB directory of HE (holds caldb.indx); without it no response is written")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gti", type=Path, help="good time intervals to use instead of the good time of the reduction")
    ap.add_argument("--time", choices=("good", "usable"), default="good",
                    help="good: the official good time; usable: also the time its cuts on rigidity, SAA and position drop")
    ap.add_argument("--tie", choices=("off", "changes", "level"), default="off",
                    help="let the background follow the counts at 154-258 keV: changes inside the observation, or its level as well")
    ap.add_argument("--occult", action="store_true", help="correct the prediction by the seconds of the observation in which the Earth hides the target")
    ap.add_argument("--line", action="store_true", help="experiment, not validated on sources: set the strength of the I-125 line (56-73 keV) from the dose history and the blind detector")
    ap.add_argument("--lc", type=int, help="also write light curves with bins of this many seconds")
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args(argv)
    files = exposure_files(args.reduced)
    if not files:
        raise SystemExit("no finished exposures in the directories given")
    args.out.mkdir(parents=True, exist_ok=True)
    pred = predict(table(files, args.model, args.out / "csi_peaks.parquet", args.processes), args.model)
    rsp = R.summed_response(args.caldb) if args.caldb else None
    products(pred, args.model, args.out, rsp, args.gti, time=args.time, tie=args.tie, lightcurve=args.lc, line=args.line, occult=args.occult).to_csv(args.out / "observations.csv", index=False)


if __name__ == "__main__":
    main()
