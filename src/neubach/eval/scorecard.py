"""The scorecard of a set of models: one command, the same checks and the same numbers for every candidate.

    python -I -m neubach.eval.scorecard <config.json> <run directory> [--only <suite> ...] [--quick <k>] [--sealed]

Everything goes through ``neubach.products.background.products``, the path a user runs, with the calibrations
of the model root as they are. The suites of the configuration (``harness/*.json``):

    kind "blank"    blank sky, where the truth is known (observed = background). Per case
                      trees           official good time, the trees alone
                      product         usable time, occultation monitor, tie on changes: what a user gets by default
                      product_level   the same with the tie setting the level (targets without flux above 150 keV)
                    level and shape of the residual per observation, chi2 of the 39 bins against the written
                    covariance, light-curve bins of 128 s against their written errors, usable against good time.
                    With "injection": a power-law source of 0, 10 and 100 mCrab added to the spectra of the case
                    "product" and fitted back with the covariance: bias, pull and stated error of its flux.
    kind "source"   a steady source (the Crab), "epoch" "tested" (inside the period the products claim) or
                    "after" (everything after the training, the frozen test): power-law fits per observation,
                    their scatter, the net spectra of every two observations against each other without a
                    response, light curves. Cases trees and product.
    "tests"         the unit tests of the repository.

A suite may carry "starts": [after, until] (mission time, either may be null): only the observations that start in
that interval are scored, whatever the period of the model. Without it a blank suite takes every observation of its
predictions and a source suite those of its epoch, which follows the training period of the model root; a model
trained over another period is put on the observations of the baseline by giving the baseline's times.

Every number is a metric with a key (``<suite>.<case>.<name>``), a unit, which way is better, the criterion of
docs/plan.md it belongs to (level, shape, errors, sources, time) and a bootstrap over observations. The
bootstrap draws the same observations for every metric and every scorecard with the same list of observations,
so two scorecards can be compared pair by pair (``neubach.eval.gate``). Suites marked "sealed" are left out
unless ``--sealed`` is given, and every such run is written into ``harness/sealed_log.jsonl``.

Written into the run directory: scorecard.json, boot.npz (the bootstrap replicates) and the product files of
every suite and case. The scorecard records what it was computed from: the hash of the code under src/, of the
model files and of the input tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time as clock
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import frames as FR
from neubach.eval import source as SRC
from neubach.eval.systematics import intrinsic_dispersion
from neubach.products import aperture as AP
from neubach.products import background as PB
from neubach.products import fit as F
from neubach.products import lightcurve as LC
from neubach.products import response as R
from neubach.products import xspec as XS

SCHEMA = 1
BOOT = 300
SEED = 20261127
STEP = 128
NB = len(PB.S)
BANDS = {"26-100": slice(0, 21), "27-35": slice(0, 3), "35-50": slice(3, 8), "50-64": slice(8, 13), "64-73": slice(13, 16),
         "73-102": slice(16, 21), "102-154": slice(21, 30), "154-258": slice(30, 39)}
# name: (time selection, tie, line monitor, occultation monitor)
BLANK_CASES = {"trees": ("good", "off", False, False), "product": ("usable", "changes", False, True), "product_level": ("usable", "level", False, True)}
SOURCE_CASES = {"trees": SRC.CASES["good"], "product": SRC.CASES["usable, tied, occulted"]}
INJECTED = (0.0, 10.0, 100.0)            # mCrab
INJECTION_INDEX = 2.1
INJECTION_DRAWS = 4
INJECTED_FIT = (10.0, 100.0)             # mCrab: the sources fitted back in two parameters
INJECTION_SPECTRA = {"crab-like": (2.1, None), "hard": (1.5, None), "cut-off": (1.5, 20.0)}      # photon index, e-folding energy (keV)
CHUNK = 16                               # observations per call of the products
REPO = Path(__file__).resolve().parents[3]
SEALED_LOG = REPO / "harness" / "sealed_log.jsonl"
log = lambda s="": print(s, flush=True)  # noqa: E731


def sigma_sys(x, e) -> float:
    """Scatter of ``x`` beyond its errors ``e``."""
    return float(intrinsic_dispersion(np.asarray(x, float), np.asarray(e, float)).sigma_sys)


class Card:
    """Metrics with their bootstrap over observations."""

    def __init__(self):
        self.metrics: dict[str, dict] = {}
        self.boot: dict[str, np.ndarray] = {}

    def add(self, key: str, estimator, obsids, *, unit: str, better: str, criterion: str, label: str, target: float | None = None) -> None:
        """``estimator(idx)``: the metric on the observations ``idx`` (positions in ``obsids``, with repetition).
        ``better``: "lower", "higher", "target" (the nearer to ``target`` the better) or "info"."""
        n = len(obsids)
        value = float(estimator(np.arange(n)))
        rng = np.random.default_rng(SEED + n)                       # the same draws for every metric of n observations
        rep = np.full(BOOT, np.nan)
        if n >= 3:
            for k, idx in enumerate(rng.integers(0, n, (BOOT, n))):
                try:
                    rep[k] = estimator(np.sort(idx))
                except (ValueError, ZeroDivisionError, FloatingPointError):
                    pass
        self.metrics[key] = {"value": value, "se": float(np.nanstd(rep)) if np.isfinite(rep).sum() > BOOT // 2 else None, "unit": unit,
                             "better": better, "target": target, "criterion": criterion, "label": label, "n": n,
                             "observations": hashlib.sha256("\n".join(map(str, obsids)).encode()).hexdigest()[:16]}
        self.boot[key] = rep

    def plain(self, key: str, value: float, *, unit: str, better: str, criterion: str, label: str, target: float | None = None, n: int = 0) -> None:
        """A metric without a bootstrap."""
        self.metrics[key] = {"value": float(value), "se": None, "unit": unit, "better": better, "target": target, "criterion": criterion,
                             "label": label, "n": n, "observations": None}


# ---------------------------------------------------------------- what the scorecard was computed from

def file_hash(path: Path, whole: int = 64 << 20, part: int = 4 << 20) -> dict:
    """Size and SHA-256 of a file; of files above ``whole`` bytes only the first and last ``part`` bytes are hashed."""
    path = Path(path)
    size, h = path.stat().st_size, hashlib.sha256()
    with open(path, "rb") as f:
        if size <= whole:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        else:
            h.update(f.read(part))
            f.seek(size - part)
            h.update(f.read(part))
    return {"bytes": size, "sha256": h.hexdigest()[:24], "partial": size > whole}


def tree_hash(directory: Path, pattern: str = "*") -> str:
    """One hash of the files below a directory (names and contents)."""
    h = hashlib.sha256()
    for p in sorted(Path(directory).rglob(pattern)):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(p.relative_to(directory).as_posix().encode())
            h.update(file_hash(p)["sha256"].encode())
    return h.hexdigest()[:24]


def provenance(cfg: dict) -> dict:
    def git(*a):
        r = subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    inputs = {}
    for name, suite in cfg["suites"].items():
        for k in ("predictions", "table", "wide_band", "seconds"):
            if k in suite:
                inputs[f"{name}.{k}"] = {"path": suite[k]} | file_hash(suite[k])
    return {"commit": git("rev-parse", "--short", "HEAD"), "uncommitted_files": len((git("status", "--porcelain") or "").splitlines()),
            "code": tree_hash(REPO / "src", "*.py"), "models": tree_hash(Path(cfg["model_root"]) / "models_live"), "inputs": inputs}


# ---------------------------------------------------------------- tables

def wide_lo(file: Path) -> pd.DataFrame:
    w = pd.read_parquet(file, columns=["time"] + [f"w_{i:02d}" for i in range(AP.BINS[1])]).drop_duplicates("time")
    return pd.DataFrame({"time": w.time.to_numpy(), "wide_lo": w.iloc[:, 1:].sum(axis=1).to_numpy()})


def all_on(reduced: Path, exp_ids) -> pd.DataFrame:
    """Seconds in which every science detector was on, from the reduced exposures."""
    import h5py

    from neubach.data import dataset as D

    parts = []
    for e in exp_ids:
        path = Path(reduced) / e[:11] / f"{e}_he.h5"
        if not path.exists():
            continue
        with h5py.File(path) as f:
            on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
            ok = on[:, D.SCIENCE_DET].all(axis=1) & np.isfinite(f["live"][:][:, D.SCIENCE_DET]).all(axis=1)
            parts.append(pd.DataFrame({"time": f["time"][:], "all_on": ok}))
    return pd.concat(parts, ignore_index=True).drop_duplicates("time")


def thin(pred: pd.DataFrame, quick: int | None) -> pd.DataFrame:
    """Every ``quick``-th observation in time."""
    if not quick or quick <= 1:
        return pred
    order = pred.groupby("obsid").time.min().sort_values().index
    return pred[pred.obsid.isin(set(order[::quick]))]


def by_start(pred: pd.DataFrame, starts) -> pd.DataFrame:
    """The observations whose first second lies in ``starts`` = [after, until] (mission time, after < start <= until;
    None leaves the side open). A suite with "starts" names its observations by fixed times, so that a model trained
    over another period is scored on the same observations as the baseline."""
    start = pred.groupby("obsid").time.transform("min")
    after, until = starts
    keep = np.ones(len(pred), bool)
    if after is not None:
        keep &= (start > after).to_numpy()
    if until is not None:
        keep &= (start <= until).to_numpy()
    return pred[keep]


def blank_table(suite: dict, quick: int | None = None) -> pd.DataFrame:
    """Per-second predictions of the blank sky with what the products read besides (shield rate, wide-field
    counts, all detectors on)."""
    keys = FR.read(suite["predictions"], ["time", "obsid"])
    if keys.duplicated(["time", "obsid"]).any():
        p = pd.read_parquet(suite["predictions"]).drop_duplicates(["time", "obsid"])
        if suite.get("starts"):
            p = by_start(p, suite["starts"])
    else:
        # the predictions of all blank sky are several gigabytes: only the seconds of the suite are read, and the
        # columns of the other tables are put on them without a copy (neubach.data.frames; the same frame)
        rows = np.ones(len(keys), bool)
        if suite.get("starts"):
            rows[:] = False
            rows[by_start(keys.assign(row=np.arange(len(keys))), suite["starts"]).row.to_numpy()] = True
        p = FR.read(suite["predictions"], rows=rows)
    del keys
    p = thin(p, quick)
    p = p.drop(columns=[c for c in ("veto", "all_on", "wide_lo") if c in p])
    p = FR.attach(p, FR.read(suite["table"], ["time", "obsid", "veto"]), ["time", "obsid"])
    p = FR.attach(p, wide_lo(suite["wide_band"]), ["time"])
    p = FR.attach(p, all_on(suite["reduced"], p.exp_id.unique()), ["time"])
    p["all_on"] = p.all_on.fillna(False).astype(bool)
    return FR.in_order(p)


def source_table(suite: dict, reference: dict, quick: int | None = None) -> pd.DataFrame:
    """The same for a source, restricted to the epoch of the suite."""
    pred = pd.read_parquet(suite["predictions"])
    sec = pd.read_parquet(suite["seconds"], columns=["time", "obsid", "veto", "all_on"])
    pred = pred.drop(columns=[c for c in ("veto", "all_on", "wide_lo") if c in pred]).merge(sec, on=["time", "obsid"], how="inner")
    pred["all_on"] = pred.all_on.fillna(False).astype(bool)
    pred = pred.merge(wide_lo(suite["wide_band"]), on="time", how="left")
    start = pred.groupby("obsid").time.transform("min")
    if suite.get("starts"):                                 # fixed times instead of the period of this model
        pred = by_start(pred, suite["starts"])
    elif suite["epoch"] == "after":
        pred = pred[start > reference["train_until"]]
    elif suite["epoch"] == "tested":
        pred = pred[(start >= reference["train_from"]) & (start <= reference["train_until"] + PB.TESTED_AFTER_TRAINING)]
    elif suite["epoch"] != "all":
        raise ValueError(f"epoch {suite['epoch']!r}")
    if suite.get("without"):
        pred = pred[~pred.obsid.isin(suite["without"])]
    return thin(pred, quick).sort_values("time").reset_index(drop=True)


def run_products(pred: pd.DataFrame, root: Path, directory: Path, rsp, case: tuple, without=()) -> pd.DataFrame:
    """``products`` over all observations, a few at a time. ``without``: observations left out (the reference of a
    card that takes observations out). They are dropped from the groups made with them, not before: the rows of the
    summary come in the order of the groups, so the list of the observations and with it the draws of the bootstrap
    stay those of a candidate in which the same observations give no spectrum (0041: taken out before, six
    observations moved between groups and the gate could not pair)."""
    order = list(pred.groupby("obsid").time.min().sort_values().index)
    obs = pred.obsid.to_numpy()
    parts = []
    for k in range(0, len(order), CHUNK):
        group = [o for o in order[k:k + CHUNK] if o not in set(without)]
        if not group:
            continue
        d = pred[np.isin(obs, group)].reset_index(drop=True)
        parts.append(PB.products(d, root, directory, rsp, log=lambda s: None, time=case[0], tie=case[1], lightcurve=STEP, line=case[2], occult=case[3]))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- the step at the limb of the Earth

STEP_SIDE, STEP_GAP, STEP_ELV = 100, 50, 1.5


def earth_steps(pred: pd.DataFrame) -> pd.DataFrame:
    """What the per-second prediction and the observed counts (26-100 keV) do when the pointed direction rises above or
    sets behind the Earth: log of (in view / occulted), means of ``STEP_SIDE`` s on either side with ``STEP_GAP`` s
    around the crossing left out, all detectors on, seconds contiguous, the elevation at least ``STEP_ELV`` degrees
    from the limb on average. One row per observation with a crossing: its mean over the crossings (``pred``, ``obs``)
    and their number. The background does not know where the telescope points: on blank sky the observed step is what
    the sky in the aperture adds; a prediction that steps with a source in view reads the source through an input
    (experiment 0031: the monitors made of the events of the science detectors)."""
    w = BANDS["26-100"]
    rows = []
    for obsid, g in pred.groupby("obsid", sort=False):
        g = g.sort_values("time")
        t, e, on = g.time.to_numpy(float), g.elv.to_numpy(float), g.all_on.to_numpy(bool)
        v = np.column_stack([g[PB.P[w]].to_numpy(float).sum(1), g[PB.S[w]].to_numpy(float).sum(1)])
        n, steps = STEP_SIDE + STEP_GAP, []
        for c in np.flatnonzero((np.sign(e[1:]) != np.sign(e[:-1])) & (np.diff(t) == 1)):
            if c < n or c + n >= len(t) or t[c + n] - t[c - n] != 2 * n:
                continue
            a, b = slice(c - n, c - STEP_GAP), slice(c + STEP_GAP, c + n)
            ea, eb = e[a].mean(), e[b].mean()
            if not (on[a].all() and on[b].all() and np.isfinite(v[a]).all() and np.isfinite(v[b]).all()) or min(abs(ea), abs(eb)) < STEP_ELV:
                continue
            if (np.sign(e[a]) != np.sign(ea)).any() or (np.sign(e[b]) != np.sign(eb)).any() or np.sign(ea) == np.sign(eb):
                continue
            va, vb = v[a].mean(0), v[b].mean(0)
            if (va <= 0).any() or (vb <= 0).any():
                continue
            steps.append(np.log(vb / va) if eb > 0 else np.log(va / vb))
        if steps:
            m = np.mean(steps, axis=0)
            rows.append({"obsid": obsid, "pred": float(m[0]), "obs": float(m[1]), "crossings": len(steps)})
    return pd.DataFrame(rows, columns=["obsid", "pred", "obs", "crossings"])


def step_metrics(card: Card, name: str, pred: pd.DataFrame, source: bool) -> dict:
    """Metrics ``<suite>.raw.*`` of ``earth_steps`` (the prediction as the model gives it, before any product stage)."""
    s = earth_steps(pred)
    if len(s) < 3:
        return {"observations": []}
    obsids, p, o = list(s.obsid), s.pred.to_numpy(), s.obs.to_numpy()
    card.add(f"{name}.raw.earth_step_pred", lambda i: 100 * p[i].mean(), obsids, unit="%", better="target" if source else "info", target=0.0 if source else None,
             criterion="sources" if source else "level", label="predicted background 26-100 keV, in view / behind the Earth - 1")
    if not source:
        card.add(f"{name}.raw.earth_step_obs", lambda i: 100 * o[i].mean(), obsids, unit="%", better="info", criterion="level",
                 label="observed counts 26-100 keV, in view / behind the Earth - 1")
        card.add(f"{name}.raw.earth_step_residual", lambda i: 100 * (o[i] - p[i]).mean(), obsids, unit="%", better="target", target=0.0, criterion="level",
                 label="observed minus predicted step at the limb of the Earth, 26-100 keV")
    return {"observations": s.to_dict("records")}


# ---------------------------------------------------------------- blank sky

def chi2_counts(observed: np.ndarray, background: np.ndarray, covariance: np.ndarray) -> float:
    """chi2 of observed against predicted counts with the fractional covariance of the background."""
    d = observed - background
    return float(d @ np.linalg.solve(F.variance(background, 0.0, covariance), d))


def stated_level_error(background: np.ndarray, covariance: np.ndarray, band: slice = BANDS["26-100"]) -> float:
    """The 1 sigma that the covariance of a background file states for the level of a band (fraction of the background)."""
    w = np.asarray(background, float)[band]
    w = w / w.sum()
    return float(np.sqrt(w @ np.asarray(covariance, float)[band, band] @ w))


def level_pull(level: np.ndarray, stated: np.ndarray, counting: np.ndarray, keep: np.ndarray) -> float:
    """Root mean square of level / (stated error and counting error in quadrature) over the observations kept: 1 if the
    level error the product states for an observation is true, above 1 if it is too small. NaN below 3 observations."""
    keep = np.asarray(keep, bool)
    if keep.sum() < 3:
        return float("nan")
    z = np.asarray(level, float)[keep] / np.hypot(np.asarray(stated, float)[keep], np.asarray(counting, float)[keep])
    return float(np.sqrt(np.mean(z ** 2)))


def read_blank(directory: Path, obsids) -> dict:
    """What the files of a case say per observation."""
    out = {k: [] for k in ("o", "b", "chi2", "exposure", "good", "flags", "applied", "outside", "lc", "level_err")}
    for obsid in obsids:
        p = PB.read(directory / f"{obsid}_he_bkg.pha")
        chk = json.load(open(directory / f"{obsid}_he_check.json"))
        lc = LC.read(directory / f"{obsid}_he_lc.fits")["26-100"]
        out["o"].append(p["observed"]), out["b"].append(p["background"]), out["exposure"].append(p["exposure"])
        out["chi2"].append(chi2_counts(p["observed"], p["background"], p["covariance"]))
        out["level_err"].append(stated_level_error(p["background"], p["covariance"]))
        out["good"].append(chk["time"]["official_good_time"]), out["flags"].append(len(chk["flags"]))
        out["applied"].append(bool(chk.get("occultation", {}).get("applied", False)))
        out["outside"].append(float(chk.get("occultation", {}).get("outside_training", 0.0) or 0.0))
        out["lc"].append({k: lc[k] for k in ("COUNTS", "BKG", "BKG_SYS", "GOOD", "AFTER")})
    return {k: (v if k == "lc" else np.array(v, float)) for k, v in out.items()}


BATCH_APART = 2.0             # days: blank-sky observations closer than this are one campaign (as in the residual state, 0026)


def batches(start) -> np.ndarray:
    """The number of the campaign of every observation, in the order of time."""
    start = np.asarray(start, float)
    order, k = np.argsort(start), np.zeros(len(start), int)
    k[order] = np.concatenate([[0], np.cumsum(np.diff(start[order]) > BATCH_APART * 86400.0)])
    return k


def batch_scatter(k: np.ndarray, o: np.ndarray, b: np.ndarray) -> float:
    """Scatter of the residual o / b - 1 from one campaign to the next beyond counting noise (a fraction): half the
    mean square of the difference of neighbouring campaigns. A slow trend does not enter; the noise that a correction
    following the campaigns adds does (docs/harness.md: a mean repaired is not a scatter reduced)."""
    n = int(k.max()) + 1 if len(k) else 0
    ob, bb = np.bincount(k, o, n), np.bincount(k, b, n)
    ob, bb = ob[bb > 0], bb[bb > 0]
    if len(ob) < 3:
        return float("nan")
    x, v = ob / bb - 1, np.maximum(ob, 1.0) / bb ** 2
    return float(np.sqrt(max((np.diff(x) ** 2).mean() - (v[1:] + v[:-1]).mean(), 0.0) / 2))


def single_observation(level: np.ndarray, flagged: np.ndarray) -> dict:
    """How far the level of one observation is off (the user, 2026-12-10: what counts is the single observation).
    ``level``: observed / predicted - 1 in per cent, one value an observation; flagged observations are left out (the
    product tells the user they are outside its range). The 90th percentile of the absolute value, the share of the
    observations beyond 1 per cent (in per cent) and the worst one."""
    x = np.abs(np.asarray(level, float)[~np.asarray(flagged, bool)])
    if not len(x):
        raise ValueError("no unflagged observation")
    return {"p90": float(np.percentile(x, 90)), "beyond1": float(100 * (x > 1.0).mean()), "worst": float(x.max())}


def blank_metrics(card: Card, prefix: str, obsids: list, r: dict, usable: bool, start=None) -> None:
    from scipy.stats import chi2 as chi2_dist

    o, b = r["o"], r["b"]
    if start is not None:
        k = batches(start)
        for band in ("26-100", "64-73"):
            ob, bb = o[:, BANDS[band]].sum(1), b[:, BANDS[band]].sum(1)
            card.add(f"{prefix}.batch_{band}", lambda i, ob=ob, bb=bb: 100 * batch_scatter(k[i], ob[i], bb[i]), obsids, unit="%", better="lower",
                     criterion="level" if band == "26-100" else "shape", label=f"scatter from one campaign to the next beyond counting noise, {band} keV")
    kind = lambda band: "level" if band in ("26-100", "102-154", "154-258") else "shape"  # noqa: E731
    for band, w in BANDS.items():
        ob, bb = o[:, w].sum(1), b[:, w].sum(1)
        card.add(f"{prefix}.bias_{band}", lambda i, ob=ob, bb=bb: 100 * (ob[i].sum() / bb[i].sum() - 1), obsids, unit="%", better="target", target=0.0,
                 criterion=kind(band), label=f"mean residual, {band} keV")
        card.add(f"{prefix}.sigma_{band}", lambda i, ob=ob, bb=bb: 100 * sigma_sys(ob[i] / bb[i] - 1, np.sqrt(ob[i]) / bb[i]), obsids, unit="%", better="lower",
                 criterion=kind(band), label=f"error per observation beyond counting noise, {band} keV")
    # the single observation: the level of 26-100 keV of every unflagged observation, not the scatter of the sample
    ob, bb, fl = o[:, BANDS["26-100"]].sum(1), b[:, BANDS["26-100"]].sum(1), np.asarray(r["flags"]) > 0
    lev = 100 * (ob / bb - 1)
    for name, label in (("p90", "90th percentile of the absolute level of an observation"), ("beyond1", "observations whose level is off by more than 1 per cent"),
                        ("worst", "the observation whose level is furthest off")):
        card.add(f"{prefix}.obs_{name}_26-100", lambda i, name=name: single_observation(lev[i], fl[i])[name], obsids, unit="%", better="lower", criterion="level",
                 label=f"{label}, 26-100 keV, unflagged observations")
    # is the level error that the file states for an observation true (H28; before, only scripts/deliver/facts.py read it)
    se, ce = np.asarray(r.get("level_err", np.full(len(ob), np.nan)), float), np.sqrt(ob) / bb       # absent in hand-built inputs (tests)
    for name, sel, label in ((("obs_pull_26-100", ~fl, "unflagged"), ("obs_pull_flagged_26-100", fl, "flagged")) if "level_err" in r else ()):
        card.add(f"{prefix}.{name}", lambda i, sel=sel: level_pull(ob[i] / bb[i] - 1, se[i], ce[i], sel[i]), obsids, unit="", better="target", target=1.0,
                 criterion="errors", label=f"level of an observation over the error stated for it (rms), 26-100 keV, {label} observations")
    # shape with the level taken out: the 64-73 keV bins against their neighbours, and the low against the high bins
    for name, a, c, label in (("line", SRC.LINE, SRC.SIDE, "64-73 keV against its neighbours"), ("tilt", slice(0, 8), slice(16, 30), "27-50 against 73-154 keV")):
        oa, ba, oc, bc = o[:, a].sum(1), b[:, a].sum(1), o[:, c].sum(1), b[:, c].sum(1)
        x, e = oa / ba - oc / bc, np.hypot(np.sqrt(oa) / ba, np.sqrt(oc) / bc)
        card.add(f"{prefix}.shape_{name}", lambda i, x=x, e=e: 100 * sigma_sys(x[i], e[i]), obsids, unit="%", better="lower", criterion="shape",
                 label=f"error of the shape per observation, {label}")
    chi = r["chi2"]
    card.add(f"{prefix}.chi2_dof", lambda i: chi[i].mean() / NB, obsids, unit="", better="target", target=1.0, criterion="errors",
             label="chi2 per bin of the spectra against the written covariance")
    card.add(f"{prefix}.chi2_tail", lambda i: 100 * (chi[i] > chi2_dist.ppf(0.99, NB)).mean(), obsids, unit="%", better="target", target=1.0, criterion="errors",
             label="spectra beyond the 99% point of chi2 (1% expected)")
    # light curve, 26-100 keV, bins of 128 s: against the written error, and beyond counting noise
    start = np.cumsum([0] + [len(c["COUNTS"]) for c in r["lc"]])
    cat = {k: np.concatenate([c[k] for c in r["lc"]]) for k in ("COUNTS", "BKG", "BKG_SYS", "GOOD", "AFTER")}
    frac = cat["COUNTS"] / cat["BKG"] - 1
    z = (cat["COUNTS"] - cat["BKG"]) / np.sqrt(np.maximum(cat["COUNTS"], 1.0) + cat["BKG_SYS"] ** 2)
    stat = np.sqrt(np.maximum(cat["COUNTS"], 1.0)) / cat["BKG"]
    kinds = {"good": cat["GOOD"] > 0.5, "added": (cat["GOOD"] <= 0.5) & (cat["AFTER"] <= 0.5), "after": (cat["GOOD"] <= 0.5) & (cat["AFTER"] > 0.5)}
    bins = lambda i: np.concatenate([np.arange(start[j], start[j + 1]) for j in i]) if len(i) else np.zeros(0, int)  # noqa: E731
    for name, m in kinds.items():
        if m.sum() < 50:
            continue
        text = {"good": "official good time", "added": "time added to it", "after": "added time within 25 min of the SAA"}[name]
        card.add(f"{prefix}.lc_z_{name}", lambda i, m=m: float(np.sqrt((z[(k := bins(i))][m[k]] ** 2).mean())), obsids, unit="", better="target", target=1.0,
                 criterion="errors", label=f"light curve: rms of residual / written error, {text}")
        card.add(f"{prefix}.lc_sigma_{name}", lambda i, m=m: 100 * sigma_sys(frac[(k := bins(i))][m[k]], stat[k][m[k]]), obsids, unit="%", better="lower",
                 criterion="level", label=f"light curve: error of a 128 s bin beyond counting noise, {text}")
    card.add(f"{prefix}.lc_beyond_3", lambda i: 100 * (np.abs(frac[bins(i)]) > 0.03).mean(), obsids, unit="%", better="lower", criterion="level",
             label="light-curve bins more than 3% off")
    if usable:
        x, g = r["exposure"], r["good"]
        card.add(f"{prefix}.time_ratio", lambda i: x[i].sum() / g[i].sum(), obsids, unit="x", better="higher", criterion="time", label="usable time / official good time")
        card.add(f"{prefix}.occulted", lambda i: 100 * r["applied"][i].mean(), obsids, unit="%", better="info", criterion="time",
                 label="observations the occultation monitor corrects")
        card.add(f"{prefix}.outside", lambda i: 100 * (r["outside"][i] > 0.5).mean(), obsids, unit="%", better="info", criterion="level",
                 label="observations taken as outside the training")
    card.add(f"{prefix}.flagged", lambda i: 100 * (r["flags"][i] > 0).mean(), obsids, unit="%", better="info", criterion="errors", label="observations with a flag")


def injection(card: Card, prefix: str, directory: Path, obsids: list, rsp) -> None:
    """A power-law source added to the blank-sky spectra of a case and fitted back with the written covariance."""
    energy, resp = rsp
    mcrab = 1e-3 * (R.powerlaw(energy, *SRC.CANONICAL) @ resp).sum() / (R.powerlaw(energy, 1.0, INJECTION_INDEX) @ resp).sum()
    rng = np.random.default_rng(SEED)
    files = [PB.read(directory / f"{o}_he_bkg.pha") for o in obsids]
    units = [p["exposure"] * (R.powerlaw(p["energy"], mcrab, INJECTION_INDEX) @ p["response"]) for p in files]   # counts per mCrab
    for flux in INJECTED:
        val, err = np.zeros((len(files), INJECTION_DRAWS)), np.zeros((len(files), INJECTION_DRAWS))
        for i, (p, unit) in enumerate(zip(files, units)):
            for k in range(INJECTION_DRAWS):
                o = p["observed"] + rng.poisson(flux * unit)
                f = F.fit_source(o, p["background"], lambda x, unit=unit: x[0] * unit, [max(flux, 1.0)], p["covariance"])
                val[i, k], err[i, k] = f.x[0] - flux, f.error[0]
        name = f"{prefix}.inject_{flux:.0f}"
        card.add(f"{name}.bias", lambda i: val[i].mean() / np.median(err[i]), obsids, unit="sigma", better="target", target=0.0, criterion="sources",
                 label=f"fitted - true flux of a {flux:.0f} mCrab source, in its stated error")
        card.add(f"{name}.pull", lambda i: (val[i] / err[i]).std(), obsids, unit="", better="target", target=1.0, criterion="errors",
                 label=f"rms of (fitted - true) / stated error, {flux:.0f} mCrab")
        card.add(f"{name}.error", lambda i: np.median(err[i]), obsids, unit="mCrab", better="lower", criterion="sources",
                 label=f"stated 1 sigma of the flux of a {flux:.0f} mCrab source, median observation")


def fit_pulls(products: list, rng, draws: int = INJECTION_DRAWS, views: list | None = None):
    """(fitted - true) / stated error of flux and shape, [observation, draw, 2], per (spectrum, mCrab): a source of
    each of ``INJECTION_SPECTRA`` added to the observed counts of every product (``PB.read``) and fitted back in two
    parameters with the written covariance. Power laws: flux and photon index; the cut-off one: flux and e-folding
    energy (index fixed). 1 mCrab is the 26-100 keV counts of a thousandth of the canonical Crab, in every spectrum.
    With ``views`` (``XS.view`` of every product) the same counts are also fitted the way XSPEC does it from the files
    it reads, and four dictionaries come back: the pulls of the covariance fit, those of XSPEC's fit, the stated
    errors of XSPEC's fit over those of the covariance fit, and per fit [.., 0] XSPEC's statistic at the point its fit
    returned minus the same statistic at the covariance fit's solution (amplitudes solved; above 0 the fit did not
    reach its minimum: H29) and [.., 1] XSPEC's statistic without the constant of the priors."""
    band = BANDS["26-100"]
    new = lambda: {(name, flux): np.full((len(products), draws, 2), np.nan) for name in INJECTION_SPECTRA for flux in INJECTED_FIT}   # noqa: E731
    z, zx, ratio, check = new(), new(), new(), new()
    for i, p in enumerate(products):
        crab = 1e-3 * p["exposure"] * (R.powerlaw(p["energy"], *SRC.CANONICAL) @ p["response"])[band].sum()

        def counts(index, fold, p=p, crab=crab):
            f = R.powerlaw(p["energy"], 1.0, index)
            u = (f if fold is None else f * np.exp(-np.sqrt(p["energy"][1:] * p["energy"][:-1]) / fold)) @ p["response"]
            return crab * u / u[band].sum()
        for name, (index, fold) in INJECTION_SPECTRA.items():
            unit, true = counts(index, fold), index if fold is None else fold
            if fold is None:
                model = lambda x, counts=counts: x[0] * counts(min(max(x[1], 0.0), 6.0), None)           # noqa: E731
            else:
                model = lambda x, counts=counts, index=index: x[0] * counts(index, min(max(x[1], 3.0), 500.0))   # noqa: E731
            for flux in INJECTED_FIT:
                for k in range(draws):
                    o = p["observed"] + rng.poisson(flux * unit)
                    f = None
                    try:
                        f = F.fit_source(o, p["background"], model, [flux, true], p["covariance"])
                        z[(name, flux)][i, k] = (f.x[0] - flux) / f.error[0], (f.x[1] - true) / f.error[1]
                    except (ValueError, np.linalg.LinAlgError):                                          # a failed fit stays NaN
                        pass
                    if views is None:
                        continue
                    try:                                                                                 # on its own: its failures are counted apart
                        g = XS.fit_full(o, p["background"], model, [flux, true], views[i]["error"], views[i]["shapes"])
                        zx[(name, flux)][i, k] = (g["x"] - (flux, true)) / g["error"]
                        check[(name, flux)][i, k, 1] = g["statistic"]
                        if f is not None and np.isfinite(z[(name, flux)][i, k]).all():
                            ratio[(name, flux)][i, k] = g["error"] / f.error[:2]
                            check[(name, flux)][i, k, 0] = g["statistic"] - XS.statistic(o, p["background"], model(f.x), views[i]["error"], views[i]["shapes"])[0]
                    except (ValueError, np.linalg.LinAlgError):
                        pass
    return z if views is None else (z, zx, ratio, check)


def injection_fit(card: Card, prefix: str, directory: Path, obsids: list, flags) -> None:
    """The stated errors of a spectral fit (mentor review 14): per suite the pull farthest from 1 of the flux and of
    the shape parameter, over three spectra and two fluxes, on the unflagged observations. The pull is the rms of
    (fitted - true) / stated error, so an offset counts. Resampled over observations: the draws of one observation
    share its background. At 10 mCrab the source is about as large as the error of the background's level, so the
    linearised errors of the fit are part of what is read. On 60 synthetic products with a true covariance
    (tests/test_scorecard_injection_fit.py) the twelve pulls come out 0.87 to 1.18; with the source five times
    fainter against the same background error the 10 mCrab pulls reach 0.74 and 1.53, the 100 mCrab ones 0.89 to 1.19."""
    keep = [o for o, f in zip(obsids, flags) if not f]
    products = [PB.read(directory / f"{o}_he_bkg.pha") for o in keep]
    z, zx, ratio, check = fit_pulls(products, np.random.default_rng(SEED + 56), views=[XS.view(directory / f"{o}_he_bkg.pha") for o in keep])
    log(f"  {prefix}.inject_fit: {len(keep)} unflagged observations, {sum(int((~np.isfinite(v[:, :, 0])).sum()) for v in z.values())} of "
        f"{sum(v[:, :, 0].size for v in z.values())} fits without a result")
    # the validity of the XSPEC reading's fits (H29, mentor review 15): a count for the log and a file, not a metric
    none_c, none_x = [~np.isfinite(v).all(axis=2) for v in z.values()], [~np.isfinite(v).all(axis=2) for v in zx.values()]
    excess = np.concatenate([v[:, :, 0].ravel() for v in check.values()])
    dof = len(products[0]["background"]) - 2
    valid = {"fits": int(excess.size), "statistic of the XSPEC reading above that at the covariance solution by more than 0.01": int((excess > 0.01).sum()),
             "largest excess": float(np.nanmax(excess)) if np.isfinite(excess).any() else None,
             "without a result, covariance fit": int(sum(m.sum() for m in none_c)), "without a result, XSPEC reading": int(sum(m.sum() for m in none_x)),
             "without a result in one way only": int(sum((a != b).sum() for a, b in zip(none_c, none_x))),
             "without a result per combination (covariance fit, XSPEC reading)": {f"{c[0]} {c[1]:g} mCrab": [int(m.sum()), int(n.sum())] for c, m, n in zip(z, none_c, none_x)},
             "degrees of freedom (channels minus 2)": dof,
             "statistic over the degrees of freedom, mean per combination": {f"{c[0]} {c[1]:g} mCrab": float(np.nanmean(v[:, :, 1]) / dof) for c, v in check.items()}}
    (directory.parent / "inject_xspec_validity.json").write_text(json.dumps(valid, indent=1), encoding="utf-8")
    log(f"  {prefix}.inject_xspec validity: {valid['statistic of the XSPEC reading above that at the covariance solution by more than 0.01']} of {valid['fits']} fits above the "
        f"covariance solution's statistic by more than 0.01 (largest excess {valid['largest excess']:.3g}); without a result: covariance fit "
        f"{valid['without a result, covariance fit']}, XSPEC reading {valid['without a result, XSPEC reading']}, in one way only {valid['without a result in one way only']}")

    def worst(j):
        def estimator(i):
            pulls = np.array([np.sqrt(np.nanmean(v[i][:, :, j] ** 2)) for v in z.values()])
            return pulls[np.argmax(np.abs(pulls - 1))]
        return estimator
    for j, what in enumerate(("flux", "shape")):
        card.add(f"{prefix}.inject_fit.{what}_pull", worst(j), keep, unit="", better="target", target=1.0, criterion="errors",
                 label=f"two-parameter fits of injected sources (3 spectra, 10 and 100 mCrab): the {what} pull farthest from 1, unflagged")
    # the same fits as XSPEC does them from the files it reads (XS.view): its pulls, and how far it is from the covariance fit
    rms = lambda v, i, j: np.sqrt(np.nanmean(v[i][:, :, j] ** 2))      # noqa: E731

    def worst_x(j):
        def estimator(i):
            pulls = np.array([rms(v, i, j) for v in zx.values()])
            return pulls[np.argmax(np.abs(pulls - 1))]
        return estimator
    for j, what in enumerate(("flux", "shape")):
        card.add(f"{prefix}.inject_xspec.{what}_pull", worst_x(j), keep, unit="", better="target", target=1.0, criterion="errors",
                 label=f"the same fits as XSPEC does them from the product's files: the {what} pull farthest from 1, unflagged")
    card.add(f"{prefix}.inject_xspec.pull_off", lambda i: max(abs(rms(zx[c], i, j) - rms(z[c], i, j)) for c in z for j in (0, 1)), keep, unit="",
             better="lower", criterion="errors", label="XSPEC's fit against the covariance fit: largest difference of a pull (3 spectra, 2 fluxes, 2 parameters)")
    card.add(f"{prefix}.inject_xspec.error_off", lambda i: max(abs(np.nanmedian(ratio[c][i][:, :, j]) - 1) for c in z for j in (0, 1)), keep, unit="",
             better="lower", criterion="errors", label="XSPEC's fit against the covariance fit: largest relative difference of the median stated error")


def blank_suite(card: Card, name: str, suite: dict, root: Path, rsp, out: Path, quick: int | None) -> dict:
    pred, without = blank_table(suite, quick), list(suite.get("without") or [])
    kept = pred[~pred.obsid.isin(without)] if without else pred
    result = {"cases": {}, "earth_step": step_metrics(card, name, kept, source=False)}
    for case, spec in BLANK_CASES.items():
        t0 = clock.time()
        directory = out / name / case
        summary = run_products(pred, root, directory, rsp if case == "product" else None, spec, without)
        obsids = list(summary.obsid)
        r = read_blank(directory, obsids)
        start = pred.groupby("obsid").time.min()
        blank_metrics(card, f"{name}.{case}", obsids, r, usable=spec[0] == "usable", start=start.reindex(obsids).to_numpy(float))
        if case == "product" and suite.get("injection"):
            injection(card, f"{name}.{case}", directory, obsids, rsp)
        if case == "product" and suite.get("injection_fit"):
            injection_fit(card, f"{name}.{case}", directory, obsids, r["flags"])
        result["cases"][case] = {"observations": [{"obsid": o, "start": float(start[o]), "exposure": float(r["exposure"][i]), "good_time": float(r["good"][i]),
                                                  "chi2": float(r["chi2"][i]), "flags": int(r["flags"][i]), "outside_training": float(r["outside"][i]),
                                                  "residual": {b: float(r["o"][i, w].sum() / r["b"][i, w].sum() - 1) for b, w in BANDS.items()},
                                                  # the sums the level metrics are made of, so that they can be resampled by batch of
                                                  # observations (scripts/harness/sealed_read.py batch); no metric reads them
                                                  "observed": {b: float(r["o"][i, w].sum()) for b, w in BANDS.items()},
                                                  "predicted": {b: float(r["b"][i, w].sum()) for b, w in BANDS.items()},
                                                  "level_err": float(r["level_err"][i]) if "level_err" in r else None}
                                                 for i, o in enumerate(obsids)]}
        log(f"  {name}.{case}: {len(obsids)} observations, {r['exposure'].sum() / 1e3:.0f} ks, {clock.time() - t0:.0f} s")
    return result


# ---------------------------------------------------------------- a steady source

def source_suite(card: Card, name: str, suite: dict, root: Path, rsp, out: Path, quick: int | None) -> dict:
    pred = source_table(suite, json.load(open(root / "models_live" / "reference.json")), quick)
    result = {"cases": {}, "earth_step": step_metrics(card, name, pred, source=True)}
    for case, spec in SOURCE_CASES.items():
        t0 = clock.time()
        t, spectra, res = SRC.run_case(pred, root, rsp, out / name / case, spec, STEP)
        obsids, prefix = list(t.obsid), f"{name}.{case}"
        pairs = SRC.pair_chi2_all(spectra)
        chi, dof, index, index_err = (t[c].to_numpy(float) for c in ("chi2", "dof", "index", "index_err"))
        f50, f50_err, line = t.flux50.to_numpy(float), (t.flux50_err / t.flux50).to_numpy(float), t.line_residual.to_numpy(float)
        lc_chi, lc_bins, lc_above = (t[c].to_numpy(float) for c in ("lc_chi2", "lc_bins", "lc_above_3"))
        x, g = t.exposure.to_numpy(float), t.good_time.to_numpy(float)
        add = lambda key, est, **kw: card.add(f"{prefix}.{key}", est, obsids, **kw)  # noqa: E731
        add("chi2_dof", lambda i: chi[i].sum() / dof[i].sum(), unit="", better="target", target=1.0, criterion="sources", label="chi2 / dof of the power-law fits")
        add("chi2_worst", lambda i: (chi[i] / dof[i]).max(), unit="", better="lower", criterion="sources", label="worst chi2 / dof of an observation")
        add("index", lambda i: np.average(index[i], weights=1 / index_err[i] ** 2), unit="", better="info", criterion="sources", label="photon index")
        add("index_scatter", lambda i: sigma_sys(index[i], index_err[i]), unit="", better="lower", criterion="sources", label="scatter of the photon index beyond its errors")
        add("flux_scatter", lambda i: 100 * sigma_sys(f50[i] / np.average(f50[i], weights=1 / (f50[i] * f50_err[i]) ** 2) - 1, f50_err[i]), unit="%", better="lower",
            criterion="sources", label="scatter of the flux density at 50 keV beyond its errors")
        add("pair_chi2", lambda i: np.nanmean(pairs[np.ix_(i, i)]), unit="", better="target", target=27.0, criterion="shape",
            label="net spectra of two observations against each other (27 dof)")
        add("line_scatter", lambda i: 100 * line[i].std(), unit="%", better="lower", criterion="shape", label="net spectrum at 64-73 keV against its neighbours: scatter")
        add("line_mean", lambda i: 100 * line[i].mean(), unit="%", better="info", criterion="shape", label="net spectrum at 64-73 keV against its neighbours: mean")
        add("lc_chi2_bin", lambda i: lc_chi[i].sum() / (lc_bins[i].sum() - len(i)), unit="", better="target", target=1.0, criterion="errors",
            label="light curve: chi2 per bin about the mean of the observation")
        add("lc_beyond_3", lambda i: 100 * lc_above[i].sum() / lc_bins[i].sum(), unit="%", better="lower", criterion="level", label="light-curve bins more than 3% off")
        if spec[0] == "usable":
            add("time_ratio", lambda i: x[i].sum() / g[i].sum(), unit="x", better="higher", criterion="time", label="usable time / official good time")
        result["cases"][case] = {k: v for k, v in res.items() if k != "fits"} | {"observations": [
            {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items() if k != "line"} for row in res["fits"]]}
        log(f"  {prefix}: {len(obsids)} observations, chi2/dof {res['chi2_per_dof']:.2f}, {clock.time() - t0:.0f} s")
    return result


# ---------------------------------------------------------------- unit tests

def tests(card: Card) -> dict:
    # without -I: the tests import each other as the package "tests" from the repository, and read no data from outside it
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], capture_output=True, text=True, cwd=REPO)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    count = lambda word: int(m.group(1)) if (m := re.search(rf"(\d+) {word}", tail)) else 0  # noqa: E731
    out = {"passed": count("passed"), "failed": count("failed") + count("error"), "summary": tail, "returncode": r.returncode}
    card.plain("tests.failed", out["failed"] if r.returncode in (0, 1) else max(out["failed"], 1), unit="", better="target", target=0.0, criterion="code",
               label="unit tests that fail", n=out["passed"] + out["failed"])
    log(f"  tests: {tail}")
    return out


# ---------------------------------------------------------------- the command

def run(cfg: dict, out: Path, only=None, quick: int | None = None, sealed: bool = False) -> dict:
    warnings.simplefilter("ignore")
    out.mkdir(parents=True, exist_ok=True)
    root = Path(cfg["model_root"])
    rsp = R.summed_response(Path(cfg["caldb"]))
    XS.WRITE = bool(cfg.get("xspec_form", True))            # false: products without the files for XSPEC (a reference of card 0056)
    card, suites, t0 = Card(), {}, clock.time()
    for name, suite in cfg["suites"].items():
        if only and name not in only:
            continue
        if suite.get("sealed") and not sealed:
            log(f"  {name}: sealed, left out")
            continue
        suites[name] = {"kind": suite["kind"], "sealed": bool(suite.get("sealed")), "calibration_in_sample": bool(suite.get("calibration_in_sample"))} | (
            blank_suite if suite["kind"] == "blank" else source_suite)(card, name, suite, root, rsp, out, quick)
    if not only or "tests" in only:
        suites["tests"] = tests(card)
    result = {"schema": SCHEMA, "name": cfg["name"], "created": clock.strftime("%Y-%m-%dT%H:%M:%S"), "quick": quick or 1, "boot": BOOT,
              "config": cfg, "provenance": provenance(cfg), "seconds": round(clock.time() - t0), "metrics": card.metrics, "suites": suites}
    (out / "scorecard.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    np.savez_compressed(out / "boot.npz", **card.boot)
    used = [n for n, s in suites.items() if s.get("sealed")]
    if used:                                                        # every look at the sealed data is on record
        SEALED_LOG.parent.mkdir(exist_ok=True)
        with open(SEALED_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"when": result["created"], "suites": used, "name": cfg["name"], "run": str(out), "code": result["provenance"]["code"],
                                "models": result["provenance"]["models"]}) + "\n")
    return result


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("out", type=Path, help="run directory, written new")
    ap.add_argument("--only", nargs="*", help="suites to run (default: all that are not sealed)")
    ap.add_argument("--quick", type=int, help="every k-th observation only; such a scorecard is for looking, not for the gate")
    ap.add_argument("--sealed", action="store_true", help="also run the sealed suites; the run is written into harness/sealed_log.jsonl")
    args = ap.parse_args(argv)
    if (args.out / "scorecard.json").exists():
        raise SystemExit(f"{args.out} holds a scorecard already: a run directory is written once")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    log(f"scorecard of {cfg['name']!r} -> {args.out}")
    r = run(cfg, args.out, args.only, args.quick, args.sealed)
    log(f"{len(r['metrics'])} metrics in {r['seconds']} s")


if __name__ == "__main__":
    main()
