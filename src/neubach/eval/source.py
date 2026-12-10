"""A steady source through the products, observation by observation: what the background gets wrong shows as
scatter of the fitted spectrum between observations (docs/plan.md 8.14, 8.18 item 10).

Used by ``scripts/cross_year/crab_products.py`` and by the scorecard (``neubach.eval.scorecard``), so both
quote the same numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.eval.systematics import intrinsic_dispersion
from neubach.products import background as PB
from neubach.products import fit as F
from neubach.products import lightcurve as LC
from neubach.products import response as R

CANONICAL = (8.76, 2.11)                 # Crab: photons / cm2 / s / keV at 1 keV, photon index
PAIR_BINS = np.arange(1, 30)             # 28 - 154 keV
SIDE = [3, 4, 5, 6, 7, 17, 18, 19, 20]   # 35 - 50 and 78 - 102 keV, the neighbours of the 64 - 73 keV bins
LINE = slice(13, 16)
# name: (time selection, tie, line monitor, occultation monitor)
CASES = {"good": ("good", "off", False, False), "usable": ("usable", "off", False, False), "usable, tied": ("usable", "changes", False, False),
         "good, occulted": ("good", "off", False, True), "usable, occulted": ("usable", "off", False, True),
         "usable, tied, occulted": ("usable", "changes", False, True),
         "good, line": ("good", "off", True, False), "usable, tied, line": ("usable", "changes", True, False)}


def scatter(x, e) -> float:
    """Scatter of ``x`` beyond its errors ``e``."""
    return float(intrinsic_dispersion(np.asarray(x), np.asarray(e)).sigma_sys)


def pair_chi2_all(spectra: list) -> np.ndarray:
    """chi2 of the ratio of the net spectra of every two observations against a power-law ratio, [observation,
    observation] (NaN on the diagonal). ``spectra``: (observed counts, background counts, exposure of a source
    per bin) per observation. No response is involved: 28 - 154 keV, 27 degrees of freedom."""
    kev = PB.KEV
    x = np.log(np.sqrt(kev[:-1] * kev[1:])[PAIR_BINS] / 60.0)
    A = np.column_stack([np.ones(len(x)), x])
    net = [((o - b) / e)[PAIR_BINS] for o, b, e in spectra]
    err = [(np.sqrt(o) / e)[PAIR_BINS] for o, b, e in spectra]
    out = np.full((len(net), len(net)), np.nan)
    for i in range(len(net)):
        for j in range(i + 1, len(net)):
            y = np.log(net[j] / net[i])
            w = 1 / ((err[i] / net[i]) ** 2 + (err[j] / net[j]) ** 2)
            c = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ y)
            out[i, j] = out[j, i] = float((w * (y - A @ c) ** 2).sum())
    return out


def pair_chi2(spectra: list) -> tuple[float, float, int]:
    """Mean and median of ``pair_chi2_all`` over the pairs, and their number."""
    m = pair_chi2_all(spectra)
    v = m[np.triu_indices(len(m), 1)]
    return float(np.mean(v)), float(np.median(v)), len(v)


def run_case(pred: pd.DataFrame, root: Path, rsp, directory: Path, case: tuple, step: int = 128) -> tuple[pd.DataFrame, list, dict]:
    """The products of every observation in ``pred`` for one case, a power law fitted to each: a row per
    observation, the spectra for ``pair_chi2`` and the summary of the case."""
    time, tie, line, occult = case
    summary = PB.products(pred, root, directory, rsp, log=lambda s: None, time=time, tie=tie, lightcurve=step, line=line, occult=occult)
    rows, spectra = [], []
    for obsid in summary.obsid:
        p = PB.read(directory / f"{obsid}_he_bkg.pha")
        source = lambda x: p["exposure"] * (R.powerlaw(p["energy"], x[0], x[1]) @ p["response"])  # noqa: E731,B023
        f = F.fit_source(p["observed"], p["background"], source, CANONICAL, p["covariance"])
        grad = np.array([1 / f.x[0], -np.log(50.0)])
        f50 = f.x[0] * 50.0 ** -f.x[1]
        lc = LC.read(directory / f"{obsid}_he_lc.fits")["26-100"]
        res_ = (p["observed"] - p["background"]) / source(f.x) - 1           # net spectrum over the fitted power law
        chk = json.load(open(directory / f"{obsid}_he_check.json"))
        spectra.append((p["observed"], p["background"], p.get("effective", np.full(len(p["observed"]), p["exposure"]))))
        mean = np.average(lc["RATE"], weights=lc["EXPOSURE"]) if len(lc["RATE"]) else np.nan
        rows.append({"obsid": obsid, "start": float(pred.time[pred.obsid == obsid].min()), "exposure": p["exposure"],
                     "good_time": chk["time"]["official_good_time"], "index": f.x[1], "index_err": f.error[1], "flux50": f50,
                     "flux50_err": f50 * np.sqrt(grad @ f.covariance @ grad), "chi2": f.chi2, "dof": f.dof,
                     "lc_bins": len(lc["RATE"]), "lc_rate": mean,
                     "lc_chi2": float((((lc["RATE"] - mean) / lc["ERROR"]) ** 2).sum()),
                     "lc_scatter": scatter(lc["RATE"] / mean - 1, np.sqrt(np.maximum(lc["COUNTS"], 1.0)) / lc["EXPOSURE"] / mean) if len(lc["RATE"]) > 5 else np.nan,
                     "lc_worst": float(np.abs(lc["RATE"] / mean - 1).max()) if len(lc["RATE"]) else np.nan,
                     "lc_above_3": int((np.abs(lc["RATE"] / mean - 1) > 0.03).sum()),
                     "line_residual": float(res_[LINE].mean() - res_[SIDE].mean()), "line": chk.get("line"),
                     "occulted_seconds": chk.get("occultation", {}).get("seconds"),
                     "occultation_64_73": chk.get("occultation", {}).get("change_of_the_background", {}).get("64-73 keV"),
                     "outside_training": chk.get("occultation", {}).get("outside_training"),
                     "left_out": chk.get("aperture", {}).get("seconds_left_out", 0), "flags": len(chk["flags"])})
    t = pd.DataFrame(rows)
    return t, spectra, summarise(t, spectra)


def summarise(t: pd.DataFrame, spectra: list) -> dict:
    """The numbers of a case over its observations (``run_case``)."""
    f50 = t.flux50 / np.average(t.flux50, weights=1 / t.flux50_err ** 2)
    return {"observations": len(t), "exposure": float(t.exposure.sum()),
            "index": float(np.average(t["index"], weights=1 / t.index_err ** 2)), "index_scatter": scatter(t["index"], t.index_err),
            "index_err_median": float(t.index_err.median()), "flux50_scatter": scatter(f50 - 1, t.flux50_err / t.flux50),
            "flux50_err_median": float((t.flux50_err / t.flux50).median()), "chi2_per_dof": float(t.chi2.sum() / t.dof.sum()),
            "chi2_worst": float((t.chi2 / t.dof).max()), "lc_bins": int(t.lc_bins.sum()), "lc_chi2_per_bin": float(t.lc_chi2.sum() / (t.lc_bins.sum() - len(t))),
            "lc_scatter_median": float(t.lc_scatter.median()), "lc_worst": float(t.lc_worst.max()), "lc_above_3": int(t.lc_above_3.sum()),
            "left_out": int(t.left_out.sum()), "line_residual_rms": float(np.sqrt((t.line_residual ** 2).mean())),
            "line_residual_mean": float(t.line_residual.mean()), "line_residual_scatter": float(t.line_residual.std()),
            "pair_chi2": pair_chi2(spectra), "fits": t.to_dict("records")}
