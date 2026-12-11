"""The product as XSPEC reads it, and a fit done the way XSPEC does it.

XSPEC (12.14.1, probed on 2026-12-11: scripts/harness/xspec_probe.py, docs/decisions.md) takes from a background file
its rate and, as the error of that rate, STAT_ERR and SYS_ERR (a fraction of the rate); it weights a chi-square fit by
the variance of the data, counts plus the background's error; a table model through a diagonal response can add
shapes to the background, their amplitudes held by Gaussian priors that enter the statistic as a^2 / sigma^2.

``view`` is what XSPEC has of a product's background error; ``fit`` is the emulation of its fit, used by the
scorecard (``inject_xspec``) to read the errors a user of XSPEC gets from the files as they are written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares


def view(bkg_file: Path) -> dict:
    """What XSPEC has of the error of the background of a product: ``error`` (counts per channel, independent) and
    ``shapes`` (counts per channel per unit amplitude, each with a unit Gaussian prior; None when the product has no
    file of them). Today's files give the diagonal of the covariance (SYS_ERR) and no shapes."""
    from astropy.io import fits

    with fits.open(bkg_file) as f:
        t = f["SPECTRUM"]
        rate, exposure = np.asarray(t.data["RATE"], float), float(t.header["EXPOSURE"])
        error = np.hypot(np.asarray(t.data["STAT_ERR"], float), np.asarray(t.data["SYS_ERR"], float) * rate) * exposure
    return {"error": error, "shapes": None}


def fit(observed: np.ndarray, background: np.ndarray, source: Callable[[np.ndarray], np.ndarray], x0, error: np.ndarray,
        shapes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Parameters of ``source(x)`` (counts per channel) and their errors from a chi-square fit with XSPEC's standard
    weighting: variance = observed counts + ``error``^2. ``shapes``: additive components of the background whose
    amplitudes are fitted with unit Gaussian priors. The errors are those of the covariance of the fit."""
    n, k = len(x0), 0 if shapes is None else len(shapes)
    sd = np.sqrt(np.maximum(np.asarray(observed, float), 1.0) + np.asarray(error, float) ** 2)

    def residual(x):
        r = (observed - background - source(x[:n]) - (x[n:] @ shapes if k else 0.0)) / sd
        return np.concatenate([r, x[n:]])
    x0 = np.concatenate([np.asarray(x0, float), np.zeros(k)])
    f = least_squares(residual, x0, x_scale=np.maximum(np.abs(x0), 1e-3))
    return f.x[:n], np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac)))[:n]
