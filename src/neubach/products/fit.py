"""Fit of a source spectrum with the covariance of the background.

The background enters as predicted, and its uncertainty through the covariance of the
error model (``neubach.models.nuisance``): the same result as fitting the amplitudes of
the background shapes together with the source and holding them by their prior, without
any free parameter of the background appearing in the fit.

    chi2 = d^T V^-1 d,   d = observed - background - source(x),
    V = covariance * background background^T + diag(background + source)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import least_squares


@dataclass
class FitResult:
    x: np.ndarray            # parameters of the source
    error: np.ndarray        # their 1 sigma errors
    covariance: np.ndarray
    chi2: float
    dof: int
    source: np.ndarray       # counts of the source model per bin
    residual: np.ndarray     # observed - background - source, counts
    sigma: np.ndarray        # 1 sigma of the residual per bin (square root of the diagonal of V)


def variance(background: np.ndarray, source: np.ndarray, covariance: np.ndarray | None) -> np.ndarray:
    """Covariance of the counts: counting noise of the expected counts plus the background error."""
    v = np.diag(np.maximum(background + source, 1.0))
    return v if covariance is None else v + covariance * np.outer(background, background)


def fit_source(observed: np.ndarray, background: np.ndarray, source: Callable[[np.ndarray], np.ndarray], x0,
               covariance: np.ndarray | None = None, bins: np.ndarray | None = None, iterations: int = 4) -> FitResult:
    """Parameters ``x`` of ``source(x)`` (counts per bin) that fit ``observed`` counts on top of the
    predicted ``background`` counts. ``covariance``: fractional covariance of the background
    [bin, bin] (``ErrorModel.covariance``); without it only counting noise is used. ``bins``:
    the bins that take part. The variance follows the fitted source and is updated ``iterations`` times."""
    bins = np.arange(len(observed)) if bins is None else np.asarray(bins)
    o, b = np.asarray(observed, float)[bins], np.asarray(background, float)[bins]
    cov = None if covariance is None else covariance[np.ix_(bins, bins)]
    x = np.asarray(x0, float)
    for _ in range(iterations):
        white = np.linalg.inv(np.linalg.cholesky(variance(b, source(x)[bins], cov)))
        fit = least_squares(lambda p: white @ (o - b - source(p)[bins]), x, x_scale=np.maximum(np.abs(x), 1e-3))
        x = fit.x
    s = source(x)
    v = variance(b, s[bins], cov)
    pcov = np.linalg.inv(fit.jac.T @ fit.jac)
    full = np.asarray(observed, float) - np.asarray(background, float) - s
    return FitResult(x, np.sqrt(np.diag(pcov)), pcov, float(2 * fit.cost), len(bins) - len(x), s, full,
                     np.sqrt(np.diag(variance(np.asarray(background, float), s, covariance))))
