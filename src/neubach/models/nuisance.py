"""Error model of a background spectrum for testing a source against it.

The residuals of predicted blank-sky spectra are not independent from bin to bin: nearly
all of their scatter beyond counting noise lies in a few shapes with a physical meaning
(docs/plan.md 8.12) -- the level, a slope, a gain shift and instrumental lines whose
strength changes from observation to observation. The error model treats the amplitudes
of these shapes as nuisance parameters with a prior measured on blank sky, plus a small
remainder per bin:

    covariance of the fractional residual = A C A^T + diag(rest^2)

``A`` [bin, shape] holds the shapes as fractions of the background of every bin, ``C``
the scatter of their amplitudes beyond counting noise. A source component is then tested
by generalised least squares over the whole spectrum (``amplitude``), which is what
keeps a change of the background level from being read as a source and the other way round.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from neubach.eval.systematics import intrinsic_dispersion

# Instrumental lines whose strength varies between observations (keV). 67.3 and 39.9 keV: electron
# capture in iodine (K and L shell); 31 keV: the same with the gamma ray escaping; 191 keV: I-123;
# 56 and 77 keV: fluorescence of the collimator and shield materials; 210 keV: activation.
LINES_KEV = (67.3, 39.9, 191.0, 31.0, 56.0, 77.0, 210.0)
RESOLUTION = 0.585          # sigma = RESOLUTION * sqrt(E / keV) keV
REST_NODES = 6              # values that describe the remainder per bin along the spectrum
# Environment variable naming a file of further shapes (scripts/m2/activation_shapes.py: ``names`` and ``rate``
# [shape, bin] in counts per second): the spectra of the activation components of a structured model, whose amplitudes
# vary with the dose history. They are shapes of that model's own error; a root of trees has none and the variable is
# then not set.
EXTRA = "NEUBACH_ERROR_SHAPES"


def line_shape(edges_kev: np.ndarray, energy: float) -> np.ndarray:
    """Fraction of a line of instrumental width falling into every bin."""
    sigma = RESOLUTION * np.sqrt(energy)
    return np.diff(0.5 * (1 + erf((np.asarray(edges_kev, float) - energy) / (sigma * np.sqrt(2)))))


def gain_shape(edges_kev: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Fractional change of the counts of every bin per unit of relative gain change, from the mean spectrum."""
    edges = np.asarray(edges_kev, float)
    mid, width = 0.5 * (edges[:-1] + edges[1:]), np.diff(edges)
    dens = np.log(np.maximum(rate / width, 1e-12))
    grid = np.linspace(edges[0] - 6, edges[-1] + 12, 4000)
    f = np.exp(np.interp(grid, mid, dens))
    cum = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(grid))])

    def counts(e):
        return np.diff(np.interp(e, grid, cum))

    return (counts(edges / 1.01) - counts(edges)) / counts(edges) / 0.01


def shapes(edges_kev: np.ndarray, rate: np.ndarray, lines=LINES_KEV) -> tuple[list[str], np.ndarray]:
    """Names and matrix [bin, shape] of the residual shapes, as fractions of the background ``rate`` [bin].
    With the file of ``EXTRA`` in the environment its components follow, each as a fraction of ``rate`` scaled to a
    mean of one over the bins (so that its amplitude reads like that of the level)."""
    edges = np.asarray(edges_kev, float)
    mid = 0.5 * (edges[:-1] + edges[1:])
    cols = {"level": np.ones(len(mid)), "slope": np.log(mid / 60.0), "gain": gain_shape(edges, rate)}
    for e in lines:
        # amplitude in percent of the total rate of the spectrum
        cols[f"line {e:g} keV"] = line_shape(edges, e) * rate.sum() / rate / 100.0
    if os.environ.get(EXTRA):
        z = np.load(os.environ[EXTRA], allow_pickle=False)
        for name, comp in zip(z["names"], np.asarray(z["rate"], float)):
            if len(comp) != len(mid):
                raise ValueError(f"{os.environ[EXTRA]}: {len(comp)} bins, the spectrum has {len(mid)}")
            frac = comp / rate
            cols[str(name)] = frac / frac.mean()
    return list(cols), np.stack(list(cols.values()), axis=1)


@dataclass
class ErrorModel:
    names: list[str]
    A: np.ndarray            # [bin, shape]
    mean: np.ndarray         # mean amplitude of every shape (bias of the prediction in these shapes)
    C: np.ndarray            # covariance of the amplitudes beyond counting noise
    rest: np.ndarray         # systematic error left per bin, fraction of the background
    rest_mean: np.ndarray    # mean residual left per bin
    inflation: float = 1.0   # factor already applied to C and rest^2 (see ``build``)

    @property
    def bias(self) -> np.ndarray:
        """Mean fractional residual of every bin on the spectra the model was built from."""
        return self.A @ self.mean + self.rest_mean

    @property
    def covariance(self) -> np.ndarray:
        """Covariance of the fractional residual beyond counting noise, [bin, bin]."""
        return self.A @ self.C @ self.A.T + np.diag(self.rest ** 2)

    def variance_of_counts(self, expected: np.ndarray) -> np.ndarray:
        """Covariance of the counts of one spectrum with ``expected`` background counts per bin."""
        return self.covariance * np.outer(expected, expected) + np.diag(expected)


def amplitudes(obs: np.ndarray, prd: np.ndarray, A: np.ndarray):
    """Amplitudes of the shapes in every spectrum by weighted least squares, their measurement
    covariance, and the fractional residual left. ``obs``, ``prd``: counts [spectrum, bin]."""
    frac = (obs - prd) / prd
    coef, meas, left = [], [], []
    for f, p in zip(frac, prd):
        Aw = A * np.sqrt(p)[:, None]
        c, *_ = np.linalg.lstsq(Aw, f * np.sqrt(p), rcond=None)
        coef.append(c), meas.append(np.linalg.inv(Aw.T @ Aw)), left.append(f - A @ c)
    return np.array(coef), np.array(meas), np.array(left)


def _moments(obs: np.ndarray, prd: np.ndarray, A: np.ndarray):
    """Mean and covariance of the amplitudes and remainder per bin from the amplitudes fitted
    spectrum by spectrum. The remainder comes out too small: the fit of the amplitudes takes
    part of the counting noise of every bin with it, which this estimate does not know."""
    coef, meas, left = amplitudes(obs, prd, A)
    c = np.cov(coef.T) - meas.mean(0)
    val, vec = np.linalg.eigh(c)
    c = (vec * np.clip(val, 0, None)) @ vec.T
    rest_mean = left.mean(0)
    rest = np.array([intrinsic_dispersion(left[:, k] - rest_mean[k], 1 / np.sqrt(prd[:, k])).sigma_sys for k in range(prd.shape[1])])
    return coef.mean(0), c, rest, rest_mean


def _likelihood(frac: np.ndarray, noise: np.ndarray, A: np.ndarray, c0: np.ndarray, rest0: np.ndarray,
                nodes: int = REST_NODES) -> tuple[np.ndarray, np.ndarray]:
    """Covariance of the amplitudes and remainder per bin that make the fractional residuals
    ``frac`` [spectrum, bin] most likely, as draws of N(0, A C A^T + diag(rest^2) + diag(noise))
    with the counting variance ``noise`` of every spectrum. The remainder is a smooth function of
    the bin (``nodes`` values, interpolated; 0: one value per bin, which a few dozen spectra do not determine)."""
    from scipy.optimize import minimize

    n_shape, n_bin = A.shape[1], A.shape[0]
    W = np.eye(n_bin)
    if nodes:
        at = np.linspace(0, n_bin - 1, nodes)
        W = np.stack([np.interp(np.arange(n_bin), at, np.eye(nodes)[k]) for k in range(nodes)], axis=1)
    unit = np.sqrt(np.maximum(np.diag(c0), 1e-6 * np.diag(c0).max()))       # amplitudes in units of their first estimate
    Au = A * unit[None, :]
    tril, eye = np.tril_indices(n_shape), np.arange(n_bin)

    def unpack(x):
        L = np.zeros((n_shape, n_shape))
        L[tril] = x[:len(tril[0])]
        return L, np.exp(W @ x[len(tril[0]):])

    def nll(x):
        L, rest2 = unpack(x)
        S = np.tile(Au @ L @ L.T @ Au.T, (len(frac), 1, 1))
        S[:, eye, eye] += rest2[None, :] + noise
        Si = np.linalg.inv(S)
        u = np.einsum("nij,nj->ni", Si, frac)
        value = 0.5 * ((frac * u).sum() + np.linalg.slogdet(S)[1].sum())
        G = 0.5 * (Si.sum(0) - u.T @ u)                       # derivative with respect to the covariance of a spectrum, summed
        return value, np.concatenate([(2 * Au.T @ G @ Au @ L)[tril], W.T @ (np.diag(G) * rest2)])

    start = np.linalg.cholesky(c0 / np.outer(unit, unit) + 1e-3 * np.eye(n_shape))
    x0 = np.concatenate([start[tril], np.linalg.lstsq(W, np.log(np.maximum(rest0, 2e-3) ** 2), rcond=None)[0]])
    L, rest2 = unpack(minimize(nll, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 4000}).x)
    return (L @ L.T) * np.outer(unit, unit), np.sqrt(rest2)


def build(obs: np.ndarray, prd: np.ndarray, exposure: np.ndarray, edges_kev: np.ndarray, lines=LINES_KEV,
          method: str = "ml", about_zero: bool = True, blocks: int = 0, rest_nodes: int = REST_NODES) -> ErrorModel:
    """Error model from observed and predicted counts [spectrum, bin] of blank-sky spectra.

    ``blocks``: with a number of blocks, the covariance is scaled so that blocks of spectra left
    out of the fit come out with chi2 = bins on average (the spectra have to be in order of
    time, so that a block is a stretch of time); ``ErrorModel.inflation`` holds the factor.

    ``about_zero``: the mean residual of these spectra is part of the error (the default; the
    mean is not known for other spectra, and the model then has no bias to apply). Otherwise
    the scatter is taken about the mean, which ``ErrorModel.bias`` returns and the user has to apply.
    ``method``: "ml" (maximum likelihood of all spectra together) or "moments" (from the
    amplitudes fitted spectrum by spectrum; kept for comparison, its remainder is too small).
    """
    rate = (prd / np.asarray(exposure, float)[:, None]).mean(0)
    names, A = shapes(edges_kev, rate, lines)
    mean, c, rest, rest_mean = _moments(obs, prd, A)
    if method == "moments":
        if about_zero:
            c, rest = c + np.outer(mean, mean), np.sqrt(rest ** 2 + rest_mean ** 2)
            mean, rest_mean = np.zeros_like(mean), np.zeros_like(rest_mean)
        return ErrorModel(names, A, mean, c, rest, rest_mean)
    frac, noise = (obs - prd) / prd, 1.0 / prd
    bias = np.zeros(prd.shape[1])
    for _ in range(1 if about_zero else 3):
        c, rest = _likelihood(frac - bias, noise, A, c, rest, rest_nodes)
        if not about_zero:
            # mean residual of every bin by generalised least squares with the covariance just found
            cov = A @ c @ A.T + np.diag(rest ** 2)
            w = [np.linalg.inv(cov + np.diag(v)) for v in noise]
            bias = np.linalg.solve(np.sum(w, axis=0), np.sum([wi @ f for wi, f in zip(w, frac)], axis=0))
    model = ErrorModel(names, A, np.zeros(len(names)), c, rest, bias)
    if blocks:
        model = _inflate(model, obs, prd, exposure, edges_kev, lines, about_zero, blocks, rest_nodes)
    return model


def _inflate(model: ErrorModel, obs, prd, exposure, edges_kev, lines, about_zero: bool, blocks: int, rest_nodes: int) -> ErrorModel:
    """Scale the covariance so that blocks of spectra left out of the fit get chi2 = bins on average.
    The covariance has more parameters than a few dozen spectra determine well, and a spectrum
    that took no part in the fit lies further out than the fitted covariance says."""
    from scipy.optimize import brentq

    n, held = len(obs), []
    for block in np.array_split(np.arange(n), blocks):
        keep = np.setdiff1d(np.arange(n), block)
        m = build(obs[keep], prd[keep], np.asarray(exposure)[keep], edges_kev, lines, about_zero=about_zero, rest_nodes=rest_nodes)
        held += [(obs[i] - prd[i] * (1 + m.bias), prd[i] * (1 + m.bias), m.covariance) for i in block]

    def excess(scale):
        return np.mean([d @ np.linalg.solve(scale * cov * np.outer(mu, mu) + np.diag(mu), d) for d, mu, cov in held]) - obs.shape[1]

    low, high = excess(0.2), excess(20.0)
    if low > 0 > high:
        scale = brentq(excess, 0.2, 20.0)
    else:
        # outside the bracket the factor is left at 1: say so, because beyond 20 this is nearly always a single spectrum
        # that is far off (backlog 14: one observation with a monitor 17 times high) and the errors are then too small
        import warnings

        scale = 1.0
        warnings.warn(f"error model: the inflation lies {'above 20' if high >= 0 else 'below 0.2'} (held-out chi2 - bins at the ends: {low:.1f}, {high:.1f}); "
                      f"left at 1.0. Look for single spectra far off before trusting these errors.", RuntimeWarning, stacklevel=2)
    return ErrorModel(model.names, model.A, model.mean, model.C * scale, model.rest * np.sqrt(scale), model.rest_mean, inflation=scale)


def save(model: ErrorModel, path, **notes) -> None:
    """Keep an error model as a file; ``notes`` (numbers or text) go with it."""
    np.savez(path, names=np.array(model.names), A=model.A, mean=model.mean, C=model.C, rest=model.rest, rest_mean=model.rest_mean,
             inflation=model.inflation, **{f"note_{k}": v for k, v in notes.items()})


def load(path) -> ErrorModel:
    z = np.load(path, allow_pickle=False)
    return ErrorModel([str(n) for n in z["names"]], z["A"], z["mean"], z["C"], z["rest"], z["rest_mean"], float(z["inflation"]))


def amplitude(observed: np.ndarray, expected: np.ndarray, shape: np.ndarray, model: ErrorModel) -> tuple[float, float]:
    """Amplitude of an additional component with counts ``shape`` per unit amplitude, and its
    error, by generalised least squares against ``expected`` background counts."""
    Vi = np.linalg.inv(model.variance_of_counts(expected))
    err = 1 / np.sqrt(shape @ Vi @ shape)
    return float((shape @ Vi @ (observed - expected)) * err ** 2), float(err)


def fit_background(observed: np.ndarray, expected: np.ndarray, model: ErrorModel) -> tuple[np.ndarray, np.ndarray]:
    """Amplitudes of the shapes that the spectrum itself prefers, held by their prior, and the
    background with them applied. This is what a joint fit of a source and the background does
    to the background; on blank sky it shows what is left once the known shapes are allowed."""
    B = expected[:, None] * model.A
    w = 1.0 / (expected + (model.rest * expected) ** 2)
    val, vec = np.linalg.eigh(model.C)
    prior = (vec / np.maximum(val, 1e-12 * val.max())) @ vec.T
    a = np.linalg.solve(B.T @ (B * w[:, None]) + prior, B.T @ (w * (observed - expected)))
    return a, expected * (1 + model.A @ a)


def chi2(observed: np.ndarray, expected: np.ndarray, model: ErrorModel) -> float:
    d = observed - expected
    return float(d @ np.linalg.inv(model.variance_of_counts(expected)) @ d)
