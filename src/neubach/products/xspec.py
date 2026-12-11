"""The product as XSPEC reads it, and a fit done the way XSPEC does it.

XSPEC (12.14.1, probed on 2026-12-11: scripts/harness/xspec_probe.py, docs/decisions.md) takes from a background file
its rate and, as the error of that rate, STAT_ERR and SYS_ERR (a fraction of the rate); it weights a chi-square fit by
the variance of the data, counts plus the background's error; a table model through a diagonal response can add
shapes to the background, their amplitudes held by Gaussian priors that enter the statistic as a^2 / sigma^2.

``write`` puts the error of the background into that form (card 0056), three files per observation beside the others:

    <ObsID>_he_bkg_xspec.pha   the predicted rate with the independent rest of its error as STAT_ERR
    <ObsID>_he_bkg_xspec.mod   additive table model: the correlated part of the error as N_COMPONENTS additional
                               parameters, the principal components of A C A^T scaled to a unit prior, times the rate
    <ObsID>_he_xspec.xcm       loads the spectrum with this background, the table model as a second model through
                               he_diag.rsp (one per directory) and the priors; the model of the source is the user's

``view`` is what XSPEC has of a product's background error; ``fit`` is the emulation of its fit, used by the
scorecard (``inject_xspec``) to read the errors a user of XSPEC gets from the files as they are written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares


N_COMPONENTS = 11                       # all of them: fewer are exact only for smooth spectra (mentor review 14)
WRITE = True                            # False: a product is written without the files of ``write`` (the scorecard's "xspec_form": false)
PRIOR_CONSTANT = N_COMPONENTS * float(np.log(2 * np.pi))     # what XSPEC's fit statistic holds besides chi-square and the squared amplitudes
MODEL_NAME = "hebkg"


def components(A: np.ndarray, C: np.ndarray) -> np.ndarray:
    """The correlated part of the fractional error, A C A^T (``A``: [channel, shape]), as rows u_k with
    sum_k u_k u_k^T = A C A^T: its principal components scaled so that each has an amplitude of unit variance."""
    w, v = np.linalg.eigh(A @ C @ A.T)
    order = np.argsort(w)[::-1][:N_COMPONENTS]
    return (v[:, order] * np.sqrt(np.maximum(w[order], 0.0))).T


def table_model(path: Path, kev: np.ndarray, spectra: np.ndarray) -> None:
    """Additive XSPEC table model (OGIP 92-009): zero base spectrum, one additional parameter per row of ``spectra``
    (photons / cm2 / s per bin of ``kev``; through the diagonal response: counts / s per channel)."""
    from astropy.io import fits

    n_e, n = len(kev) - 1, len(spectra)
    keys = {"HDUCLASS": "OGIP", "HDUCLAS1": "XSPEC TABLE MODEL", "HDUVERS": "1.0.0"}
    prim = fits.PrimaryHDU()
    prim.header.update({"MODLNAME": MODEL_NAME, "MODLUNIT": "photons/cm^2/s", "REDSHIFT": False, "ADDMODEL": True} | keys)
    value = np.zeros((n + 1, 2), "f4")
    value[0] = (0.0, 1.0)
    par = fits.BinTableHDU.from_columns([
        fits.Column("NAME", "12A", array=["dummy"] + [f"a{k + 1:02d}" for k in range(n)]), fits.Column("METHOD", "J", array=np.zeros(n + 1, int)),
        fits.Column("INITIAL", "E", array=np.zeros(n + 1)), fits.Column("DELTA", "E", array=[-1.0] + [0.01] * n),
        fits.Column("MINIMUM", "E", array=[0.0] + [-20.0] * n), fits.Column("BOTTOM", "E", array=[0.0] + [-20.0] * n),
        fits.Column("TOP", "E", array=[1.0] + [20.0] * n), fits.Column("MAXIMUM", "E", array=[1.0] + [20.0] * n),
        fits.Column("NUMBVALS", "J", array=[2] + [0] * n), fits.Column("VALUE", "2E", array=value)], name="PARAMETERS")
    par.header.update({"NINTPARM": 1, "NADDPARM": n, "HDUCLAS2": "PARAMETERS"} | keys)
    energies = fits.BinTableHDU.from_columns([fits.Column("ENERG_LO", "E", "keV", array=kev[:-1]), fits.Column("ENERG_HI", "E", "keV", array=kev[1:])], name="ENERGIES")
    energies.header.update({"HDUCLAS2": "ENERGIES"} | keys)
    cols = [fits.Column("PARAMVAL", "1E", array=np.array([[0.0], [1.0]], "f4")), fits.Column("INTPSPEC", f"{n_e}E", "photons/cm^2/s", array=np.zeros((2, n_e), "f4"))]
    cols += [fits.Column(f"ADDSP{k + 1:03d}", f"{n_e}E", "photons/cm^2/s", array=np.tile(spectra[k], (2, 1)).astype("f4")) for k in range(n)]
    spec = fits.BinTableHDU.from_columns(cols, name="SPECTRA")
    spec.header.update({"HDUCLAS2": "MODEL SPECTRA"} | keys)
    fits.HDUList([prim, par, energies, spec]).writeto(path, overwrite=True)


def names(out_dir: Path, stem: str) -> dict[str, Path]:
    out_dir = Path(out_dir)
    return {"bkg": out_dir / f"{stem}_he_bkg_xspec.pha", "mod": out_dir / f"{stem}_he_bkg_xspec.mod", "xcm": out_dir / f"{stem}_he_xspec.xcm", "diag": out_dir / "he_diag.rsp"}


def write(out_dir: Path, stem: str, rate: np.ndarray, exposure: float, A: np.ndarray, C: np.ndarray, rest: np.ndarray) -> dict[str, Path]:
    """The three files of an observation and the directory's diagonal response. ``rate``: predicted background,
    counts / s per channel; ``A`` [channel, shape], ``C``, ``rest``: the error model (covariance = A C A^T + diag(rest^2))."""
    from astropy.io import fits

    from neubach.data import dataset as D
    from neubach.products import background as PB
    from neubach.products import response as R

    f = names(out_dir, stem)
    rate = np.asarray(rate, float)
    bkg = PB._pha(None, rate, exposure, HDUCLAS2="BKG", HDUCLAS3="RATE", BACKFILE="NONE", RESPFILE="NONE", extra_columns=[
        fits.Column("STAT_ERR", "E", "count/s", array=np.asarray(rest, float) * rate), fits.Column("SYS_ERR", "E", array=np.zeros(len(rate)))])
    bkg.header["COMMENT"] = "for XSPEC with the table model beside it: STAT_ERR is the independent rest of the error only"
    fits.HDUList([fits.PrimaryHDU(), bkg]).writeto(f["bkg"], overwrite=True)
    kev = D.pi_to_kev(np.asarray(D.SPEC_EDGES)).astype(float)
    table_model(f["mod"], kev, components(np.asarray(A, float), np.asarray(C, float)) * rate)
    if not f["diag"].exists():
        R.write_rsp(f["diag"], kev, np.eye(len(rate)))
    amplitudes = [f"{MODEL_NAME}:{k + 2}" for k in range(N_COMPONENTS)]
    lines = [f"# {stem}: the spectrum with the full error of its background (NeuBacH). Run it with @{f['xcm'].name}, then give the",
             "# model of the source (model ...) and fit. The background's error is the STAT_ERR of the background file plus",
             f"# {N_COMPONENTS} amplitudes of the table model, each held by a Gaussian prior of unit width: do not free or freeze them,",
             f"# and keep the standard weighting. Goodness of fit: XSPEC's fit statistic minus {PRIOR_CONSTANT:.2f} (the constant of the",
             "# priors), for the number of channels minus the free parameters of the source. XSPEC's line \"Test statistic\"",
             "# and its degrees of freedom leave the priors out and count the amplitudes as free: do not use them.",
             "# Measured with sources injected into blank sky (two free parameters): this statistic over its degrees of",
             "# freedom averaged 0.95 to 0.98 for observations in the fit period, 1.15 to 1.21 in the half year after it.",
             "# The method line stays: with XSPEC's default (10 trials, critical delta 0.01) a fit with the 11 amplitudes can",
             "# stop before its minimum (seen in XSPEC 12.14.1: parameters off by 0.1 of their error, errors by 20 %).",
             "statistic chi", "method leven 200 1e-6", f"data 1:1 {stem}_he_src.pha", f"backgrnd 1 {f['bkg'].name}", f"response 2:1 {f['diag'].name}",
             f"model 2:{MODEL_NAME} atable{{{f['mod'].name}}} & /*", f"newpar {MODEL_NAME}:1 0.0 -1", f"newpar {MODEL_NAME}:{N_COMPONENTS + 2} 1.0 -1", "bayes on"]
    lines += [f"bayes {q} gauss 0.0 1.0" for q in amplitudes]
    f["xcm"].write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return f


def view(bkg_file: Path) -> dict:
    """What XSPEC has of the error of the background of a product: ``error`` (counts per channel, independent) and
    ``shapes`` (counts per channel per unit amplitude, each with a unit Gaussian prior; None when the product has no
    file of them). With the files of ``write`` beside the product they are read; without them XSPEC has the product's
    own background file: the diagonal of the covariance (SYS_ERR) and no shapes."""
    from astropy.io import fits

    bkg_file = Path(bkg_file)
    form = names(bkg_file.parent, bkg_file.name.split("_he_bkg")[0])
    both = form["bkg"].exists() and form["mod"].exists()
    with fits.open(form["bkg"] if both else bkg_file) as f:
        t = f["SPECTRUM"]
        rate, exposure = np.asarray(t.data["RATE"], float), float(t.header["EXPOSURE"])
        error = np.hypot(np.asarray(t.data["STAT_ERR"], float), np.asarray(t.data["SYS_ERR"], float) * rate) * exposure
    shapes = None
    if both:
        with fits.open(form["mod"]) as f:
            n = int(f["PARAMETERS"].header["NADDPARM"])
            shapes = np.array([np.asarray(f["SPECTRA"].data[f"ADDSP{k + 1:03d}"][0], float) for k in range(n)]) * exposure
    return {"error": error, "shapes": shapes}


def statistic(observed: np.ndarray, background: np.ndarray, counts: np.ndarray, error: np.ndarray, shapes: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """XSPEC's fit statistic without the constant of the priors, for the source's ``counts`` per channel, and the
    amplitudes that minimise it: chi-square of the data (variance = observed counts + ``error``^2) plus the squared
    amplitudes. The amplitudes enter linearly, so this is exact."""
    sd = np.sqrt(np.maximum(np.asarray(observed, float), 1.0) + np.asarray(error, float) ** 2)
    r = (observed - background - counts) / sd
    if shapes is None or not len(shapes):
        return float(r @ r), np.zeros(0)
    g = (np.asarray(shapes, float) / sd).T
    a = np.linalg.solve(g.T @ g + np.eye(g.shape[1]), g.T @ r)
    r = r - g @ a
    return float(r @ r + a @ a), a


def fit_full(observed: np.ndarray, background: np.ndarray, source: Callable[[np.ndarray], np.ndarray], x0, error: np.ndarray,
             shapes: np.ndarray | None = None) -> dict:
    """A chi-square fit of ``source(x)`` (counts per channel) with XSPEC's standard weighting: variance = observed
    counts + ``error``^2. ``shapes``: additive components of the background whose amplitudes are fitted with unit
    Gaussian priors, from 0. Returns ``x`` and ``error`` of the source's parameters, ``amplitudes`` and
    ``amplitude_error``, and ``statistic`` (chi-square plus the squared amplitudes). The errors are those of the
    covariance of the fit.
    The minimiser scales every parameter by its column of the Jacobian and runs to tolerances of 1e-12 (H29,
    2026-12-11): scaled by max(|start|, 1e-3) with scipy's default tolerances, the amplitudes (start 0) moved too
    little per step and a fit that needed amplitudes of order 1 stopped before the minimum."""
    n, k = len(x0), 0 if shapes is None else len(shapes)
    sd = np.sqrt(np.maximum(np.asarray(observed, float), 1.0) + np.asarray(error, float) ** 2)

    def residual(x):
        r = (observed - background - source(x[:n]) - (x[n:] @ shapes if k else 0.0)) / sd
        return np.concatenate([r, x[n:]])
    f = least_squares(residual, np.concatenate([np.asarray(x0, float), np.zeros(k)]), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    e = np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac)))
    return {"x": f.x[:n], "error": e[:n], "amplitudes": f.x[n:], "amplitude_error": e[n:], "statistic": float(2 * f.cost)}


def fit(observed: np.ndarray, background: np.ndarray, source: Callable[[np.ndarray], np.ndarray], x0, error: np.ndarray,
        shapes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The source's parameters and their errors of ``fit_full``."""
    f = fit_full(observed, background, source, x0, error, shapes)
    return f["x"], f["error"]
