"""How much of the background's covariance must reach XSPEC as fitted shapes: a reading before card 0056.

    python -I scripts/harness/xspec_form.py <run dir> <suite> [<suite> ...] --out <dir> [--every 4] [--draws 4]

The product states the error of its background as a covariance between channels (COVAR), which XSPEC cannot read. The
file also holds what the covariance is made of: 11 shapes (NUISANCE: level, slope, gain, seven lines, tie) with the
covariance of their amplitudes (NUISCOV) and an independent rest per channel (REST_ERR); COVAR is exactly their sum.
XSPEC can fit a shape with an amplitude held by a Gaussian prior, and can take an independent error per channel. A fit
with the amplitudes of some shapes held by their prior is the fit with the covariance of those shapes (the amplitudes
enter linearly), so a form with the shapes K is emulated by the covariance

    V_K = A_K^T C_KK A_K + diag(diag(COVAR) - diag(A_K^T C_KK A_K))

i.e. the shapes K as fitted amplitudes and everything else as an independent error per channel of the same size as
now. K = none is what XSPEC reads today (SYS_ERR only); K = all is the COVAR fit itself.

What is read. To the observed counts of the unflagged observations of a suite (case product, every ``--every``-th in
order of name) Poisson counts of a source are added, and the source is fitted back with every form: a Crab-like power
law (index 2.1) and a hard one (1.5), fitted in normalisation and index, and a cut-off power law (index 1.5 fixed,
e-folding energy 20 keV), fitted in normalisation and e-folding energy; at 10 and 100 mCrab (26-100 keV counts of the
canonical Crab). Per suite, source, flux, parameter and form: the pull (rms of (fitted - true) / stated error), the
bias in units of the stated error, and the median stated error over that of the COVAR fit.

Thresholds, written before the first run: a form is SUFFICIENT if for every suite, source, flux and parameter its pull
is within 0.05 of the COVAR fit's and its stated error within 5 % of the COVAR fit's. The COVAR fit itself is read
against the customary band of the error metrics, pull 0.85 to 1.15, per suite: that says for which period the prior
of the shapes holds. Nothing here changes a product; the card that follows writes the smallest sufficient form.

Second run (--components), added on 2026-12-11 after the first was read: no subset of named shapes was sufficient (the
level alone is worse than none: what is left of the correlated part then counts as independent and too small), only
all 11. Eleven fitted amplitudes are much to ask of a user of XSPEC, so the question becomes how many combinations of
the shapes are needed: the forms are the first 2, 4, 6 and 8 principal components of the correlated part
(A^T C A of the observation), the rest on the diagonal as before. Same sample, same draws (same seed), same thresholds.

Third use (mentor review 14, 2026-12-11), stated before it is run: the same reading on the forward references of the
fits cut at the end of 2022 (D:/NeuBacH/runs/0046-forward-unified, suites blank_near and blank_far) and of 2023
(0053-cut2023-reference, the same suites), forms of the first run. The question is the one line of the first run that
is not about forms: is the COVAR fit's pull inside 0.85 to 1.15 forward of a fit, or only inside its period? The
forward half-year after the orbit raise (pull 1.24 to 2.14) is one period and has a known offset above 73 keV.
--identity writes the check that COVAR equals the shapes with their prior plus the rest (identity.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from neubach.eval import source as SRC
from neubach.products import background as PB
from neubach.products import fit as F
from neubach.products import response as R

FORMS = {"none": [], "level": ["level"], "level+slope": ["level", "slope"], "smooth": ["level", "slope", "gain", "tie"], "all": None}
if "--components" in __import__("sys").argv:           # second run, added after the first was read (see the module text)
    FORMS = {"none": [], "pc2": 2, "pc4": 4, "pc6": 6, "pc8": 8, "all": None}
SOURCES = {"crab-like": (2.1, None), "hard": (1.5, None), "cut-off": (1.5, 20.0)}      # photon index, e-folding energy (keV)
FLUXES = (10.0, 100.0)
SUFFICIENT = {"pull": 0.05, "error": 0.05}


def photons(edges, norm, index, fold):
    p = R.powerlaw(edges, norm, index)
    return p if fold is None else p * np.exp(-np.sqrt(edges[1:] * edges[:-1]) / fold)


def covariance_of(names, A, C, cov, keep):
    if isinstance(keep, int):                           # the first ``keep`` principal components of the correlated part
        w, v = np.linalg.eigh(A.T @ C @ A)
        v, w = v[:, np.argsort(w)[::-1][:keep]], np.sort(w)[::-1][:keep]
        part = (v * w) @ v.T
        return part + np.diag(np.maximum(np.diag(cov) - np.diag(part), 0.0))
    k = list(range(len(names))) if keep is None else [names.index(n) for n in keep]
    part = A[k].T @ C[np.ix_(k, k)] @ A[k] if k else np.zeros_like(cov)
    return part + np.diag(np.maximum(np.diag(cov) - np.diag(part), 0.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path); ap.add_argument("suites", nargs="+")
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--every", type=int, default=4); ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--identity", action="store_true", help="no fits: only the check that COVAR is the shapes with their prior plus the rest")
    ap.add_argument("--components", action="store_true", help="the forms of the second run: the first 2, 4, 6, 8 principal components of the correlated part")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(56)
    result = {"run": str(a.run), "forms": {k: ("every shape" if v is None else f"first {v} principal components" if isinstance(v, int) else v) for k, v in FORMS.items()}, "thresholds": SUFFICIENT, "suites": {}}
    for suite in a.suites:
        d = a.run / suite / "product"
        ids = sorted(f.name.split("_he_bkg")[0] for f in d.glob("*_he_bkg.pha"))
        ids = [o for o in ids if not json.loads((d / f"{o}_he_check.json").read_text(encoding="utf-8"))["flags"]][::a.every]
        rec = {s: {fl: {f: [] for f in FORMS} for fl in FLUXES} for s in SOURCES}
        identity = 0.0                                  # largest |COVAR - (A^T C A + diag(REST_ERR^2))| of the sample
        for n, o in enumerate(ids):
            p = PB.read(d / f"{o}_he_bkg.pha")
            with fits.open(d / f"{o}_he_bkg.pha") as h:
                names = [str(x).strip() for x in h["NUISANCE"].data["NAME"]]
                A, C = np.asarray(h["NUISANCE"].data["SHAPE"], float), np.asarray(h["NUISCOV"].data, float)
                rest = np.asarray(h[1].data["REST_ERR"], float)
            identity = max(identity, float(np.abs(A.T @ C @ A + np.diag(rest ** 2) - p["covariance"]).max()))
            if a.identity:
                continue
            covs = {f: covariance_of(names, A, C, p["covariance"], keep) for f, keep in FORMS.items()}
            band = slice(0, 21)
            crab = p["exposure"] * (R.powerlaw(p["energy"], *SRC.CANONICAL) @ p["response"])[band].sum() * 1e-3        # counts of 1 mCrab, 26-100 keV
            for s, (index, fold) in SOURCES.items():
                unit = p["exposure"] * (photons(p["energy"], 1.0, index, fold) @ p["response"])
                unit = unit / unit[band].sum() * crab                                       # counts per mCrab with this spectrum
                if fold is None:
                    model = lambda x, i0=index, c=crab: x[0] * c * (lambda u: u / u[band].sum())(p["exposure"] * (R.powerlaw(p["energy"], 1.0, x[1]) @ p["response"]))   # noqa: E731
                    true2 = index
                else:
                    model = lambda x, i0=index, c=crab: x[0] * c * (lambda u: u / u[band].sum())(p["exposure"] * (photons(p["energy"], 1.0, i0, max(x[1], 3.0)) @ p["response"]))   # noqa: E731
                    true2 = fold
                for flux in FLUXES:
                    for _ in range(a.draws):
                        obs = p["observed"] + rng.poisson(flux * unit)
                        for f, cov in covs.items():
                            try:
                                r = F.fit_source(obs, p["background"], model, [flux, true2], cov)
                                rec[s][flux][f].append([r.x[0] - flux, r.error[0], r.x[1] - true2, r.error[1]])
                            except Exception:                                               # a fit that fails is counted, not hidden
                                rec[s][flux][f].append([np.nan] * 4)
            print(suite, n + 1, "of", len(ids), flush=True)
        if a.identity:
            result["suites"][suite] = {"observations": len(ids), "covar_identity_max": identity}
            print(suite, len(ids), "observations, largest |COVAR - shapes - rest|", identity, flush=True)
            continue
        out = {"observations": len(ids), "draws": a.draws, "covar_identity_max": identity, "readings": {}}
        for s in SOURCES:
            for flux in FLUXES:
                ref = np.array(rec[s][flux]["all"])
                for f in FORMS:
                    v = np.array(rec[s][flux][f])
                    ok = np.isfinite(v).all(axis=1) & np.isfinite(ref).all(axis=1) & (v[:, 1] > 0) & (v[:, 3] > 0)
                    row = {"failed": int((~np.isfinite(v).all(axis=1)).sum())}
                    for j, par in ((0, "flux"), (2, "shape")):
                        z = v[ok, j] / v[ok, j + 1]
                        row[par] = {"pull": float(np.sqrt(np.mean(z ** 2))), "bias": float(np.mean(z)), "error_over_covar": float(np.median(v[ok, j + 1]) / np.median(ref[ok, j + 1])),
                                    "error": float(np.median(v[ok, j + 1]))}
                    out["readings"][f"{s} {flux:.0f} mCrab / {f}"] = row
        verdict = {}
        for f in FORMS:
            worst_pull = max(abs(out["readings"][f"{s} {fl:.0f} mCrab / {f}"][par]["pull"] - out["readings"][f"{s} {fl:.0f} mCrab / all"][par]["pull"]) for s in SOURCES for fl in FLUXES for par in ("flux", "shape"))
            worst_err = max(abs(out["readings"][f"{s} {fl:.0f} mCrab / {f}"][par]["error_over_covar"] - 1) for s in SOURCES for fl in FLUXES for par in ("flux", "shape"))
            verdict[f] = {"pull_from_covar_worst": float(worst_pull), "error_from_covar_worst": float(worst_err), "sufficient": bool(worst_pull <= SUFFICIENT["pull"] and worst_err <= SUFFICIENT["error"])}
        pulls = [out["readings"][f"{s} {fl:.0f} mCrab / all"][par]["pull"] for s in SOURCES for fl in FLUXES for par in ("flux", "shape")]
        out["forms"] = verdict
        out["covar_fit"] = {"pull_min": float(min(pulls)), "pull_max": float(max(pulls)), "inside_0.85_1.15": bool(0.85 <= min(pulls) and max(pulls) <= 1.15)}
        result["suites"][suite] = out
        print(suite, json.dumps(verdict), json.dumps(out["covar_fit"]), flush=True)
    (a.out / ("identity.json" if a.identity else "readings.json")).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
