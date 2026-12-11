"""Files for a probe of XSPEC's mechanics, and what the emulation expects of it (mentor review 14, before card 0056).

    python -I scripts/harness/xspec_probe.py <product dir> <ObsID> <out dir>
    python -I scripts/harness/xspec_probe.py --read <out dir>          (after probe_results.txt came back)

The form card 0056 would write: the background file keeps the predicted rate and carries the independent rest of the
error as STAT_ERR; the correlated part of the error (COVAR minus the rest, exactly the 11 shapes with their prior) goes
into one additive table model with 11 "additional parameters": its spectrum is sum_k a_k u_k b, u_k the principal
components of the correlated part scaled so that every a_k has a unit Gaussian prior, b the predicted rate. XSPEC
fits it as a second model of the spectrum through a diagonal response, the a_k held by `bayes` priors.

What can differ from the emulation, and what the probe reads for each (expectations written before any run of XSPEC):
  1. STAT_ERR of a background file enters the variance (variance of a channel = N / T^2 + STAT_ERR^2 with standard
     weighting); and whether SYS_ERR of a background file is read at all (statistic at fixed parameters, both files).
  2. A table model whose spectrum has negative lobes and whose additional parameters go negative is accepted.
  3. A Gaussian prior set with `bayes` enters the fit statistic as a^2 / sigma^2 (statistic at a = 0 and at a_1 = 1),
     and the fit and its errors use it.
  4. Weighting: the fit is done with XSPEC's standard weighting (variance from the data), and the emulation here
     uses the same, so 4 is a matter of the emulation; `weight model` is read at fixed parameters for information.
Expected if all hold: the statistic at fixed parameters agrees to 1e-4 relative, fitted parameters within 0.02 of
their stated error and stated errors within 1 % of the emulation (same statistic, two minimisers). Any larger
difference is read against the alternatives in expected.json ("if not" entries).

The spectrum is synthetic: background, exposure, shapes, their prior, rest and response of one judged blank-sky
product; the counts are drawn here: Poisson of T (b (1 + a.u + rest e) + source), a ~ N(0, 1), e ~ N(0, 1), the
source a power law of 100 mCrab (0.1 of the canonical Crab). Nothing of an observation's counts goes into the files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

from neubach.data import dataset as D
from neubach.eval import source as SRC
from neubach.products import background as PB
from neubach.products import response as R

N_C = 11
TRUE = (SRC.CANONICAL[1], 0.1 * SRC.CANONICAL[0])          # photon index, normalisation (XSPEC's order)
START = (2.0, 1.0)


def table_model(path: Path, kev: np.ndarray, spectra: np.ndarray) -> None:
    """Additive XSPEC table model (OGIP 92-009): zero base spectrum, one additional parameter per row of ``spectra``."""
    n_e, n = len(kev) - 1, len(spectra)
    prim = fits.PrimaryHDU()
    prim.header.update({"MODLNAME": "hebkgnui", "MODLUNIT": "photons/cm^2/s", "REDSHIFT": False, "ADDMODEL": True,
                        "HDUCLASS": "OGIP", "HDUCLAS1": "XSPEC TABLE MODEL", "HDUVERS": "1.0.0"})
    names = ["dummy"] + [f"a{k + 1:02d}" for k in range(n)]
    value = np.zeros((n + 1, 2), "f4"); value[0] = (0.0, 1.0)
    par = fits.BinTableHDU.from_columns([
        fits.Column("NAME", "12A", array=names), fits.Column("METHOD", "J", array=np.zeros(n + 1, int)),
        fits.Column("INITIAL", "E", array=np.zeros(n + 1)), fits.Column("DELTA", "E", array=[-1.0] + [0.01] * n),
        fits.Column("MINIMUM", "E", array=[0.0] + [-20.0] * n), fits.Column("BOTTOM", "E", array=[0.0] + [-20.0] * n),
        fits.Column("TOP", "E", array=[1.0] + [20.0] * n), fits.Column("MAXIMUM", "E", array=[1.0] + [20.0] * n),
        fits.Column("NUMBVALS", "J", array=[2] + [0] * n), fits.Column("VALUE", "2E", array=value)], name="PARAMETERS")
    par.header.update({"NINTPARM": 1, "NADDPARM": n, "HDUCLASS": "OGIP", "HDUCLAS1": "XSPEC TABLE MODEL", "HDUCLAS2": "PARAMETERS", "HDUVERS": "1.0.0"})
    en = fits.BinTableHDU.from_columns([fits.Column("ENERG_LO", "E", "keV", array=kev[:-1]), fits.Column("ENERG_HI", "E", "keV", array=kev[1:])], name="ENERGIES")
    en.header.update({"HDUCLASS": "OGIP", "HDUCLAS1": "XSPEC TABLE MODEL", "HDUCLAS2": "ENERGIES", "HDUVERS": "1.0.0"})
    cols = [fits.Column("PARAMVAL", "1E", array=np.array([[0.0], [1.0]], "f4")), fits.Column("INTPSPEC", f"{n_e}E", "photons/cm^2/s", array=np.zeros((2, n_e), "f4"))]
    cols += [fits.Column(f"ADDSP{k + 1:03d}", f"{n_e}E", "photons/cm^2/s", array=np.tile(spectra[k], (2, 1)).astype("f4")) for k in range(n)]
    sp = fits.BinTableHDU.from_columns(cols, name="SPECTRA")
    sp.header.update({"HDUCLASS": "OGIP", "HDUCLAS1": "XSPEC TABLE MODEL", "HDUCLAS2": "MODEL SPECTRA", "HDUVERS": "1.0.0"})
    fits.HDUList([prim, par, en, sp]).writeto(path, overwrite=True)


def components(A, C):
    """Principal components of the correlated part, scaled to unit prior: rows u_k with sum_k u_k u_k^T = A^T C A."""
    w, v = np.linalg.eigh(A.T @ C @ A)
    order = np.argsort(w)[::-1][:N_C]
    return (v[:, order] * np.sqrt(np.maximum(w[order], 0.0))).T


def build(product: Path, obsid: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = PB.read(product / f"{obsid}_he_bkg.pha")
    with fits.open(product / f"{obsid}_he_bkg.pha") as h:
        A, C = np.asarray(h["NUISANCE"].data["SHAPE"], float), np.asarray(h["NUISCOV"].data, float)
        rest = np.asarray(h[1].data["REST_ERR"], float)
    T, b = p["exposure"], p["background"] / p["exposure"]                     # s, counts / s per channel
    u = components(A, C)
    rng = np.random.default_rng(1456)
    a_true, e = rng.normal(size=N_C), rng.normal(size=len(b))
    fold = lambda index, norm: R.powerlaw(p["energy"], norm, index) @ p["response"]      # noqa: E731  counts / s per channel
    counts = rng.poisson(T * (b * (1 + a_true @ u + rest * e) + fold(*TRUE)))
    kev = D.pi_to_kev(np.asarray(D.SPEC_EDGES)).astype(float)

    def pha(name, **cols):
        hdu = PB._pha(None, b, T, HDUCLAS2="BKG", HDUCLAS3="RATE", BACKFILE="NONE", RESPFILE="NONE", extra_columns=[
            fits.Column("STAT_ERR", "E", "count/s", array=cols.get("stat", np.zeros(len(b)))), fits.Column("SYS_ERR", "E", array=cols.get("sys", np.zeros(len(b))))])
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(out / name, overwrite=True)
    pha("probe_bkg.pha", stat=rest * b)
    pha("probe_bkg_sys.pha", sys=rest)
    src = PB._pha(counts, None, T, HDUCLAS2="TOTAL", HDUCLAS3="COUNT", BACKFILE="probe_bkg.pha", RESPFILE="probe.rsp")
    fits.HDUList([fits.PrimaryHDU(), src]).writeto(out / "probe_src.pha", overwrite=True)
    R.write_rsp(out / "probe.rsp", p["energy"], p["response"])
    R.write_rsp(out / "probe_diag.rsp", kev, np.eye(len(b)))
    table_model(out / "probe_nui.mod", kev, u * b)

    # the emulation: XSPEC's standard weighting (variance from the data), background error from the file, unit priors
    def fit(var, shapes, prior=1.0):
        k = len(shapes)
        def res(x):
            r = (counts / T - b - fold(x[0], x[1]) - (x[2:] @ shapes if k else 0.0)) / np.sqrt(var)
            return np.concatenate([r, prior * x[2:]])
        f = least_squares(res, list(START) + [0.0] * k, x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
        return {"par": f.x.tolist(), "sigma": np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac))).tolist(), "stat": float(2 * f.cost)}
    stat = lambda var, a=None: float((((counts / T - b - fold(*TRUE) - (0.0 if a is None else a @ (u * b))) ** 2) / var).sum())   # noqa: E731
    v_data, v_file = counts / T ** 2, counts / T ** 2 + (rest * b) ** 2
    a1 = np.eye(N_C)[0]
    expected = {
        "product": str(product), "obsid": obsid, "exposure": T, "true": {"PhoIndex": TRUE[0], "norm": TRUE[1], "a": a_true.tolist()},
        "S1 statistic at the true power law, probe_bkg.pha": {"expected (STAT_ERR in the variance)": stat(v_file), "if not (data variance only)": stat(v_data)},
        "S1b the same with probe_bkg_sys.pha": {"if SYS_ERR of a background file is read as a fraction of its rate": stat(v_file), "if it is not read": stat(v_data)},
        "S2 fit of the power law alone, probe_bkg.pha": fit(v_file, np.zeros((0, len(b)))),
        "S3 table model loaded, all a = 0, bayes off: statistic at the true power law": stat(v_file),
        "S4 a01 = 1, others 0, at the true power law": {"bayes off": stat(v_file, a1), "bayes on, expected (adds a^2)": stat(v_file, a1) + 1.0,
                                                        "bayes on, if -2 ln of the normalised Gaussians": stat(v_file, a1) + 1.0 + N_C * float(np.log(2 * np.pi))},
        "S5 fit of the power law and the 11 amplitudes with priors": fit(v_file, u * b),
        "S5 the same without priors (for contrast)": fit(v_file, u * b, prior=0.0),
        "S8 weight model at the true power law, a = 0": {"variance = model + background (b + s) / T + STAT_ERR^2": stat((b + fold(*TRUE)) / T + (rest * b) ** 2),
                                                           "variance = folded model only s / T + STAT_ERR^2": stat(np.maximum(fold(*TRUE), 1e-12) / T + (rest * b) ** 2)},
        "tolerance": {"statistic, relative": 1e-4, "parameter, in its stated error": 0.02, "stated error, relative": 0.01},
    }
    (out / "expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")
    amp = "\n".join(f"bayes nui:{k + 2} gauss 0.0 1.0" for k in range(N_C))
    rec_all = " ".join(f"nui:{k + 2}" for k in range(N_C))
    (out / "probe.xcm").write_text(f"""log probe.log
version
query yes
statistic chi
method leven 200 1e-6
set out [open probe_results.txt w]
proc rec {{out label pars}} {{
    tclout stat; puts $out "$label stat $xspec_tclout"
    foreach q $pars {{
        tclout param $q; set v [lindex $xspec_tclout 0]
        tclout sigma $q; puts $out "$label par $q $v sigma $xspec_tclout"
    }}
    flush $out
}}
data 1:1 probe_src.pha
show files
model powerlaw & {TRUE[0]} & {TRUE[1]}
rec $out S1 {{}}
backgrnd 1 probe_bkg_sys.pha
rec $out S1b {{}}
backgrnd 1 probe_bkg.pha
newpar 1 {START[0]}
newpar 2 {START[1]}
fit
rec $out S2 {{1 2}}
response 2:1 probe_diag.rsp
model 2:nui atable{{probe_nui.mod}} & /*
show parameters
newpar nui:1 0.0 -1
newpar nui:{N_C + 2} 1.0 -1
newpar 1 {TRUE[0]}
newpar 2 {TRUE[1]}
rec $out S3 {{}}
newpar nui:2 1.0
rec $out S4off {{}}
bayes on
{amp}
show parameters
rec $out S4on {{}}
newpar nui:2 0.0
newpar 1 {START[0]}
newpar 2 {START[1]}
fit
fit
rec $out S5 {{1 2 {rec_all}}}
error 1.0 1 2
tclout error 1; puts $out "S6 error 1 $xspec_tclout"
tclout error 2; puts $out "S6 error 2 $xspec_tclout"
bayes off
newpar 1 {TRUE[0]}
newpar 2 {TRUE[1]}
foreach k {{{" ".join(str(k + 2) for k in range(N_C))}}} {{ newpar nui:$k 0.0 }}
weight model
rec $out S8 {{}}
close $out
log none
exit
""", encoding="utf-8", newline="\n")
    print("written", out, "counts per channel", int(counts.min()), "to", int(counts.max()), "exposure", round(T))


def read(out: Path) -> None:
    exp = json.loads((out / "expected.json").read_text(encoding="utf-8"))
    for line in (out / "probe_results.txt").read_text().splitlines():
        print(line)
    print(json.dumps({k: v for k, v in exp.items() if k.startswith("S")}, indent=1)[:6000])


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        read(Path(sys.argv[2]))
    else:
        build(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
