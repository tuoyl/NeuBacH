"""One session of real XSPEC against the emulation, on products as card 0056 writes them (readings 3 and 4 of the card).

    python -I scripts/harness/xspec_session.py build docs/experiments/0056-xspec-session.json <out dir>
    python -I scripts/harness/xspec_session.py read  docs/experiments/0056-xspec-session.json <out dir> <verdict.json>

``build`` copies the files of the listed products that XSPEC needs, writes the spectra to fit and one script
(session.xcm), and fits every spectrum with the emulation (expected.json). The script, for every spectrum, runs the
lines of the product's own <ObsID>_he_xspec.xcm as they were delivered (for an injected spectrum with the name of the
file of counts replaced in the data line, nothing else), then gives the model of the source and fits; it writes
session_results.txt. At the end the Crab product's script is called with @, as a user does. ``read`` compares the two
by the tolerances of the list.
Tcl in the script is kept to set, puts, lindex, open and close: in XSPEC 12.14.1 a proc and `flush` each ended a
script without a message (probes of 2026-12-11 on synthetic files, docs/server.md).

The second session (mentor review 15, a condition of adoption): XSPEC as a user runs it.

    python -I scripts/harness/xspec_session.py build2 <list.json> <out dir>
    python -I scripts/harness/xspec_session.py read2  <list.json> <out dir> <verdict.json>

One script per spectrum (<label>.xcm, run on its own): the lines of the delivered script and nothing else of
XSPEC's settings (no method, no query), the model of the source started away from the injected values (the list's
"start"), one `fit`; the results go to <label>.txt. The expected values are those of the scorecard's instrument,
neubach.products.xspec.fit_full, from the same start. A spectrum without a result counts as outside the tolerance.
The list has "groups", each with its seed and items, so that the draws are those of the first session.

The spectra: for a blank-sky product the observed counts plus a Poisson draw of an injected source (the spectra and
fluxes of the scorecard's injection, 1 mCrab as there; the seed is in the list); for the Crab product the observed
counts. The fit: XSPEC's powerlaw (PhoIndex, norm) or cutoffpl (PhoIndex frozen at the injected index, HighECut,
norm) plus the 11 amplitudes of the product's table model with their priors, started at the injected values. The
emulation reads the error of the background from the files XSPEC reads (neubach.products.xspec.view) and weights by
the variance of the data, as XSPEC's standard weighting does (probed, scripts/harness/xspec_probe.py).

Judged (the list's tolerance): every fitted parameter (source and amplitudes) within 0.1 of its stated error and every
stated error within 5 %. Reported besides: the statistic at the start (XSPEC's includes the constant of the priors,
11 ln 2 pi), the source parameters alone, and whether a call of the product's script with @ gives the same statistic.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import least_squares

from neubach.eval import scorecard as SC
from neubach.eval import source as SRC
from neubach.products import background as PB
from neubach.products import response as R
from neubach.products import xspec as XS

GL_X, GL_W = np.polynomial.legendre.leggauss(16)


def cutoffpl(edges: np.ndarray, norm: float, index: float, fold: float) -> np.ndarray:
    """Photons / cm2 / s per bin of norm E^-index exp(-E / fold): XSPEC's cutoffpl, integrated per bin."""
    lo, hi = edges[:-1, None], edges[1:, None]
    e = 0.5 * (hi + lo) + 0.5 * (hi - lo) * GL_X
    return norm * (0.5 * (hi - lo) * GL_W * e ** -index * np.exp(-e / fold)).sum(axis=1)


def spectra_of(item: dict, p: dict, rng) -> list[dict]:
    """The spectra of an item: label, counts, XSPEC's model line, the folded model of the free parameters, the start."""
    band = SC.BANDS["26-100"]
    if not item.get("inject"):
        fold = lambda x: R.powerlaw(p["energy"], x[1], x[0]) @ p["response"]                     # noqa: E731
        start = [SRC.CANONICAL[1], SRC.CANONICAL[0]]
        return [{"label": item["label"], "counts": p["observed"], "model": f"model powerlaw & {start[0]} & {start[1]}", "free": [1, 2], "fold": fold, "start": start}]
    crab = 1e-3 * p["exposure"] * (R.powerlaw(p["energy"], *SRC.CANONICAL) @ p["response"])[band].sum()
    out = []
    for k, (name, flux) in enumerate(item["inject"]):
        index, efold = SC.INJECTION_SPECTRA[name]
        f = R.powerlaw(p["energy"], 1.0, index)
        u = (f if efold is None else f * np.exp(-np.sqrt(p["energy"][1:] * p["energy"][:-1]) / efold)) @ p["response"]     # the scorecard's injected spectrum
        counts = p["observed"] + rng.poisson(flux * crab * u / u[band].sum())
        if efold is None:
            fold = lambda x: R.powerlaw(p["energy"], x[1], x[0]) @ p["response"]                 # noqa: E731
            norm = flux * crab / (p["exposure"] * fold([index, 1.0])[band].sum())
            start, model, free = [index, norm], f"model powerlaw & {index} & {norm:.6g}", [1, 2]
        else:
            fold = lambda x, index=index: cutoffpl(p["energy"], x[1], index, x[0]) @ p["response"]   # noqa: E731
            norm = flux * crab / (p["exposure"] * fold([efold, 1.0])[band].sum())
            start, model, free = [efold, norm], f"model cutoffpl & {index} -1 & {efold} & {norm:.6g}", [2, 3]
        start = [float(f"{s:.6g}") for s in start]                                          # the digits the script gives XSPEC
        out.append({"label": f"{item['label']}.{k + 1}", "counts": counts, "model": model, "free": free, "fold": fold, "start": start, "what": f"{name} {flux} mCrab"})
    return out


def emulate(counts, p, view, fold, start) -> dict:
    """XSPEC's fit: variance = counts + (error of the background file)^2, the amplitudes with unit priors."""
    T, k = p["exposure"], len(view["shapes"])
    sd = np.sqrt(np.maximum(counts, 1.0) + view["error"] ** 2)

    def res(x):
        return np.concatenate([(counts - p["background"] - T * fold(x[:2]) - x[2:] @ view["shapes"]) / sd, x[2:]])
    x0 = np.array(list(start) + [0.0] * k)
    f = least_squares(res, x0, x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return {"par": f.x.tolist(), "sigma": np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac))).tolist(), "stat": float(2 * f.cost),
            "stat at the start": float((res(x0) ** 2).sum())}


def build(listing: dict, out: Path) -> None:
    out.mkdir(parents=True)
    rng = np.random.default_rng(listing["seed"])
    amplitudes = [f"{XS.MODEL_NAME}:{k + 2}" for k in range(XS.N_COMPONENTS)]
    lines = ["log session.log", "version", "query yes", "method leven 200 1e-6", "set out [open session_results.txt w]", "close $out"]
    expected, called = {}, None
    for item in listing["items"]:
        d, o = Path(item["product"]), item["obsid"]
        f = XS.names(d, o)
        for path in (d / f"{o}_he_bkg.pha", d / f"{o}_he.rsp", f["bkg"], f["mod"], f["xcm"]):
            shutil.copy(path, out / path.name)
        if not (out / f["diag"].name).exists():
            shutil.copy(f["diag"], out / f["diag"].name)
        p, view = PB.read(d / f"{o}_he_bkg.pha"), XS.view(d / f"{o}_he_bkg.pha")
        product_lines = [x for x in f["xcm"].read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
        for s in spectra_of(item, p, rng):
            name = f"{s['label']}.pha" if item.get("inject") else f"{o}_he_src.pha"
            with fits.open(d / f"{o}_he_src.pha") as h:                      # the product's file, for an injection with the counts replaced
                h["SPECTRUM"].data["COUNTS"][:] = s["counts"]
                h.writeto(out / name)
            assert sum(f"{o}_he_src.pha" in x for x in product_lines) == 1
            mine = [x.replace(f"{o}_he_src.pha", name) for x in product_lines]
            e = emulate(np.asarray(s["counts"], float), p, view, s["fold"], s["start"])
            expected[s["label"]] = e | {"obsid": o, "what": s.get("what", "observed counts"), "flags": p["flags"], "free": s["free"]}
            record = lambda label: ["tclout stat", f'puts $out "{label} stat $xspec_tclout"']      # noqa: E731
            lines += ["data none", "model clear", "bayes off"] + mine + [s["model"], "set out [open session_results.txt a]"] + record(f"{s['label']} start")
            lines += ["fit", "fit"] + record(s["label"])
            for q in list(s["free"]) + amplitudes:
                lines += [f"tclout param {q}", "set v [lindex $xspec_tclout 0]", f"tclout sigma {q}", f'puts $out "{s["label"]} par {q} $v sigma $xspec_tclout"']
            lines += ["close $out"]
            if not item.get("inject"):
                called = (o, s)
    if called:                                                           # last: the product's script called with @, as a user does
        o, s = called
        lines += ["data none", "model clear", "bayes off", f"@{o}_he_xspec.xcm", s["model"], "tclout stat", "set out [open session_results.txt a]",
                  f'puts $out "called {s["label"]} start stat $xspec_tclout"', "close $out"]
    lines += ["log none", "exit"]
    (out / "session.xcm").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (out / "expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")
    print("written", out, len(expected), "spectra,", len(list(out.iterdir())), "files")


def read(listing: dict, out: Path, verdict: Path) -> None:
    exp, tol = json.loads((out / "expected.json").read_text(encoding="utf-8")), listing["tolerance"]
    stat, par = {}, {}
    for line in (out / "session_results.txt").read_text().splitlines():
        w = line.split()
        if w[1] == "par":
            par.setdefault(w[0], []).append((float(w[3]), float(w[5])))
        elif "stat" in w:
            stat[" ".join(w[:w.index("stat")])] = float(w[w.index("stat") + 1])
    prior = XS.N_COMPONENTS * float(np.log(2 * np.pi))
    rows = {}
    for label, e in exp.items():
        if label not in par or len(par[label]) != len(e["par"]):
            rows[label] = {"missing": True}
            continue
        x, sg, ex = np.array(par[label]), np.array(e["sigma"]), np.array(e["par"])
        rows[label] = {"obsid": e["obsid"], "what": e["what"], "flagged": bool(e["flags"]),
                       "parameters, largest difference in the stated error": float(np.abs((x[:, 0] - ex) / sg).max()),
                       "stated errors, largest relative difference": float(np.abs(x[:, 1] / sg - 1).max()),
                       "source parameters, difference in the stated error": np.abs((x[:2, 0] - ex[:2]) / sg[:2]).tolist(),
                       "source parameters, relative difference of the stated error": np.abs(x[:2, 1] / sg[:2] - 1).tolist(),
                       "source parameters (XSPEC)": x[:2, 0].tolist(), "their stated errors (XSPEC)": x[:2, 1].tolist(),
                       "statistic at the start, XSPEC minus the emulation minus the priors' constant": stat.get(f"{label} start", float("nan")) - e["stat at the start"] - prior,
                       "statistic of the fit, the same": stat.get(label, float("nan")) - e["stat"] - prior}
    done = [r for r in rows.values() if not r.get("missing")]
    worst_par = max((r["parameters, largest difference in the stated error"] for r in done), default=float("nan"))
    worst_err = max((r["stated errors, largest relative difference"] for r in done), default=float("nan"))
    called = {k[len("called "):-len(" start")]: x for k, x in stat.items() if k.startswith("called ")}
    v = {"xspec": "12.14.1 of the deployment (hxmtsoft v2.07 environment)", "spectra": len(exp), "read": len(done), "missing": [k for k, r in rows.items() if r.get("missing")],
         "reading 3: parameters, largest difference in the stated error": worst_par, "reading 3 passes": bool(len(done) == len(exp) and worst_par <= tol["parameter, in its stated error"]),
         "reading 4: stated errors, largest relative difference": worst_err, "reading 4 passes": bool(len(done) == len(exp) and worst_err <= tol["stated error, relative"]),
         "the product's script called with @: statistic at the start minus that of the same lines run in the session": {k: x - stat[f"{k} start"] for k, x in called.items() if f"{k} start" in stat} or None,
         "tolerance": tol, "per spectrum": rows}
    verdict.parent.mkdir(parents=True, exist_ok=True)
    verdict.write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps({k: x for k, x in v.items() if k != "per spectrum"}, indent=1))


def build2(listing: dict, out: Path) -> None:
    out.mkdir(parents=True)
    amplitudes = [f"{XS.MODEL_NAME}:{k + 2}" for k in range(XS.N_COMPONENTS)]
    away, expected, labels = listing["start"], {}, []
    for group in listing["groups"]:
        rng = np.random.default_rng(group["seed"])
        for item in group["items"]:
            d, o = Path(item["product"]), item["obsid"]
            f = XS.names(d, o)
            for path in (d / f"{o}_he_bkg.pha", d / f"{o}_he.rsp", f["bkg"], f["mod"], f["xcm"]):
                shutil.copy(path, out / path.name)
            if not (out / f["diag"].name).exists():
                shutil.copy(f["diag"], out / f["diag"].name)
            p, view = PB.read(d / f"{o}_he_bkg.pha"), XS.view(d / f"{o}_he_bkg.pha")
            product_lines = [x for x in f["xcm"].read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
            for s in spectra_of(item, p, rng):
                name = f"{s['label']}.pha" if item.get("inject") else f"{o}_he_src.pha"
                with fits.open(d / f"{o}_he_src.pha") as h:
                    h["SPECTRUM"].data["COUNTS"][:] = s["counts"]
                    h.writeto(out / name)
                assert sum(f"{o}_he_src.pha" in x for x in product_lines) == 1
                mine = [x.replace(f"{o}_he_src.pha", name) for x in product_lines]
                cut = s["model"].startswith("model cutoffpl")
                start = [s["start"][0] * away["folding energy, factor"] if cut else s["start"][0] + away["photon index, added"], s["start"][1] * away["norm, factor"]]
                start = [float(f"{x:.6g}") for x in start]
                model = f"model cutoffpl & {s['model'].split('&')[1].strip()} & {start[0]} & {start[1]}" if cut else f"model powerlaw & {start[0]} & {start[1]}"
                counts = np.asarray(s["counts"], float)
                e = XS.fit_full(counts, p["background"], lambda x, fold=s["fold"]: p["exposure"] * fold(x), start, view["error"], view["shapes"])
                expected[s["label"]] = {"par": list(e["x"]) + list(e["amplitudes"]), "sigma": list(e["error"]) + list(e["amplitude_error"]), "stat": e["statistic"],
                                        "obsid": o, "what": s.get("what", "observed counts"), "flags": p["flags"], "free": s["free"], "start": start}
                lines = mine + [model, "fit", f"set out [open {s['label']}.txt w]", "tclout stat", f'puts $out "{s["label"]} stat $xspec_tclout"']
                for q in list(s["free"]) + amplitudes:
                    lines += [f"tclout param {q}", "set v [lindex $xspec_tclout 0]", f"tclout sigma {q}", f'puts $out "{s["label"]} par {q} $v sigma $xspec_tclout"']
                lines += ["close $out", "exit"]
                (out / f"{s['label']}.xcm").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
                labels.append(s["label"])
    (out / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8", newline="\n")
    (out / "expected.json").write_text(json.dumps(expected, indent=1, default=float), encoding="utf-8")
    print("written", out, len(expected), "spectra,", len(list(out.iterdir())), "files")


def read2(listing: dict, out: Path, verdict: Path) -> None:
    exp, tol = json.loads((out / "expected.json").read_text(encoding="utf-8")), listing["tolerance"]
    rows = {}
    for label, e in exp.items():
        f, par, stat = out / f"{label}.txt", [], None
        for line in (f.read_text().splitlines() if f.exists() else []):
            w = line.split()
            if len(w) > 5 and w[1] == "par":
                par.append((float(w[3]), float(w[5])))
            elif len(w) > 2 and w[1] == "stat":
                stat = float(w[2])
        if len(par) != len(e["par"]):
            rows[label] = {"missing": True, "obsid": e["obsid"], "what": e["what"]}
            continue
        x, sg, ex = np.array(par), np.array(e["sigma"]), np.array(e["par"])
        rows[label] = {"obsid": e["obsid"], "what": e["what"], "flagged": bool(e["flags"]), "start": e["start"],
                       "parameters, largest difference in the stated error": float(np.abs((x[:, 0] - ex) / sg).max()),
                       "stated errors, largest relative difference": float(np.abs(x[:, 1] / sg - 1).max()),
                       "source parameters, difference in the stated error": np.abs((x[:2, 0] - ex[:2]) / sg[:2]).tolist(),
                       "source parameters, relative difference of the stated error": np.abs(x[:2, 1] / sg[:2] - 1).tolist(),
                       "source parameters (XSPEC)": x[:2, 0].tolist(), "their stated errors (XSPEC)": x[:2, 1].tolist(),
                       "XSPEC's fit statistic minus the priors' constant minus the instrument's statistic": None if stat is None else stat - XS.PRIOR_CONSTANT - e["stat"]}
    done = [r for r in rows.values() if not r.get("missing")]
    worst_par = max((r["parameters, largest difference in the stated error"] for r in done), default=float("nan"))
    worst_err = max((r["stated errors, largest relative difference"] for r in done), default=float("nan"))
    v = {"xspec": "12.14.1 of the deployment (hxmtsoft v2.07 environment), only the lines of the delivered script (which set method leven 200 1e-6), one fit, start away from the injected values", "spectra": len(exp), "read": len(done),
         "missing": [k for k, r in rows.items() if r.get("missing")],
         "parameters, largest difference in the stated error": worst_par, "stated errors, largest relative difference": worst_err,
         "passes": bool(len(done) == len(exp) and worst_par <= tol["parameter, in its stated error"] and worst_err <= tol["stated error, relative"]),
         "outside the tolerance": [k for k, r in rows.items() if not r.get("missing") and (r["parameters, largest difference in the stated error"] > tol["parameter, in its stated error"]
                                                                                              or r["stated errors, largest relative difference"] > tol["stated error, relative"])],
         "tolerance": tol, "per spectrum": rows}
    verdict.parent.mkdir(parents=True, exist_ok=True)
    verdict.write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps({k: x for k, x in v.items() if k != "per spectrum"}, indent=1))


if __name__ == "__main__":
    listing = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    {"build": build, "build2": build2}[sys.argv[1]](listing, Path(sys.argv[3])) if sys.argv[1].startswith("build") else {"read": read, "read2": read2}[sys.argv[1]](listing, Path(sys.argv[3]), Path(sys.argv[4]))
