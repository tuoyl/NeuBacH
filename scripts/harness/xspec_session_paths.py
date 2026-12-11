"""Real XSPEC on user paths the first two sessions did not take (backlog X1, the skeptic's list for card 0056).

    python -I scripts/harness/xspec_session_paths.py build <list.json> <out dir>
    python -I scripts/harness/xspec_session_paths.py read  <list.json> <out dir> <verdict.json>

Every case runs the lines of the delivered script, then its own lines, one XSPEC run per case (<label>.xcm -> <label>.txt):
  error    after the fit, `error 1.0` on the source's free parameters (XSPEC's delta-statistic interval, not tclout sigma);
           expected: the interval where the profiled statistic (chi-square plus the squared amplitudes) rises by 1
  ignore   `ignore 1:1-6` before the fit; expected: the instrument's fit on the remaining channels
  three    a cut-off power law with the photon index free as well (three source parameters)
  level    the two-parameter fit on a product written with --tie level (10 shapes; the 11th component is null)
Expected values: neubach.products.xspec (the scorecard's instrument). Not covered here: grouped spectra, joint fits
with other instruments (the script's fixed data group and source numbers), other versions of XSPEC.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import brentq, least_squares

sys.path.insert(0, str(Path(__file__).parent))
import xspec_session as XSS                                                      # noqa: E402
from neubach.products import background as PB                                    # noqa: E402
from neubach.products import xspec as XS                                         # noqa: E402

IGNORE = 6                                                                       # channels 1 to 6 of 39


def interval(o, b, model, best, error, shapes, j, rise=1.0):
    """Where the statistic, minimised over everything but parameter j, is `rise` above its minimum."""
    sd, n = np.sqrt(np.maximum(o, 1.0) + error ** 2), len(best["x"])
    rest = [k for k in range(n) if k != j]

    def above(v):
        def res(y):
            x = np.empty(n); x[j] = v; x[rest] = y[:n - 1]
            return np.concatenate([(o - b - model(x) - y[n - 1:] @ shapes) / sd, y[n - 1:]])
        y0 = np.concatenate([np.asarray(best["x"])[rest], best["amplitudes"]])
        f = least_squares(res, y0, x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
        return 2 * f.cost - best["statistic"] - rise
    x, s = best["x"][j], best["error"][j]
    return [brentq(above, x - 4 * s, x, xtol=1e-9 * s), brentq(above, x, x + 4 * s, xtol=1e-9 * s)]


def build(listing: dict, out: Path) -> None:
    out.mkdir(parents=True)
    away, expected, labels = listing["start"], {}, []
    amplitudes = [f"{XS.MODEL_NAME}:{k + 2}" for k in range(XS.N_COMPONENTS)]
    for group in listing["groups"]:
        rng = np.random.default_rng(group["seed"])
        d, o = Path(group["product"]), group["obsid"]
        f = XS.names(d, o)
        tag, rsp = group["tag"], Path(group.get("response_from", d))             # a scorecard's level-tied product has no response of its own
        for path in (d / f"{o}_he_bkg.pha", rsp / f"{o}_he.rsp", f["bkg"], f["mod"], f["xcm"], f["diag"]):
            shutil.copy(path, out / path.name)
        p, view = PB.read(d / f"{o}_he_bkg.pha"), XS.view(d / f"{o}_he_bkg.pha")
        if "response_from" in group:
            other = PB.read(rsp / f"{o}_he_bkg.pha")
            p["energy"], p["response"] = other["energy"], other["response"]
        product_lines = [x for x in f["xcm"].read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
        if "response_from" in group:
            product_lines.append(f"response 1:1 {o}_he.rsp")
        spectra = XSS.spectra_of({"label": group["label"], "inject": group["inject"]}, p, rng)
        for s in spectra:
            name = f"{s['label']}.pha"
            with fits.open(d / f"{o}_he_src.pha") as h:
                h["SPECTRUM"].data["COUNTS"][:] = s["counts"]
                h.writeto(out / name)
            mine = [x.replace(f"{o}_he_src.pha", name) for x in product_lines]
            cut = s["model"].startswith("model cutoffpl")
            index = float(s["model"].split("&")[1].split()[0]) if cut else None
            for case in group["cases"]:
                if case == "three" and not cut:
                    continue
                label, counts = f"{s['label']}.{case}", np.asarray(s["counts"], float)
                keep = slice(IGNORE, None) if case == "ignore" else slice(None)
                if case == "three":
                    start = [index + away["photon index, added"], s["start"][0] * away["folding energy, factor"], s["start"][1] * away["norm, factor"]]
                    fold = lambda x: XSS.cutoffpl(p["energy"], x[2], x[0], x[1]) @ p["response"]          # noqa: E731
                    free, model = [1, 2, 3], "model cutoffpl & {} & {} & {}"
                else:
                    start = [s["start"][0] * away["folding energy, factor"] if cut else s["start"][0] + away["photon index, added"], s["start"][1] * away["norm, factor"]]
                    fold, free = s["fold"], s["free"]
                    model = f"model cutoffpl & {index} -1 & {{}} & {{}}" if cut else "model powerlaw & {} & {}"
                start = [float(f"{x:.6g}") for x in start]
                src = lambda x, fold=fold, keep=keep: p["exposure"] * fold(x)[keep]                       # noqa: E731
                e = XS.fit_full(counts[keep], p["background"][keep], src, start, view["error"][keep], view["shapes"][:, keep])
                exp = {"par": list(e["x"]) + list(e["amplitudes"]), "sigma": list(e["error"]) + list(e["amplitude_error"]), "stat": e["statistic"],
                       "case": case, "what": s["what"], "obsid": o, "product": tag or "default", "start": start, "free": free}
                lines = mine + ([f"ignore 1:1-{IGNORE}"] if case == "ignore" else []) + [model.format(*start), "fit", f"set out [open {label}.txt w]"]
                for q in list(free) + amplitudes:
                    lines += [f"tclout param {q}", "set v [lindex $xspec_tclout 0]", f"tclout sigma {q}", f'puts $out "{label} par {q} $v sigma $xspec_tclout"']
                if case == "error":
                    exp["interval"] = [interval(counts, p["background"], src, e, view["error"], view["shapes"], j) for j in range(len(free))]
                    lines += ["query yes", "error 1.0 " + " ".join(str(q) for q in free)]
                    for q in free:
                        lines += [f"tclout error {q}", f'puts $out "{label} err {q} $xspec_tclout"']
                lines += ["tclout stat", f'puts $out "{label} stat $xspec_tclout"', "close $out", "exit"]
                (out / f"{label}.xcm").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
                expected[label] = exp
                labels.append(label)
    (out / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8", newline="\n")
    (out / "expected.json").write_text(json.dumps(expected, indent=1, default=float), encoding="utf-8")
    print("written", out, len(expected), "cases,", len(list(out.iterdir())), "files")


def read(listing: dict, out: Path, verdict: Path) -> None:
    exp, tol, rows = json.loads((out / "expected.json").read_text(encoding="utf-8")), listing["tolerance"], {}
    for label, e in exp.items():
        f, par, err = out / f"{label}.txt", [], []
        for line in (f.read_text().splitlines() if f.exists() else []):
            w = line.split()
            if len(w) > 5 and w[1] == "par":
                par.append((float(w[3]), float(w[5])))
            elif len(w) > 4 and w[1] == "err":
                err.append((float(w[3]), float(w[4]), " ".join(w[5:])))
        if len(par) != len(e["par"]) or (e["case"] == "error" and len(err) != len(e["free"])):
            rows[label] = {"missing": True, "case": e["case"], "what": e["what"]}
            continue
        x, sg, ex = np.array(par), np.array(e["sigma"]), np.array(e["par"])
        r = {"case": e["case"], "what": e["what"], "product": e["product"],
             "parameters, largest difference in the stated error": float(np.abs((x[:, 0] - ex) / sg).max()),
             "stated errors, largest relative difference": float(np.abs(x[:, 1] / sg - 1).max())}
        ok = r["parameters, largest difference in the stated error"] <= tol["parameter, in its stated error"] and r["stated errors, largest relative difference"] <= tol["stated error, relative"]
        if e["case"] == "error":
            got, want = np.array([[a, b] for a, b, _ in err]), np.array(e["interval"])
            r["error command: bounds, largest difference over the half width"] = float(np.abs((got - want) / (0.5 * (want[:, 1] - want[:, 0]))[:, None]).max())
            r["error command: XSPEC's flags"] = [c for _, _, c in err]
            r["half width of the interval over the stated error"] = ((want[:, 1] - want[:, 0]) / 2 / sg[:len(want)]).tolist()
            ok = ok and r["error command: bounds, largest difference over the half width"] <= tol["error interval, of its half width"]
        r["within the tolerance"] = bool(ok)
        rows[label] = r
    v = {"cases": len(exp), "read": sum(not r.get("missing") for r in rows.values()), "missing": [k for k, r in rows.items() if r.get("missing")],
         "outside the tolerance": [k for k, r in rows.items() if not r.get("missing") and not r["within the tolerance"]],
         "passes": all(r.get("within the tolerance", False) for r in rows.values()), "tolerance": tol, "per case": rows}
    verdict.write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps({k: x for k, x in v.items() if k != "per case"}, indent=1))
    for k, r in rows.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items() if a not in ("what", "product")})


if __name__ == "__main__":
    listing = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    build(listing, Path(sys.argv[3])) if sys.argv[1] == "build" else read(listing, Path(sys.argv[3]), Path(sys.argv[4]))
