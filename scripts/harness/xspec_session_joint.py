"""Fourth session of real XSPEC (docs/experiments/0056-xspec-session-4.json): a grouped spectrum, and HE together with
other data groups. The list was committed before this script.

    python -I scripts/harness/xspec_session_joint.py build <list.json> <out dir>
    python -I scripts/harness/xspec_session_joint.py read  <list.json> <out dir> <verdict.json>

  grouped  a GROUPING column in a copy of the source spectrum (channels 22-39 in threes); expected: the instrument's fit
           on the grouped channels (counts, background and the 11 shapes summed, the independent error in quadrature)
  after    the delivered script, then a second data group (another HE observation with an injected source, its plain
           background file and response, its own untied parameters); expected: the single fit of the first observation
  before   another spectrum loaded as data 1:1, then the delivered script; recorded: what XSPEC holds afterwards
  two_he   the delivered scripts of two observations one after the other; recorded likewise
  tied     (list of the fifth session) the delivered script, then a second HE observation with the same injected source as
           data group 2 (background <ObsID>_he_bkg_xspec.pha without the table model), source parameters tied, a free
           constant on group 2; expected: the instrument's fit on the concatenated channels, shapes zero on group 2;
           the statistic is compared (XSPEC's minus 11 ln 2 pi)
The recorded cases have no tolerance: the list states what is expected from reading the script.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
import xspec_session as XSS                                                      # noqa: E402
from neubach.products import background as PB                                    # noqa: E402
from neubach.products import xspec as XS                                         # noqa: E402

FIRST_GROUPED, WIDTH = 21, 3                                                     # channels 22 to 39 (0-based 21..38) in threes


def grouping(n: int):
    flag = np.ones(n, int)
    flag[FIRST_GROUPED:] = np.where((np.arange(n - FIRST_GROUPED) % WIDTH) == 0, 1, -1)
    start = np.flatnonzero(flag == 1)
    g = np.zeros((len(start), n))
    for i, a in enumerate(start):
        g[i, a:(start[i + 1] if i + 1 < len(start) else n)] = 1.0
    return flag, g


def second_of(d: Path, o: str) -> str:
    for f in sorted(d.glob("*_he_check.json")):
        k = f.name.split("_he_check")[0]
        if k > o and not json.loads(f.read_text(encoding="utf-8")).get("flags"):
            return k
    raise SystemExit("no second unflagged observation")


def record(label: str) -> list[str]:
    return [f"set out [open {label}.txt w]", "tclout datasets", f'puts $out "{label} info datasets $xspec_tclout"',
            "tclout filename 1", f'puts $out "{label} info filename1 $xspec_tclout"', "tclout backgrnd 1", f'puts $out "{label} info backgrnd1 $xspec_tclout"',
            "show all", "close $out", "exit"]


def build(listing: dict, out: Path) -> None:
    out.mkdir(parents=True)
    away, expected, labels = listing["start"], {}, []
    amplitudes = [f"{XS.MODEL_NAME}:{k + 2}" for k in range(XS.N_COMPONENTS)]
    for group in listing["groups"]:
        rng = np.random.default_rng(group["seed"])
        d, o = Path(group["product"]), group["obsid"]
        o2 = second_of(d, o)
        f, f2 = XS.names(d, o), XS.names(d, o2)
        for path in (d / f"{o}_he_bkg.pha", d / f"{o}_he.rsp", f["bkg"], f["mod"], f["xcm"], f["diag"],
                     d / f"{o2}_he_bkg.pha", d / f"{o2}_he.rsp", d / f"{o2}_he_src.pha", f2["bkg"], f2["mod"], f2["xcm"]):
            shutil.copy(path, out / path.name)
        p, view, p2 = PB.read(d / f"{o}_he_bkg.pha"), XS.view(d / f"{o}_he_bkg.pha"), PB.read(d / f"{o2}_he_bkg.pha")
        view2 = XS.view(d / f"{o2}_he_bkg.pha")
        lines_of = lambda x: [q for q in x.read_text(encoding="utf-8").splitlines() if q.strip() and not q.startswith("#")]      # noqa: E731
        product_lines, second_lines = lines_of(f["xcm"]), lines_of(f2["xcm"])
        spectra = XSS.spectra_of({"label": group["label"], "inject": group["inject"]}, p, rng)
        others = XSS.spectra_of({"label": group["label"] + "b", "inject": group["inject"]}, p2, rng)
        flag, g = grouping(len(p["background"]))
        for k, (s, s2) in enumerate(zip(spectra, others)):
            name, name2, named = f"{s['label']}.pha", f"{s2['label']}.pha", f"{s['label']}.grouped.pha"
            for src, counts, target, col in ((o, s["counts"], name, None), (o2, s2["counts"], name2, None), (o, s["counts"], named, flag)):
                with fits.open(d / f"{src}_he_src.pha") as h:
                    h["SPECTRUM"].data["COUNTS"][:] = counts
                    if col is not None:
                        t = h["SPECTRUM"]
                        new = fits.BinTableHDU.from_columns(t.columns + fits.ColDefs([fits.Column(name="GROUPING", format="I", array=col)]), header=t.header, name="SPECTRUM")
                        new.header.remove("GROUPING", ignore_missing=True)        # the keyword GROUPING = 0 would stand against the column
                        h["SPECTRUM"] = new
                    h.writeto(out / target)
            mine = [x.replace(f"{o}_he_src.pha", name) for x in product_lines]
            cut = s["model"].startswith("model cutoffpl")
            index = float(s["model"].split("&")[1].split()[0]) if cut else None
            start = [s["start"][0] * away["folding energy, factor"] if cut else s["start"][0] + away["photon index, added"], s["start"][1] * away["norm, factor"]]
            start = [float(f"{x:.6g}") for x in start]
            one = f"model cutoffpl & {index} -1 & {{}} & {{}}" if cut else "model powerlaw & {} & {}"
            two = (f"model cutoffpl & {index} -1 & {{}} & {{}} & {index} -1 & {s2['start'][0]} & {s2['start'][1]}" if cut
                   else f"model powerlaw & {{}} & {{}} & {s2['start'][0]} & {s2['start'][1]}")
            src_model = lambda x: p["exposure"] * s["fold"](x)                                            # noqa: E731
            for case in group["cases"]:
                label, counts = f"{s['label']}.{case}", np.asarray(s["counts"], float)
                if case in ("before", "two_he"):
                    if k:
                        continue                                                 # the recorded cases once per group
                    if case == "before":
                        lines, expect = [f"data 1:1 {name2}"] + mine + record(label), {"datasets": "1", "filename1": name}
                    else:
                        lines, expect = mine + second_lines + record(label), {"datasets": "1", "filename1": f"{o2}_he_src.pha"}
                    expected[label] = {"case": case, "record": True, "expected by reading the script": expect, "what": s["what"]}
                elif case == "tied":
                    c0 = float(away["constant"])
                    both = lambda x: np.concatenate([p["exposure"] * s["fold"](x[:2]), x[2] * p2["exposure"] * s2["fold"](x[:2])])      # noqa: E731
                    e = XS.fit_full(np.concatenate([counts, np.asarray(s2["counts"], float)]), np.concatenate([p["background"], p2["background"]]), both, start + [c0],
                                    np.concatenate([view["error"], view2["error"]]), np.hstack([view["shapes"], np.zeros_like(view2["shapes"])]))
                    free = [3, 4, 5] if cut else [2, 3, 4]
                    model = (f"model constant*cutoffpl & 1 -1 & {index} -1 & {start[0]} & {start[1]} & {c0} 0.01 & =2 & =3 & =4" if cut
                             else f"model constant*powerlaw & 1 -1 & {start[0]} & {start[1]} & {c0} 0.01 & =2 & =3")
                    lines = mine + [f"data 2:2 {name2}", f"backgrnd 2 {o2}_he_bkg_xspec.pha", f"response 1:2 {o2}_he.rsp", model, "fit", f"set out [open {label}.txt w]"]
                    for q in free + amplitudes:
                        lines += [f"tclout param {q}", "set v [lindex $xspec_tclout 0]", f"tclout sigma {q}", f'puts $out "{label} par {q} $v sigma $xspec_tclout"']
                    lines += ["tclout stat", f'puts $out "{label} stat $xspec_tclout"', "tclout datasets", f'puts $out "{label} info datasets $xspec_tclout"', "close $out", "exit"]
                    expected[label] = {"par": list(e["x"]) + list(e["amplitudes"]), "sigma": list(e["error"]) + list(e["amplitude_error"]), "stat": e["statistic"], "compare_stat": True,
                                       "case": case, "what": s["what"], "obsid": o, "second": o2, "start": start + [c0], "free": free}
                else:
                    if case == "grouped":
                        e = XS.fit_full(g @ counts, g @ p["background"], lambda x: g @ src_model(x), start, np.sqrt(g @ view["error"] ** 2), view["shapes"] @ g.T)
                        lines = [x.replace(name, named) for x in mine] + [one.format(*start)]
                    else:
                        e = XS.fit_full(counts, p["background"], src_model, start, view["error"], view["shapes"])
                        lines = mine + [f"data 2:2 {name2}", f"backgrnd 2 {o2}_he_bkg.pha", f"response 1:2 {o2}_he.rsp", two.format(*start)]
                    lines += ["fit", f"set out [open {label}.txt w]"]
                    for q in list(s["free"]) + amplitudes:
                        lines += [f"tclout param {q}", "set v [lindex $xspec_tclout 0]", f"tclout sigma {q}", f'puts $out "{label} par {q} $v sigma $xspec_tclout"']
                    lines += ["tclout stat", f'puts $out "{label} stat $xspec_tclout"', "tclout datasets", f'puts $out "{label} info datasets $xspec_tclout"', "close $out", "exit"]
                    expected[label] = {"par": list(e["x"]) + list(e["amplitudes"]), "sigma": list(e["error"]) + list(e["amplitude_error"]), "stat": e["statistic"],
                                       "case": case, "what": s["what"], "obsid": o, "second": o2, "start": start, "free": s["free"],
                                       "bins": int(g.shape[0]) if case == "grouped" else int(g.shape[1])}
                (out / f"{label}.xcm").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
                labels.append(label)
    (out / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8", newline="\n")
    (out / "expected.json").write_text(json.dumps(expected, indent=1, default=float), encoding="utf-8")
    print("written", out, len(expected), "cases,", len(list(out.iterdir())), "files")


def read(listing: dict, out: Path, verdict: Path) -> None:
    exp, tol, rows = json.loads((out / "expected.json").read_text(encoding="utf-8")), listing["tolerance"], {}
    for label, e in exp.items():
        f, par, info, stat = out / f"{label}.txt", [], {}, None
        for line in (f.read_text().splitlines() if f.exists() else []):
            w = line.split()
            if len(w) > 5 and w[1] == "par":
                par.append((float(w[3]), float(w[5])))
            elif len(w) > 2 and w[1] == "stat":
                stat = float(w[2])
            elif len(w) > 2 and w[1] == "info":
                info[w[2]] = " ".join(w[3:])
        if e.get("record"):
            want = e["expected by reading the script"]
            rows[label] = {"case": e["case"], "recorded": info, "expected by reading the script": want, "missing": not info,
                           "as expected": bool(info) and all(info.get(k, "").strip().split("/")[-1] == v for k, v in want.items())}     # XSPEC gives the full path
            continue
        if len(par) != len(e["par"]):
            rows[label] = {"missing": True, "case": e["case"], "what": e["what"]}
            continue
        x, sg, ex = np.array(par), np.array(e["sigma"]), np.array(e["par"])
        r = {"case": e["case"], "what": e["what"], "datasets": info.get("datasets"),
             "parameters, largest difference in the stated error": float(np.abs((x[:, 0] - ex) / sg).max()),
             "stated errors, largest relative difference": float(np.abs(x[:, 1] / sg - 1).max())}
        r["within the tolerance"] = bool(r["parameters, largest difference in the stated error"] <= tol["parameter, in its stated error"]
                                         and r["stated errors, largest relative difference"] <= tol["stated error, relative"])
        if e.get("compare_stat"):
            r["statistic, XSPEC minus the priors' constant minus the instrument"] = None if stat is None else float(stat - XS.N_COMPONENTS * np.log(2 * np.pi) - e["stat"])
            r["within the tolerance"] = bool(r["within the tolerance"] and stat is not None and abs(r["statistic, XSPEC minus the priors' constant minus the instrument"]) <= tol["statistic, absolute"])
        rows[label] = r
    judged = {k: r for k, r in rows.items() if "recorded" not in r}
    v = {"cases": len(exp), "judged": len(judged), "read": sum(not r.get("missing") for r in rows.values()), "missing": [k for k, r in rows.items() if r.get("missing")],
         "outside the tolerance": [k for k, r in judged.items() if not r.get("missing") and not r["within the tolerance"]],
         "passes": all(r.get("within the tolerance", False) for r in judged.values()),
         "recorded cases as expected": {k: r["as expected"] for k, r in rows.items() if "recorded" in r}, "tolerance": tol, "per case": rows}
    verdict.write_text(json.dumps(v, indent=1), encoding="utf-8")
    print(json.dumps({k: x for k, x in v.items() if k != "per case"}, indent=1))


if __name__ == "__main__":
    listing = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    build(listing, Path(sys.argv[3])) if sys.argv[1] == "build" else read(listing, Path(sys.argv[3]), Path(sys.argv[4]))
