"""The 64-73 keV lines behind the Earth, on a source: the standard reading of a card that touches the line region.

    python -I scripts/harness/occulted_line.py <run dir> [<run dir> ...] --suite <suite> [--suite <suite> ...]
                                               [--case product] [--only <file with one obsid a line>] [--out <json>]

While the Earth hides the target, the science detectors see background only, on the very pointing of the source. The
product measures there, in its own occulted seconds of the normal mode (``products.background.hidden_normal``), what the
background model leaves: observed over predicted minus one, per band, before the occultation monitor corrects anything
(``occultation.occulted_residual`` of ``<obsid>_he_check.json``). The reading is the residual of 64-73 keV minus that of
26-100 keV, in per cent: the level of the band drops out (a source that leaks into the monitors, an offset of the whole
background) and what is left is the line region against its surroundings. It uses no response and no power law.

Per run and suite: the mean over the observations with its error (scatter between the observations over root n), the
mean weighted by the occulted seconds, and every observation. An observation without occulted seconds in its product,
or not in --only, is listed and left out. First read by the skeptic of 0051 on the scorecard runs of the cut at the end
of 2022 (docs/experiments/0051-forward-line-term.skeptic.md); a threshold on it is at least twice the error it has on
the reference (docs/harness.md, the rules after 0051).
"""
import argparse
import json
from pathlib import Path

import numpy as np

LINE, BAND = "64-73 keV", "26-100 keV"


def reading(rows: list[dict]) -> dict:
    """Mean, error and weighted mean (per cent) of line minus band over ``rows`` (keys line, band, seconds)."""
    d = np.array([r["line"] - r["band"] for r in rows], float)
    w = np.array([r["seconds"] for r in rows], float)
    n = len(d)
    if n == 0:
        return {"n": 0}
    return {"n": n, "mean_pct": float(d.mean()), "err_pct": float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "weighted_pct": float((w * d).sum() / w.sum()), "line_pct": float(np.mean([r["line"] for r in rows])),
            "band_pct": float(np.mean([r["band"] for r in rows]))}


def read_suite(run: Path, suite: str, case: str, only: set | None) -> dict:
    card = json.loads((run / "scorecard.json").read_text())
    rows, left = [], []
    for o in card["suites"][suite]["cases"][case]["observations"]:
        if only is not None and o["obsid"] not in only:
            left.append({"obsid": o["obsid"], "why": "not in the list"})
            continue
        oc = json.loads((run / suite / case / f"{o['obsid']}_he_check.json").read_text()).get("occultation") or {}
        res = oc.get("occulted_residual") or {}
        if LINE not in res or BAND not in res or not oc.get("seconds"):
            left.append({"obsid": o["obsid"], "why": "no occulted seconds in the product"})
            continue
        rows.append({"obsid": o["obsid"], "start": o["start"], "seconds": int(oc["seconds"]), "line": 100 * res[LINE], "band": 100 * res[BAND],
                     "line_minus_band": 100 * (res[LINE] - res[BAND]), "outside_training": oc.get("outside_training")})
    return {**reading(rows), "observations": rows, "left_out": left}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--suite", action="append", required=True)
    ap.add_argument("--case", default="product")
    ap.add_argument("--only")
    ap.add_argument("--out")
    a = ap.parse_args()
    only = {x.strip() for x in Path(a.only).read_text().split() if x.strip()} if a.only else None
    out = {"reading": f"occulted residual {LINE} minus {BAND}, per cent, product's normal-mode occulted seconds", "case": a.case, "runs": {}}
    for run in a.runs:
        per = {s: read_suite(Path(run), s, a.case, only) for s in a.suite}
        rows = [r for s in a.suite for r in per[s]["observations"]]
        out["runs"][run] = {"all": reading(rows), **per}
        r = out["runs"][run]["all"]
        print(f"{run}: {r['n']} observations" + (f", line minus band {r['mean_pct']:+.2f} +- {r['err_pct']:.2f} % (weighted by seconds {r['weighted_pct']:+.2f} %); "
                                                 f"line {r['line_pct']:+.2f} %, band {r['band_pct']:+.2f} %" if r["n"] else ""))
        for s in a.suite:
            for x in per[s]["observations"]:
                print(f"   {s} {x['obsid']} {x['seconds']:6d} s  line {x['line']:+6.2f}  band {x['band']:+6.2f}  line minus band {x['line_minus_band']:+6.2f}")
            for x in per[s]["left_out"]:
                print(f"   {s} {x['obsid']} left out: {x['why']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
