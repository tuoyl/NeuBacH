"""Default product of observations processed one at a time against the same observations from a batch: a reading.

    python -I scripts/harness/alone_vs_batch.py <product dir, alone> <product dir, batch> <out dir>

Reads <ObsID>_he_bkg.pha (RATE per channel, 39 channels) and <ObsID>_he_check.json (flags, start) of both directories
and writes readings.json: per observation the background of "alone" over that of "batch" minus one, in per cent, in
three bands, the worst channel, whether the flags agree and the days after the end of the fit; and the summary (rms,
largest). The reference of card 0055 (docs/decisions.md, 2026-12-10): the two product directories of
D:/NeuBacH/runs/0055-reference-alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from neubach.products import background as PB

BANDS = {"26-100": slice(0, 21), "102-154": slice(21, 30), "154-258": slice(30, 39)}


def main(argv=None) -> None:
    alone, batch, out = (Path(a) for a in (argv or sys.argv[1:])[:3])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(alone.glob("*_he_bkg.pha")):
        o = f.name.split("_he_bkg")[0]
        g = batch / f.name
        if not g.exists():
            continue
        a = np.asarray(fits.getdata(f, 1)["RATE"], float)
        b = np.asarray(fits.getdata(g, 1)["RATE"], float)
        ca = json.loads((alone / f"{o}_he_check.json").read_text(encoding="utf-8"))
        cb = json.loads((batch / f"{o}_he_check.json").read_text(encoding="utf-8"))
        row = {"obsid": o, "days_after_fit": round((ca["period"]["start"] - (ca["period"]["tested_until"] - PB.TESTED_AFTER_TRAINING)) / 86400.0, 1),
               "flags_equal": sorted(ca["flags"]) == sorted(cb["flags"]), "worst_channel": float(100 * np.abs(a / b - 1).max())}
        for name, sl in BANDS.items():
            row[name] = float(100 * (a[sl].sum() / b[sl].sum() - 1))
        rows.append(row)
    summary = {"observations": len(rows), "flags_differ": int(sum(not r["flags_equal"] for r in rows)),
               "worst_channel": max(r["worst_channel"] for r in rows), "days_after_fit_max": max(r["days_after_fit"] for r in rows)}
    for name in BANDS:
        v = np.array([r[name] for r in rows])
        summary[name] = {"rms": float(np.sqrt(np.mean(v ** 2))), "mean": float(v.mean()), "largest": float(np.abs(v).max())}
    (out / "readings.json").write_text(json.dumps({"alone": str(alone), "batch": str(batch), "unit": "per cent of the background, alone / batch - 1",
                                                   "summary": summary, "per_observation": rows}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
