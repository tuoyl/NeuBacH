"""Are the product files of two directories the same, array by array: the check of a delivery against a judged run.

    python -I scripts/deliver/compare.py <directory> <reference directory>

For every <ObsID>_he_bkg.pha of the first directory: every column of every extension of the background file, the
counts and the exposure of the source spectrum, the matrix of the response when both have one, the rates of the light
curves, and the check file, against the files of the same name in the reference. Prints the largest absolute
difference per observation and ends with an error when anything differs or a file is missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def arrays(path: Path) -> dict:
    out = {}
    with fits.open(path) as h:
        for k, e in enumerate(h):
            if e.data is None:
                continue
            if getattr(e, "columns", None) is not None:
                for c in e.columns.names:
                    out[f"{e.name or k}.{c}"] = np.asarray(e.data[c])
            else:
                out[f"{e.name or k}"] = np.asarray(e.data)
            for key in ("EXPOSURE", "BACKSCAL", "AREASCAL"):
                if key in e.header:
                    out[f"{e.name or k}:{key}"] = np.asarray(e.header[key])
    return out


def differ(a: dict, b: dict) -> tuple[float, list]:
    worst, bad = 0.0, []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b or a[k].shape != b[k].shape:
            bad.append(k); continue
        if a[k].dtype.kind in "fiub" and b[k].dtype.kind in "fiub":
            x, y = a[k].astype(float), b[k].astype(float)
            if (np.isnan(x) != np.isnan(y)).any():
                bad.append(k); continue
            d = float(np.nanmax(np.abs(x - y))) if x.size and np.isfinite(x).any() else 0.0
            worst = max(worst, d)
            if d > 0:
                bad.append(f"{k} ({d:.3g})")
        elif not np.array_equal(a[k], b[k]):
            bad.append(k)
    return worst, bad


def main() -> None:
    new, ref = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(new.glob("*_he_bkg.pha"))
    wrong = 0
    for f in files:
        o = f.name[:-len("_he_bkg.pha")]
        worst, bad = 0.0, []
        for suffix in ("_he_bkg.pha", "_he_src.pha", "_he.rsp", "_he_lc.fits"):
            p, q = new / (o + suffix), ref / (o + suffix)
            if p.exists() != q.exists():
                bad.append(f"{suffix}: in one directory only"); continue
            if p.exists():
                w, b = differ(arrays(p), arrays(q))
                worst = max(worst, w); bad += [f"{suffix}: {x}" for x in b]
        p, q = new / (o + "_he_check.json"), ref / (o + "_he_check.json")
        own = lambda f: {k: v for k, v in json.load(open(f)).items() if k != "gain_reach"}     # added by products.py, in no judged run
        if not q.exists() or own(p) != own(q):
            bad.append("_he_check.json")
        wrong += bool(bad)
        print(f"{o}  largest difference {worst:.3g}  " + ("identical" if not bad else "DIFFERS: " + "; ".join(bad[:6])), flush=True)
    print(f"{len(files)} observations compared, {wrong} differ")
    if wrong or not files:
        sys.exit(1)


if __name__ == "__main__":
    main()
