"""hpipeline's products next to those of the direct chain (official_job.sh), exposure by exposure: are the tables equal?

    python -I scripts/server/hpipeline_same.py <hpipeline outputs> <direct-chain outputs>

Both directories as official_copy.sh leaves them (<ObsID>/<exposure id>/, DONE). Compared in every column: the good time,
the spectrum, the background spectrum, the 1 s light curve of PI 8-59 and its background.
"""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
A, B = Path(sys.argv[1]), Path(sys.argv[2])       # hpipeline, direct chain
PAIRS = [("*_HE_gti.fits", "he_gti.fits", "GTI0"), ("*_HE_spec_g0.pha", "he_spec_g0.pha", "SPECTRUM"), ("*_HE_specbkg.pha", "he_bkg_spec.pha", "SPECTRUM"),
         ("*_HE_lc_27.0-101.0keV_1s_g0.lc", "he_lc_g0.lc", 1), ("*_HE_lcbkg_27.0-101.0keV_1s_all.lc", "he_bkg_lc_all.lc", 1)]
n = same = 0
worst = {}
for d in sorted(A.glob("*/*/DONE")):
    e = d.parent; f = B / e.parent.name / e.name
    if not (f / "DONE").exists():
        continue
    n += 1
    ok = True
    for pa, pb, ext in PAIRS:
        x, y = fits.getdata(sorted(e.glob(pa))[0], ext), fits.getdata(f / pb, ext)
        if len(x) != len(y):
            ok = False; worst[pa] = max(worst.get(pa, 0), float("inf")); print(e.name, pa, "lengths", len(x), len(y)); continue
        for c in x.names:
            u, v = np.asarray(x[c], float), np.asarray(y[c], float)
            dif = float(np.nanmax(np.abs(u - v) / np.maximum(np.abs(v), 1e-30))) if len(u) else 0.0
            worst[pa] = max(worst.get(pa, 0), dif)
            if dif > 0:
                ok = False
    same += ok
print(f"{n} exposures in both; identical in every column of the five products: {same}")
for k, v in worst.items():
    print(f"  {k:40s} largest relative difference {v:.3g}")
