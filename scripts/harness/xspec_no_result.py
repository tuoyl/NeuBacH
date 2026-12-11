"""The fits of the XSPEC reading that return nothing (H29, mentor review 16): which, and where the minimiser ended.

    python -I scripts/harness/xspec_no_result.py <run dir> <out.json>      (suite blank_new, the scorecard's draws)
"""
import json, sys, collections
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from neubach.eval import scorecard as SC
from neubach.products import background as PB, xspec as XS
d = Path(sys.argv[1]) / "blank_new" / "product"
keep = sorted(p.name[:-11] for p in d.glob("*_he_bkg.pha") if not PB.read(p)["flags"])
orig, fails = XS.fit_full, []
def wrapped(o, b, model, x0, error, shapes=None):
    try:
        return orig(o, b, model, x0, error, shapes)
    except Exception as err:
        sd = np.sqrt(np.maximum(o, 1.0) + error ** 2)
        f = least_squares(lambda x: (o - b - model(x)) / sd, np.asarray(x0, float), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
        fails.append({"error": type(err).__name__ + ": " + str(err)[:40], "start": list(map(float, x0)), "stop": f.x.tolist(), "status": f.message[:40]})
        raise
XS.fit_full = wrapped
ps = [PB.read(d / f"{o}_he_bkg.pha") for o in keep]
z, zx, ratio, check = SC.fit_pulls(ps, np.random.default_rng(SC.SEED + 56), views=[XS.view(d / f"{o}_he_bkg.pha") for o in keep])
print(len(keep), "observations;", len(fails), "fits of the XSPEC reading without a result")
for f in fails: print(f)
where = collections.Counter()
for c, v in zx.items():
    for i, k in zip(*np.where(~np.isfinite(v).all(axis=2))): where[(keep[i], c)] += 1
print(dict(where))
json.dump(fails, open(sys.argv[2], "w"), indent=1)
