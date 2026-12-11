"""Where the XSPEC reading of a product and the covariance fit part (card 0056, after its verdict).

    python -I scripts/harness/xspec_pull_off.py <run dir> <suite> <out.json>

Repeats the scorecard's injected fits of a suite (same observations, same seed, so the same draws) and keeps every
fit: per combination of spectrum and flux the two pulls (rms) and their difference, and the fits in which the two
ways of fitting differ by more than 0.5 of a stated error. No threshold: it is a diagnosis of one number of the
scorecard, ``<suite>.product.inject_xspec.pull_off``.
"""
import json
import sys
from pathlib import Path

import numpy as np

from neubach.eval import scorecard as SC
from neubach.products import background as PB
from neubach.products import xspec as XS

run, suite, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
d = run / suite / "product"
ids = sorted(f.name.split("_he_bkg")[0] for f in d.glob("*_he_bkg.pha"))
products = {o: PB.read(d / f"{o}_he_bkg.pha") for o in ids}
keep = [o for o in ids if not products[o]["flags"]]
z, zx, ratio, check = SC.fit_pulls([products[o] for o in keep], np.random.default_rng(SC.SEED + 56), views=[XS.view(d / f"{o}_he_bkg.pha") for o in keep])
rms = lambda v: float(np.sqrt(np.nanmean(v ** 2)))      # noqa: E731
rows, apart = {}, []
for c in z:
    for j, what in enumerate(("flux", "shape")):
        a, b = z[c][:, :, j], zx[c][:, :, j]
        rows[f"{c[0]} {c[1]:g} mCrab, {what}"] = {"pull, covariance fit": rms(a), "pull, as XSPEC reads the files": rms(b), "difference": rms(b) - rms(a),
                                                  "median |difference of a fit|": float(np.nanmedian(np.abs(b - a))), "fits apart by more than 0.5": int((np.abs(b - a) > 0.5).sum()),
                                                  "pull as XSPEC reads the files, without those fits": rms(np.where(np.abs(b - a) > 0.5, np.nan, b)),
                                                  "pull of the covariance fit, without those fits": rms(np.where(np.abs(b - a) > 0.5, np.nan, a))}
    far = np.argwhere(np.abs(zx[c] - z[c]).max(axis=2) > 0.5)
    apart += [{"obsid": keep[i], "draw": int(k), "spectrum": c[0], "mCrab": c[1], "z covariance fit (flux, shape)": z[c][i, k].tolist(),
               "z as XSPEC reads the files": zx[c][i, k].tolist(), "stated error, XSPEC over covariance fit": ratio[c][i, k].tolist()} for i, k in far]
card = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))["metrics"]
res = {"run": str(run), "suite": suite, "observations": len(keep), "fits": int(sum(v[:, :, 0].size for v in z.values())),
       "largest difference of a pull here": max(abs(r["difference"]) for r in rows.values()),
       "the scorecard's pull_off": card[f"{suite}.product.inject_xspec.pull_off"]["value"], "combinations": rows, "fits apart": apart}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k not in ("fits apart",)}, indent=1)[:3500])
print("fits apart:", len(apart), "in", len({a["obsid"] for a in apart}), "observations")
