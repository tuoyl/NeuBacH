"""Are the fits in which the XSPEC reading and the covariance fit part two minima of one statistic? (card 0056)

    python -I scripts/harness/xspec_two_minima.py <pull_off json of xspec_pull_off.py> <out.json>

For every observation named in "fits apart": new draws of the injected spectrum at that flux (seed below), fitted
(a) with the covariance (neubach.products.fit), (b) as XSPEC reads the files from the scorecard's start (the injected
values), (c) the same started at the solution of (a). The statistic of the XSPEC reading (the amplitudes fitted with
their priors, standard weighting) is evaluated at the source parameters of (a) and of (b), profiled over the
amplitudes. If the statistic at (a) is the lower one and (c) stays at (a), the two fits have the same statistic with
two minima, and (b) stopped in the shallower one.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from neubach.eval import scorecard as SC
from neubach.eval import source as SRC
from neubach.products import background as PB
from neubach.products import fit as F
from neubach.products import response as R
from neubach.products import xspec as XS

src, out = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2])
d = Path(src["run"]) / src["suite"] / "product"
band, rng, rows = SC.BANDS["26-100"], np.random.default_rng(560056), []
for obsid, name, flux in sorted({(a["obsid"], a["spectrum"], a["mCrab"]) for a in src["fits apart"]}):
    p, v = PB.read(d / f"{obsid}_he_bkg.pha"), XS.view(d / f"{obsid}_he_bkg.pha")
    index, fold = SC.INJECTION_SPECTRA[name]
    crab = 1e-3 * p["exposure"] * (R.powerlaw(p["energy"], *SRC.CANONICAL) @ p["response"])[band].sum()

    def counts(index, fold):
        f = R.powerlaw(p["energy"], 1.0, index)
        u = (f if fold is None else f * np.exp(-np.sqrt(p["energy"][1:] * p["energy"][:-1]) / fold)) @ p["response"]
        return crab * u / u[band].sum()
    true = index if fold is None else fold
    model = (lambda x: x[0] * counts(min(max(x[1], 0.0), 6.0), None)) if fold is None else (lambda x: x[0] * counts(index, min(max(x[1], 3.0), 500.0)))
    for k in range(4):
        o = p["observed"] + rng.poisson(flux * counts(index, fold))
        sd = np.sqrt(np.maximum(o, 1.0) + v["error"] ** 2)

        def profiled(x):                                      # XSPEC's statistic at fixed source parameters, the amplitudes fitted
            f = least_squares(lambda a: np.concatenate([(o - p["background"] - model(x) - a @ v["shapes"]) / sd, a]), np.zeros(len(v["shapes"])))
            return float(2 * f.cost)
        a = F.fit_source(o, p["background"], model, [flux, true], p["covariance"])
        xb, eb = XS.fit(o, p["background"], model, [flux, true], v["error"], v["shapes"])
        try:                                                  # at a bound of the shape parameter the Jacobian is singular
            xc, ec = XS.fit(o, p["background"], model, a.x, v["error"], v["shapes"])
        except np.linalg.LinAlgError:
            xc, ec = np.full(2, np.nan), np.full(2, np.nan)
        rows.append({"obsid": obsid, "spectrum": name, "mCrab": flux, "draw": k, "true": [flux, true],
                     "(a) covariance fit": a.x.tolist(), "(b) XSPEC reading from the scorecard's start": xb.tolist(), "(c) XSPEC reading started at (a)": xc.tolist(),
                     "statistic of the XSPEC reading at (a)": profiled(a.x), "at (b)": profiled(xb), "at (c)": profiled(xc) if np.isfinite(xc).all() else None, "at the injected values": profiled([flux, true]),
                     "(c) minus (a) in the stated errors of (a)": ((xc - a.x) / a.error[:2]).tolist(), "stated errors, (c) over (a)": (ec / a.error[:2]).tolist()})
deeper = sum(r["statistic of the XSPEC reading at (a)"] < r["at (b)"] - 1e-6 for r in rows)
apart = [r for r in rows if max(abs(np.subtract(r["(b) XSPEC reading from the scorecard's start"], r["(a) covariance fit"]) / np.maximum(np.abs(r["(a) covariance fit"]), 1e-9))) > 0.05]
res = {"source": sys.argv[1], "fits": len(rows), "fits in which (b) is away from (a) by more than 5 % of a parameter": len(apart),
       "of those, the statistic of the XSPEC reading is lower at (a) than at (b)": sum(r["statistic of the XSPEC reading at (a)"] < r["at (b)"] - 1e-6 for r in apart),
       "fits in which (c) has no error (singular: a parameter at its bound)": sum(r["at (c)"] is None for r in rows),
       "largest |(c) minus (a)| in the stated errors of (a), fits with (c)": float(np.nanmax([np.abs(r["(c) minus (a) in the stated errors of (a)"]).max() for r in rows])),
       "largest |stated errors (c) over (a) - 1|, fits with (c)": float(np.nanmax([np.abs(np.array(r["stated errors, (c) over (a)"]) - 1).max() for r in rows])), "rows": rows}
out.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: x for k, x in res.items() if k != "rows"}, indent=1))
for r in rows:
    print(r["obsid"], r["spectrum"], "a", np.round(r["(a) covariance fit"], 2), "b", np.round(r["(b) XSPEC reading from the scorecard's start"], 2), "c", np.round(r["(c) XSPEC reading started at (a)"], 2),
          "stat a/b/c/injected", round(r["statistic of the XSPEC reading at (a)"], 2), round(r["at (b)"], 2), r["at (c)"] and round(r["at (c)"], 2), round(r["at the injected values"], 2))
