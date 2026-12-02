"""Arrays behind the error-model figure of the report (docs/plan.md 8.14).

    python -I scripts/report/error_arrays.py <test predictions directory> <CALDB directory of HE> <output npz>

For every blank-sky spectrum of the test year, with the error model built from the other
blocks of time: chi2 of the whole spectrum with counting noise alone and with the
covariance; and the significance of a power-law source (index 2.1) fitted to it, with
nothing injected and with 10 mCrab injected, both ways.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.models import spectrum as SP
from neubach.products import fit as F
from neubach.products import response as R

kev = D.pi_to_kev(D.SPEC_EDGES)
BLOCKS = 8


def main():
    info, obs, prd = SP.observation_counts(pd.read_parquet(Path(sys.argv[1]) / "test_predictions.parquet"))
    expo = info.exposure.to_numpy()
    energy, resp = R.summed_response(sys.argv[2])
    crab = R.powerlaw(energy, 8.76, 2.11) @ resp
    unit = R.powerlaw(energy, 1.0, 2.1) @ resp
    mcrab = 1e-3 * crab.sum() / unit.sum()
    rng = np.random.default_rng(11)
    cov = {}
    for block in np.array_split(np.arange(len(obs)), BLOCKS):
        keep = np.setdiff1d(np.arange(len(obs)), block)
        m = N.build(obs[keep], prd[keep], expo[keep], kev, blocks=6)
        cov |= {int(i): m.covariance for i in block}
        print("block done", flush=True)
    chi_p, chi_c, sig = [], [], np.sqrt(np.array([np.diag(cov[i]) for i in range(len(obs))]))
    for i in range(len(obs)):
        d = obs[i] - prd[i]
        chi_p.append((d ** 2 / prd[i]).sum())
        chi_c.append(d @ np.linalg.solve(F.variance(prd[i], np.zeros_like(prd[i]), cov[i]), d))
    pulls = {}
    for flux in (0.0, 10.0):
        for name in ("counting", "covariance"):
            p = []
            for _ in range(8):
                for i in range(len(obs)):
                    o = obs[i] + rng.poisson(flux * mcrab * unit * expo[i])
                    source = lambda x: x[0] * mcrab * unit * expo[i]   # noqa: E731,B023
                    f = F.fit_source(o, prd[i], source, [max(flux, 1.0)], cov[i] if name == "covariance" else None)
                    p.append(((f.x[0] - flux) / f.error[0], f.x[0], f.error[0]))
            pulls[f"{name}_{flux:.0f}"] = np.array(p)
    np.savez(sys.argv[3], chi2_counting=chi_p, chi2_covariance=chi_c, sigma=sig, obs=obs, prd=prd, exposure=expo, **pulls)


if __name__ == "__main__":
    main()
