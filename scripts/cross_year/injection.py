"""A source of known spectrum added to blank-sky spectra and fitted back (docs/plan.md 6.4, third check).

    python -I scripts/cross_year/injection.py <test predictions directory> <CALDB directory of HE>

Each blank-sky spectrum of the test year gets the counts of a power-law source (photon
index 2.1) drawn and added, and is fitted with ``neubach.products.fit`` against the
predicted background. The error model used for a spectrum comes from the other blocks of
time (8 blocks), so no spectrum is judged with an error model it helped to build. What
has to hold: the fitted flux is unbiased, and its error is the scatter of the fitted
flux about the truth (pull of rms 1). Fluxes in mCrab: 1 Crab = 8.76 E^-2.11 photons / cm2 / s / keV.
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

log = lambda s="": print(s, flush=True)  # noqa: E731
kev = D.pi_to_kev(D.SPEC_EDGES)
NB = D.N_SPEC
INDEX = 2.1
BLOCKS = 8


def main():
    info, obs, prd = SP.observation_counts(pd.read_parquet(Path(sys.argv[1]) / "test_predictions.parquet"))
    expo = info.exposure.to_numpy()
    energy, resp = R.summed_response(sys.argv[2])
    crab = R.powerlaw(energy, 8.76, 2.11) @ resp                      # counts / s per bin of 1 Crab
    unit = R.powerlaw(energy, 1.0, INDEX) @ resp
    mcrab = 1e-3 * crab.sum() / unit.sum()                             # normalisation of 1 mCrab at this index
    low = kev[1:] <= 102.5
    log(f"{len(obs)} blank-sky spectra, median exposure {np.median(expo):.0f} s; 1 Crab = {crab[low].sum():.0f} counts/s in 26-100 keV, "
        f"the background {np.median(prd[:, low].sum(1) / expo):.0f}")
    rng = np.random.default_rng(11)
    models = {}
    for block in np.array_split(np.arange(len(obs)), BLOCKS):
        keep = np.setdiff1d(np.arange(len(obs)), block)
        m = N.build(obs[keep], prd[keep], expo[keep], kev, blocks=6)
        models |= {int(i): m.covariance for i in block}

    log("\nflux fitted with the index fixed (mCrab): mean of fitted - true, stated error (median), pull rms, |pull| > 2 (4.6% expected), > 3 (0.27%)")
    for flux in (0.0, 3.0, 10.0, 30.0, 100.0):
        for name in ("counting noise alone", "with the covariance"):
            pulls, errs, vals = [], [], []
            for _ in range(8):                                         # several draws of the source counts per spectrum
                for i in range(len(obs)):
                    o = obs[i] + rng.poisson(flux * mcrab * unit * expo[i])
                    source = lambda x: x[0] * mcrab * unit * expo[i]   # noqa: E731,B023
                    f = F.fit_source(o, prd[i], source, [max(flux, 1.0)], models[i] if name.startswith("with") else None)
                    pulls.append((f.x[0] - flux) / f.error[0]), errs.append(f.error[0]), vals.append(f.x[0] - flux)
            pulls = np.array(pulls)
            log(f"  {flux:5.0f} mCrab, {name:22s}: {np.mean(vals):+6.2f}, error {np.median(errs):5.2f}, pull rms {pulls.std():5.2f}, "
                f"> 2: {100 * (np.abs(pulls) > 2).mean():4.1f}%, > 3: {100 * (np.abs(pulls) > 3).mean():4.1f}%")

    log("\nflux and index both free, 100 mCrab and 1 Crab: pull rms of the flux and of the index, index fitted (mean, scatter, stated error)")
    for flux in (100.0, 1000.0):
        for name in ("counting noise alone", "with the covariance"):
            pn, pg, g, ge = [], [], [], []
            for i in range(len(obs)):
                o = obs[i] + rng.poisson(R.powerlaw(energy, flux * mcrab, INDEX) @ resp * expo[i])
                source = lambda x: R.powerlaw(energy, x[0] * mcrab, x[1]) @ resp * expo[i]   # noqa: E731,B023
                f = F.fit_source(o, prd[i], source, [flux, INDEX], models[i] if name.startswith("with") else None)
                pn.append((f.x[0] - flux) / f.error[0]), pg.append((f.x[1] - INDEX) / f.error[1]), g.append(f.x[1]), ge.append(f.error[1])
            log(f"  {flux:5.0f} mCrab, {name:22s}: pull rms flux {np.std(pn):5.2f}, index {np.std(pg):5.2f}; index {np.mean(g):.3f}, scatter {np.std(g):.3f}, stated {np.median(ge):.3f}")


if __name__ == "__main__":
    main()
