"""Crab: net spectra with the official background in the official good time and with ours in the
usable time, each fitted with a power law through the response.

    python -I scripts/cross_year/crab_fit_compare.py <Crab predictions> <per-second table of crab_exposure.py>
           <crab_exposure.json> <reduced Crab directory> <raw-channel spectra> <CALDB>/data/hxmt/bkg/hebkg
           <products directory> <output directory>

Three spectra per observation that has raw-channel spectra:

  official   official good time; background of hebkgmap (re-implemented), its error as hebkgmap writes
             STAT_ERR (statistical and its systematic term), independent between bins
  ours, good the same seconds; our background with the covariance of the error model
  ours, wide every second with the pointing stable and ELV > 10; our background and covariance; the
             exposure of every bin corrected for the loss of source photons at the rate of the anticoincidence
             shield (one curve per band, crab_probe.py), relative to the mean of the good time so that the normalisation stays on
             the scale of the calibration; fitted also without that correction. Seconds with a shield
             rate above 2500 per second are left out: the correction was not calibrated there

The response is the one of the products (neubach.products.response). The fit is that of
neubach.products.fit: chi2 with the counting noise of the expected counts and the background error.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402

from neubach.products import background as PB  # noqa: E402
from neubach.products import fit as F  # noqa: E402
from neubach.products import response as R  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
CANONICAL = (8.76, 2.11)
V_MAX = 2500.0            # shield rate up to which the loss of exposure was calibrated (crab_exposure.py)
NB = O.NB
BINS = {"26-258 keV": np.arange(NB), "26-100 keV": np.flatnonzero(O.kev[1:] <= 102.5), "35-258 keV": np.flatnonzero(O.kev[:-1] >= 35.0)}


def fit(observed, background, exposure, cov, energy, response):
    out = {}
    source = lambda x: exposure * (R.powerlaw(energy, x[0], x[1]) @ response)  # noqa: E731
    for name, bins in BINS.items():
        f = F.fit_source(observed, background, source, CANONICAL, cov, bins)
        # the normalisation at 1 keV moves with the index (0.009 in the index is 3.5%); the flux density at 50 keV does not
        grad = np.array([1 / f.x[0], -np.log(50.0)])
        f50 = f.x[0] * 50.0 ** -f.x[1]
        out[name] = {"flux50": float(f50), "flux50_err": float(f50 * np.sqrt(grad @ f.covariance @ grad)),
                     "norm": float(f.x[0]), "norm_err": float(f.error[0]), "index": float(f.x[1]), "index_err": float(f.error[1]),
                     "chi2": float(f.chi2), "dof": int(f.dof), "model": f.source.tolist(), "sigma": f.sigma.tolist()}
    return out


def main():
    pred_file, sec_file, loss_file, reduced, pha_dir, refdir, products, out = (Path(a) for a in sys.argv[1:9])
    out.mkdir(parents=True, exist_ok=True)
    curves = json.load(open(loss_file))                     # exposure_loss.json of crab_probe.py: one curve per band
    loss = lambda v, k: 1e-5 * k[0] * v + 1e-9 * k[1] * v ** 2  # noqa: E731

    def exposure(g, v_ref):
        """Exposure of every bin: live time less the loss at the shield rate, relative to the mean of the good time."""
        out = np.zeros(NB)
        for f, (a, b) in curves["bins"].items():
            k = curves["k"][curves["group"][f]]
            out[a:b] = float((g.live * (1 - loss(g.veto, k)) / (1 - loss(v_ref, k))).sum())
        return out
    have = {f.stem for f in pha_dir.glob("*.npz")}
    pred = pd.read_parquet(pred_file)
    pred = pred[pred.mask_wide & pred.exp_id.isin(have)].merge(pd.read_parquet(sec_file, columns=["time", "obsid", "veto"]), on=["time", "obsid"], how="left")
    pred = pred.sort_values("time").reset_index(drop=True)
    ref = O.Reference(refdir)
    res = {}
    for obsid, g in pred.groupby("obsid", sort=False):
        p = PB.read(products / f"{obsid}_he_bkg.pha")
        energy, response, cov = p["energy"], p["response"], p["covariance"]
        good = g[g.mask_good]
        # official: its own good time
        t, pha = O.gather(obsid, good, reduced, pha_dir, O.S + O.P)
        _, empty = ref.model(float(t.time.mean()))
        cell, kind = O.cells(t.lon.to_numpy(), t.lat.to_numpy(), t.desc.to_numpy())
        assert not empty[kind, cell].any()
        a = (ref, t.time.to_numpy(), t.lon.to_numpy(), t.lat.to_numpy(), t.desc.to_numpy(), t.dead.to_numpy(), pha)
        off = O.rebin(O.official(*a))[0]
        stat, sys_ = (O.rebin_error(e) for e in O.official_error(*a, float(t.live.sum())))
        err = np.hypot(stat, sys_)
        obs_g, ours_g, live_g = good[O.S].to_numpy(float).sum(0), good[O.P].to_numpy(float).sum(0), float(good.live.sum())
        v_ref = float((good.veto * good.live).sum() / live_g)
        n_wide = len(g)
        g = g[g.veto <= V_MAX]
        eff = exposure(g, v_ref)
        obs_w, ours_w = g[O.S].to_numpy(float).sum(0), g[O.P].to_numpy(float).sum(0)
        cases = {
            "official": dict(observed=obs_g, background=off, exposure=live_g, cov=np.diag((err / off) ** 2), bkg_err=err),
            "ours_good": dict(observed=obs_g, background=ours_g, exposure=live_g, cov=cov, bkg_err=np.sqrt(np.diag(cov)) * ours_g),
            "ours_wide": dict(observed=obs_w, background=ours_w, exposure=eff, cov=cov, bkg_err=np.sqrt(np.diag(cov)) * ours_w),
            "ours_wide_uncorrected": dict(observed=obs_w, background=ours_w, exposure=float(g.live.sum()), cov=cov, bkg_err=np.sqrt(np.diag(cov)) * ours_w),
        }
        res[obsid] = {"start": float(g.time.min()), "seconds_good": int(len(good)), "seconds_wide": int(len(g)), "seconds_above_v_max": int(n_wide - len(g)), "live_good": live_g, "live_wide": float(g.live.sum()), "veto_good": v_ref, "veto_wide": float(g.veto.mean())}
        for name, c in cases.items():
            f = fit(c["observed"], c["background"], c["exposure"], c["cov"], energy, response)
            res[obsid][name] = {"exposure": np.broadcast_to(c["exposure"], NB).tolist(), "observed": c["observed"].tolist(), "background": c["background"].tolist(),
                                "bkg_err": c["bkg_err"].tolist(), "fit": f}
            w = f["26-258 keV"]
            O.log(f"{obsid} {name:>22}: exposure {np.mean(c['exposure']) / 1e3:5.2f} ks; 26-258 keV norm {w['norm']:.3f} +- {w['norm_err']:.3f}, index {w['index']:.4f} +- {w['index_err']:.4f}, "
                  f"chi2 {w['chi2']:.1f} / {w['dof']};  26-100 keV: {f['26-100 keV']['norm']:.3f} +- {f['26-100 keV']['norm_err']:.3f}, "
                  f"{f['26-100 keV']['index']:.4f} +- {f['26-100 keV']['index_err']:.4f}, chi2 {f['26-100 keV']['chi2']:.1f} / {f['26-100 keV']['dof']}")
    json.dump(res, open(out / "crab_fit_compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()
