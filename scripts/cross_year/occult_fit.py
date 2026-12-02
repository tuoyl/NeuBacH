"""Calibration of the occultation monitor (neubach.products.occultation) on blank sky, and what it gains there.

    python -I scripts/cross_year/occult_fit.py <root (D:/NeuBacH/y123)> <models directory (writes occult.json, error_model_occult.npz, error_model_occult_tied.npz)>
           [<file .npz for the spectra per observation>]

On the blank-sky observations of the year after the training (the product models have not seen them; the
held-out blocks of the first year were predicted by another fit, whose behaviour below the horizon is its
own, and are not used): the spectrum of the seconds in which the Earth hides the field (normal mode only)
against the prediction, and the spectrum of the good time against the prediction. Offset and slope per bin
relate the two (occultation.fit). Everything measured below uses, for an observation, the calibration of the
other half of the visits (blocks of seven days, alternating).

Measured per observation, without and with the monitor, for the good time and the usable time, and with the
high-band tie applied after it: mean and error beyond counting noise of bands, chi2 of the 39 bins against
the error model of the products. Scored on the observations that have occulted seconds in the normal mode;
the others stay as predicted.

error_model_occult.npz / error_model_occult_tied.npz: error models (neubach.models.nuisance) of the corrected
spectra over the usable time, without tie and tied in level.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.data import frames as F
from neubach.eval.systematics import intrinsic_dispersion
from neubach.models import nuisance as N
from neubach.products import background as PB
from neubach.products import exposure as X
from neubach.products import occultation as OC
from neubach.products import tie as T

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
NB = D.N_SPEC
KEV = D.pi_to_kev(D.SPEC_EDGES)
T0 = 172108800
BANDS = {"26-100": slice(0, 21), "27-35": slice(0, 3), "35-50": slice(3, 8), "50-64": slice(8, 13), "64-73": slice(13, 16), "73-102": slice(16, 21),
         "102-154": slice(21, 30), "154-258": slice(30, 39)}
CASES = (("good", "off"), ("usable", "off"), ("usable", "changes"), ("usable", "level"))
MIN_GOOD_S = 500
S, P = PB.S, PB.P


def stats(s, b, w):
    """Mean and scatter beyond counting noise (per cent) of a band over the observations."""
    so, bo = s[:, w].sum(1), b[:, w].sum(1)
    m = intrinsic_dispersion(so / bo - 1, np.sqrt(so) / bo)
    return 100 * float(so.sum() / bo.sum() - 1), 100 * float(m.sigma_sys)


def load(root: Path) -> pd.DataFrame:
    """The cross-predicted blank sky in order of time with the columns of the table used here, without the bins of
    the blind detector (not used here), read so that it is not held twice (neubach.data.frames)."""
    tab = F.read(root / "table.parquet", ["time", "obsid", "cor", "t_saa", "tn_saa", "veto", "elv", "ang_dist", "hv_det"])
    file = root / "cross_live" / "test_predictions.parquet"
    p = F.unique(F.read(file, [c for c in F.columns(file) if not c.startswith("sb_")]), ["time", "obsid"])
    return F.in_order(F.attach(p, tab, ["time", "obsid"]))


def occulted(p: pd.DataFrame) -> np.ndarray:
    return (np.isfinite(p[P[0]]) & (p.live > 0) & (p.elv < PB.OCCULTED_ELV) & (p.ang_dist <= 0.04) & (p.t_saa > 300) & (p.tn_saa > 300) & (p.cor > 8)).to_numpy()


def main():
    root, models = Path(sys.argv[1]), Path(sys.argv[2])
    p = load(root)
    slopes = T.load(models / "tie.json")
    usable, occ = X.usable(p) & np.isfinite(p[P[0]].to_numpy()), occulted(p)
    obs, low = [], [0, 0, 0]
    sample = models / "calibration_sample.json"                       # observations the calibrations leave out (calibration_sample.py)
    left = set(json.load(open(sample))["left_out"]) if sample.exists() else set()
    product_seconds = "--product-seconds" in sys.argv                 # the counts in view over the seconds the default product keeps
    if left:
        log(f"{len(left)} observations of calibration_sample.json take no part")
    lo, hi = (float(sys.argv[sys.argv.index(a) + 1]) if a in sys.argv else b for a, b in (("--from", -np.inf), ("--until", np.inf)))
    if np.isfinite(lo) or np.isfinite(hi):                            # the calibration of one era (experiment 0007)
        log(f"observations that start in [{lo}, {hi}) only")
    for obsid, d in p.groupby("obsid", sort=False):
        if obsid in left or not lo <= d.time.iloc[0] < hi:
            continue
        k = d.index.to_numpy()
        gd = d.mask_good.to_numpy() & usable[k]
        if d.live[gd].sum() < MIN_GOOD_S:
            continue
        s, q, t, live = d[S].to_numpy(float), d[P].to_numpy(float), d.time.to_numpy(float), d.live.to_numpy(float)
        oc = occ[k]
        ok = OC.normal(t[oc], s[oc], q[oc])
        lowered = np.abs(d.hv_det.to_numpy(float)[oc] + 832) < 30          # the lowered voltage itself
        low = [low[0] + int(lowered.sum()), low[1] + int((lowered & ok).sum()), low[2] + int((~lowered & ~ok).sum())]
        # the counts and the predictions are kept as they are stored (integers, single precision) and made floats where used
        obs.append({"obsid": obsid, "day": (t[gd].mean() - T0) / 86400, "s": d[S].to_numpy(), "q": d[P].to_numpy(), "t": t, "live": live, "good": gd, "usable": usable[k],
                    "occ_o": s[oc][ok].sum(0), "occ_p": q[oc][ok].sum(0), "occ_s": int(ok.sum())})
    obs.sort(key=lambda r: r["day"])
    have = np.array([r["occ_s"] >= OC.MIN_SECONDS for r in obs])
    log(f"{len(obs)} blank-sky observations after the training; {have.sum()} with at least {OC.MIN_SECONDS} occulted seconds in the normal mode "
        f"(median {np.median([r['occ_s'] for r in obs if r['occ_s'] >= OC.MIN_SECONDS]):.0f} s)")
    log(f"low-gain mode: {low[0]} occulted seconds at the lowered voltage, of which {low[1]} pass as normal; {low[2]} seconds at the normal voltage are left out (guard and odd pieces)")
    day = np.array([r["day"] for r in obs])
    half = np.unique((day // 7).astype(int), return_inverse=True)[1] % 2
    del p
    if product_seconds:
        # usable seconds, the prediction tied in changes mode as in the default product (experiment 0006)
        vo = np.array([r["s"][r["usable"]].astype(float).sum(0) for r in obs])
        vp = np.array([T.apply(r["t"][m], r["s"][m].astype(float), r["q"][m].astype(float), slopes, reference=r["good"][m], exposure=r["live"][m])[0].sum(0)
                       for r in obs for m in [r["usable"]]])
        log("counts in view: usable seconds, prediction tied in changes mode")
    else:
        vo, vp = (np.array([r[k][r["good"]].astype(float).sum(0) for r in obs]) for k in ("s", "q"))
    oo, op = (np.array([r[k] for r in obs]) for k in ("occ_o", "occ_p"))
    cal = OC.fit(vo[have], vp[have], oo[have], op[have])
    for name, w in BANDS.items():
        log(f"  {name:>8} keV: mean residual in view {100 * (vo[have][:, w].sum() / vp[have][:, w].sum() - 1):+.2f}%, occulted {100 * (oo[have][:, w].sum() / op[have][:, w].sum() - 1):+.2f}%;  "
            f"offset {100 * np.mean(cal['offset'][w]):+.2f}%;  slope {np.mean(cal['slope'][w]):.2f}")
    log("offset per bin, per cent:       " + " ".join(f"{100 * x:+.1f}" for x in cal["offset"]))
    log("slope per bin:                  " + " ".join(f"{x:.2f}" for x in cal["slope"]))
    log("left in view per bin, per cent: " + " ".join(f"{100 * np.sqrt(x):.1f}" for x in cal["left"]))

    model = N.load(models / "error_model.npz")
    result, arrays = {}, {}
    for smooth in (1, 3, OC.SMOOTH, NB):
        cal_half = [OC.fit(vo[have & (half != h)], vp[have & (half != h)], oo[have & (half != h)], op[have & (half != h)], smooth) for h in (0, 1)]
        rows = {(c, m): [] for c in CASES for m in ("as predicted", "monitor")}
        for j, r in enumerate(obs):
            f = OC.correction(r["occ_o"], r["occ_p"], cal_half[half[j]], r["occ_s"])[0]
            s = r["s"].astype(float)
            for corr, fac in (("as predicted", np.ones(NB)), ("monitor", f)):
                q = r["q"].astype(float) * fac
                for sel, tie in CASES:
                    m = r[sel] if sel == "good" else r["usable"]
                    b = q[m] if tie == "off" else T.apply(r["t"][m], s[m], q[m], slopes, reference=r["good"][m] if tie == "changes" else None, exposure=r["live"][m])[0]
                    rows[(sel, tie), corr].append((s[m].sum(0), b.sum(0), r["live"][m].sum()))
        if smooth == OC.SMOOTH:
            log(f"\nper observation, the {have.sum()} observations with occulted seconds: mean / error beyond counting noise, per cent; chi2 of the 39 bins against the error model of the products")
        for (sel, tie) in CASES:
            for corr in ("as predicted", "monitor"):
                s, b, x = (np.array([q[i] for q in rows[(sel, tie), corr]])[have] for i in range(3))
                row = {band: stats(s, b, w) for band, w in BANDS.items()}
                chi = np.array([N.chi2(si, bi, model) for si, bi in zip(s, b)])
                text = ";  ".join(f"{k} {v[0]:+.2f}/{v[1]:.2f}" for k, v in row.items()) + f";  chi2 mean {chi.mean():.1f}"
                if smooth == OC.SMOOTH:
                    arrays[sel, tie, corr] = (s, b, x)
                    result[f"{sel}, {tie}, {corr}"] = {k: list(v) for k, v in row.items()} | {"chi2": float(chi.mean()), "chi2_median": float(np.median(chi))}
                    log(f"  {sel:>6}, {tie:>7}, {corr:>12}: " + text)
                elif (sel, tie) == ("usable", "off") and corr == "monitor":
                    log(f"\n  slope averaged over {smooth} bins; usable, off, monitor: " + text)

    for name, key in (("error_model_occult.npz", ("usable", "off", "monitor")), ("error_model_occult_tied.npz", ("usable", "level", "monitor"))):
        s, b, x = arrays[key]
        em = N.build(s, b, x, KEV, blocks=8)
        N.save(em, models / name, spectra=len(s), source=f"occult_fit.py: usable time, occultation monitor, tie {key[1]}", blocks=8)
        s0, b0, x0 = arrays[key[0], key[1], "as predicted"]
        em0 = N.build(s0, b0, x0, KEV, blocks=8)                    # the same observations without the monitor, for comparison
        sd, sd0 = np.sqrt(np.diag(em.covariance)), np.sqrt(np.diag(em0.covariance))
        chi = np.array([N.chi2(si, bi, em) for si, bi in zip(s, b)])
        log(f"\n{name}: covariance x{em.inflation:.2f}; 1 sigma per bin, median below 150 keV {100 * np.median(sd[:30]):.2f}% (the same observations without the monitor {100 * np.median(sd0[:30]):.2f}%), "
            f"at 64-73 keV {100 * sd[13:16].mean():.2f}% ({100 * sd0[13:16].mean():.2f}%); chi2 of its own spectra {chi.mean():.1f}")
    rest = [a for i, a in enumerate(sys.argv) if i >= 3 and not a.startswith("--") and sys.argv[i - 1] not in ("--from", "--until")]
    if rest:                                                        # per observation, for the figures of the report
        np.savez(rest[0], day=day, have=have, view_o=vo, view_p=vp, occ_o=oo, occ_p=op, occ_s=np.array([r["occ_s"] for r in obs]),
                 **{f"{sel}_{tie}_{corr}".replace(" ", "_"): np.stack(v[:2]) for (sel, tie, corr), v in arrays.items()})
    OC.save(models / "occult.json", cal, elevation=PB.OCCULTED_ELV,
            fitted_on=f"{int(have.sum())} blank-sky observations of the year after the training, "
                      + ("usable time tied in changes mode" if product_seconds else "good time") + " against occulted time in the normal mode"
                      + (f", without the {len(left)} observations of calibration_sample.json" if left else ""),
            spectrum_error=result)


if __name__ == "__main__":
    main()
