"""Source observations in detail: hidden seconds per observation, and the stability of the subtracted spectrum.

    python -I scripts/cross_year/crab_shape.py <figure directory of crab_check.py> <error_model.npz, or a directory of blank-sky test predictions>

Reads crab_spectra.npz, crab_observations.csv and crab_hidden.csv written by crab_check.py.
The error model (neubach.models.nuisance) comes from the blank-sky test predictions named.

The spectrum of a steady source is the same in every observation up to its normalisation
(pointing) and the gain of the detectors. Each observation is therefore compared with

    observed = background + k * mean source spectrum * (1 + g * gain shape of the source)

with k and g free, and what is left is tested against the error model of the background.
Where the source is weak against the background (above 100 keV for the Crab) this is a
test of the background in a source observation.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.models import nuisance as N  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

log = lambda s="": print(s, flush=True)  # noqa: E731
kev = D.pi_to_kev(D.SPEC_EDGES)
mid = 0.5 * (kev[:-1] + kev[1:])
NB = len(mid)
HIGH = np.flatnonzero(kev[:-1] >= 102.5)
HI2 = np.flatnonzero(kev[:-1] >= 148)


def fit(o, p, shapes, V):
    """Generalised least squares of o - p on the columns of ``shapes``; returns amplitudes, their errors, residual, chi2."""
    Vi = np.linalg.inv(V)
    cov = np.linalg.inv(shapes.T @ Vi @ shapes)
    a = cov @ shapes.T @ Vi @ (o - p)
    r = o - p - shapes @ a
    return a, np.sqrt(np.diag(cov)), r, float(r @ Vi @ r)


def main():
    out, other = Path(sys.argv[1]), Path(sys.argv[2])
    z = np.load(out / "crab_spectra.npz", allow_pickle=True)
    ids, o, p, expo, start = z["ids"], z["obs"], z["prd"], z["exposure"], z["start"]
    date = (SP.MET_EPOCH + pd.to_timedelta(start, unit="s")).strftime("%Y-%m-%d")
    if other.suffix == ".npz":                  # the error model kept with the saved trees
        model = N.load(other)
    else:
        info, b_obs, b_prd = SP.observation_counts(pd.read_parquet(other / "test_predictions.parquet"))
        model = N.build(b_obs, b_prd, info.exposure.to_numpy(), kev)

    hid = pd.read_csv(out / "crab_hidden.csv", index_col=0)
    good = pd.read_csv(out / "crab_observations.csv", index_col=0)
    log("hidden seconds per observation: observed / predicted - 1 (%)")
    t = pd.DataFrame({"date": good.date.reindex(hid.index), "seconds": hid.seconds, "elv": hid.elv.round(1),
                      "sci 26-100": 100 * (hid["o_26-100"] / hid["p_26-100"] - 1), "sci 100-150": 100 * (hid["o_100-150"] / hid["p_100-150"] - 1),
                      "sci 150-258": 100 * (hid["o_150-258"] / hid["p_150-258"] - 1),
                      "blind lo": 100 * (hid.bo_lo / hid.bp_lo - 1), "blind hi": 100 * (hid.bo_hi / hid.bp_hi - 1),
                      "blind lo good": 100 * (good.bo_lo / good.bp_lo - 1).reindex(hid.index), "blind hi good": 100 * (good.bo_hi / good.bp_hi - 1).reindex(hid.index)})
    log(t.round(2).to_string())
    for band in ("lo", "hi"):
        d = (t[f"blind {band} good"] - t[f"blind {band}"]).to_numpy()
        log(f"  blind {band}: source in view minus source hidden, same observation: {d.mean():+.2f} +- {d.std(ddof=1) / np.sqrt(len(d)):.2f} % (scatter {d.std(ddof=1):.2f})")

    # the stability of the subtracted spectrum
    first = (pd.Timestamp("2017-11-02") - SP.MET_EPOCH).total_seconds()
    last = 215_740_800.0 + 2 * 365 * 86400
    # the model knows the background from the first blank-sky observation to the end of the test year;
    # the mean spectrum of the source comes from the observations in between
    period = np.where(start < first, "before", np.where(start < last, "covered", "later"))
    covered = period == "covered"
    net = (o - p) / expo[:, None]
    mean = net[covered].mean(0)
    gain = N.gain_shape(kev, np.maximum(mean, 1e-6)) * mean
    rows, res, pulls = [], [], []
    for i in range(len(ids)):
        shapes = np.stack([mean * expo[i], gain * expo[i]], axis=1)
        # counting noise of the observed counts, and the background error model
        V = model.covariance * np.outer(p[i], p[i]) + np.diag(o[i])
        a, e, r, c = fit(o[i], p[i], shapes, V)
        _, _, _, cp = fit(o[i], p[i], shapes, np.diag(o[i]))
        ch = float(r[HIGH] @ np.linalg.inv(V[np.ix_(HIGH, HIGH)]) @ r[HIGH])
        rows.append({"obsid": ids[i], "date": date[i], "exposure": expo[i], "period": period[i], "k": a[0], "k_err": e[0], "gain %": 100 * a[1] / a[0],
                     "chi2": c, "chi2 >100 keV": ch, "chi2 counting only": cp,
                     "net 150-258 / bkg %": 100 * (o[i, HI2].sum() - p[i, HI2].sum()) / p[i, HI2].sum() - 100 * a[0] * mean[HI2].sum() * expo[i] / p[i, HI2].sum()})
        res.append(r / p[i])
        pulls.append(r / np.sqrt(np.diag(V)))
    full = pd.DataFrame(rows)
    res, pulls = np.array(res), np.array(pulls)
    log("\nsubtracted spectrum against the mean of the observations of the covered period (normalisation and gain free)")
    log(full.round(3).to_string(index=False))
    full.to_csv(out / "crab_stability.csv", index=False)
    band = np.sqrt(np.diag(model.covariance))
    q = stats.chi2(NB - 2)
    sets = [(name, period == key) for key, name in (("covered", "training and test years"), ("later", "later years")) if (period == key).any()]
    for name, m in sets:
        s = full[m]
        log(f"\n{name}: {len(s)} observations, {expo[m].sum() / 1e3:.0f} ks")
        log(f"  normalisation: mean {s.k.mean():.3f}, scatter {100 * s.k.std(ddof=1):.2f}%")
        log(f"  chi2 with the error model: median {s.chi2.median():.0f} for {NB - 2} degrees of freedom; above the 95% point: {(s.chi2 > q.ppf(0.95)).sum()} of {len(s)}")
        log(f"  chi2 with counting noise alone: median {s['chi2 counting only'].median():.0f}")
        log(f"  bins above 100 keV ({len(HIGH)} bins): chi2 median {s['chi2 >100 keV'].median():.0f}; above the 95% point of {len(HIGH)} d.o.f.: "
            f"{(s['chi2 >100 keV'] > stats.chi2(len(HIGH)).ppf(0.95)).sum()} of {len(s)}")
        log(f"  pulls per bin: rms {pulls[m].std():.2f} (below 100 keV {pulls[m][:, :HIGH[0]].std():.2f}, above {pulls[m][:, HIGH].std():.2f})")
        rms = np.sqrt((res[m] ** 2).mean(0))
        stat = np.sqrt((o[m] / p[m] ** 2).mean(0))
        log("  residual as a fraction of the background: mean and rms over the observations, error model (1 sigma), counting noise")
        for lo, hi_, label in ((26, 50, "26-50"), (50, 80, "50-80"), (80, 102.5, "80-100"), (102.5, 150, "100-150"), (150, 260, "150-258")):
            b = (mid >= lo) & (mid < hi_)
            log(f"    {label:>8} keV: mean {100 * res[m][:, b].mean():+.2f}%, rms {100 * np.sqrt((rms[b] ** 2).mean()):.2f}%, error model {100 * np.sqrt((band[b] ** 2).mean()):.2f}%, "
                f"counting {100 * np.sqrt((stat[b] ** 2).mean()):.2f}%, source/background {(mean[b].sum() * expo[m].sum() / p[m][:, b].sum()):.2f}")

    fig, ax = plt.subplots(1 + len(sets), 1, figsize=(9, 4 + 3.6 * len(sets)), sharex=True, gridspec_kw={"hspace": 0.08})
    a = ax[0]
    a.step(kev, np.append(mean / np.diff(kev), 0), where="post", color="C0", label="Crab, mean of the covered period (observed - background)")
    a.step(kev, np.append((p[covered] / expo[covered, None]).mean(0) / np.diff(kev), 0), where="post", color="C3", label="background (mean)")
    a.set_yscale("log")
    a.set_ylim(0.05, 60)
    a.set_ylabel("counts / s / keV (17 detectors)")
    a.legend(fontsize=8)
    a.set_title("Crab: each observation against the mean spectrum (normalisation and gain free)", fontsize=10)
    for a, (name, m) in zip(ax[1:], sets):
        rms = np.sqrt((res[m] ** 2).mean(0))
        a.fill_between(mid, -100 * band, 100 * band, color="C3", alpha=0.25, lw=0, label="error model of the background (1 sigma)")
        a.plot(mid, 100 * res[m].T, color="0.45", lw=0.7, alpha=0.7)
        a.plot(mid, 100 * rms, "k-", lw=1.5, label="rms over the observations")
        a.plot(mid, -100 * rms, "k-", lw=1.5)
        a.plot(mid, 100 * res[m].mean(0), color="C0", lw=1.5, label="mean")
        a.axhline(0, color="k", lw=0.8)
        a.set_ylim(-8, 8)
        a.set_ylabel("residual / background (%)")
        a.set_title(f"{name}: {m.sum()} observations, {expo[m].sum() / 1e3:.0f} ks, chi2 median {full[m].chi2.median():.0f} / {NB - 2}", fontsize=9, y=0.88)
        a.legend(fontsize=8, loc="lower left", ncol=3)
    a.set_xlabel("energy (keV)")
    a.set_xscale("log")
    a.set_xticks([30, 40, 50, 70, 100, 150, 200, 250])
    a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    fig.savefig(out / "crab_stability.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
