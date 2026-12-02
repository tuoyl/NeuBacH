"""Residual spectra of the test observations, as predicted and with the error model applied.

    python scripts/cross_year/residual_figure.py <model directory> <root/model of another period> <output directory> [ObsIDs to save as PNG]

The error model (neubach.models.nuisance) is built from the blank-sky spectra of the other
period and model, so nothing of the spectra shown went into it. Left: the prediction as it
is. Right: the same spectra after the amplitudes of the known shapes (level, slope, gain,
seven lines) were fitted to each spectrum within their prior -- what a joint fit with a
source model does to the background.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.models import nuisance as N  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

kev = D.pi_to_kev(D.SPEC_EDGES)
mid, width = 0.5 * (kev[:-1] + kev[1:]), np.diff(kev)
NB = len(mid)


def load(path):
    info, obs, prd = SP.observation_counts(pd.read_parquet(Path(path) / "test_predictions.parquet"))
    return info, obs, prd


def energy_axis(a):
    a.set_xscale("log")
    a.set_xticks([30, 40, 50, 70, 100, 150, 200, 250])
    a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    a.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())


def steps(a, y, **kw):
    a.step(kev, np.append(y, y[-1]), where="post", **kw)


def main():
    name, other, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    info, obs, prd = load(ROOT / name)
    o_info, o_obs, o_prd = load(other)
    model = N.build(o_obs, o_prd, o_info.exposure.to_numpy(), kev)
    n = len(obs)
    band = np.sqrt(np.diag(model.covariance))
    fitted, amps = np.zeros_like(prd), []
    for i in range(n):
        a, fitted[i] = N.fit_background(obs[i], prd[i], model)
        amps.append(a)
    amps = np.array(amps)
    raw, aft = (obs - prd) / prd, (obs - fitted) / fitted
    pull_raw = (obs - prd) / np.sqrt(prd + (band * prd) ** 2)
    pull_aft = (obs - fitted) / np.sqrt(fitted + (model.rest * fitted) ** 2)
    chi = np.array([N.chi2(obs[i], prd[i], model) for i in range(n)])

    fig, ax = plt.subplots(2, 2, figsize=(14, 9), sharex="col")
    for a, r, b, title in ((ax[0, 0], raw, band, "As predicted"), (ax[0, 1], aft, model.rest, "Known shapes fitted to each spectrum within their prior")):
        a.fill_between(mid, -100 * b, 100 * b, color="C3", alpha=0.25, lw=0, label="systematic error of the error model (1 sigma)")
        a.plot(mid, 100 * r.T, color="0.45", lw=0.6, alpha=0.6)
        a.plot(mid, 100 * r.mean(0), color="C3", lw=1.8, label="mean of the spectra")
        a.axhline(0, color="k", lw=0.8)
        a.set_ylim(-6, 7)
        a.set_title(f"{title}: {n} blank-sky spectra", fontsize=10)
        a.set_ylabel("(observed - background) / background (%)")
        a.legend(fontsize=8, loc="upper left")
        energy_axis(a)
    stat = 100 * np.sqrt((1 / prd).mean(0))
    for a, r, title in ((ax[1, 0], raw, "as predicted"), (ax[1, 1], aft, "after the fit")):
        a.plot(mid, 100 * np.sqrt((r ** 2).mean(0)), "o-", ms=3, color="C0", label=f"rms of the residual, {title}")
        a.plot(mid, stat, "k--", lw=1, label="counting noise alone")
        a.set_ylim(0, 3.2)
        a.set_xlabel("energy (keV)")
        a.set_ylabel("% of the background")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
        energy_axis(a)
    fig.suptitle("Third-year blank sky, model trained on the first two years; error model from the second-year test (another model)\n"
                 f"pulls: rms {pull_raw.std():.2f} as predicted, {pull_aft.std():.2f} after the fit; "
                 f"chi2 with the full covariance: median {np.median(chi):.0f} for {NB} bins", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "residuals_overview.png", dpi=130)
    plt.close(fig)

    summary = []
    with PdfPages(out / "residuals_per_observation.pdf") as pdf:
        for i in np.argsort(info.start.to_numpy()):
            oid, expo = info.index[i], info.exposure.iloc[i]
            date = (SP.MET_EPOCH + pd.to_timedelta(info.start.iloc[i], unit="s")).strftime("%Y-%m-%d")
            fig, ax = plt.subplots(3, 1, figsize=(8.5, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.4, 1.4], "hspace": 0.06})
            a = ax[0]
            a.errorbar(mid, obs[i] / expo / width, yerr=np.sqrt(obs[i]) / expo / width, xerr=width / 2, fmt="k.", ms=3, lw=0.8, label="observed (blank sky)")
            steps(a, prd[i] / expo / width, color="C3", lw=1.3, label="background as predicted")
            steps(a, fitted[i] / expo / width, color="C0", lw=1.0, ls="--", label="with the known shapes fitted")
            a.set_yscale("log")
            a.set_ylabel("counts / s / keV (17 detectors)")
            a.legend(fontsize=8)
            p = stats.chi2(NB).sf(chi[i])
            a.set_title(f"{oid}   {date}   good time {expo:.0f} s\nchi2 with the full covariance {chi[i]:.0f} / {NB} bins (p = {p:.2g});   "
                        f"fitted level {100 * amps[i, 0]:+.2f}%", fontsize=10)
            a = ax[1]
            a.fill_between(mid, -100 * band, 100 * band, color="C3", alpha=0.25, lw=0, label="systematic error (1 sigma)")
            a.errorbar(mid, 100 * raw[i], yerr=100 / np.sqrt(prd[i]), xerr=width / 2, fmt="k.", ms=3, lw=0.8, label="as predicted (bars: counting error)")
            a.plot(mid, 100 * (fitted[i] / prd[i] - 1), color="C0", lw=1.2, label="fitted shapes")
            a.axhline(0, color="k", lw=0.8)
            a.set_ylabel("(obs. - bkg.) / bkg. (%)")
            a.set_ylim(-7, 9)
            a.legend(fontsize=7, ncol=3, loc="upper left")
            a = ax[2]
            a.fill_between(mid, -100 * model.rest, 100 * model.rest, color="C0", alpha=0.25, lw=0, label="systematic error left (1 sigma)")
            a.errorbar(mid, 100 * aft[i], yerr=100 / np.sqrt(fitted[i]), xerr=width / 2, fmt="k.", ms=3, lw=0.8, label="after the fit")
            a.axhline(0, color="k", lw=0.8)
            a.set_ylabel("(obs. - bkg.) / bkg. (%)")
            a.set_xlabel("energy (keV)")
            a.set_ylim(-7, 9)
            a.legend(fontsize=7, ncol=2, loc="upper left")
            energy_axis(a)
            pdf.savefig(fig)
            if oid in sys.argv[4:]:
                fig.savefig(out / f"residual_{oid}.png", dpi=120)
            plt.close(fig)
            summary.append({"obsid": oid, "date": date, "exposure": expo, "chi2": chi[i], "p": p, "level": amps[i, 0], "rms_raw": raw[i].std(), "rms_after": aft[i].std()})
    s = pd.DataFrame(summary)
    s.to_csv(out / "residuals_summary.csv", index=False)
    q = stats.chi2(NB)
    print(f"{n} spectra; pulls rms as predicted {pull_raw.std():.2f}, after the fit {pull_aft.std():.2f}; "
          f"|pull| > 3: {100 * (np.abs(pull_raw) > 3).mean():.2f}% / {100 * (np.abs(pull_aft) > 3).mean():.2f}%")
    print(f"chi2 (full covariance, no fit): median {np.median(chi):.1f}, above the 95% point {100 * (chi > q.ppf(0.95)).mean():.0f}%, "
          f"above the 99% point {100 * (chi > q.ppf(0.99)).mean():.0f}%")
    print(f"rms of the residual of a spectrum over its bins, median: {100 * s.rms_raw.median():.2f}% -> {100 * s.rms_after.median():.2f}%; "
          f"counting noise per bin, median {100 * np.median(np.sqrt(1 / prd)):.2f}%")
    print("largest chi2:")
    print(s.sort_values("chi2", ascending=False).head(6).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
