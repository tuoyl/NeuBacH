"""From residuals to a background one can test a source against.

    python scripts/cross_year/usability.py <model directory> [other root/model for the covariance]

On the blank-sky spectra of the test period (split by NEUBACH_CROSS):

  1  what the residual of a spectrum is made of: level, slope, gain shift, lines
  2  level taken from the high-energy bins of the same observation (for sources without flux there)
  3  an error model with the covariance between bins, checked on spectra it has not seen:
     chi2 of whole spectra, and lines fitted with it
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

np.set_printoptions(linewidth=250, suppress=True, precision=2)
NB = D.N_SPEC
kev = D.pi_to_kev(D.SPEC_EDGES)
mid = 0.5 * (kev[:-1] + kev[1:])
width = np.diff(kev)
low = kev[1:] <= 102.5


def log(s=""):
    print(s, flush=True)


def gaussian(e0):
    s = 0.585 * np.sqrt(e0)
    return np.diff(0.5 * (1 + erf((kev - e0) / (s * np.sqrt(2)))))


def gain_template(rate):
    """Fractional change of the counts of every bin for a gain 1% higher, from the mean spectrum."""
    dens = rate / width
    grid = np.linspace(kev[0] - 6, kev[-1] + 12, 4000)
    f = np.exp(np.interp(grid, mid, np.log(dens), left=np.log(dens[0]), right=np.log(dens[-1])))
    cum = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(grid))])
    counts = lambda edges: np.diff(np.interp(edges, grid, cum))  # noqa: E731
    return (counts(kev / 1.01) - counts(kev)) / counts(kev)


def load(root, name):
    pred = pd.read_parquet(Path(root) / name / "test_predictions.parquet")
    info, obs, prd = SP.observation_counts(pred)
    return info, obs, prd


def sys_per_bin(frac, prd):
    return np.array([intrinsic_dispersion(frac[:, k], 1 / np.sqrt(prd[:, k])).sigma_sys for k in range(NB)])


def templates(prd, expo):
    """Shapes a residual spectrum is built from, as fractions of the background of every bin."""
    rate = (prd / expo[:, None]).mean(0)
    return {"level": np.ones(NB), "slope": np.log(mid / 60), "gain": gain_template(rate) / 0.01,
            "I-125 K (67 keV)": gaussian(67.3) * rate.sum() / rate / 100, "I-125 L (40 keV)": gaussian(39.9) * rate.sum() / rate / 100,
            "line at 191 keV": gaussian(191.0) * rate.sum() / rate / 100, "line at 31 keV": gaussian(31.0) * rate.sum() / rate / 100,
            "line at 56 keV": gaussian(56.0) * rate.sum() / rate / 100, "line at 77 keV": gaussian(77.0) * rate.sum() / rate / 100,
            "line at 210 keV": gaussian(210.0) * rate.sum() / rate / 100}


def template_model(obs, prd, expo, T=None):
    """Bias and covariance of the fractional residuals built from the template amplitudes of the
    spectra given (their scatter beyond counting noise) plus what is left per bin."""
    T = templates(prd, expo) if T is None else T
    A = np.stack(list(T.values()), axis=1)
    frac = (obs - prd) / prd
    coef, meas, res = [], [], []
    for i in range(len(frac)):
        w = np.sqrt(prd[i])
        Aw = A * w[:, None]
        co, *_ = np.linalg.lstsq(Aw, frac[i] * w, rcond=None)
        coef.append(co), meas.append(np.linalg.inv(Aw.T @ Aw)), res.append(frac[i] - A @ co)
    coef, res = np.array(coef), np.array(res)
    c_int = np.cov(coef.T) - np.mean(meas, axis=0)
    val, vec = np.linalg.eigh(c_int)
    c_int = (vec * np.clip(val, 0, None)) @ vec.T
    rest = sys_per_bin(res - res.mean(0), prd)
    return A @ coef.mean(0) + res.mean(0), A @ c_int @ A.T + np.diag(rest ** 2)


def part1(obs, prd, expo):
    log("1  what the residual of a spectrum is made of")
    frac = (obs - prd) / prd
    frac = frac - np.average(frac, axis=0, weights=prd)
    rate = (prd / expo[:, None]).mean(0)
    T = templates(prd, expo)
    log("   gain template, % change of a bin for 1% of gain: " + " ".join(f"{mid[k]:.0f}:{T['gain'][k]:+.1f}" for k in range(0, NB, 3)))
    names, left = [], [frac]
    log(f"   systematic error of a bin (median below / above 100 keV): {100 * np.median(sys_per_bin(frac, prd)[low]):.2f}% / {100 * np.median(sys_per_bin(frac, prd)[~low]):.2f}%")
    for name in T:
        names.append(name)
        A = np.stack([T[n] for n in names], axis=1)
        coef = np.zeros((len(frac), len(names)))
        cerr = np.zeros_like(coef)
        res = np.zeros_like(frac)
        for i in range(len(frac)):
            w = np.sqrt(prd[i])
            co, *_ = np.linalg.lstsq(A * w[:, None], frac[i] * w, rcond=None)
            coef[i], res[i] = co, frac[i] - A @ co
            cerr[i] = np.sqrt(np.diag(np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))))
        s = sys_per_bin(res, prd)
        r = intrinsic_dispersion(coef[:, -1], cerr[:, -1])
        unit = {"level": ("%", 100), "slope": ("in index", 1), "gain": ("% of gain", 100)}.get(name, ("% of the 26-250 keV rate", 1))
        log(f"   + {name:18s} left per bin: {100 * np.median(s[low]):.2f}% / {100 * np.median(s[~low]):.2f}% | this term from spectrum to spectrum: "
            f"{unit[1] * r.sigma_sys:.3f} {unit[0]} (counting error of one spectrum {unit[1] * np.median(cerr[:, -1]):.3f})")
    return coef, names


def part2(obs, prd):
    log("\n2  level taken from the high-energy bins of the same observation (leave-one-out)")
    frac_lo = (obs[:, low].sum(1) - prd[:, low].sum(1)) / prd[:, low].sum(1)
    stat_lo = 1 / np.sqrt(prd[:, low].sum(1))
    log(f"   26-100 keV as predicted: bias {100 * intrinsic_dispersion(frac_lo, stat_lo).bias:+.2f}%, systematic error {100 * intrinsic_dispersion(frac_lo, stat_lo).sigma_sys:.2f}%")
    n = len(obs)
    for e_min in (100, 125, 150, 200):
        ref = kev[:-1] >= e_min - 1
        x = (obs[:, ref].sum(1) - prd[:, ref].sum(1)) / prd[:, ref].sum(1)
        x_err = 1 / np.sqrt(prd[:, ref].sum(1))
        fit = np.zeros(n)
        slopes = []
        for i in range(n):
            k = np.arange(n) != i
            p = np.polyfit(x[k], frac_lo[k], 1)
            fit[i] = np.polyval(p, x[i])
            slopes.append(p[0])
        r = intrinsic_dispersion(frac_lo - fit, np.sqrt(stat_lo ** 2 + (np.mean(slopes) * x_err) ** 2))
        # the bins below the reference band, one by one
        target = np.flatnonzero(kev[1:] <= e_min + 1)
        per = []
        for b in target:
            y = (obs[:, b] - prd[:, b]) / prd[:, b]
            f = np.array([np.polyval(np.polyfit(x[np.arange(n) != i], y[np.arange(n) != i], 1), x[i]) for i in range(n)])
            per.append(intrinsic_dispersion(y - f, 1 / np.sqrt(prd[:, b])).sigma_sys)
        before = sys_per_bin((obs - prd) / prd, prd)[target]
        log(f"   reference {e_min:3d}-258 keV ({prd[:, ref].sum(1).mean() / 1e3:.0f} k counts per spectrum): correlation with the 26-100 keV residual {np.corrcoef(x, frac_lo)[0, 1]:+.2f}, "
            f"slope {np.mean(slopes):.2f}; 26-100 keV after: {100 * r.sigma_sys:.2f}%; bins below the reference, median {100 * np.median(before):.2f}% -> {100 * np.median(per):.2f}%")


def covariance(obs, prd, rank=6):
    """Intrinsic covariance of the fractional residuals: leading components plus a diagonal."""
    frac = (obs - prd) / prd
    bias = np.average(frac, axis=0, weights=prd)
    c = np.cov((frac - bias).T) - np.diag((1 / prd).mean(0))
    val, vec = np.linalg.eigh(c)
    val, vec = val[::-1], vec[:, ::-1]
    lead = (vec[:, :rank] * np.clip(val[:rank], 0, None)) @ vec[:, :rank].T
    rest = np.clip(np.diag(c) - np.diag(lead), 0, None)
    return bias, lead + np.diag(rest)


def check(obs, prd, expo, bias_of, cov_of, label, scale=None):
    """chi2 of whole spectra and fitted lines, with bias and covariance from ``*_of(i)`` (not containing spectrum i)."""
    n = len(obs)
    chi, z_cov, z_poi, amp_err = np.zeros(n), [], [], []
    energies = [mid[k] for k in range(1, NB - 1)]
    for i in range(n):
        b, c = bias_of(i), cov_of(i)
        mu = prd[i] * (1 + b)
        V = c * np.outer(mu, mu) + np.diag(mu)
        Vi = np.linalg.inv(V)
        d = obs[i] - mu
        chi[i] = d @ Vi @ d
        zc, zp, ae = [], [], []
        for e0 in energies:
            t = gaussian(e0)
            a = (t @ Vi @ d) / (t @ Vi @ t)
            ea = 1 / np.sqrt(t @ Vi @ t)
            zc.append(a / ea)
            ae.append(ea / expo[i])
            s = 0.585 * np.sqrt(e0)
            win = (kev[1:] > e0 - 3 * s) & (kev[:-1] < e0 + 3 * s)
            A = np.stack([t[win], mu[win]], axis=1) / np.sqrt(mu[win])[:, None]
            co, *_ = np.linalg.lstsq(A, d[win] / np.sqrt(mu[win]), rcond=None)
            zp.append(co[0] / np.sqrt(np.linalg.inv(A.T @ A)[0, 0]))
        z_cov.append(zc), z_poi.append(zp), amp_err.append(ae)
    z_cov, z_poi, amp_err = np.array(z_cov), np.array(z_poi), np.array(amp_err)
    q = stats.chi2(NB)
    log(f"   {label}")
    # a continuum source: power law in counts, amplitude as a fraction of the 26-100 keV background
    for gamma in (1.5, 2.5):
        t = np.diff(kev ** (1 - gamma)) / (1 - gamma)
        t = t / t[low].sum()
        zs, es = [], []
        for i in range(n):
            b, c = bias_of(i), cov_of(i)
            mu = prd[i] * (1 + b)
            Vi = np.linalg.inv(c * np.outer(mu, mu) + np.diag(mu))
            ea = 1 / np.sqrt(t @ Vi @ t)
            zs.append((t @ Vi @ (obs[i] - mu)) * ea)
            es.append(ea / mu[low].sum())
        zs = np.array(zs)
        log(f"      continuum source, counts ~ E^-{gamma}: significance on blank sky mean {zs.mean():+.2f}, rms {zs.std():.2f}; 1 sigma sensitivity {100 * np.median(es):.2f}% of the 26-100 keV background")
    if scale is not None:
        zc = z_cov / scale[1][None, :]
        log(f"      with the scale of every energy taken from the other period: significance rms {zc.std():.2f}, beyond 3 sigma {100 * (np.abs(zc) > 3).mean():.2f}%, beyond 4 sigma {100 * (np.abs(zc) > 4).mean():.2f}%; "
            f"chi2 / {scale[0]:.2f}: above the 95% point {100 * (chi / scale[0] > q.ppf(0.95)).mean():.0f}%, above the 99% point {100 * (chi / scale[0] > q.ppf(0.99)).mean():.0f}%")
    log(f"      chi2 of a spectrum ({NB} bins): median {np.median(chi):.1f} (expected {q.median():.1f}), above the 95% point {100 * (chi > q.ppf(0.95)).mean():.0f}%, "
        f"above the 99% point {100 * (chi > q.ppf(0.99)).mean():.0f}%, largest {chi.max():.0f}")
    log(f"      lines at {len(energies)} energies: significance rms {z_cov.std():.2f} (Poisson only: {z_poi.std():.2f}); beyond 3 sigma {100 * (np.abs(z_cov) > 3).mean():.2f}% "
        f"(Poisson only: {100 * (np.abs(z_poi) > 3).mean():.1f}%; 0.27% expected); beyond 4 sigma {100 * (np.abs(z_cov) > 4).mean():.2f}%")
    rms_e = z_cov.std(0)
    log("      significance rms by energy: " + " ".join(f"{e:.0f}:{r:.2f}" for e, r in list(zip(energies, rms_e))[::3]))
    log("      1 sigma line sensitivity of a median spectrum (counts/s, 17 detectors): " + " ".join(f"{e:.0f}:{s:.2f}" for e, s in list(zip(energies, np.median(amp_err, 0)))[::3]))
    return chi.mean() / NB, z_cov.std(0)


def part3(obs, prd, expo, other=None):
    log("\n3  error model with the covariance between bins")
    n = len(obs)
    loo = [covariance(np.delete(obs, i, 0), np.delete(prd, i, 0)) for i in range(n)]
    check(obs, prd, expo, lambda i: loo[i][0], lambda i: loo[i][1], "bias and covariance from the other spectra of the same test period (leave-one-out)")
    sy = [SP.model_error(np.delete(obs, i, 0), np.delete(prd, i, 0)) for i in range(n)]
    check(obs, prd, expo, lambda i: sy[i][1], lambda i: np.diag(sy[i][0] ** 2), "for comparison: independent systematic error per bin, as in the products now")
    T = templates(prd, expo)
    tm = [template_model(np.delete(obs, i, 0), np.delete(prd, i, 0), np.delete(expo, i), T) for i in range(n)]
    check(obs, prd, expo, lambda i: tm[i][0], lambda i: tm[i][1], "physical templates (level, slope, gain, five lines) with their scatter, plus a remainder per bin; from the other spectra")
    if other is not None:
        b, c = template_model(other[1], other[2], other[0].exposure.to_numpy(), T)
        check(obs, prd, expo, lambda i: b, lambda i: c, "physical templates, bias and scatter taken from another test period and model")
        log("   --- the other period, judged with its own templates model (leave-one-out, no bias): gives the scale ---")
        o_obs, o_prd, o_expo = other[1], other[2], other[0].exposure.to_numpy()
        otm = [template_model(np.delete(o_obs, i, 0), np.delete(o_prd, i, 0), np.delete(o_expo, i), T) for i in range(len(o_obs))]
        scale = check(o_obs, o_prd, o_expo, lambda i: np.zeros(NB), lambda i: otm[i][1], "other period, leave-one-out")
        log("   --- back to this period ---")
        check(obs, prd, expo, lambda i: np.zeros(NB), lambda i: c, "physical templates from the other period, no bias correction, scale from the other period", scale=scale)
        b, c = covariance(other[1], other[2])
        check(obs, prd, expo, lambda i: b, lambda i: c, "bias and covariance taken from another test period and model (nothing of this period used)")
        check(obs, prd, expo, lambda i: np.zeros(NB), lambda i: c, "the same covariance, no bias correction")


def main():
    name = sys.argv[1]
    info, obs, prd = load(ROOT, name)
    expo = info.exposure.to_numpy()
    log(f"{ROOT.name}/{name}: {len(info)} spectra\n")
    part1(obs, prd, expo)
    part2(obs, prd)
    other = load(*sys.argv[2].rsplit("/", 1)) if len(sys.argv) > 2 else None
    part3(obs, prd, expo, other)


if __name__ == "__main__":
    main()
