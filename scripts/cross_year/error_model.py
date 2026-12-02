"""Why the error model gives too large a chi2, and an estimator that does not.

    python -I scripts/cross_year/error_model.py <period A>/<model> <period B>/<model>

e.g. ``D:/NeuBacH/y123/cross_live D:/NeuBacH/y12/cross_live``. Each directory holds the
test predictions of blank-sky spectra (``test_predictions.parquet``).

Two mechanisms are named and tested (docs/plan.md 8.14):

1. Leverage. The remainder per bin is measured on what is left after ten amplitudes were
   fitted to the 39 bins of every spectrum. The fit takes part of the counting noise with
   it, and the estimator compares the scatter left with the full counting noise, so the
   remainder comes out too small. Check: spectra simulated with a known remainder.
2. Bias. The scatter is measured about the mean residual of the spectra, but the mean is
   not carried to other spectra (it does not transfer between models). What is not
   corrected has to be in the covariance.

The estimators are compared on spectra they have not seen: blocks of time left out of the
same period, and the other period.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.models import spectrum as SP

log = lambda s="": print(s, flush=True)  # noqa: E731
kev = D.pi_to_kev(D.SPEC_EDGES)
mid = 0.5 * (kev[:-1] + kev[1:])
NB = len(mid)
low = kev[:-1] < 100.0


def load(path):
    info, obs, prd = SP.observation_counts(pd.read_parquet(Path(path) / "test_predictions.parquet"))
    return info.exposure.to_numpy(), obs, prd


def judge(obs, prd, expo, bias, cov):
    """chi2 of every spectrum and significance of a line at every bin centre, for the error model given."""
    chi, z = [], []
    lines = [N.line_shape(kev, e) for e in mid[1:-1]]
    for o, p, t in zip(obs, prd, expo):
        mu = p * (1 + bias)
        Vi = np.linalg.inv(cov * np.outer(mu, mu) + np.diag(mu))
        d = o - mu
        chi.append(d @ Vi @ d)
        z.append([(s @ Vi @ d) / np.sqrt(s @ Vi @ s) for s in lines])
    return np.array(chi), np.array(z)


def report(label, chi, z, expo=None):
    q = stats.chi2(NB)
    s = (f"   {label:58s} chi2/bin {chi.mean() / NB:5.2f}, median {np.median(chi):5.1f} ({q.median():.1f}), >95%: {100 * (chi > q.ppf(0.95)).mean():4.1f}%, "
         f">99%: {100 * (chi > q.ppf(0.99)).mean():4.1f}% | lines: rms {z.std():.2f}, >3 sigma {100 * (np.abs(z) > 3).mean():.2f}%")
    if expo is not None:
        order = np.argsort(expo)
        third = len(order) // 3
        s += " | chi2/bin, short / long third: " + " / ".join(f"{chi[k].mean() / NB:.2f}" for k in (order[:third], order[-third:]))
    log(s)


def variants(obs, prd, expo):
    """Error models (bias, covariance) from the spectra given, by name."""
    m = N.build(obs, prd, expo, kev, method="moments", about_zero=False)
    z = N.build(obs, prd, expo, kev, method="moments")
    ml = N.build(obs, prd, expo, kev)
    mlb = N.build(obs, prd, expo, kev, about_zero=False)
    cal = N.build(obs, prd, expo, kev, blocks=6)
    zero = np.zeros(NB)
    return {f"maximum likelihood about zero, scaled on blocks left out (x{cal.inflation:.2f})"[:58]: (zero, cal.covariance),"moments about the mean, bias not applied (until now)": (zero, m.covariance),
            "moments about the mean, bias applied": (m.bias, m.covariance),
            "moments about zero": (zero, z.covariance),
            "maximum likelihood about zero": (zero, ml.covariance),
            "maximum likelihood about the mean, bias applied": (mlb.bias, mlb.covariance)}


def simulation(prd, expo, rng):
    log("1  the remainder recovered from simulated spectra (truth: level 1%, 67 keV line 0.2% of the rate, remainder 0.5% in every bin)")
    names, A = N.shapes(kev, (prd / expo[:, None]).mean(0))
    n = len(prd)
    amp = np.zeros((n, len(names)))
    amp[:, 0] = 0.01 * rng.standard_normal(n)
    amp[:, names.index("line 67.3 keV")] = 0.2 * rng.standard_normal(n)
    true = prd * (1 + amp @ A.T + 0.005 * rng.standard_normal(prd.shape))
    obs = rng.poisson(true).astype(float)
    for method in ("moments", "ml"):
        m = N.build(obs, prd, expo, kev, method=method)
        sd = np.sqrt(np.diag(m.C))
        log(f"   {method:8s} remainder: median {100 * np.median(m.rest):.2f}% (below 100 keV {100 * np.median(m.rest[low]):.2f}%, above {100 * np.median(m.rest[~low]):.2f}%); "
            f"level {100 * sd[0]:.2f}%, 67 keV line {sd[names.index('line 67.3 keV')]:.3f}")
    new = rng.poisson(prd * (1 + (np.c_[0.01 * rng.standard_normal(n), np.zeros((n, len(names) - 1))]
                                  + np.eye(len(names))[names.index("line 67.3 keV")] * 0.2 * rng.standard_normal((n, 1))) @ A.T
                             + 0.005 * rng.standard_normal(prd.shape))).astype(float)
    for method, blocks in (("moments", 0), ("ml", 0), ("ml", 6)):
        m = N.build(obs, prd, expo, kev, method=method, blocks=blocks)
        report(f"{method}, on new simulated spectra (covariance x{m.inflation:.2f})", *judge(new, prd, expo, np.zeros(NB), m.covariance))


def folds(obs, prd, expo, k=8):
    """Every block of time judged with the model of the other blocks."""
    out = {}
    for block in np.array_split(np.arange(len(obs)), k):
        keep = np.setdiff1d(np.arange(len(obs)), block)
        for name, (bias, cov) in variants(obs[keep], prd[keep], expo[keep]).items():
            chi, z = judge(obs[block], prd[block], expo[block], bias, cov)
            out.setdefault(name.split(" (x")[0], []).append((chi, z))
    return {name: (np.concatenate([c for c, _ in v]), np.concatenate([z for _, z in v])) for name, v in out.items()}


def parts(obs, prd, model):
    """chi2 of every spectrum split into the part carried by the amplitudes of the shapes (against
    their prior) and the part left in the bins, with the amplitudes in units of their prior scatter."""
    val, vec = np.linalg.eigh(model.C)
    prior = (vec / np.maximum(val, 1e-9 * val.max())) @ vec.T
    sd = np.sqrt(np.diag(model.C))
    out = []
    for o, p in zip(obs, prd):
        B = p[:, None] * model.A
        w = 1.0 / (p + (model.rest * p) ** 2)
        a = np.linalg.solve(B.T @ (B * w[:, None]) + prior, B.T @ (w * (o - p)))
        r = (o - p - B @ a) * np.sqrt(w)
        out.append((a @ prior @ a, r @ r, a / sd, r))
    return out


def outliers(info, obs, prd, expo, k=8):
    log("   the spectra with the largest chi2 (model of the other blocks): part in the amplitudes (10) + part in the bins (39)")
    rows, pulls, amps = [], [], []
    for block in np.array_split(np.arange(len(obs)), k):
        keep = np.setdiff1d(np.arange(len(obs)), block)
        model = N.build(obs[keep], prd[keep], expo[keep], kev)
        for i, (ca, cr, a, r) in zip(block, parts(obs[block], prd[block], model)):
            rows.append({"obsid": info.index[i], "date": str((SP.MET_EPOCH + pd.Timedelta(seconds=info.start.iloc[i])).date()), "exposure": expo[i],
                         "amplitudes": ca, "bins": cr, "largest amplitude": f"{model.names[np.argmax(np.abs(a))]} {a[np.argmax(np.abs(a))]:+.1f}",
                         "largest bin": f"{mid[np.argmax(np.abs(r))]:.0f} keV {r[np.argmax(np.abs(r))]:+.1f}"})
            pulls.append(r), amps.append(a)
    t = pd.DataFrame(rows)
    pulls, amps = np.array(pulls), np.array(amps)
    log(t.sort_values("amplitudes", ascending=False).head(8).round(1).to_string(index=False))
    log(t.sort_values("bins", ascending=False).head(8).round(1).to_string(index=False))
    log(f"   mean of the part in the amplitudes {t.amplitudes.mean():.1f} (10 expected), in the bins {t.bins.mean():.1f} (about 39 - 10 * shrinkage expected)")
    log("   amplitudes in units of their prior, rms by shape: " + "; ".join(f"{n} {s:.2f}" for n, s in zip(model.names, amps.std(0))))
    log("   kurtosis of the amplitudes (0 for a normal distribution): " + "; ".join(f"{n} {stats.kurtosis(amps[:, j]):+.1f}" for j, n in enumerate(model.names)))
    log("   pull of the bins after the amplitudes, rms by bin: " + " ".join(f"{mid[j]:.0f}:{pulls[:, j].std():.2f}" for j in range(NB)))
    log(f"   exposure against the two parts (rank correlation): amplitudes {stats.spearmanr(expo, t.amplitudes)[0]:+.2f}, bins {stats.spearmanr(expo, t.bins)[0]:+.2f}")


def main():
    sets = {p: load(p) for p in sys.argv[1:3]}
    names = list(sets)
    if len(sys.argv) > 3:                       # only the outliers of the first period
        info = SP.observation_counts(pd.read_parquet(Path(names[0]) / "test_predictions.parquet"))[0]
        expo, obs, prd = sets[names[0]]
        return outliers(info, obs, prd, expo)
    simulation(sets[names[0]][2], sets[names[0]][0], np.random.default_rng(3))
    for name in names:
        expo, obs, prd = sets[name]
        log(f"\n2  {name}: {len(obs)} spectra; blocks of time left out (8 blocks)")
        for label, (chi, z) in folds(obs, prd, expo).items():
            report(label, chi, z, expo)
        m, ml = N.build(obs, prd, expo, kev, method="moments"), N.build(obs, prd, expo, kev)
        log(f"   remainder per bin, moments -> maximum likelihood: below 100 keV {100 * np.median(m.rest[low]):.2f}% -> {100 * np.median(ml.rest[low]):.2f}%, "
            f"above {100 * np.median(m.rest[~low]):.2f}% -> {100 * np.median(ml.rest[~low]):.2f}%")
        log("   1 sigma of the bins, moments about the mean / maximum likelihood about zero (%): "
            + " ".join(f"{mid[k]:.0f}:{100 * np.sqrt(m.covariance[k, k]):.2f}/{100 * np.sqrt(ml.covariance[k, k]):.2f}" for k in range(0, NB, 4)))
        log("   amplitudes, 1 sigma, moments about the mean / maximum likelihood about zero: "
            + "; ".join(f"{n} {np.sqrt(m.C[k, k]):.3g}/{np.sqrt(ml.C[k, k]):.3g}" for k, n in enumerate(m.names)))
    for a, b in (names, names[::-1]):
        log(f"\n3  model from {a}, judged on {b}")
        for label, (bias, cov) in variants(*[sets[a][k] for k in (1, 2, 0)]).items():
            report(label, *judge(sets[b][1], sets[b][2], sets[b][0], bias, cov), sets[b][0])


if __name__ == "__main__":
    main()
