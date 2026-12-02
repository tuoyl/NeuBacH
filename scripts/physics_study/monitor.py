"""Amplitude of the 191 keV line (I-123, 13.2 h) per exposure as a monitor of the day-scale
activation level, and how the continuum bands follow it."""
import numpy as np
import pandas as pd

np.set_printoptions(linewidth=250, suppress=True, precision=3)
LAUNCH = 172_108_800.0
z = np.load("D:/NeuBacH/m2/cells.npz")
day = (z["time"] - LAUNCH) / 86400.0
C, X = z["counts"], z["expo"]
E = 15.0 + (np.arange(256) + 0.5) * 370.0 / 256.0
E0 = 15.0 + np.arange(257) * 370.0 / 256.0


def line_fit(spec, var, lo=140.0, hi=245.0, mu=(190.8, 164.0), sigma=None, free=False):
    """Quadratic continuum plus Gaussians at fixed energies; returns amplitudes (counts) and errors."""
    m = (E > lo) & (E < hi)
    x = (E[m] - 190.0) / 50.0
    cols = [np.ones(m.sum()), x, x ** 2] + [np.exp(-0.5 * ((E[m] - u) / s) ** 2) for u, s in zip(mu, sigma)]
    A = np.stack(cols, axis=1)
    w = 1 / np.sqrt(np.maximum(var[m], 1.0))
    coef, *_ = np.linalg.lstsq(A * w[:, None], spec[m] * w, rcond=None)
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    chi2 = (((A @ coef - spec[m]) * w) ** 2).sum() / (m.sum() - len(coef))
    return coef, np.sqrt(np.diag(cov)), chi2


# width of the line from the year sum, by a scan
tot = C[:, :, :, 0].sum((0, 1, 2))
best = min(((line_fit(tot, tot, sigma=(s, s * np.sqrt(164 / 190.8)))[2], s) for s in np.arange(5.0, 14.0, 0.25)))
sig = best[1]
print(f"year sum: sigma of the 191 keV line {sig:.2f} keV (FWHM {2.355 * sig:.1f} keV, {100 * 2.355 * sig / 190.8:.1f}%), reduced chi2 {best[0]:.1f}")
coef, err, _ = line_fit(tot, tot, sigma=(sig, sig * np.sqrt(164 / 190.8)))
W = 370.0 / 256.0
area = lambda a, s: a * s * np.sqrt(2 * np.pi) / W      # counts in a Gaussian of height a per channel
print(f"  191 line counts {area(coef[3], sig):.3e}, 164 line / 191 line {coef[4] * np.sqrt(164 / 190.8) / coef[3]:.3f}; continuum at 190 keV {coef[0]:.3e} per channel")
sigmas = (sig, sig * np.sqrt(164 / 190.8))

rows = []
for i in range(len(day)):
    for g, name in ((0, "sci"), (1, "blind")):
        n = C[i, :, :, g].sum((0, 1)); x = X[i, :, :, g].sum()
        c, e, chi = line_fit(n, n, sigma=sigmas)
        rows.append({"i": i, "g": name, "day": day[i], "live": x, "line": area(c[3], sig) / x, "line_err": area(e[3], sig) / x, "cont": c[0] / x / W, "chi2": chi})
t = pd.DataFrame(rows)
s = t[t.g == "sci"].set_index("i"); b = t[t.g == "blind"].set_index("i")
print(f"\nper exposure, science: line rate {s.line.mean():.3f} counts/s (17 det), error {100 * (s.line_err / s.line).median():.2f}%, scatter {100 * s.line.std() / s.line.mean():.1f}%; chi2 median {s.chi2.median():.2f}")
print(f"per exposure, blind:   line rate {b.line.mean():.4f} counts/s, error {100 * (b.line_err / b.line).median():.2f}%, scatter {100 * b.line.std() / b.line.mean():.1f}%")
print(f"correlation science line vs blind line {np.corrcoef(s.line, b.line)[0, 1]:.2f};  science/blind per detector {s.line.mean() / 17 / b.line.mean():.3f}")
edges = np.linspace(day.min(), day.max() + 1e-6, 9)
tb = np.digitize(day, edges)
print("science line by time bin, relative to first:", np.array([np.average(s.line[tb == k], weights=s.live[tb == k]) for k in range(1, 9)]) / np.average(s.line[tb == 1], weights=s.live[tb == 1]))
print("blind line by time bin, relative to first:  ", np.array([np.average(b.line[tb == k], weights=b.live[tb == k]) for k in range(1, 9)]) / np.average(b.line[tb == 1], weights=b.live[tb == 1]))

# band rates relative to the year mean of the same (rigidity, time since SAA) cell, per exposure
bands = {"29-35": (29.5, 35), "38-43": (38, 43.5), "47-53": (47, 53), "55-61": (55, 61), "64-72": (64, 72), "84-92": (84, 92), "100-140": (100, 140), "141-151": (141, 151), "212-256": (212, 256)}
m = (s.line / s.line.mean()).to_numpy()
tr = day < 362
print("\nband: rms of the relative rate per exposure (%); correlation with the line; slope (% per %); rms left (%), fitted on days < 362; then mean residual of days > 420 with and without the line (%)")
for g, name in ((0, "science"), (1, "blind")):
    print(name)
    for k, (lo, hi) in bands.items():
        a, bb = np.searchsorted(E0, lo), np.searchsorted(E0, hi)
        n, x = C[:, :, :, g, a:bb].sum(3), X[:, :, :, g]
        mean = n.sum(0) / np.maximum(x.sum(0), 1)
        r = n.sum((1, 2)) / (x * mean).sum((1, 2))
        A = np.stack([np.ones(tr.sum()), m[tr] - 1], axis=1)
        co, *_ = np.linalg.lstsq(A, r[tr], rcond=None)
        res = r - (co[0] + co[1] * (m - 1))
        te = day > 420
        print(f"  {k:8s} rms {100 * r.std():5.2f}  corr {np.corrcoef(r, m)[0, 1]:5.2f}  slope {co[1] / co[0]:5.2f}  left {100 * res[tr].std():5.2f} | test residual with line {100 * res[te].mean():+5.2f} (rms {100 * res[te].std():.2f}), without {100 * (r[te].mean() - r[tr].mean()):+5.2f} (rms {100 * r[te].std():.2f})")
t.to_parquet("D:/NeuBacH/m2/line191.parquet")
