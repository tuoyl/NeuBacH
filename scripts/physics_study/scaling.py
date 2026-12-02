"""Is the slow rise a constant added everywhere, or does it scale with the activation
(larger right after the SAA)? Late minus early by time since the SAA, same rigidity."""
import numpy as np

np.set_printoptions(linewidth=250, suppress=True, precision=2)
LAUNCH = 172_108_800.0
z = np.load("D:/NeuBacH/m2/cells.npz")
day = (z["time"] - LAUNCH) / 86400.0
C, X = z["counts"], z["expo"]
E0 = 15.0 + np.arange(257) * 370.0 / 256.0
bands = {"29-35": (29.5, 35), "47-54": (47, 54), "64-72": (64, 72), "84-100": (84, 100), "100-150": (100, 150), "150-250": (150, 250)}
half = day < np.median(day)
print("exposures early/late", half.sum(), (~half).sum(), " mean day", day[half].mean().round(0), day[~half].mean().round(0))
print("time since SAA bins (s):", z["tsaa"][:-1], "\nper band: rate early (counts/s, 17 det) | late minus early (counts/s) | in % of early")
for g, name in ((0, "science"), (1, "blind")):
    print(name)
    for k, (lo, hi) in bands.items():
        a, b = np.searchsorted(E0, lo), np.searchsorted(E0, hi)
        r0, dd, er = [], [], []
        for t in range(C.shape[2]):
            num = base = w = var = 0
            for c in range(C.shape[1]):
                x0, x1 = X[half, c, t, g].sum(), X[~half, c, t, g].sum()
                if x0 < 2000 or x1 < 2000:
                    continue
                n0, n1 = C[half, c, t, g, a:b].sum(), C[~half, c, t, g, a:b].sum()
                ww = min(x0, x1)
                num += ww * (n1 / x1 - n0 / x0); base += ww * n0 / x0; w += ww; var += ww ** 2 * (n1 / x1 ** 2 + n0 / x0 ** 2)
            r0.append(base / w); dd.append(num / w); er.append(np.sqrt(var) / w)
        r0, dd, er = np.array(r0), np.array(dd), np.array(er)
        print(f"  {k:8s} {r0} | {dd} (+-{er.max():.2f}) | {100 * dd / r0}")
