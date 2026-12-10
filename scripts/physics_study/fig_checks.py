"""Figures of the two physical checks: the 191 keV line against the 19 h activation state,
and the 67 keV excess against the 59.4 d curve."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAUNCH = 172_108_800.0
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "exp_id", "live", "blind_on", "mask_wide"])
h = pd.read_parquet("D:/NeuBacH/m2/history.parquet")
df = df.merge(h, on="time", how="left")
wide = (df.mask_wide & df.blind_on).to_numpy()
means = df[wide].groupby(df.exp_id[wide].str[:13])[["histm_20h", "histo_20h", "histm_3h"]].mean()
ln = pd.read_parquet("D:/NeuBacH/m2/line191.parquet")
z = np.load("D:/NeuBacH/m2/cells.npz")
s = ln[ln.g == "sci"].set_index("i")
line = pd.Series(s.line.to_numpy(), index=z["exp_id"]).reindex(means.index).to_numpy()
err = pd.Series(s.line_err.to_numpy(), index=z["exp_id"]).reindex(means.index).to_numpy()
day = (z["time"] - LAUNCH) / 86400.0

fig, (a0, a1) = plt.subplots(1, 2, figsize=(12.5, 4.8))
x = means.histm_20h.to_numpy()
a0.errorbar(x, line, yerr=err, fmt="o", ms=3, lw=0.7, color="k")
co = np.polyfit(x, line, 1)
xx = np.array([0, x.max() * 1.05])
a0.plot(xx, np.polyval(co, xx), color="C3", lw=1.2, label=f"line fit, intercept {100 * co[1] / line.mean():+.0f}% of the mean")
a0.set_xlim(0, None); a0.set_ylim(0, None)
a0.set_xlabel("Activation state, mean life 19 h (I-123), from the reconstructed dose history\n(particle-monitor counts/s, exponentially averaged)")
a0.set_ylabel("191 keV line, counts/s (17 detectors)")
a0.set_title(f"139 exposures: correlation {np.corrcoef(x, line)[0, 1]:.2f}", fontsize=10)
a0.legend(frameon=False, fontsize=9)

# 64-72 keV band relative to the 100-140 keV band, far from the SAA, against days since launch
C, X = z["counts"], z["expo"]
E0 = 15.0 + np.arange(257) * 370.0 / 256.0
band = lambda lo, hi: C[:, :, 3:, 0, np.searchsorted(E0, lo):np.searchsorted(E0, hi)].sum((2, 3))
xs = X[:, :, 3:, 0].sum(2)
edges = np.linspace(day.min(), day.max() + 1e-6, 13)
tb = np.digitize(day, edges)
r, t, e = [], [], []
for i in range(1, 13):
    m = tb == i
    if m.sum() == 0:
        continue
    num = den = 0
    for nm, acc in (("l", band(64, 72)), ("c", band(100, 140))):
        mean = acc.sum(0) / np.maximum(xs.sum(0), 1)
        v = acc[m].sum() / (xs[m] * mean).sum()
        if nm == "l":
            num = v; cnt = acc[m].sum()
        else:
            den = v
    r.append(num / den); t.append(np.average(day[m], weights=xs[m].sum(1))); e.append(num / den / np.sqrt(cnt))
r, t, e = np.array(r), np.array(t), np.array(e)
tau = 59.4 / np.log(2)
sat = 1 - np.exp(-t / tau)
A = np.stack([np.ones(len(t)), sat], axis=1)
co, *_ = np.linalg.lstsq(A, r, rcond=None)
tt = np.linspace(130, 510, 200)
norm = r.mean()
a1.errorbar(t, 100 * (r / norm - 1), yerr=100 * e / norm, fmt="o", ms=4, color="k", label="64-72 keV relative to 100-140 keV")
chi = {}
for hl, ls, col in ((59.4, "-", "C3"), (30.0, ":", "0.4"), (150.0, "--", "0.4")):
    tau2 = hl / np.log(2)
    c2, *_ = np.linalg.lstsq(np.stack([np.ones(len(t)), 1 - np.exp(-t / tau2)], axis=1), r, rcond=None)
    chi[hl] = float(((r - c2[0] - c2[1] * (1 - np.exp(-t / tau2))) ** 2).sum())
    a1.plot(tt, 100 * ((c2[0] + c2[1] * (1 - np.exp(-tt / tau2))) / norm - 1), color=col, lw=1.3 if hl == 59.4 else 0.9, ls=ls,
            label=f"{hl:g} d half-life from launch" + (" (I-125)" if hl == 59.4 else ""))
print("sum of squared residuals by half-life", {k: round(v * 1e4, 2) for k, v in chi.items()})
a1.set_xlabel("Days since launch"); a1.set_ylabel("Ratio of the bands, % around its mean")
a1.set_xlim(130, 510); a1.legend(frameon=False, fontsize=9)
a1.set_title("growth of the 67 keV band beyond the continuum (each curve: constant + amplitude fitted)", fontsize=9)
fig.tight_layout(); fig.savefig("D:/NeuBacH/m2/physics_checks.png", dpi=120)
print("I-125 share of the band at saturation (relative to the rest):", round(100 * co[1] / co[0], 1), "%; chi2 per point:", round(float((((r - A @ co) / e) ** 2).mean()), 1))
