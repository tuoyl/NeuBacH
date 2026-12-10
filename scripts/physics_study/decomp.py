"""Per channel: rate far from the SAA against time = constant per rigidity cell
+ alpha * (I-125 saturation curve, 59.4 d, from launch) + beta * (linear rise).
The spectra alpha(E) and beta(E) show which lines belong to which behaviour."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.set_printoptions(linewidth=250, suppress=True, precision=3)
LAUNCH = 172_108_800.0
z = np.load("D:/NeuBacH/m2/cells.npz")
day = (z["time"] - LAUNCH) / 86400.0
C, X = z["counts"], z["expo"]
E = 15.0 + (np.arange(256) + 0.5) * 370.0 / 256.0
W = 370.0 / 256.0
TAU = 59.4 / np.log(2)
sat = lambda d, tau=TAU: 1 - np.exp(-d / tau)
LINES = {"31.8": 31.8, "I-125 esc/L 40": 40.0, "Ta Ka 57.5": 57.5, "I-125 K 67.3": 67.3, "Te-127m 88.3": 88.3, "Te-125m 144.8": 144.8, "I-123 190.8": 190.8, "Te-123m 247.6": 247.6}


def decompose(g, taus=(TAU,), rebin=1):
    n = C[:, :, 3:, g].sum(2)            # [exp, cor, ch]
    x = X[:, :, 3:, g].sum(2)            # [exp, cor]
    if rebin > 1:
        n = n.reshape(n.shape[0], n.shape[1], -1, rebin).sum(3)
    nc = n.shape[1]
    ok = x > 200
    rows = np.argwhere(ok)
    A = np.zeros((len(rows), nc + len(taus) + 1))
    for r, (i, c) in enumerate(rows):
        A[r, c] = 1
        for j, tau in enumerate(taus):
            A[r, nc + j] = sat(day[i], tau) - sat(day.min(), tau)
        A[r, -1] = (day[i] - day.min()) / (day.max() - day.min())
    xx = x[ok]
    out = np.zeros((n.shape[2], len(taus) + 1)); err = np.zeros_like(out); base = np.zeros(n.shape[2]); chi = np.zeros(n.shape[2])
    for ch in range(n.shape[2]):
        y = n[:, :, ch][ok] / xx
        w = xx / np.sqrt(np.maximum(n[:, :, ch][ok], 25.0))      # 1/sigma of the rate
        Aw = A * w[:, None]
        co, *_ = np.linalg.lstsq(Aw, y * w, rcond=None)
        cov = np.linalg.inv(Aw.T @ Aw)
        out[ch], err[ch] = co[nc:], np.sqrt(np.diag(cov))[nc:]
        base[ch] = (co[:nc] * x.sum(0)).sum() / x.sum()
        chi[ch] = (((A @ co - y) * w) ** 2).sum() / (len(y) - A.shape[1])
    return out, err, base, chi


fig, axes = plt.subplots(3, 2, figsize=(15, 12), sharex=True)
res = {}
for g, name, norm in ((0, "science (per detector)", 17.0), (1, "blind", 1.0)):
    out, err, base, chi = decompose(g)
    res[g] = (out / norm / W, err / norm / W, base / norm / W)
    o, e, b = res[g]; b = np.where(b > 1e-6, b, np.nan); e = np.abs(e)
    full = sat(day.max()) - sat(day.min())
    axes[0, 0].errorbar(E, o[:, 0] * full, yerr=e[:, 0] * full, lw=0.9, elinewidth=0.3, label=name)
    axes[1, 0].errorbar(E, o[:, 1], yerr=e[:, 1], lw=0.9, elinewidth=0.3, label=name)
    axes[0, 1].errorbar(E, 100 * o[:, 0] * full / b, yerr=100 * e[:, 0] * full / b, lw=0.9, elinewidth=0.3, label=name)
    axes[1, 1].errorbar(E, 100 * o[:, 1] / b, yerr=100 * e[:, 1] / b, lw=0.9, elinewidth=0.3, label=name)
    axes[2, 0].plot(E, b, lw=0.9, label=name)
    axes[2, 1].plot(E, chi, lw=0.9, label=name)
axes[0, 0].set_title("part following the 59.4 d saturation curve: growth over the data span (counts/s/keV/det)", fontsize=9)
axes[1, 0].set_title("part rising linearly: growth over the data span (counts/s/keV/det)", fontsize=9)
axes[0, 1].set_title("same, % of the constant part", fontsize=9); axes[1, 1].set_title("same, % of the constant part", fontsize=9)
axes[2, 0].set_title("constant part", fontsize=9); axes[2, 0].set_yscale("log"); axes[2, 1].set_title("reduced chi2 of the fit per channel", fontsize=9)
axes[0, 1].set_ylim(-5, 15); axes[1, 1].set_ylim(-5, 25); axes[2, 1].set_ylim(0, 6)
for ax in axes.ravel():
    for nm, en in LINES.items():
        ax.axvline(en, color="C3", lw=0.5, ls=":")
    ax.axhline(0, color="0.5", lw=0.5); ax.set_xlim(20, 300); ax.legend(fontsize=7)
for nm, en in LINES.items():
    axes[0, 0].text(en, axes[0, 0].get_ylim()[1], nm, rotation=90, fontsize=6, va="top", ha="right", color="C3")
fig.tight_layout(); fig.savefig("D:/NeuBacH/m2/step0_decomposition.png", dpi=110)
np.savez("D:/NeuBacH/m2/step0_decomposition.npz", E=E, sci=np.stack(res[0][:2] + (res[0][2][:, None].repeat(2, 1),)), blind=np.stack(res[1][:2] + (res[1][2][:, None].repeat(2, 1),)))

# line positions in the saturating part (science)
o, e, b = res[0]
full = sat(day.max()) - sat(day.min())


def gauss_fit(y, yerr, lo, hi, mu0, s0):
    from scipy.optimize import curve_fit
    m = (E > lo) & (E < hi)
    f = lambda x, a, mu, s, c0, c1: a * np.exp(-0.5 * ((x - mu) / s) ** 2) + c0 + c1 * (x - mu0)
    p, cov = curve_fit(f, E[m], y[m], p0=[y[m].max(), mu0, s0, 0, 0], sigma=yerr[m], absolute_sigma=True)
    return p, np.sqrt(np.diag(cov))


for label, col, lo, hi, mu0, s0 in (("saturating part, peak near 67", 0, 55, 85, 67, 5), ("saturating part, peak near 40", 0, 33, 48, 40, 3),
                                    ("linear part, peak near 191", 1, 150, 235, 191, 11), ("linear part, peak near 31", 1, 27, 40, 32, 3), ("linear part, peak near 60", 1, 46, 82, 60, 6)):
    try:
        p, pe = gauss_fit(o[:, col], e[:, col], lo, hi, mu0, s0)
        print(f"{label}: centre {p[1]:.2f} +- {pe[1]:.2f} keV, sigma {abs(p[2]):.2f} +- {pe[2]:.2f} keV, area {p[0] * abs(p[2]) * np.sqrt(2 * np.pi) * (full if col == 0 else 1):.4f} counts/s/det")
    except Exception as ex:
        print(label, "fit failed", ex)
# share of the two parts in bands (science)
for lo, hi in ((27, 35), (37, 44), (47, 54), (55, 62), (63, 73), (84, 92), (100, 140), (141, 151), (180, 204), (240, 256)):
    m = (E > lo) & (E < hi)
    print(f"  {lo}-{hi} keV: saturating part +{100 * o[m, 0].sum() * full / b[m].sum():.1f}% of the constant part over the data span (at saturation {100 * o[m, 0].sum() / b[m].sum():.0f}%), linear part +{100 * o[m, 1].sum() / b[m].sum():.1f}%")
# does a second time constant do better? chi2 summed over channels 26-260 keV
m = (E > 26) & (E < 260)
for taus in ((TAU,), (TAU, 119.3 / np.log(2)), (30.0,), (150.0,), (300.0,)):
    out, err, base, chi = decompose(0, taus)
    print(f"time constants {[round(t, 1) for t in taus]} d: mean reduced chi2 {chi[m].mean():.3f}; in 60-75 keV {chi[(E > 60) & (E < 75)].mean():.3f}")
