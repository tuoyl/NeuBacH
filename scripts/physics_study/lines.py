"""Step 0: three difference spectra at full resolution, science detectors and blind detector."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.set_printoptions(linewidth=250, suppress=True, precision=3)
z = np.load("D:/NeuBacH/m2/cells.npz")
LAUNCH = 172_108_800.0            # 2017-06-15 in seconds since 2012-01-01
day = (z["time"] - LAUNCH) / 86400.0
C, X = z["counts"], z["expo"]     # [exp, cor, tsaa, group, ch], [exp, cor, tsaa, group]
E = 15.0 + (np.arange(256) + 0.5) * 370.0 / 256.0
W = 370.0 / 256.0
print("exposures", len(day), "days since launch", day.min().round(1), day.max().round(1))
LINES = {"I/Te K 31.8": 31.8, "I-125 L 40.4": 40.4, "Ta Ka 57.5": 57.5, "Ta Kb 65.2": 65.2, "I-125 K 67.3": 67.3, "Te-127m 88.3": 88.3,
         "Te-125m 144.8": 144.8, "I-123 L 164": 164.0, "I-123 K 190.8": 190.8, "Te-123m 247.6": 247.6}


def rate(sel_exp, cells, g):
    """Rate spectrum per detector (counts/s/keV), averaged over the cells with given weights."""
    n = C[sel_exp][:, :, :, g].sum(0)              # [cor, tsaa, ch]
    x = X[sel_exp][:, :, :, min(g, 1) if g < 2 else 0].sum(0)
    return n, x


def diff(sel_a, cells_a, sel_b, cells_b, g):
    """Spectrum of selection b minus selection a over matched cells (lists of (cor, tsaa) pairs)."""
    na, xa = rate(sel_a, None, g)
    nb, xb = rate(sel_b, None, g)
    num, var, wsum, base = 0, 0, 0, 0
    for (ca, ta), (cb, tb) in zip(cells_a, cells_b):
        if xa[ca, ta] < 500 or xb[cb, tb] < 500:
            continue
        w = min(xa[ca, ta], xb[cb, tb])
        ra, rb = na[ca, ta] / xa[ca, ta], nb[cb, tb] / xb[cb, tb]
        num = num + w * (rb - ra); base = base + w * ra
        var = var + w ** 2 * (na[ca, ta] / xa[ca, ta] ** 2 + nb[cb, tb] / xb[cb, tb] ** 2)
        wsum += w
    return num / wsum / W, np.sqrt(var) / wsum / W, base / wsum / W


nc, nt = C.shape[1], C.shape[2]
allexp = np.ones(len(day), bool)
early, late = day < day.min() + 60, day > day.max() - 75
far = [(c, t) for c in range(nc) for t in (3, 4)]
specs = {
    "slow: last 75 d minus first 60 d (same rigidity, >3000 s after SAA)": (early, far, late, far),
    "after SAA: <600 s minus >6000 s after SAA (same rigidity)": (allexp, [(c, 4) for c in range(nc)], allexp, [(c, 0) for c in range(nc)]),
    "prompt: rigidity <5 GV minus >13 GV (>3000 s after SAA)": (allexp, [(5, 3), (5, 4)], allexp, [(0, 3), (0, 4)]),
}
fig, axes = plt.subplots(4, 2, figsize=(15, 17), sharex=True)
out = {}
for row, (name, (sa, ca, sb, cb)) in enumerate(specs.items(), start=1):
    for g, lab in ((0, "science (per detector)"), (1, "blind")):
        d, e, base = diff(sa, ca, sb, cb, g)
        if g == 0:
            d, e, base = d / 17, e / 17, base / 17
        out[(row, g)] = (d, e, base)
        ax = axes[row, 0]
        ax.errorbar(E, d, yerr=e, fmt="-", lw=0.9, elinewidth=0.4, label=lab)
        axes[row, 1].errorbar(E, 100 * d / base, yerr=100 * e / base, fmt="-", lw=0.9, elinewidth=0.4, label=lab)
    axes[row, 0].set_title(name, fontsize=9); axes[row, 0].set_ylabel("difference (counts/s/keV/det)")
    axes[row, 1].set_title("same, in % of the spectrum subtracted", fontsize=9)
    axes[row, 0].axhline(0, color="0.5", lw=0.5); axes[row, 1].axhline(0, color="0.5", lw=0.5)
# total spectrum
for g, lab in ((0, "science (per detector)"), (1, "blind")):
    n, x = rate(allexp, None, g)
    s = n[:, 3:].sum((0, 1)) / x[:, 3:].sum() / W / (17 if g == 0 else 1)
    out[(0, g)] = s
    axes[0, 0].plot(E, s, lw=0.9, label=lab)
n, x = rate(allexp, None, 2)
axes[0, 0].plot(E, n[:, 3:].sum((0, 1)) / x[:, 3:].sum() / W / 17, lw=0.7, color="0.5", label="science, veto-tagged")
axes[0, 0].set_yscale("log"); axes[0, 0].set_title("whole year, >3000 s after SAA", fontsize=9)
axes[0, 1].plot(E, out[(0, 0)] / out[(0, 1)], lw=0.9); axes[0, 1].set_title("science / blind, per detector", fontsize=9); axes[0, 1].set_ylim(0.8, 1.3)
for ax in axes.ravel():
    for nm, en in LINES.items():
        ax.axvline(en, color="C3", lw=0.5, ls=":")
    ax.set_xlim(20, 300); ax.legend(fontsize=7)
for nm, en in LINES.items():
    axes[0, 0].text(en, axes[0, 0].get_ylim()[1], nm, rotation=90, fontsize=6, va="top", ha="right", color="C3")
axes[1, 1].set_ylim(-5, 40); axes[2, 1].set_ylim(-5, 60); axes[3, 1].set_ylim(-5, 120)
axes[-1, 0].set_xlabel("Energy (keV)"); axes[-1, 1].set_xlabel("Energy (keV)")
fig.tight_layout(); fig.savefig("D:/NeuBacH/m2/step0_spectra.png", dpi=110)
np.savez("D:/NeuBacH/m2/step0_spectra.npz", E=E, **{f"r{r}_g{g}": np.array(v) for (r, g), v in out.items()})

# numbers: 8-channel groups
print("\nenergy (keV), slow difference science & blind (% of early spectrum), after-SAA difference (%), prompt difference (%)")
for a in range(6, 176, 4):
    sl = slice(a, a + 4)
    line = f"{E[a] - W / 2:6.1f}-{E[a + 3] + W / 2:6.1f}"
    for r in (1, 2, 3):
        for g in (0, 1):
            d, e, b = out[(r, g)]
            line += f"  {100 * d[sl].sum() / b[sl].sum():6.1f}"
        line += " |"
    line += f"  rate {out[(0, 0)][sl].mean():.3f}  sci/blind {out[(0, 0)][sl].sum() / out[(0, 1)][sl].sum():.3f}"
    print(line)
