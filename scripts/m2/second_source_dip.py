import glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from neubach.products import background as PB, fit as F, response as R
from neubach.eval.source import CANONICAL
LN, SD = list(range(11, 16)), [6, 7, 8, 9, 10, 16, 17, 18, 19]
def dip(res, stat): return res[LN].mean() - res[SD].mean(), np.sqrt((stat[LN] ** 2).sum()) / 5
pts = []
for suite in ("crab_tested", "crab_after"):
    for f in sorted(glob.glob(f"D:/NeuBacH/runs/0039-chain-state/{suite}/product/*_he_bkg.pha")):
        q = PB.read(f)
        src = lambda x: q["exposure"] * (R.powerlaw(q["energy"], x[0], x[1]) @ q["response"])
        r = F.fit_source(q["observed"], q["background"], src, CANONICAL, q["covariance"]); m = src(r.x)
        d, e = dip((q["observed"] - q["background"]) / m - 1, np.sqrt(q["observed"]) / m)
        pts.append(("Crab", (q["background"] / m)[LN].mean(), d, e))
z = np.load("E:/NeuBacH/src1820_m2allc1/residuals.npz")
for i in range(len(z["obsid"])):
    d, e = dip(z["res"][i], z["stat"][i]); pts.append(("MAXI J1820+070", z["bs"][i][LN].mean(), d, e))
x, y, e = (np.array([p[k] for p in pts], float) for k in (1, 2, 3))
e = np.hypot(e, 0.003)                       # 0.3 % for the continuum model, the scatter of Crab
w = 1 / e ** 2
out = {}
for name, A in (("constant in the source (response)", np.ones((len(x), 1))), ("proportional to background / source", x[:, None]), ("both", np.column_stack([np.ones(len(x)), x]))):
    c = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ y); cov = np.linalg.inv((A * w[:, None]).T @ A)
    out[name] = c
    print(f"{name}: coefficients (%) {np.round(100 * c, 3)} +- {np.round(100 * np.sqrt(np.diag(cov)), 3)}; chi2 {float((w * (y - A @ c) ** 2).sum()):.1f} for {len(x)} points")
for n in ("Crab", "MAXI J1820+070"):
    k = [p[0] == n for p in pts]; print(n, "bkg/src", np.round(x[k], 2), "dip %", np.round(100 * y[k], 2), "+-", np.round(100 * e[k], 2))
fig, a = plt.subplots(figsize=(7.2, 4.6))
for n, c in (("Crab", "#1f5fa8"), ("MAXI J1820+070", "#c8641e")):
    k = np.array([p[0] == n for p in pts]); a.errorbar(x[k], 100 * y[k], 100 * e[k], fmt="o", color=c, ms=4, lw=1, label=n)
g = np.geomspace(0.2, 7, 100)
a.plot(g, 100 * out["constant in the source (response)"][0] * np.ones_like(g), color="0.2", lw=1.3, label="constant share of the source (response)")
a.plot(g, 100 * out["proportional to background / source"][0] * g, color="0.2", lw=1.3, ls="--", label="proportional to background / source")
a.set_xscale("log"); a.axhline(0, color="k", lw=0.5); a.set_ylim(-9, 3)
a.set_xticks([0.3, 1, 3, 6]); a.set_xticklabels(["0.3", "1", "3", "6"])
a.set_xlabel("background / source at 60-72 keV"); a.set_ylabel("net spectrum at 60-72 keV minus its neighbours (%)")
a.set_title("The dip at 60-72 keV does not grow with the background share"); a.legend(frameon=False, fontsize=8, loc="lower left"); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("C:/Users/youli/Documents/Work/NeuBacH/out/harness/dip_second_source.png", dpi=140)
