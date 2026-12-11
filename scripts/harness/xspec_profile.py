"""The fits in which the scorecard's first emulation of XSPEC stopped short: where it stopped, what makes it stop, and
whether the statistic has one minimum or two along the shape parameter (H29, conditions 2 and 3 of mentor review 15).

    python -I scripts/harness/xspec_profile.py <pull_off json of xspec_pull_off.py> <out.json> [<figure.png>]

For every (observation, spectrum, flux) of "fits apart", one new draw (seed below):
  - the minimiser of the first emulation (x_scale = max(|start|, 1e-3), scipy's default tolerances): the statistic at
    its start (amplitudes 0), at its stop, the amplitudes at the stop, scipy's reason for stopping;
  - the same with one setting changed at a time (x_scale "jac" alone; the tolerances 1e-12 alone) and with both (the
    repair, neubach.products.xspec.fit_full);
  - the profile of the statistic along the shape parameter: at every value the flux and the 11 amplitudes are solved
    exactly (the model is linear in them), so the profile has no minimiser in it; its local minima are counted.
No threshold: it explains, it does not judge.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from neubach.eval import scorecard as SC
from neubach.eval import source as SRC
from neubach.products import background as PB
from neubach.products import response as R
from neubach.products import xspec as XS

src, out = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2])
d = Path(src["run"]) / src["suite"] / "product"
band, rng, rows = SC.BANDS["26-100"], np.random.default_rng(560057), []
for obsid, name, flux in sorted({(a["obsid"], a["spectrum"], a["mCrab"]) for a in src["fits apart"]}):
    p, v = PB.read(d / f"{obsid}_he_bkg.pha"), XS.view(d / f"{obsid}_he_bkg.pha")
    index, fold = SC.INJECTION_SPECTRA[name]
    crab = 1e-3 * p["exposure"] * (R.powerlaw(p["energy"], *SRC.CANONICAL) @ p["response"])[band].sum()

    def unit(shape):
        f = R.powerlaw(p["energy"], 1.0, index if fold is not None else shape)
        u = (f if fold is None else f * np.exp(-np.sqrt(p["energy"][1:] * p["energy"][:-1]) / shape)) @ p["response"]
        return crab * u / u[band].sum()
    lo, hi = (0.0, 6.0) if fold is None else (3.0, 500.0)
    true = index if fold is None else fold
    model = lambda x: x[0] * unit(min(max(x[1], lo), hi))                                 # noqa: E731
    o = p["observed"] + rng.poisson(flux * unit(true))
    sd, k = np.sqrt(np.maximum(o, 1.0) + v["error"] ** 2), len(v["shapes"])
    res = lambda x: np.concatenate([(o - p["background"] - model(x[:2]) - x[2:] @ v["shapes"]) / sd, x[2:]])   # noqa: E731
    x0 = np.array([flux, true] + [0.0] * k)

    def run(**settings):
        f = least_squares(res, x0, **settings)
        return {"flux, shape": f.x[:2].tolist(), "statistic": float(2 * f.cost), "amplitudes": f.x[2:].tolist(), "largest |amplitude|": float(np.abs(f.x[2:]).max()),
                "stopped because": f.message, "evaluations": int(f.nfev)}
    first = np.maximum(np.abs(x0), 1e-3)
    tight = {"xtol": 1e-12, "ftol": 1e-12, "gtol": 1e-12}
    grid = np.linspace(lo, hi, 601) if fold is None else np.geomspace(lo, hi, 601)
    profile = []
    for s in grid:                                             # flux and amplitudes solved exactly at this shape
        g = np.column_stack([unit(s) / sd] + [w / sd for w in v["shapes"]])
        pen = np.diag([0.0] + [1.0] * k)
        c = np.linalg.solve(g.T @ g + pen, g.T @ ((o - p["background"]) / sd))
        r = (o - p["background"]) / sd - g @ c
        profile.append((float(r @ r + c[1:] @ c[1:]), float(c[0])))
    stat = np.array([q[0] for q in profile])
    minima = [i for i in range(1, len(grid) - 1) if stat[i] < stat[i - 1] and stat[i] < stat[i + 1]] + ([0] if stat[0] < stat[1] else []) + ([len(grid) - 1] if stat[-1] < stat[-2] else [])
    rows.append({"obsid": obsid, "spectrum": name, "mCrab": flux, "true flux, shape": [flux, true], "statistic at the start, amplitudes 0": float((res(x0) ** 2).sum()),
                 "first emulation": run(x_scale=first), "x_scale jac alone": run(x_scale="jac"), "tolerances 1e-12 alone": run(x_scale=first, **tight),
                 "repair (both)": run(x_scale="jac", **tight),
                 "profile": {"shape": grid.tolist(), "statistic": stat.tolist(), "flux": [q[1] for q in profile]},
                 "local minima of the profile (shape, flux, statistic)": [[float(grid[i]), profile[i][1], profile[i][0]] for i in sorted(minima)]})
res_all = {"source": sys.argv[1], "seed": 560057, "rows": rows}
out.write_text(json.dumps(res_all, indent=1), encoding="utf-8")
for r in rows:
    print(r["obsid"], r["spectrum"], "| start", round(r["statistic at the start, amplitudes 0"], 1))
    for key in ("first emulation", "x_scale jac alone", "tolerances 1e-12 alone", "repair (both)"):
        q = r[key]
        print(f"   {key:24s} x {np.round(q['flux, shape'], 2)} stat {q['statistic']:.2f} max|a| {q['largest |amplitude|']:.2f} nfev {q['evaluations']} : {q['stopped because'][:60]}")
    print("   minima of the profile:", [[round(x, 2) for x in m] for m in r["local minima of the profile (shape, flux, statistic)"]])
if len(sys.argv) > 3:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for a, r in zip(ax.ravel(), rows):
        g, s = np.array(r["profile"]["shape"]), np.array(r["profile"]["statistic"])
        a.plot(g, s - s.min(), color="#1f2430", lw=1.5)
        for key, c, m in (("first emulation", "#c2410c", "x"), ("repair (both)", "#1d4ed8", "o")):
            q = r[key]
            a.plot(q["flux, shape"][1], q["statistic"] - s.min(), m, color=c, ms=9, mew=2, label={"first emulation": "第一版模拟停在这里", "repair (both)": "修复后的模拟"}[key])
        a.axvline(r["true flux, shape"][1], color="#9ca3af", lw=0.8, ls=":")
        a.set_ylim(-2, 60); a.set_xscale("log" if r["spectrum"] == "cut-off" else "linear")
        a.set_title(f"{r['obsid']}  {r['spectrum']} {r['mCrab']:g} mCrab", fontsize=10, loc="left")
        a.set_xlabel("折叠能量 (keV)" if r["spectrum"] == "cut-off" else "光子指数"); a.set_ylabel("统计量 − 最小值（流量与 11 个幅度已精确求解）")
        a.spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(sys.argv[3], dpi=120)
