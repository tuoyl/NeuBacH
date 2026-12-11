"""Is the stated variance of the product's component 'tie' too small inside the fit period, and what would setting it
right do to the shape pull? Card-free reading of mentor review 18; definition: docs/readings/2026-12-11-tie-prior.json.

    python -I scripts/harness/tie_prior.py <prereg.json> <out.json>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from neubach.eval import scorecard as SC
from neubach.products import background as PB

spec = importlib.util.spec_from_file_location("eaf", Path(__file__).parent / "errors_after_fit.py")
EAF = importlib.util.module_from_spec(spec); spec.loader.exec_module(EAF)
RUN, SEED, LOW95 = Path("D:/NeuBacH/runs/0056-xspec-form-reread"), 1018, 0.760


def raw(r, extra=None):
    res = r["o"] - r["b"] + (0.0 if extra is None else extra)
    w = 1.0 / (np.maximum(r["o"], 1.0) + r["rest"] ** 2)
    m = np.linalg.inv((r["S"] * w) @ r["S"].T)
    return m @ ((r["S"] * w) @ res), m


def scaled(c, t, k):
    c = c.copy(); c[t, :] *= np.sqrt(k); c[:, t] *= np.sqrt(k)
    return c


def numbers(rows, products, t, k):
    """With the prior variance of 'tie' multiplied by k: the injected-fit pulls, the statistic per channel, the level pull."""
    mine, chi, lev = [], [], []
    for r, p in zip(rows, products):
        c = scaled(r["C"], t, k)
        v = r["S"].T @ c @ r["S"] + np.diag(r["rest"] ** 2)                         # counts
        q = np.sqrt(np.diag(r["S"].T @ r["C"] @ r["S"] + np.diag(r["rest"] ** 2)) / np.diag(p["covariance"]))   # counts per unit of the file's covariance
        if k == 1.0:
            assert np.abs(v / np.outer(q, q) - p["covariance"]).max() < 1e-6 * np.abs(p["covariance"]).max(), r["obsid"]
        mine.append({**p, "covariance": v / np.outer(q, q)})
        x = r["o"] - r["b"]
        chi.append(float(x @ np.linalg.solve(v + np.diag(np.maximum(r["o"], 1.0)), x)) / len(x))
        band = SC.BANDS["26-100"]
        ob, bb = r["o"][band].sum(), r["b"][band].sum()
        one = np.zeros(len(x)); one[band] = 1.0
        lev.append((ob / bb - 1) / np.hypot(np.sqrt(one @ v @ one) / bb, np.sqrt(ob) / bb))
    z = SC.fit_pulls(mine, np.random.default_rng(SC.SEED + 56))
    worst = lambda j: (lambda pulls: float(pulls[np.argmax(np.abs(pulls - 1))]))(np.array([np.sqrt(np.nanmean(u[:, :, j] ** 2)) for u in z.values()]))   # noqa: E731
    return {"flux pull": worst(0), "shape pull": worst(1), "statistic per channel": float(np.mean(chi)), "level pull": float(np.sqrt(np.mean(np.square(lev))))}


def main():
    out = Path(sys.argv[2]); out.parent.mkdir(parents=True, exist_ok=True)
    card = json.loads((RUN / "scorecard.json").read_text(encoding="utf-8"))["metrics"]
    res, sets = {"prereg": sys.argv[1], "sets": {}}, {}
    rng = np.random.default_rng(SEED)
    for name in ("blank", "blank_new"):
        d = RUN / name / "product"
        rows = EAF.load(d)
        products = [PB.read(d / f"{r['obsid']}_he_bkg.pha") for r in rows]
        t, n = rows[0]["names"].index("tie"), len(rows)
        a, m = zip(*[raw(r) for r in rows])
        a2, ct, mt = np.array([x[t] ** 2 for x in a]), np.array([r["C"][t, t] for r in rows]), np.array([x[t, t] for x in m])
        z2 = a2 / (ct + mt)
        chk = [json.loads((d / f"{r['obsid']}_he_check.json").read_text(encoding="utf-8"))["tie"] for r in rows]
        nt, mode = np.array([c["seconds_not_tied"] for c in chk]), np.array([c["mode"] for c in chk])
        order = np.sort(z2)
        low = order[:int(round(0.95 * n))]
        half = rng.permutation(n) < n // 2
        zc = np.array([raw(r, rng.normal() * np.sqrt(r["C"][t, t]) * r["S"][t])[0][t] ** 2 if h else x for r, h, x in zip(rows, half, a2)]) / (ct + mt)
        dc, ec = float(zc[half].mean() - zc[~half].mean()), float(np.sqrt(2.0 / half.sum() + 2.0 / (~half).sum()))
        k = float(brentq(lambda k: np.mean(a2 / (k * ct + mt)) - 1.0, 0.05, 200.0))
        base = numbers(rows, products, t, 1.0)
        want = {"flux pull": card[f"{name}.product.inject_fit.flux_pull"]["value"], "shape pull": card[f"{name}.product.inject_fit.shape_pull"]["value"],
                "statistic per channel": card[f"{name}.product.chi2_dof"]["value"], "level pull": card[f"{name}.product.obs_pull_26-100"]["value"]}
        res["sets"][name] = {"n": n, "mean z2": float(z2.mean()), "error": float(np.sqrt(2.0 / n)), "median z2": float(np.median(z2)),
                             "mean of the lower 95 %": float(low.mean()), "share of the excess from the worst 5 %": float((order[len(low):] - 1).sum() / (z2 - 1).sum()),
                             "width": bool(low.mean() > LOW95 + 2 * np.sqrt(2.0 / n)),
                             "not tied 0 s / more": [int((nt == 0).sum()), float(z2[nt == 0].mean()) if (nt == 0).any() else None, int((nt > 0).sum()), float(z2[nt > 0].mean()) if (nt > 0).any() else None],
                             "per tie mode": {str(u): [int((mode == u).sum()), float(z2[mode == u].mean())] for u in np.unique(mode)},
                             "share of the tie's stated variance in its z (C / (C + m)), median": float(np.median(ct / (ct + mt))),
                             "factor k": k, "planted control": {"difference": dc, "error": ec, "recovered": bool(dc > 2 * ec)},
                             "unchanged covariance": base, "scorecard": want,
                             "instrument": {"pulls equal the scorecard's": bool(abs(base["flux pull"] - want["flux pull"]) < 1e-6 and abs(base["shape pull"] - want["shape pull"]) < 1e-6),
                                            "level pull within 0.03": bool(abs(base["level pull"] - want["level pull"]) < 0.03),
                                            "statistic within 0.03": bool(abs(base["statistic per channel"] - want["statistic per channel"]) < 0.03)}}
        sets[name] = (rows, products, t, k)
    l10 = json.loads(Path("out/harness/errors_after_fit/readings.json").read_text(encoding="utf-8"))["null"]
    res["reproduces the L10 reading"] = all(abs(res["sets"][n]["mean z2"] - l10[n]["components"]["tie"]["mean z2"]) < 0.01 for n in sets)
    for name, other in (("blank", "blank_new"), ("blank_new", "blank")):
        rows, products, t, _ = sets[name]
        k = sets[other][3]
        p = numbers(rows, products, t, k)
        p["factor from"], p["k"] = other, k
        p["inside"] = bool(p["shape pull"] <= 1.10 and all(0.85 <= p[q] <= 1.15 for q in ("flux pull", "statistic per channel", "level pull")))
        res["sets"][name]["predicted with the other set's factor"] = p
    s = res["sets"]
    sound = res["reproduces the L10 reading"] and all(all(v["instrument"].values()) and v["planted control"]["recovered"] for v in s.values())
    res["outcome"] = ("unknown" if not sound else "tail" if not all(v["width"] for v in s.values()) else
                      "holds" if all(v["predicted with the other set's factor"]["inside"] for v in s.values()) else "does not hold")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("outcome:", res["outcome"], "| reproduces L10:", res["reproduces the L10 reading"])
    for n, v in s.items():
        print(n, {q: (round(x, 3) if isinstance(x, float) else x) for q, x in v.items() if not isinstance(x, dict)})
        for q in ("planted control", "instrument", "unchanged covariance", "scorecard", "per tie mode", "predicted with the other set's factor"):
            print("   ", q, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v[q].items()})


if __name__ == "__main__":
    main()
