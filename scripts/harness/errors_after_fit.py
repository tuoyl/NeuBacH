"""L10, the card-free reading of mentor review 17: do the product's named shapes carry more variance than stated, growing
with the time since the end of the fit? Definition, thresholds and outcomes: docs/readings/2026-12-11-errors-after-fit.json.

    python -I scripts/harness/errors_after_fit.py <prereg.json> <out.json> [<figure.png>]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import spearmanr

from neubach.products import background as PB
from neubach.products import xspec as XS

NAMED, LEVEL, SEED, EPOCH = ("slope", "gain", "line 191 keV"), "level", 1017, pd.Timestamp("2012-01-01")
FIT_END = {"cut 2022": "2023-01-01", "cut 2023": "2024-01-01", "raise (fit to 2025-02)": "2025-03-01"}


def load(directory: Path, fit_end: float | None = None) -> list[dict]:
    rows = []
    for f in sorted(directory.glob("*_he_bkg.pha")):
        p = PB.read(f)
        if p["flags"]:
            continue
        with fits.open(f) as h:
            names, shape, c = [str(x).strip() for x in h["NUISANCE"].data["NAME"]], np.asarray(h["NUISANCE"].data["SHAPE"], float), np.asarray(h["NUISCOV"].data, float)
            rest = np.asarray(h["SPECTRUM"].data["REST_ERR"], float)
        b = np.asarray(p["background"], float)
        v = XS.view(f)                                  # the error of the rest and the correlated part IN COUNTS, as the scorecard's fits use them
        s, e = shape * b, np.asarray(v["error"], float)
        if not np.allclose(s.T @ c @ s, v["shapes"].T @ v["shapes"], rtol=1e-3, atol=1e-6 * np.abs(v["shapes"].T @ v["shapes"]).max()):
            s = shape * (e / np.where(rest > 0, rest, 1.0))    # the file's own unit, taken from its rest
        assert np.allclose(s.T @ c @ s, v["shapes"].T @ v["shapes"], rtol=1e-3, atol=1e-5 * np.abs(v["shapes"].T @ v["shapes"]).max()), f
        k = json.loads(Path(str(f).replace("_bkg.pha", "_check.json")).read_text(encoding="utf-8"))["period"]
        rows.append({"obsid": f.name[:11], "names": names, "S": s, "C": c, "rest": e, "o": np.asarray(p["observed"], float), "b": b,
                     "start": k["start"], "days": (k["start"] - (fit_end if fit_end is not None else k["tested_until"] - PB.TESTED_AFTER_TRAINING)) / 86400.0})
    return rows


def amplitudes(r: dict, extra=None) -> tuple[np.ndarray, float]:
    res = r["o"] - r["b"] + (0.0 if extra is None else extra)
    w = 1.0 / (np.maximum(r["o"], 1.0) + r["rest"] ** 2)
    m = np.linalg.inv((r["S"] * w) @ r["S"].T)
    a = m @ ((r["S"] * w) @ res)
    left = res - a @ r["S"]
    return a / np.sqrt(np.diag(r["C"]) + np.diag(m)), float((w * left ** 2).sum() / (len(res) - len(a)))


def segment(z: np.ndarray, rest: np.ndarray, names: list[str]) -> dict:
    n = len(z)
    out = {"n": n, "rest per dof": {"mean": float(rest.mean()), "error": float(np.sqrt(2.0 / (28 * n)))}, "components": {}}
    for k, name in enumerate(names):
        out["components"][name] = {"mean z": float(z[:, k].mean()), "sd z": float(z[:, k].std(ddof=1)), "mean z2": float((z[:, k] ** 2).mean()), "error": float(np.sqrt(2.0 / n)),
                                   "under-stated": bool((z[:, k] ** 2).mean() > 1 + 2 * np.sqrt(2.0 / n))}
    others = [x for x in names if x not in NAMED and x != LEVEL]
    worst = max(others, key=lambda x: out["components"][x]["mean z2"])
    out["the other seven"] = {"largest mean z2": out["components"][worst]["mean z2"], "which": worst, "threshold": float(1 + 2.7 * np.sqrt(2.0 / n))}
    return out


def grows(near: dict, far: dict, name: str) -> dict:
    a, b = near["components"][name], far["components"][name]
    d, e = b["mean z2"] - a["mean z2"], float(np.sqrt(2.0 / near["n"] + 2.0 / far["n"]))
    return {"far minus near": d, "error": e, "grows": bool(d > 2 * e and b["under-stated"])}


def split(rows, edge):
    z, rest = zip(*[amplitudes(r) for r in rows])
    z, rest, days, names = np.array(z), np.array(rest), np.array([r["days"] for r in rows]), rows[0]["names"]
    near, far = segment(z[days <= edge], rest[days <= edge], names), segment(z[days > edge], rest[days > edge], names)
    d, e = far["rest per dof"]["mean"] - near["rest per dof"]["mean"], float(np.sqrt(2.0 / (28 * near["n"]) + 2.0 / (28 * far["n"])))
    return {"edge, days": edge, "days": [float(days.min()), float(days.max())], "near": near, "far": far, "growth": {c: grows(near, far, c) for c in NAMED + (LEVEL,)},
            "rest": {"far minus near": d, "error": e, "grows": bool(d > 2 * e)}}, z, days


def distances(fit_end: str, out: Path) -> dict:
    f = out / f"state-range-{fit_end}.json"
    if not f.exists():
        until = str((pd.Timestamp(fit_end) + pd.DateOffset(months=30)).date()) if fit_end < "2025" else "2025-09-01"
        subprocess.run([sys.executable, "-I", "scripts/harness/state_range.py", "--fit-end", fit_end, "--until", until, "--out", str(f), "--figure", str(f.with_suffix(".png"))], check=True)
    return {k: v["distance"] for k, v in json.loads(f.read_text(encoding="utf-8"))["months"].items()}


def main():
    pre, out = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    res, pooled, keep = {"prereg": sys.argv[1], "references": {}, "null": {}}, {"z": [], "days": [], "dist": []}, {}
    for name in FIT_END:
        rows = load(Path(pre["inputs"][name]), (pd.Timestamp(FIT_END[name]) - EPOCH).total_seconds() if name == "cut 2023" else None)   # amendment 1 of the pre-registration
        r, z, days = split(rows, 98.0 if name.startswith("raise") else 180.0)
        dist = distances(FIT_END[name], out.parent)
        month = [str((EPOCH + pd.Timedelta(seconds=q["start"])).to_period("M")) for q in rows]
        dd = np.array([dist.get(m, np.nan) for m in month])
        r["state distance"] = {"observations with a distance": int(np.isfinite(dd).sum()), "range": [float(np.nanmin(dd)), float(np.nanmax(dd))] if np.isfinite(dd).any() else None}
        res["references"][name], keep[name] = r, (z, days, rows[0]["names"])
        if not name.startswith("raise"):
            pooled["z"].append(z); pooled["days"].append(days); pooled["dist"].append(dd)
    nulls = {}
    for d in pre["inputs"]["null (fit period, cross-predictions)"]:
        rows = load(Path(d))
        z, rest = zip(*[amplitudes(r) for r in rows])
        nulls[Path(d).parent.name] = rows
        res["null"][Path(d).parent.name] = segment(np.array(z), np.array(rest), rows[0]["names"])
    names = keep["cut 2022"][2]
    res["null is sound"] = {c: all(abs(s["components"][c]["mean z2"] - 1) <= 2 * s["components"][c]["error"] or s["components"][c]["mean z2"] < 1 for s in res["null"].values()) for c in NAMED + (LEVEL,)}
    # the competing covariate
    z, days, dist = np.concatenate(pooled["z"]), np.concatenate(pooled["days"]), np.concatenate(pooled["dist"])
    ok, rng, cov = np.isfinite(dist), np.random.default_rng(SEED), {}
    for c in NAMED:
        v = z[ok, names.index(c)] ** 2
        boot = np.array([(lambda i: (spearmanr(v[i], days[ok][i])[0], spearmanr(v[i], dist[ok][i])[0]))(rng.integers(0, ok.sum(), ok.sum())) for _ in range(1000)])
        rd, rs = spearmanr(v, days[ok])[0], spearmanr(v, dist[ok])[0]
        e = float((boot[:, 0] - boot[:, 1]).std())
        cov[c] = {"n": int(ok.sum()), "with days": [float(rd), float(boot[:, 0].std())], "with the state distance": [float(rs), float(boot[:, 1].std())], "difference": [float(rd - rs), e],
                  "reading": "favours time" if rd - rs > 2 * e else "favours the states" if rs - rd > 2 * e else "cannot be separated"}
    res["competing covariate"] = cov
    res["days against the state distance, Spearman"] = float(spearmanr(days[ok], dist[ok])[0])
    # the planted control
    rows = sorted(nulls["blank_new"], key=lambda r: r["start"])
    d = np.linspace(0.0, 360.0, len(rows)); k = names.index("slope"); rng = np.random.default_rng(SEED)
    zc, rc = zip(*[amplitudes(r, rng.normal() * np.sqrt(2.0 * r["C"][k, k]) * (t / 360.0) * r["S"][k]) for r, t in zip(rows, d)])
    zc, rc = np.array(zc), np.array(rc)
    near, far = segment(zc[d <= 180], rc[d <= 180], names), segment(zc[d > 180], rc[d > 180], names)
    res["planted control"] = {c: grows(near, far, c) for c in NAMED + (LEVEL,)}
    res["planted control"]["recovered"] = bool(res["planted control"]["slope"]["grows"] and not any(res["planted control"][c]["grows"] for c in ("gain", "line 191 keV", LEVEL)))
    # the outcome
    count = {c: sum(res["references"][n]["growth"][c]["grows"] and not res["references"][n]["rest"]["grows"] for n in FIT_END) for c in NAMED}
    rest_only = sum(res["references"][n]["rest"]["grows"] and not any(res["references"][n]["growth"][c]["grows"] for c in NAMED) for n in FIT_END)
    res["references in which it grows (and the rest does not)"] = count
    res["instrument check"] = "per null segment the mean statistic per channel with the whole stated covariance must be near 1 (scorecard: chi2_dof 0.97-0.98)"
    for d, rows_ in nulls.items():
        q = [(lambda r, x: float(x @ np.linalg.solve(r["S"].T @ r["C"] @ r["S"] + np.diag(np.maximum(r["o"], 1.0) + r["rest"] ** 2), x)) / len(x))(r, r["o"] - r["b"]) for r in rows_]
        res["null"][d]["statistic per channel with the whole covariance"] = float(np.mean(q))
    res["outcome"] = ("unknown" if not res["planted control"]["recovered"] else "holds" if max(count.values()) >= 2 else "in the rest" if rest_only >= 2 else "flat in time")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("outcome:", res["outcome"], "| grows in references:", count, "| control recovered:", res["planted control"]["recovered"], "| null sound:", res["null is sound"])
    for n, r in res["references"].items():
        print(n, "days", [round(x) for x in r["days"]], "n", r["near"]["n"], r["far"]["n"], "rest", round(r["near"]["rest per dof"]["mean"], 2), round(r["far"]["rest per dof"]["mean"], 2))
        for c in NAMED + (LEVEL,):
            a, b = r["near"]["components"][c], r["far"]["components"][c]
            print(f"   {c:13s} near z2 {a['mean z2']:.2f} (mean {a['mean z']:+.2f}, sd {a['sd z']:.2f})  far z2 {b['mean z2']:.2f} (mean {b['mean z']:+.2f}, sd {b['sd z']:.2f})  grows {r['growth'][c]['grows']}")
        print("   other seven:", r["near"]["the other seven"], r["far"]["the other seven"])
    for n, s in res["null"].items():
        print("null", n, "chi2/channel with the whole covariance", round(s["statistic per channel with the whole covariance"], 3))
        print("null", n, s["n"], {c: round(s["components"][c]["mean z2"], 2) for c in NAMED + (LEVEL,)}, "rest", round(s["rest per dof"]["mean"], 2), "others", s["the other seven"])
    print("covariate:", {c: v["reading"] for c, v in cov.items()}, "days~distance", round(res["days against the state distance, Spearman"], 2))
    if len(sys.argv) > 3:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        comps = NAMED + (LEVEL,)
        fig, ax = plt.subplots(1, len(comps), figsize=(15, 4.2), sharey=True)
        cols = {"cut 2022": "#1d4ed8", "cut 2023": "#0f766e", "raise (fit to 2025-02)": "#c2410c"}
        lab = {"cut 2022": "拟合到 2022 年底", "cut 2023": "拟合到 2023 年底", "raise (fit to 2025-02)": "拟合到 2025-02（抬轨后）"}
        for a, c in zip(ax, comps):
            for n, (z, days, nm) in keep.items():
                v, order = z[:, nm.index(c)] ** 2, np.argsort(days)
                edges = np.array_split(order, max(2, len(order) // 15))
                a.errorbar([days[i].mean() for i in edges], [v[i].mean() for i in edges], yerr=[np.sqrt(2.0 / len(i)) for i in edges], fmt="o-", ms=4, lw=1.2, color=cols[n], label=lab[n])
            for s in res["null"].values():
                a.axhline(s["components"][c]["mean z2"], color="#9ca3af", lw=0.8, ls=":")
            a.axhline(1.0, color="#1f2430", lw=0.8)
            a.set_title({"slope": "斜率", "gain": "增益", "line 191 keV": "191 keV 线", "level": "水平"}[c], loc="left", fontsize=11)
            a.set_xlabel("拟合期结束后的天数"); a.set_yscale("log"); a.spines[["top", "right"]].set_visible(False)
        ax[0].set_ylabel("幅度² / 给出的方差（1 = 误差为真）"); ax[0].legend(frameon=False, fontsize=8)
        fig.suptitle("拟合期之后：产品各形状的实际幅度与给出误差之比（未标记的空天区观测；虚线为拟合期内的值）", fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(sys.argv[3], dpi=120)


if __name__ == "__main__":
    main()
