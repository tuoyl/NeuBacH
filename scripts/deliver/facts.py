"""The numbers and figures of the delivery text, from the judged runs: nothing in docs/delivery is typed by hand.

    python -I scripts/deliver/facts.py [--run D:/NeuBacH/runs/0056-xspec-form-reread] [--forward D:/NeuBacH/runs/raise-reference-unified]
            [--official out/report/stage_full/assess.json] [--direction out/harness/level_offset/readings.json] [--out docs/delivery]

Written: <out>/facts.json and <out>/figs/{bands,single_observation,direction}.png.
  periods            the default product on blank sky in three periods: inside the fit before and after 2020-07
                     (cross-predictions: every observation by a fit that has not seen it) and the half year after the
                     fit, after the orbit raise (forward). Mean residual and scatter per band, chi2, usable time.
  single observation the level of 26-100 keV per observation: 90th percentile, share beyond 1 %, worst; unflagged and
                     flagged, and by the kind of flag (from the check files of the run); and what the background file
                     itself states for that level (the covariance summed over 26-100 keV) against what it is: the
                     rms of level / (stated error and counting error together), 1 when the stated error is true
  official           the comparison with the official model on the observations run through hpipeline on the server
  direction          the shape of the level offset over the 39 bins (direct output of the model)
Residual = observed / predicted - 1: positive means the model is too low.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

BANDS = ["27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
PERIODS = {"blank": "2017-11 至 2020-06（拟合期内，交叉预言）", "blank_new": "2020-07 至 2025-02（拟合期内，交叉预言）", "sealed_forward_2": "2025-09 至 12（拟合之后，前向，封存的 42 次）"}
SEALED = "sealed_forward_2"


def summary_rows(card: Path, column: int) -> dict:
    """Rows of a file written by scripts/harness/sealed_read.py card (summary numbers of two sealed runs; the sealed
    scorecards themselves are not opened): key -> {value, se}; column 0 is the first run, 1 the second."""
    out = {}
    for line in card.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\S+)\s+(\S+) \+/- (\S+) \(n \d+\)\s+(\S+) \+/- (\S+) \(n \d+\)", line)
        if m:
            out[m.group(1)] = {"value": float(m.group(2 + 2 * column)), "se": float(m.group(3 + 2 * column))}
    return out


def stats(v: np.ndarray) -> dict:
    v = np.asarray(v, float)
    if not len(v):
        return {"observations": 0}
    return {"observations": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "rms": float(np.sqrt((v ** 2).mean())),
            "p90": float(np.percentile(np.abs(v), 90)), "beyond1": float(100 * (np.abs(v) > 1).mean()), "worst": float(np.abs(v).max())}


def stated_level(directory: Path, obsid: str) -> tuple[float, float, float]:
    """Of one product: the level of 26-100 keV (observed / predicted - 1), the 1 sigma the covariance of the background
    file states for it, and the counting error of the observed counts; all in percent."""
    from astropy.io import fits
    b, s = directory / f"{obsid}_he_bkg.pha", directory / f"{obsid}_he_src.pha"
    if not (b.exists() and s.exists()):
        return (np.nan, np.nan, np.nan)
    with fits.open(b) as h:
        rate, C = np.asarray(h[1].data["RATE"], float)[:21], np.asarray(h["COVAR"].data, float)[:21, :21]
    with fits.open(s) as h:
        counts, exposure = np.asarray(h[1].data["COUNTS"], float)[:21], float(h[1].header["EXPOSURE"])
    w, predicted = rate / rate.sum(), rate.sum() * exposure
    return (100 * (counts.sum() / predicted - 1), 100 * float(np.sqrt(w @ C @ w)), 100 * float(np.sqrt(counts.sum())) / predicted)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/v1.1-baseline"))
    ap.add_argument("--sealed-card", type=Path, default=Path("docs/experiments/sealed-0004-card.txt"), help="summary rows of sealed run 4: first column v1.0, second the update")
    ap.add_argument("--sealed-batch", type=Path, default=Path("docs/experiments/sealed-0004-batch.json"))
    ap.add_argument("--official", type=Path, default=Path("out/report/stage_full/assess.json"))
    ap.add_argument("--direction", type=Path, default=Path("out/harness/level_offset/readings.json"))
    ap.add_argument("--out", type=Path, default=Path("docs/delivery"))
    a = ap.parse_args()
    (a.out / "figs").mkdir(parents=True, exist_ok=True)
    cards = {"blank": a.run, "blank_new": a.run}
    facts = {"sources": {k: str(v / "scorecard.json") for k, v in cards.items()}, "periods": {}, "single_observation": {}}
    levels = {}
    for name, run in cards.items():
        card = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))
        m = card["metrics"]
        get = lambda k: {"value": m[k]["value"], "se": m[k].get("se")} if k in m else None   # noqa: E731
        facts["periods"][name] = {"label": PERIODS[name], "created": card.get("created"), "name": card.get("name"),
                                  "bias": {b: get(f"{name}.product.bias_{b}") for b in ["26-100"] + BANDS},
                                  "sigma": {b: get(f"{name}.product.sigma_{b}") for b in ["26-100"] + BANDS},
                                  **{k: get(f"{name}.product.{k}") for k in ("chi2_dof", "time_ratio", "occulted", "flagged", "lc_z_good", "lc_z_added", "lc_sigma_good", "lc_sigma_added",
                                                                              "obs_p90_26-100", "obs_beyond1_26-100", "obs_worst_26-100")}}
        rows = card["suites"][name]["cases"]["product"]["observations"]
        lv = np.array([100 * r["residual"]["26-100"] for r in rows]); fl = np.array([r["flags"] > 0 for r in rows])
        kinds, by_kind = Counter(), {}
        stated = np.array([stated_level(run / name / "product", r["obsid"]) for r in rows])       # (level, sys, stat) in %
        ok = np.isfinite(stated[:, 0])
        if ok.any() and np.abs(stated[ok, 0] - lv[ok]).max() > 1e-6:
            raise SystemExit(f"{name}: the level read from the product files is not the one of the scorecard")
        pull = lv / np.hypot(stated[:, 1], stated[:, 2])
        for r, v in zip(rows, lv):
            f = run / name / "product" / f"{r['obsid']}_he_check.json"
            for k in (json.load(open(f))["flags"] if f.exists() else []):
                k = re.sub(r"in \d+ s", "in N s", k)                 # one kind whatever the number of seconds
                kinds[k] += 1; by_kind.setdefault(k, []).append(v)
        facts["single_observation"][name] = {"unflagged": stats(lv[~fl]), "flagged": stats(lv[fl]), "all": stats(lv), "flagged_share": float(100 * fl.mean()),
                                             "by_flag": {k: stats(np.array(v)) for k, v in by_kind.items()},
                                             "stated_level_error": {tag: {"observations": int(m.sum()), "stated_median": float(np.median(stated[m, 1])),
                                                                          "counting_median": float(np.median(stated[m, 2])), "pull_rms": float(np.sqrt((pull[m] ** 2).mean())),
                                                                          "beyond_2_sigma": float(100 * (np.abs(pull[m]) > 2).mean())}
                                                                    for tag, m in (("unflagged", ok & ~fl), ("flagged", ok & fl)) if m.any()}}
        levels[name] = (lv, fl)
    keys = ("chi2_dof", "time_ratio", "flagged", "lc_z_good", "lc_z_added", "lc_sigma_good", "lc_sigma_added", "obs_p90_26-100", "obs_beyond1_26-100", "obs_worst_26-100", "obs_pull_26-100")
    for tag, column in (("forward", 1), ("forward_v1.0", 0)):          # the sealed forward set: summary rows only
        r = summary_rows(a.sealed_card, column)
        block = {"label": PERIODS[SEALED], "source": str(a.sealed_card), "bias": {b: r.get(f"{SEALED}.product.bias_{b}") for b in ["26-100"] + BANDS},
                 "sigma": {b: r.get(f"{SEALED}.product.sigma_{b}") for b in ["26-100"] + BANDS}, **{k: r.get(f"{SEALED}.product.{k}") for k in keys}}
        if column == 1:
            facts["periods"][SEALED] = block
        else:
            facts[tag] = block
    facts["sources"][SEALED] = str(a.sealed_card)
    if a.sealed_batch.exists():
        facts["rule_A"] = json.loads(a.sealed_batch.read_text(encoding="utf-8"))
    if a.official.exists():
        o = json.loads(a.official.read_text(encoding="utf-8"))
        per = o["per_observation"]
        ours, off = np.array([v["ours_low"] for v in per.values()]), np.array([v["official_low"] for v in per.values()])
        facts["official"] = {"source": str(a.official), "observations": len(per), "dates": [min(v["date"] for v in per.values()), max(v["date"] for v in per.values())],
                             "ours": stats(ours), "official": stats(off), "ours_closer": int((np.abs(ours) < np.abs(off)).sum())}
    if a.direction.exists():
        d = json.loads(a.direction.read_text(encoding="utf-8"))["direction"]
        facts["direction"] = {"source": str(a.direction), "by_bin_keV": d["by_bin"], "share_of_variance_beyond_counting": d["share_of_variance_beyond_counting"],
                              "mean_26-100": d["mean_26-100"], "mean_100-258": d["mean_100-258"]}
    (a.out / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    COL = {"blank": "#0B5CAD", "blank_new": "#15803D", SEALED: "#D97706"}
    clean = lambda q: [q.spines[s].set_visible(False) for s in ("top", "right")] and q.grid(color="#E5E7EB", lw=0.6) or q.set_axisbelow(True)   # noqa: E731

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw={"wspace": 0.25})
    x = np.arange(len(BANDS))
    for j, (name, p) in enumerate(facts["periods"].items()):
        for q, key in ((ax[0], "bias"), (ax[1], "sigma")):
            v = [p[key][b]["value"] if p[key][b] else np.nan for b in BANDS]; e = [p[key][b]["se"] or 0 if p[key][b] else 0 for b in BANDS]
            q.bar(x + 0.27 * (j - 1), v, 0.25, yerr=e, color=COL[name], label=p["label"], error_kw={"lw": 1, "ecolor": "#1F2937"})
    ax[0].axhline(0, color="#6B7280", lw=0.8); ax[0].axhspan(-0.5, 0.5, color="#9CA3AF", alpha=0.15, lw=0)
    ax[0].set_ylabel("平均残差 (%)：正 = 模型给低，负 = 模型给高"); ax[0].set_title("(a) 各能段的平均偏差（灰带 ±0.5%）", fontsize=10.5, loc="left")
    ax[1].set_ylabel("逐次观测的弥散，扣除计数涨落 (%)"); ax[1].set_title("(b) 各能段逐次观测的弥散", fontsize=10.5, loc="left")
    for q in ax:
        q.set_xticks(x, BANDS, fontsize=9); q.set_xlabel("能段 (keV)"); clean(q)
    ax[0].legend(fontsize=8.5, loc="lower left")
    fig.savefig(a.out / "figs" / "bands.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"wspace": 0.25})
    for q, flagged, title in ((ax[0], False, "(a) 没有标记的观测"), (ax[1], True, "(b) 带标记的观测")):
        for name, (lv, fl) in levels.items():
            v = np.sort(np.abs(lv[fl == flagged]))
            if len(v):
                q.step(v, 100 * np.arange(1, len(v) + 1) / len(v), where="post", color=COL[name], lw=1.6, label=f"{PERIODS[name].split('（')[0]}：{len(v)} 次")
        q.axvline(0.7, color="#DC2626", lw=1, ls=":"); q.axvline(1.0, color="#DC2626", lw=1, ls="--"); q.axhline(90, color="#6B7280", lw=0.8, ls=":")
        q.set_xlim(0, 3); q.set_ylim(0, 100); q.set_xlabel("26–100 keV 水平偏差的绝对值 (%)"); q.set_ylabel("偏差不超过此值的观测 (%)")
        q.set_title(title, fontsize=10.5, loc="left"); q.legend(fontsize=8.5, loc="lower right"); clean(q)
    fig.savefig(a.out / "figs" / "single_observation.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    if "direction" in facts:
        d = facts["direction"]["by_bin_keV"]
        e, v = np.array([float(k) for k in d]), np.array(list(d.values()))
        fig, q = plt.subplots(figsize=(8.5, 3.8))
        q.plot(e, v, "o-", color="#0B5CAD", ms=4, lw=1.4); q.axhline(1, color="#6B7280", lw=0.8)
        q.set_xscale("log"); q.set_xticks([30, 40, 60, 80, 100, 150, 200, 250], ["30", "40", "60", "80", "100", "150", "200", "250"])
        q.set_xlabel("能量 (keV)"); q.set_ylabel("水平偏移 1% 时该能道的偏移 (%)")
        q.set_title("单次观测水平偏移的谱形（模型直接输出，632 次空天区观测）", fontsize=10.5, loc="left"); clean(q)
        fig.savefig(a.out / "figs" / "direction.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    for name, s in facts["single_observation"].items():
        print(name, {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in s.items() if k in ("unflagged", "flagged")}, round(s["flagged_share"], 1))
        print("  by flag", {k: (v["observations"], round(v["rms"], 2)) for k, v in s["by_flag"].items()})
        print("  stated", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in s["stated_level_error"].items()})
    print("official", facts.get("official"))
    print("written", a.out / "facts.json")


if __name__ == "__main__":
    main()
