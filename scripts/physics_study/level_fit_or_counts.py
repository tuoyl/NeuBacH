"""Does the level offset of an observation sit in the counts or in the prediction: reading E1b (line L9, paused;
a diagnosis allowed by mentor review 11, no card).

    python -I scripts/physics_study/level_fit_or_counts.py [--root E:/NeuBacH/m2_allm1]
            [--run D:/NeuBacH/runs/base-0050-rules7] [--trees D:/NeuBacH/runs/ref-0007-without-six]
            [--out out/harness/level_fit_or_counts]

The five readings so far regressed the offset on things outside the prediction and found nothing; none asked whether
the prediction itself is what moves. Three comparisons that need no new input, on the level of 26-100 keV
(100 * (counts / prediction - 1), bins 0..20) of the unflagged blank-sky observations of the scorecard:

  seeds     the four fits of every fold differ only in their seed. Level of an observation from the fit that left it
            out, seed 0 against the mean of seeds 1 to 3. If the offset is noise of the fit, the seeds disagree.
  in fit    the same observations from the fits that saw them (tag "all", mean of four seeds) against the fits that
            left them out. If no input of the model carries the state, seeing the observation does not help.
  models    the direct output of the tree model (run --trees) against the unified model (run --run), and the default
            products of the two, observation by observation. Two models fitted separately to the same counts: what they
            share is in the counts or in the inputs they share, what they do not share is made by the fit. If they
            share little, their mean is a level with less scatter, and that is a step that needs nothing of the source.

Read as deviations from the mean of the batch (observations less than a day apart, three or more) and, for the
standards, over all observations about zero.

Control (a positive one, read first): the level from the four-seed mean of the left-out fits must reproduce the level
of the direct output in the scorecard (correlation 0.98 or more); otherwise the tables of the fits are not what the
scorecard judges and the first two comparisons are not read.

Thresholds, written before the script was run on the data:
  seeds    correlation of seed 0 with the others inside batches: 0.9 or more, the seed is not it; below 0.7 a part
           worth a card is seed noise (more seeds)
  in fit   variance inside batches in fit / left out: 0.8 or more, seeing the observation does not help (no input
           carries it); 0.5 or less, the model can take it up from its inputs
  models   correlation inside batches: 0.7 or more, common to both (counts or shared inputs); 0.3 or less, made by the
           fit. A handle: the mean of the two lowers the mean square of the level of the unified model (default
           product, all observations) by 30 % or more (the mentor's condition to lift the pause); 10 % or more
           contributes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_offset as L  # noqa: E402
import level_per_detector as P  # noqa: E402

LOW = slice(0, 21)
SEED_NOT, SEED_IS, INFIT_NO, INFIT_YES, COMMON, FIT_MADE, HANDLE, CONTRIBUTES, CONTROL = 0.9, 0.7, 0.8, 0.5, 0.7, 0.3, 0.30, 0.10, 0.98
SEEDS = ["", "_s1", "_s2", "_s3"]


def table(root: Path, tag: str) -> pd.DataFrame:
    t = pq.read_table(root / "fits" / tag / "per_observation.parquet").to_pandas()
    s = t[[f"s_{i:02d}" for i in range(39)]].to_numpy(float)[:, LOW].sum(1)
    p = t[[f"p_{i:02d}" for i in range(39)]].to_numpy(float)[:, LOW].sum(1)
    return pd.DataFrame({"s": s, "p": p, "start": t["start"].to_numpy(float)}, index=t.index.astype(str))


def batches(start: np.ndarray) -> np.ndarray:
    order = np.argsort(start)
    b = np.empty(len(start), int); b[order] = np.cumsum(np.r_[0, np.diff(start[order]) > 86400.0])
    return b


def inside(x: np.ndarray, y: np.ndarray, b: np.ndarray) -> dict:
    """Two levels of the same observations inside batches of three or more: their scatter, correlation, variance ratio."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, b = x[ok], y[ok], b[ok]
    m = np.bincount(b)[b] >= 3
    x, y, b = x[m], y[m], b[m]
    dx, dof = P.within(x, b); dy, _ = P.within(y, b)
    rng = np.random.default_rng(5)
    ub, inv = np.unique(b, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ub))]
    ratios = []
    for _ in range(400):
        i = np.concatenate([members[k] for k in rng.integers(0, len(ub), len(ub))])
        ratios.append((dy[i] ** 2).sum() / (dx[i] ** 2).sum())
    return {"observations": int(len(x)), "batches": int(len(ub)), "sd_first": float(np.sqrt((dx ** 2).sum() / dof)), "sd_second": float(np.sqrt((dy ** 2).sum() / dof)),
            "sd_difference": float(np.sqrt(((dx - dy) ** 2).sum() / dof)), "sd_mean": float(np.sqrt(((0.5 * (dx + dy)) ** 2).sum() / dof)),
            "correlation": L.corr(dx, dy, b), "variance_second_over_first": float((dy ** 2).sum() / (dx ** 2).sum()), "variance_ratio_error": float(np.std(ratios))}


def about_zero(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    return {"observations": int(len(v)), "rms": float(np.sqrt((v ** 2).mean())), "p90": float(np.percentile(np.abs(v), 90)), "beyond1": float(100 * (np.abs(v) > 1).mean()),
            "worst": float(np.abs(v).max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("E:/NeuBacH/m2_allm1"))
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/base-0050-rules7"))
    ap.add_argument("--trees", type=Path, default=Path("D:/NeuBacH/runs/ref-0007-without-six"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_fit_or_counts"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids, card = L.observations(a.run)
    fold = pq.read_table(a.root / "cross_live" / "test_predictions.parquet", columns=["obsid", "fold"]).to_pandas().drop_duplicates().set_index("obsid")["fold"]
    fold.index = fold.index.astype(str)
    T = {tag + s: table(a.root, tag + s) for tag in ("all", "fold_0", "fold_1", "fold_2") for s in SEEDS}
    names = [o for o in ids if o in T["all"].index and o in fold.index]
    f = fold.loc[names].to_numpy(int)
    start = T["all"].loc[names, "start"].to_numpy()
    b = batches(start)

    def level(tags: list[str]) -> np.ndarray:
        s = np.mean([T[t].loc[names, "s"].to_numpy() for t in tags], 0); p = np.mean([T[t].loc[names, "p"].to_numpy() for t in tags], 0)
        return 100 * (s / p - 1)

    def left_out(seeds: list[str]) -> np.ndarray:
        per = np.stack([level([f"fold_{k}{s}" for s in seeds]) for k in range(3)])
        return per[f, np.arange(len(names))]
    out_all, out_0, out_rest, in_fit = left_out(SEEDS), left_out([""]), left_out(SEEDS[1:]), level(["all" + s for s in SEEDS])
    direct = np.array([card["trees"][o] for o in names])
    out = {"thresholds": {"seed_not": SEED_NOT, "seed_is": SEED_IS, "in_fit_no": INFIT_NO, "in_fit_yes": INFIT_YES, "common": COMMON, "fit_made": FIT_MADE, "handle": HANDLE,
                          "contributes": CONTRIBUTES, "control": CONTROL},
           "sample": {"observations": len(names), "batches": int(b.max() + 1), "per_fold": np.bincount(f, minlength=3).tolist()}}
    c = L.corr(out_all, direct)
    out["control"] = {"left-out four-seed level against the direct output of the scorecard": c, "rms_difference": float(np.sqrt(np.mean((out_all - direct) ** 2))), "passed": bool(c["r"] >= CONTROL)}
    print("control", out["control"])
    if out["control"]["passed"]:
        s = inside(out_0, out_rest, b)
        s["seed_is_not_it"], s["seed_noise"] = bool(s["correlation"]["r"] >= SEED_NOT), bool(s["correlation"]["r"] < SEED_IS)
        out["seeds"] = s
        s = inside(out_all, in_fit, b)
        s["no_input_carries_it"], s["model_takes_it_up"] = bool(s["variance_second_over_first"] >= INFIT_NO), bool(s["variance_second_over_first"] <= INFIT_YES)
        out["in_fit"] = s
        print("seeds", json.dumps(out["seeds"])[:600]); print("in fit", json.dumps(out["in_fit"])[:600])

    # ------------------------------------------------------------ the two models, from the two scorecards
    ids_t, card_t = L.observations(a.trees)
    out["models"] = {}
    for layer, key in (("direct output", "trees"), ("default product", "product")):
        common = [o for o in ids if o in card[key] and o in card_t[key] and o in T["all"].index]
        u, t = np.array([card[key][o] for o in common]), np.array([card_t[key][o] for o in common])
        bb = batches(T["all"].loc[common, "start"].to_numpy())
        s = inside(u, t, bb)
        s["common"], s["made_by_the_fit"] = bool(s["correlation"]["r"] >= COMMON), bool(s["correlation"]["r"] <= FIT_MADE)
        z = {"unified": about_zero(u), "trees": about_zero(t), "mean_of_the_two": about_zero(0.5 * (u + t))}
        gain = 1 - z["mean_of_the_two"]["rms"] ** 2 / z["unified"]["rms"] ** 2
        rng = np.random.default_rng(7); ub, inv = np.unique(bb, return_inverse=True); members = [np.flatnonzero(inv == k) for k in range(len(ub))]
        gs = []
        for _ in range(400):
            i = np.concatenate([members[k] for k in rng.integers(0, len(ub), len(ub))])
            gs.append(1 - ((0.5 * (u + t))[i] ** 2).mean() / (u[i] ** 2).mean())
        out["models"][layer] = {"inside_batches": s, "all_observations": z, "mean_square_removed_by_the_mean": float(gain), "error": float(np.std(gs)),
                                "handle": bool(gain >= HANDLE), "contributes": bool(gain >= CONTRIBUTES and gain >= 3 * np.std(gs))}
        print(layer, json.dumps(out["models"][layer])[:900])
        out["models"][layer]["_plot"] = [u.tolist(), t.tolist()]
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE = "#0B5CAD"
    panels = []
    if out["control"]["passed"]:
        panels += [(out_0, out_rest, "种子 0（留出）", "种子 1–3 的平均（留出）", "(a) 不同随机种子的拟合", out["seeds"]["correlation"]),
                   (out_all, in_fit, "留出这次观测的拟合", "见过这次观测的拟合", "(b) 拟合内 对 留出", out["in_fit"]["correlation"])]
    for layer, lab in (("direct output", "(c) 两个模型的直接输出"), ("default product", "(d) 两个模型的默认产品")):
        u, t = (np.array(v) for v in out["models"][layer].pop("_plot"))
        panels.append((u, t, "统一模型", "树模型", lab, out["models"][layer]["inside_batches"]["correlation"]))
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    fig, ax = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.3), gridspec_kw={"wspace": 0.28})
    for q, (x, y, xl, yl, title, c) in zip(np.atleast_1d(ax), panels):
        lim = float(np.nanpercentile(np.abs(np.r_[x, y]), 99.5)) * 1.1
        q.plot([-lim, lim], [-lim, lim], color="#9CA3AF", lw=0.8)
        q.scatter(x, y, s=7, color=BLUE, alpha=0.6, lw=0)
        q.set_xlim(-lim, lim); q.set_ylim(-lim, lim); q.set_aspect("equal")
        q.set_xlabel(f"{xl}：26–100 keV 水平偏差 (%)"); q.set_ylabel(f"{yl} (%)")
        q.set_title(f"{title}\n批次内相关 r = {c['r']:+.2f} ± {c['error']:.2f}", fontsize=10, loc="left")
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_fit_or_counts.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
