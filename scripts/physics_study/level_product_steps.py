"""How much of the level offset of the default product do the product's own steps make: reading E1c (line L9,
paused; the third and last diagnosis allowed by mentor review 11, no card).

    python -I scripts/physics_study/level_product_steps.py [--stages out/harness/level_product_steps]
            [--run D:/NeuBacH/runs/base-0050-rules7] [--out out/harness/level_product_steps]

The default product is the direct output of the model taken through three steps: the usable time in place of the good
time, the tie on changes, the occultation monitor. scripts/physics_study/blank_stages.py made the product of every
blank-sky observation of the two suites at each combination (its stages.json per suite; its log was not read before
this script and its thresholds were committed). Level of an observation: 100 * (counts / background - 1), 26-100 keV,
over the unflagged observations of the product case of the scorecard.

Read:
  cases    for each combination the mean square about zero, the 90th percentile, the share beyond 1 % and the worst
  steps    usable time:  "usable" minus "good";  tie: "usable, tied" minus "usable";  occultation monitor:
           "usable, tied, occulted" minus "usable, tied". For each step what it changes (scatter), whether the mean
           square after it is lower, and the one number k for which  before + k * step  has the least mean square,
           k chosen on other batches (folds of whole batches). k near 1: the step is scaled right; k near 0: the step
           adds what is not there; in between or beyond: a step worth rescaling.
  mean     the mean level of each combination with its error (the product showed +0.19 % inside official good time)

Controls, read first:
  positive  "good" must reproduce the direct output of the scorecard and "usable, tied, occulted" its default
            product (correlation 0.98 or more each)
  planted   a step of pure noise (scatter 0.4 %) added to the product: the reading must return k within 0.15 of 0 and
            the share of the mean square that the noise added, within 0.05

Thresholds, written before the script was run on the data:
  NAMED        dropping or rescaling one step (k from other batches) removes 0.30 or more of the mean square of the
               product level (the mentor's condition to lift the pause)
  CONTRIBUTES  0.10 or more that is also 3 of its errors from zero
  ADDS_NOISE   the mean square after a step is higher than before it by more than 2 of its errors
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_offset as L  # noqa: E402

NAMED, CONTRIBUTES, SIGMAS, CONTROL = 0.30, 0.10, 3.0, 0.98
STEPS = {"usable time": ("good", "usable"), "tie on changes": ("usable", "usable, tied"), "occultation monitor": ("usable, tied", "usable, tied, occulted")}
CASES = ["good", "usable", "usable, tied", "good, occulted", "usable, occulted", "usable, tied, occulted"]


def about_zero(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    return {"observations": int(len(v)), "mean": float(v.mean()), "mean_error": float(v.std(ddof=1) / np.sqrt(len(v))), "rms": float(np.sqrt((v ** 2).mean())),
            "p90": float(np.percentile(np.abs(v), 90)), "beyond1": float(100 * (np.abs(v) > 1).mean()), "worst": float(np.abs(v).max())}


def rescale(before: np.ndarray, step: np.ndarray, batch: np.ndarray, folds: int = 8, seed: int = 2) -> dict:
    """before + k * step with k from the other folds (whole batches); mean squares about zero. The gain is against k = 1."""
    ok = np.isfinite(before) & np.isfinite(step)
    b, s, g = before[ok], step[ok], batch[ok]
    ug, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(seed)
    f = (rng.permutation(len(ug)) % folds)[inv]
    best = np.empty(len(b)); ks = []
    for j in range(folds):
        tr, te = f != j, f == j
        k = -float((b[tr] * s[tr]).sum() / (s[tr] ** 2).sum())
        ks.append(k); best[te] = b[te] + k * s[te]
    full, none = b + s, b
    e_best, e_full, e_none = np.bincount(inv, best ** 2, len(ug)), np.bincount(inv, full ** 2, len(ug)), np.bincount(inv, none ** 2, len(ug))
    gr, gd, df = [], [], []
    for _ in range(400):
        i = rng.integers(0, len(ug), len(ug))
        gr.append(1 - e_best[i].sum() / e_full[i].sum()); gd.append(1 - e_none[i].sum() / e_full[i].sum()); df.append((e_full[i].sum() - e_none[i].sum()) / len(b))
    out = {"observations": int(len(b)), "step_sd": float(s.std(ddof=1)), "k": float(np.mean(ks)), "k_spread_over_folds": float(np.std(ks)),
           "mean_square_before": float((none ** 2).mean()), "mean_square_after": float((full ** 2).mean()), "after_minus_before_error": float(np.std(df)),
           "removed_by_rescaling": float(1 - (best ** 2).mean() / (full ** 2).mean()), "removed_by_rescaling_error": float(np.std(gr)),
           "removed_by_dropping": float(1 - (none ** 2).mean() / (full ** 2).mean()), "removed_by_dropping_error": float(np.std(gd))}
    out["adds_noise"] = bool(out["mean_square_after"] - out["mean_square_before"] > 2 * out["after_minus_before_error"])
    top = max(("rescaling", "dropping"), key=lambda w: out["removed_by_" + w])
    v, e = out["removed_by_" + top], out["removed_by_" + top + "_error"]
    out["best"], out["named"], out["contributes"] = top, bool(v >= NAMED), bool(v >= CONTRIBUTES and v >= SIGMAS * e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=Path, default=Path("out/harness/level_product_steps"))
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/base-0050-rules7"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_product_steps"))
    a = ap.parse_args()
    card = json.loads((a.run / "scorecard.json").read_text(encoding="utf-8"))
    suites = card.get("suites") or card.get("details") or card
    out = {"thresholds": {"named": NAMED, "contributes": CONTRIBUTES, "sigmas": SIGMAS, "control": CONTROL}, "suites": {}}
    pooled = {c: [] for c in CASES}; pooled_start = []; pooled_ref = {"trees": [], "product": []}
    for name in ("blank", "blank_new"):
        st = json.loads((a.stages / name / "stages.json").read_text(encoding="utf-8"))
        rows = {r["obsid"]: r for r in suites[name]["cases"]["product"]["observations"]}
        direct = {r["obsid"]: 100 * r["residual"]["26-100"] for r in suites[name]["cases"]["trees"]["observations"]}
        ids = [o for o in st["good"]["obsid"] if o in rows and not rows[o]["flags"] and all(o in st[c]["obsid"] for c in CASES)]
        lv = {c: np.array([100 * st[c]["residual"][st[c]["obsid"].index(o)] for o in ids]) for c in CASES}
        out["suites"][name] = {"observations": len(ids), "cases": {c: about_zero(lv[c]) for c in CASES}}
        for c in CASES:
            pooled[c].append(lv[c])
        pooled_start.append(np.array([rows[o]["start"] for o in ids], float))
        pooled_ref["trees"].append(np.array([direct.get(o, np.nan) for o in ids])); pooled_ref["product"].append(np.array([100 * rows[o]["residual"]["26-100"] for o in ids]))
    lv = {c: np.concatenate(v) for c, v in pooled.items()}
    start = np.concatenate(pooled_start); ref = {k: np.concatenate(v) for k, v in pooled_ref.items()}
    order = np.argsort(start)
    batch = np.empty(len(start), int); batch[order] = np.cumsum(np.r_[0, np.diff(start[order]) > 86400.0])
    c1, c2 = L.corr(lv["good"], ref["trees"]), L.corr(lv["usable, tied, occulted"], ref["product"])
    out["control_positive"] = {"good against the direct output of the scorecard": c1, "usable, tied, occulted against its default product": c2,
                               "passed": bool(c1["r"] is not None and c2["r"] is not None and min(c1["r"], c2["r"]) >= CONTROL)}
    print("control", out["control_positive"])
    if not out["control_positive"]["passed"]:
        (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print("the positive control failed: nothing else is read"); return
    out["pooled"] = {"observations": int(len(start)), "batches": int(batch.max() + 1), "cases": {c: about_zero(lv[c]) for c in CASES}}
    out["steps"] = {s: rescale(lv[b], lv[af] - lv[b], batch) for s, (b, af) in STEPS.items()}
    rng = np.random.default_rng(13)
    noise = rng.normal(0, 0.4, len(start)); prod = lv["usable, tied, occulted"]
    p = rescale(prod, noise, batch)
    planted = float(1 - (prod ** 2).mean() / ((prod + noise) ** 2).mean())
    out["control_planted"] = {**p, "planted_share": planted, "passed": bool(abs(p["k"]) <= 0.15 and abs(p["removed_by_rescaling"] - planted) <= 0.05)}
    out["verdict"] = {"named": [s for s, v in out["steps"].items() if v["named"]], "contributes": [s for s, v in out["steps"].items() if v["contributes"]],
                      "adds_noise": [s for s, v in out["steps"].items() if v["adds_noise"]], "planted_control_passed": out["control_planted"]["passed"]}
    for c in CASES:
        z = out["pooled"]["cases"][c]
        print(f"{c:24s} n {z['observations']}  mean {z['mean']:+.3f} ± {z['mean_error']:.3f}  rms {z['rms']:.3f}  p90 {z['p90']:.3f}  beyond 1%: {z['beyond1']:.1f}%  worst {z['worst']:.2f}")
    for s, v in out["steps"].items():
        print(s, json.dumps(v)[:700])
    print("planted", json.dumps(out["control_planted"])[:500]); print("verdict", out["verdict"])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE = "#0B5CAD", "#D97706"
    zh = {"good": "好时间（模型直接输出）", "usable": "可用时间", "usable, tied": "可用时间 + 变化处接续", "good, occulted": "好时间 + 遮挡监测",
          "usable, occulted": "可用时间 + 遮挡监测", "usable, tied, occulted": "默认产品（三步都做）"}
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw={"wspace": 0.55})
    y = np.arange(len(CASES))[::-1]
    for q, key, lab, lim in ((ax[0], "p90", "90% 的观测的水平偏差在此以内 (%)", 0.7), (ax[1], "beyond1", "水平偏差超过 1% 的观测 (%)", 5.0)):
        v = [out["pooled"]["cases"][c][key] for c in CASES]
        q.barh(y, v, height=0.6, color=[ORANGE if c == "usable, tied, occulted" else BLUE for c in CASES])
        for yy, vv in zip(y, v):
            q.text(vv, yy, f" {vv:.2f}" if key == "p90" else f" {vv:.1f}", va="center", fontsize=9)
        q.axvline(lim, color="#DC2626", lw=1, ls="--")
        q.set_yticks(y, [zh[c] for c in CASES]); q.set_xlabel(lab)
        q.grid(axis="x", color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    ax[0].set_title(f"产品各步之后，单次观测的水平（{len(start)} 次未标记的空天区观测；红线：验收标准）", fontsize=10.5, loc="left")
    fig.savefig(a.out / "level_product_steps.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
