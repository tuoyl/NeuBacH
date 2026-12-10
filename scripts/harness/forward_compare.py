"""A candidate of the forward test against its reference, quarter by quarter (docs/harness.md section 9).

usage: forward_compare.py <run reference> <run candidate> <run in period> <out.png> [label of the candidate]

The reference and the candidate are trained to the cut and judged after it; the third run is the baseline, whose
training contains the judged observations (cross-predicted), as the level that can be reached. Every number is read
from the scorecard.json of the three runs; the quarterly values are derived from their per-observation records.
"""
import datetime
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BANDS = ["26-100", "27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
T0 = datetime.datetime(2012, 1, 1)
CUT, QUARTER = 347155200.0, 7889400.0
EDGES = [CUT + k * QUARTER for k in range(10)]
NAMES = ["2023\nQ1", "Q2", "Q3", "Q4", "2024\nQ1", "Q2", "Q3", "Q4", "2025\nQ1"]


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)


def by_quarter(card, case, what):
    """Per quarter: mean residual, rms of the residual (per cent, 26-100 keV) or mean chi2 of the blank sky."""
    obs = card["suites"]["blank_forward"]["cases"][case]["observations"]
    t = np.array([o["start"] for o in obs])
    r = 100 * np.array([o["residual"]["26-100"] if o["residual"]["26-100"] is not None else np.nan for o in obs], float)
    c = np.array([o["chi2"] if o["chi2"] is not None else np.nan for o in obs], float)
    out, n = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (t >= lo) & (t < hi) & np.isfinite(r)
        n.append(int(k.sum()))
        if k.sum() < 3:
            out.append(np.nan)
        elif what == "mean":
            out.append(float(np.mean(r[k])))
        elif what == "rms":
            out.append(float(np.sqrt(np.mean(r[k] ** 2))))
        else:
            out.append(float(np.nanmean(c[k])))
    return out, n


def crab(card, case):
    t, v = [], []
    for suite in ("crab_forward", "crab_new_forward"):
        for o in card["suites"].get(suite, {}).get("cases", {}).get(case, {}).get("observations", []):
            if o.get("chi2") is not None and o.get("dof"):
                t.append(T0 + datetime.timedelta(seconds=float(o["start"])))
                v.append(o["chi2"] / o["dof"])
    k = np.argsort(t)
    return np.array(t)[k], np.array(v)[k]


def main():
    runs = [json.load(open(Path(p) / "scorecard.json")) for p in sys.argv[1:4]]
    label = sys.argv[5] if len(sys.argv) > 5 else "候选"
    series = [("参照：现在的树，训练到 2022 年底", "#eb6834", "s"), (label + "，训练到 2022 年底", "#2a78d6", "o"),
              ("现基线：训练到 2025-02（训练期内，交叉预言）", "#1baf7a", "D")]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.4), facecolor=SURFACE)
    q = np.arange(9)
    panels = ((axes[0, 0], "trees", "mean", "空天区，只用树，26–100 keV：各季度的平均残差（%），目标 0"),
              (axes[0, 1], "product", "rms", "空天区，产品，26–100 keV：各季度残差的均方根（%，含计数噪声）"),
              (axes[0, 2], "product", "chi2", "空天区，产品：每次观测整谱 39 道 χ² 的季度平均（对数轴）"))
    for ax, case, what, title in panels:
        style(ax, title)
        for (name, color, marker), card in zip(series, runs):
            v, n = by_quarter(card, case, what)
            print(case, what, name, " ".join("%.2f" % a for a in v), n)
            ax.plot(q, v, marker=marker, color=color, lw=2, ms=7, markeredgecolor=SURFACE, markeredgewidth=0.8, label=name)
        ax.set_xticks(q)
        ax.set_xticklabels(NAMES)
        ax.axvspan(2.5, 8.4, color="#000000", alpha=0.035, lw=0)
        if what == "mean":
            ax.axhline(0, color=AXIS, lw=1)
        elif what == "rms":
            ax.set_ylim(bottom=0)
        else:
            ax.set_yscale("log")
            ax.axhline(39, color=MUTED, lw=0.8, ls=(0, (4, 3)))
            ax.text(0.01, 39, "道数 39", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8, color=MUTED)
    fig.text(0.992, 0.93, "灰底：2023 年第四季度起，轨道低于训练范围", ha="right", fontsize=9.5, color=MUTED)

    ax = axes[1, 0]
    style(ax, "空天区 2023 Q4 之后（138 次），产品：超出计数噪声的弥散（%）")
    x = np.arange(len(BANDS))
    for (name, color, marker), card, d in zip(series, runs, (-0.2, 0.0, 0.2)):
        m = card["metrics"]
        if f"blank_far.product.sigma_{BANDS[0]}" not in m:
            continue
        v = np.array([m[f"blank_far.product.sigma_{b}"]["value"] for b in BANDS], float)
        e = np.array([m[f"blank_far.product.sigma_{b}"]["se"] for b in BANDS], float)
        ax.errorbar(x + d, v, yerr=e, fmt=marker, color=color, ms=6, lw=1.4, capsize=0, markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([b + "\nkeV" for b in BANDS])
    ax.axvline(0.5, color=AXIS, lw=0.8)
    ax.set_ylim(bottom=0)

    for ax, case, title in ((axes[1, 1], "trees", "Crab 2023–2025，只用树：每次观测的谱拟合 χ²/dof（对数轴）"),
                            (axes[1, 2], "product", "Crab 2023–2025，产品：每次观测的谱拟合 χ²/dof（对数轴）")):
        style(ax, title)
        for (name, color, marker), card in zip(series, runs):
            t, v = crab(card, case)
            print("crab", case, name, " ".join("%.1f" % a for a in v))
            ax.plot(t, v, marker=marker, color=color, lw=1.2, ms=7, markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.set_yscale("log")
        ax.axhline(1, color=AXIS, lw=1)
        ax.axhline(1.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.text(0.995, 1.5, "标准 1.5", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=MUTED)
        ax.tick_params(axis="x", labelrotation=20)

    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.008, 0.955), ncol=3)
    fig.suptitle("前向检验：候选对参照，同一批 2023 年之后的观测", x=0.012, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(sys.argv[4], dpi=140, facecolor=SURFACE)
    print("written", sys.argv[4])


if __name__ == "__main__":
    main()
