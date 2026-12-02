"""Forward test in one figure: the same observations from 2023 on under three sets of trees.

usage: ladder.py <run old> <run forward> <run baseline> <out.png>
Every number is read from the scorecard.json of the three runs.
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
SERIES = [("旧基线：训练到 2020-06（提前 2.5–4.7 年）", "#2a78d6", "o"),
          ("前向：训练到 2022 年底（提前 0–2.2 年）", "#eb6834", "s"),
          ("现基线：训练到 2025-02（训练期内，交叉预言）", "#1baf7a", "D")]
BANDS = ["26-100", "27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
T0 = datetime.datetime(2012, 1, 1)
CUT = 347155200.0


def date(s):
    return T0 + datetime.timedelta(seconds=float(s))


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)


def main():
    runs = [json.load(open(Path(p) / "scorecard.json")) for p in sys.argv[1:4]]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), facecolor=SURFACE)
    x = np.arange(len(BANDS))
    off = (-0.22, 0.0, 0.22)

    for ax, key, title in ((axes[0, 0], "sigma", "空天区 2023–2025，产品：超出计数噪声的弥散（%），越低越好"),
                           (axes[0, 1], "bias", "空天区 2023–2025，产品：平均偏差（%），目标 0")):
        style(ax, title)
        for (label, color, marker), card, d in zip(SERIES, runs, off):
            m = card["metrics"]
            v = np.array([m[f"blank_forward.product.{key}_{b}"]["value"] for b in BANDS])
            e = np.array([m[f"blank_forward.product.{key}_{b}"]["se"] for b in BANDS])
            ax.errorbar(x + d, v, yerr=e, fmt=marker, color=color, ms=6, lw=1.4, capsize=0, label=label,
                        markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([b + "\nkeV" for b in BANDS])
        ax.axvline(0.5, color=AXIS, lw=0.8)
        if key == "bias":
            ax.axhline(0, color=AXIS, lw=1)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.008, 0.955), ncol=3)
    axes[0, 0].set_ylim(bottom=0)

    ax = axes[1, 0]
    style(ax, "空天区，产品，26–100 keV：各季度内残差的均方根（%，含计数噪声）；下方是轨道高度的中位数")
    import pyarrow.parquet as pq
    tab = pq.read_table("D:/NeuBacH/y17_25/table.parquet", columns=["time", "alt"]).to_pandas()
    edges = [CUT + k * 7889400.0 for k in range(10)]
    names = ["2023 Q1", "Q2", "Q3", "Q4", "2024 Q1", "Q2", "Q3", "Q4", "2025 Q1"]
    alt = [np.nanmedian(tab.alt[(tab.time >= lo) & (tab.time < hi)]) / 1000 for lo, hi in zip(edges[:-1], edges[1:])]
    before = tab.alt[tab.time < CUT]
    print("altitude, km: training (before 2023) 1%%, median: %.0f, %.0f; by quarter:" % (np.nanpercentile(before, 1) / 1000, np.nanmedian(before) / 1000),
          " ".join("%.0f" % a for a in alt))
    for (label, color, marker), card, d in zip(SERIES, runs, off):
        obs = card["suites"]["blank_forward"]["cases"]["product"]["observations"]
        t = np.array([o["start"] for o in obs])
        r = 100 * np.array([o["residual"]["26-100"] for o in obs])
        v, n = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = (t >= lo) & (t < hi) & np.isfinite(r)
            v.append(np.sqrt(np.mean(r[k] ** 2)) if k.sum() > 2 else np.nan)
            n.append(int(k.sum()))
        print(label, " ".join("%.2f" % q for q in v), n)
        ax.plot(np.arange(9), v, marker=marker, color=color, lw=2, ms=7, markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.set_xticks(np.arange(9))
    ax.set_xticklabels(["%s\n%d 次\n%.0f km" % (a, k, h) for a, k, h in zip(names, n, alt)])
    ax.set_ylim(bottom=0)

    ax = axes[1, 1]
    style(ax, "Crab 2023–2025，产品：每次观测的谱拟合 χ²/dof（对数轴），目标 1")
    for (label, color, marker), card in zip(SERIES, runs):
        t, v = [], []
        for suite in ("crab_forward", "crab_new_forward"):
            if suite not in card["suites"]:
                continue
            for o in card["suites"][suite]["cases"]["product"]["observations"]:
                t.append(date(o["start"]))
                v.append(o["chi2"] / o["dof"])
        k = np.argsort(t)
        ax.plot(np.array(t)[k], np.array(v)[k], marker=marker, color=color, lw=1.2, ms=7, markeredgecolor=SURFACE,
                markeredgewidth=0.8)
    ax.set_yscale("log")
    ax.axhline(1, color=AXIS, lw=1)
    ax.axhline(1.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.995, 1.5, "标准 1.5", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=MUTED)

    fig.suptitle("前向检验：同一批 2023 年之后的观测，在三套树下的表现", x=0.012, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(sys.argv[4], dpi=140, facecolor=SURFACE)
    print("written", sys.argv[4])


if __name__ == "__main__":
    main()
