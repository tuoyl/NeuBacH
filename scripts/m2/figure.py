"""Residual per bin after the cut of fits of scripts/m2/fit.py next to the trees, from their log.json.

    python -I scripts/m2/figure.py <out.png> <fits dir> <tag>=<label> [...]
"""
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
root = Path(sys.argv[2])
picks = [a.split("=", 1) for a in sys.argv[3:]]
logs = {t: json.load(open(root / t / "log.json")) for t, _ in picks}
first = logs[picks[0][0]]
kev = np.array(first["kev"])
series = [("trees, reference", "参照的树", "#eb6834", "s", first), ("trees, 0008", "比值树（实验 0008）", "#898781", "^", first)]
for (t, label), color, marker in zip(picks, ("#1baf7a", "#2a78d6", "#4a3aa8"), ("D", "o", "v")):
    series.append(("model", label, color, marker, logs[t]))
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor=SURFACE, sharey=True)
for ax, group, title in ((axes[0], "far", "2023 Q4 – 2025 Q1"), (axes[1], "last", "其中 2024 Q4 – 2025 Q1（轨道最低）")):
    ax.set_facecolor(SURFACE)
    n = first["scores"][group]["model"]["n"]
    ax.set_title("%s，%d 次观测" % (title, n), loc="left", fontsize=11, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.axhline(0, color=AXIS, lw=1)
    for key, label, color, marker, log in series:
        v = log["scores"][group][key]
        ax.plot(kev, 100 * np.array(v["residual"]), marker=marker, color=color, lw=2 if key == "model" else 1.4, ms=5.5, markeredgecolor=SURFACE, markeredgewidth=0.7,
                label="%s：谱形 χ² %.0f" % (label, v["chi2_level_free"]) if group == "last" else label)
    ax.set_xscale("log")
    ax.set_xticks([30, 40, 50, 60, 70, 100, 150, 200, 250])
    ax.set_xticklabels(["30", "40", "50", "60", "70", "100", "150", "200", "250"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("能量 (keV)", color=INK2, fontsize=10)
axes[0].set_ylabel("（实测 − 预言）/ 预言，%", color=INK2, fontsize=10)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=10, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.008, 0.94), ncol=2)
fig.suptitle("都只用 2022 年底之前的空天区训练，预言之后的叠加谱：逐道残差（图例里是 2024 Q4 之后每次观测 39 道 χ² 的中位数，水平放开）", x=0.012, ha="left", fontsize=12.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.82))
fig.savefig(sys.argv[1], dpi=140, facecolor=SURFACE)
print("written", sys.argv[1])
