"""Figure of the rolling forward test of dose_forward.py: the cut moved on by quarters, the two quarters after it scored.

    python -I scripts/physics_study/dose_rolling_figure.py <dose_forward.json> <out.png>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
d = json.load(open(sys.argv[1]))
rows = d["rolling"]
names = ["2022\nQ4", "2023\nQ1", "Q2", "Q3", "Q4", "2024\nQ1", "Q2", "Q3"]
x = np.array([r["cut_quarter"] for r in rows])
series = [("ratio", "对盲探测器同能段的固定比值（比值树出界后的行为）", "#eb6834", "s"),
          ("dose", "盲探测器能段计数率 + 活化状态量（线性）", "#1baf7a", "D"), ("dose only", "只有活化状态量，不用盲探测器", "#2a78d6", "o")]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), facecolor=SURFACE)
for ax, key, scale, title in ((axes[0], "rms", 100, "随后两个季度叠加谱的逐道残差：各道间的均方根（%）"),
                              (axes[1], "chi2_level_free", 1, "随后两个季度每次观测 39 道的 χ²（水平放开，只计计数噪声），中位数")):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    for name, label, color, marker in series:
        v = [scale * r[name][key] for r in rows]
        ax.plot(x, v, marker=marker, color=color, lw=2, ms=7, markeredgecolor=SURFACE, markeredgewidth=0.8, label=label)
        ax.text(x[-1] + 0.12, v[-1], ("%.1f" if scale == 100 else "%.0f") % v[-1], color=INK2, fontsize=9, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n%d 次" % (names[r["cut_quarter"]], r["n_test"]) for r in rows])
    ax.set_xlim(-0.3, x[-1] + 0.7)
    ax.set_xlabel("训练用到哪个季度为止（下面是被预言的观测数）", color=INK2, fontsize=10)
    if key == "rms":
        ax.set_ylim(bottom=0)
    else:
        ax.set_yscale("log")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=10, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.008, 0.93), ncol=3)
fig.suptitle("不用树的结构模型，滚动前向：系数只用截止之前的空天区定，预言随后两个季度", x=0.012, ha="left", fontsize=13.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(sys.argv[2], dpi=140, facecolor=SURFACE)
print("written", sys.argv[2])
