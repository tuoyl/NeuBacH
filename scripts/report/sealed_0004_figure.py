"""Figure of sealed run 4 (card 0057): the mean residual per band of the default product, v1.0 against the update.

    python -I scripts/report/sealed_0004_figure.py <card.txt of sealed_read.py card> <batch.json> <out.png>

Reads summary rows only (the output of scripts/harness/sealed_read.py), nothing per observation.
"""
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BANDS = ["27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
rows = {}
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = re.match(r"sealed_forward_2\.product\.(\S+)\s+(-?[\d.e-]+) \+/- ([\d.e-]+) \(n \d+\)\s+(-?[\d.e-]+) \+/- ([\d.e-]+)", line)
    if m:
        rows[m.group(1)] = [float(x) for x in m.groups()[1:]]
g = json.load(open(sys.argv[2]))
BLUE, ORANGE, GREY = "#0B5CAD", "#D97706", "#6B7280"
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.25})
q, x = ax[0], np.arange(len(BANDS))
v = np.array([rows[f"bias_{b}"] for b in BANDS])
q.bar(x - 0.2, v[:, 0], 0.38, yerr=v[:, 1], color=ORANGE, label="v1.0（拟合到 2025-02）", error_kw={"lw": 1, "ecolor": "#1F2937"})
q.bar(x + 0.2, v[:, 2], 0.38, yerr=v[:, 3], color=BLUE, label="更新（拟合到 2025-08）", error_kw={"lw": 1, "ecolor": "#1F2937"})
for y in (0.5, -0.5):
    q.axhline(y, color="#DC2626", lw=1, ls="--")
q.axhline(0, color=GREY, lw=0.8)
q.set_xticks(x, BANDS); q.set_xlabel("能段 (keV)"); q.set_ylabel("平均残差 实测/模型 − 1 (%)\n负 = 模型给高")
q.set_title(f"(a) 封存的 {g['observations']} 次空天区（2025-09 至 12），默认产品；虚线 ±0.5%", fontsize=10.5, loc="left"); q.legend(fontsize=9, loc="upper right")
q = ax[1]
names = [("bias_26-100", "26–100 keV\n平均残差"), ("sigma_26-100", "26–100 keV\n逐次观测弥散"), ("obs_p90_26-100", "单次观测水平\n90% 分位")]
x = np.arange(len(names)); v = np.array([rows[k] for k, _ in names])
q.bar(x - 0.2, v[:, 0], 0.38, yerr=v[:, 1], color=ORANGE, error_kw={"lw": 1, "ecolor": "#1F2937"})
q.bar(x + 0.2, v[:, 2], 0.38, yerr=v[:, 3], color=BLUE, error_kw={"lw": 1, "ecolor": "#1F2937"})
q.axhline(0, color=GREY, lw=0.8); q.set_xticks(x, [n for _, n in names], fontsize=9); q.set_ylabel("%")
q.set_title("(b) 26–100 keV 的水平", fontsize=10.5, loc="left")
for q in ax:
    q.grid(axis="y", color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
    for side in ("top", "right"):
        q.spines[side].set_visible(False)
fig.savefig(sys.argv[3], dpi=170, bbox_inches="tight")
