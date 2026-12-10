"""The figure of a sealed comparison, from the summary rows printed by sealed_read.py card and nothing else.

    python -I scripts/harness/sealed_figure.py     reads out/harness/sealed-0003/card_U0_vs_T.txt, writes out/harness/sealed-0003.png

No scorecard is opened: the text file holds the metrics of the two runs side by side (candidate first, baseline
second), so no per-observation number can reach the figure (H19, mentor's seventh review)."""
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Microsoft YaHei"; plt.rcParams["axes.unicode_minus"] = False
rows = {}
for line in open("out/harness/sealed-0003/card_U0_vs_T.txt", encoding="utf-8"):
    m = re.match(r"(\S+)\s+(-?[\d.e+-]+) \+/- ([\d.e+-]+) \(n \d+\)\s+(-?[\d.e+-]+) \+/- ([\d.e+-]+) \(n \d+\)", line)
    if m:
        rows[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
BANDS = ["27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
INK, MUTED, GRID, CT, CU = "#1f2430", "#6b7280", "#e5e7eb", "#c2410c", "#2563eb"
fig, ax = plt.subplots(2, 3, figsize=(16.5, 8.6), gridspec_kw={"width_ratios": [1.25, 1.25, 0.9]})
x = np.arange(len(BANDS))
for i, (suite, title) in enumerate((("sealed_forward", "拟合结束后的半年（2025-03 到 08，61 次，抬轨之后）"), ("sealed_interleaved", "训练期内的封存观测（30 次）"))):
    for j, (what, lab) in enumerate((("bias", "平均残差（%）"), ("sigma", "观测间的弥散（%）"))):
        a = ax[i, j]
        v = np.array([rows[f"{suite}.product.{what}_{b}"] for b in BANDS])
        a.errorbar(x - 0.09, v[:, 2], v[:, 3], fmt="o", color=CT, ms=7, lw=1.6, capsize=3, label="树（基线）")
        a.errorbar(x + 0.09, v[:, 0], v[:, 1], fmt="s", color=CU, ms=7, lw=1.6, capsize=3, label="统一模型")
        if what == "bias":
            a.axhline(0, color=INK, lw=0.9)
        else:
            a.set_ylim(0, None)
        a.set_xticks(x); a.set_xticklabels(BANDS, fontsize=10, color=INK); a.set_xlabel("能段（keV）", color=MUTED, fontsize=10.5)
        a.set_ylabel(lab, color=MUTED, fontsize=10.5); a.set_title(title if j == 0 else "", loc="left", fontsize=12.5, color=INK, pad=10)
        a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False); a.tick_params(colors=MUTED)
        if i == 0 and j == 0:
            a.legend(frameon=False, fontsize=10.5, loc="lower left", labelcolor=INK)
            a.annotate("树：线区低 3.2 %", xy=(3 - 0.09, v[3, 2]), xytext=(0.6, -2.6), fontsize=10, color=CT, arrowprops=dict(arrowstyle="-", color=CT, lw=0.8))
            a.annotate("统一模型：100 keV 以上低约 1 %", xy=(5 + 0.09, v[5, 0]), xytext=(3.55, -2.1), fontsize=10, color=CU, arrowprops=dict(arrowstyle="-", color=CU, lw=0.8))
    a = ax[i, 2]
    keys = [("sigma_26-100", "弥散 26–100 keV（%）"), ("sigma_64-73", "弥散 64–73 keV（%）"), ("chi2_dof", "谱的 χ²/dof"), ("lc_z_good", "光变 z 的弥散：好时间"), ("lc_z_after", "光变 z 的弥散：SAA 之后")]
    y = np.arange(len(keys))[::-1]
    for yy, (k, lab) in zip(y, keys):
        u, ue, t, te = rows[f"{suite}.product.{k}"]
        a.plot([t, u], [yy, yy], color=GRID, lw=3, zorder=1)
        a.errorbar(t, yy, xerr=te, fmt="o", color=CT, ms=7, capsize=3, zorder=2); a.errorbar(u, yy, xerr=ue, fmt="s", color=CU, ms=7, capsize=3, zorder=3)
        a.text(max(t + te, u + ue) + 0.05, yy, f"{t:.2f} → {u:.2f}", va="center", fontsize=10, color=INK)
    a.axvline(1, color=INK, lw=0.9, ls=(0, (4, 3)))
    a.set_yticks(y); a.set_yticklabels([k[1] for k in keys], fontsize=10, color=INK); a.set_xlim(0.4, 2.75); a.set_ylim(-0.6, len(keys) - 0.4)
    a.set_title("主要的量（树 → 统一模型）", loc="left", fontsize=12.5, color=INK, pad=10)
    a.grid(axis="x", color=GRID, lw=0.8); a.set_axisbelow(True); a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(colors=MUTED, length=0)
fig.suptitle("封存集第 3 次运行：统一模型对基线的树（默认产品；误差是自助误差）", x=0.012, ha="left", fontsize=14, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.965), w_pad=2.2, h_pad=2.2); fig.savefig("out/harness/sealed-0003.png", dpi=150); print("saved", len(rows))
