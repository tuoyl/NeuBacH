"""Figure of card 0056: the pulls of injected fits before and after, and real XSPEC against the emulation."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
m = lambda run: json.load(open(f"D:/NeuBacH/runs/{run}/scorecard.json", encoding="utf-8"))["metrics"]      # noqa: E731
ref, cand, fwd = m("base-0050-rules10"), m("0056-xspec-form"), m("0056-xspec-form-forward")
INK, MUTED = "#1f2430", "#6b7280"
C = {"old": "#c2410c", "new": "#1d4ed8", "cov": "#9ca3af"}
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
suites = [("blank", "2017–2020\n(211 次)", ref, cand), ("blank_new", "2020–2025\n(235 次)", ref, cand), ("blank_raise", "抬轨后半年\n(34 次)", None, fwd)]
for a, (what, title) in zip(ax[:2], (("flux", "流量"), ("shape", "谱形参数"))):
    a.axhspan(0.85, 1.15, color="#e5e7eb", zorder=0)
    a.axhline(1, color=MUTED, lw=0.8, zorder=1)
    for i, (s, lab, r, c) in enumerate(suites):
        rows = [("old", r, f"{s}.product.inject_xspec.{what}_pull"), ("new", c, f"{s}.product.inject_xspec.{what}_pull"), ("cov", c, f"{s}.product.inject_fit.{what}_pull")]
        for k, (key, card, name) in enumerate(rows):
            if card is None:
                continue
            v, e = card[name]["value"], card[name]["se"]
            x = i + (k - 1) * 0.24
            a.errorbar(x, v, yerr=e, fmt="o", ms=8, color=C[key], capsize=3, lw=1.6, zorder=3)
            a.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(-9, 8) if key == "new" else (9, -3), ha="right" if key == "new" else "left", fontsize=9, color=INK)
    a.set_xticks(range(3), [s[1] for s in suites], fontsize=10)
    a.set_xlim(-0.55, 2.7); a.set_ylim(0.7, 3.4)
    a.set_ylabel("实际偏差 / 给出误差（1 = 误差是真的）", fontsize=10, color=INK)
    a.set_title(f"注入源两参数拟合：{title}", fontsize=12, color=INK, loc="left")
    a.spines[["top", "right"]].set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color=C[k], ms=8, label=l) for k, l in (("old", "现在的文件，XSPEC 的读法"), ("new", "新文件，XSPEC 的读法"), ("cov", "完整协方差拟合"))]
ax[0].legend(handles=h, frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 1.0))
ax[0].text(-0.5, 0.74, "灰带：标准 0.85–1.15；抬轨后半年在拟合期之后，不设标准", fontsize=9, color=MUTED)
a = ax[2]
n = 0
for g, col, lab in (("main", "#1d4ed8", "清单内 29 个谱（读数 3、4）"), ("extra", "#c2410c", "追加 9 个谱（模拟未收敛的 3 次观测）")):
    v = json.load(open(f"out/harness/xspec_session/{g}/verdict.json", encoding="utf-8"))["per spectrum"]
    x = np.arange(n, n + len(v)); n += len(v)
    a.semilogy(x, [r["parameters, largest difference in the stated error"] for r in v.values()], "o", color=col, ms=6, label=lab + "：参数差 / 给出误差")
    a.semilogy(x, [r["stated errors, largest relative difference"] for r in v.values()], "s", mfc="none", color=col, ms=6, label="给出误差的相对差")
a.axhline(0.1, color=INK, lw=1, ls="--"); a.text(0.3, 0.115, "容差：参数 0.1 个给出误差", fontsize=9, color=INK)
a.axhline(0.05, color=MUTED, lw=1, ls=":"); a.text(0.3, 0.032, "容差：给出误差 5 %", fontsize=9, color=MUTED)
a.set_ylim(1e-6, 3e3); a.set_xlabel("谱（每个：源的 2 个参数和 11 个幅度里最大的差）", fontsize=10)
a.set_title("真 XSPEC 12.14.1 对模拟", fontsize=12, color=INK, loc="left")
a.legend(frameon=False, fontsize=8.5, loc="upper right"); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=130)
print(out)
