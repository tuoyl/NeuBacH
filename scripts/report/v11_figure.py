"""v1.0 against v1.1 on the sealed forward set (2025-09 to 12), from the summary rows of sealed run 4 only, and the
price inside the fit from the two development scorecards.

    python -I scripts/report/v11_figure.py <sealed card txt> <v1.0 run> <v1.1 run> <out png>
"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

card, run0, run1, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
rows = {}
for line in card.read_text(encoding="utf-8").splitlines():
    m = re.match(r"(\S+)\s+(\S+) \+/- (\S+) \(n \d+\)\s+(\S+) \+/- (\S+) \(n \d+\)", line)
    if m:
        rows[m.group(1)] = [float(m.group(k)) for k in (2, 3, 4, 5)]
BANDS = ["27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
C0, C1, INK = "#B45309", "#1D4ED8", "#1F2937"
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4), gridspec_kw={"wspace": 0.28, "width_ratios": [1.25, 1.25, 1]})
x = np.arange(len(BANDS))
for q, key, title, ylab in ((ax[0], "bias", "(a) 封存的前向集：各能段的平均偏差", "平均残差 (%)：正 = 模型给低，负 = 模型给高"),
                            (ax[1], "sigma", "(b) 封存的前向集：逐次观测的弥散", "逐次观测的弥散，扣除计数涨落 (%)")):
    v = np.array([rows[f"sealed_forward_2.product.{key}_{b}"] for b in BANDS])
    q.bar(x - 0.2, v[:, 0], 0.36, yerr=v[:, 1], color=C0, label="v1.0（拟合到 2025-02）", error_kw={"lw": 1, "ecolor": INK})
    q.bar(x + 0.2, v[:, 2], 0.36, yerr=v[:, 3], color=C1, label="v1.1（拟合到 2025-08）", error_kw={"lw": 1, "ecolor": INK})
    q.set_xticks(x, BANDS, fontsize=8); q.set_xlabel("能段 (keV)"); q.set_ylabel(ylab); q.set_title(title, fontsize=10.5, loc="left")
ax[0].axhline(0, color="#6B7280", lw=0.8); ax[0].axhspan(-0.5, 0.5, color="#9CA3AF", alpha=0.15, lw=0); ax[0].set_ylim(-1.55, 0.98); ax[0].legend(fontsize=8.5, loc="lower right")
ax[0].text(0.99, 0.97, "42 次观测，2025-09 至 12\n灰带 ±0.5%", transform=ax[0].transAxes, ha="right", va="top", fontsize=8.5, color="#4B5563")
m0 = json.loads((run0 / "scorecard.json").read_text(encoding="utf-8"))["metrics"]; m1 = json.loads((run1 / "scorecard.json").read_text(encoding="utf-8"))["metrics"]
price = [("给出的流量误差\n(0 mCrab)", "blank.product.inject_0.error"), ("光变弥散\n2017–20", "blank.product_level.lc_sigma_good"), ("光变弥散\n2020–25", "blank_new.product.lc_sigma_good"),
         ("SAA 后光变弥散\n2020–25", "blank_new.product.lc_sigma_after"), ("水平弥散\n2017–20", "blank.product.sigma_26-100"), ("水平弥散\n2020–25", "blank_new.product.sigma_26-100")]
r = [100 * (m1[k]["value"] / m0[k]["value"] - 1) for _, k in price]
y = np.arange(len(price))[::-1]
ax[2].barh(y, r, 0.55, color=["#B91C1C" if v > 0 else C1 for v in r])
for yy, v in zip(y, r):
    ax[2].text(v + (0.15 if v >= 0 else -0.15), yy, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
ax[2].set_yticks(y, [p[0] for p in price], fontsize=8.5); ax[2].axvline(0, color="#6B7280", lw=0.8); ax[2].set_xlim(min(r) - 1.5, max(r) + 2)
ax[2].set_xlabel("v1.1 相对 v1.0 的变化 (%)：红 = 变差，蓝 = 变好"); ax[2].set_title("(c) 拟合期内付出的", fontsize=10.5, loc="left")
for q in ax:
    for sp in ("top", "right"):
        q.spines[sp].set_visible(False)
    q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
fig.savefig(out, dpi=170, bbox_inches="tight"); print("written", out, {k: round(v, 2) for (_, k), v in zip(price, r)})
