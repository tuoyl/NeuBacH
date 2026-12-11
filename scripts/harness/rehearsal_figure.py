"""The figure and the numbers of the rehearsal of the half-yearly refit (mentor review 24): three panels.

    python -I scripts/harness/rehearsal_figure.py

(a) every guarded row the gate lists as worse or better, plus the predicted rows it does not count: candidate minus
    baseline in units of the paired error, with the shift of 0054 where its verdict has the row;
(b) the stated error and the pull of a 0 mCrab source against the number of post-raise observations in the fit;
(c) the residual by month of 2025-03 to 08: v1.0 forward against the refit cross-predicted (in-fit, not a forward gain).
Reads verdict.json and scorecard.json of existing runs only; fits nothing.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("D:/NeuBacH/runs")
V = json.loads((R / "rehearsal-refit-2025-08/verdict.json").read_text(encoding="utf-8"))
V54 = json.loads((R / "0054-refit-with-raise-r2/verdict.json").read_text(encoding="utf-8"))
INFIT, FWD = R / "rehearsal-refit-2025-08-infit", R / "0056-xspec-form-forward-reread"
PRED = json.loads(Path("docs/readings/2026-12-11-refit-rehearsal.json").read_text(encoding="utf-8"))
OUT, FIG = Path("docs/readings/2026-12-11-refit-rehearsal.result.json"), Path("docs/readings/figs/2026-12-11-refit-rehearsal.png")
BANDS = ("26-100", "73-102", "102-154", "154-258")


def z(v, k):
    m = v["metrics"].get(k)
    return None if not m or not m.get("se") else m["worse_by"] / m["se"]


def main():
    predicted = [k for k in next(v for k, v in PRED.items() if k.startswith("signed predictions")).values()][0]
    rows = list(V["worse"]) + [k for k in predicted if k not in V["worse"] and k in V["metrics"]] + list(V["better"])
    a = [{"row": k, "z": z(V, k), "z_0054": z(V54, k), "listed": "worse" if k in V["worse"] else "better" if k in V["better"] else "predicted, not counted",
          "predicted": k in predicted, "candidate": V["metrics"][k]["candidate"], "baseline": V["metrics"][k]["baseline"]} for k in rows]
    b = {"n_added": [0, 35, 61]}
    for q in ("error", "pull"):
        k = f"blank.product.inject_0.{q}"
        b[q] = [V["metrics"][k]["baseline"], V54["metrics"][k]["candidate"], V["metrics"][k]["candidate"]]
    rep = Path("out/harness/rehearsal/months.json")
    subprocess.run([sys.executable, "-I", "scripts/harness/refit_report.py", "--run", f"v1.0 forward={FWD}:blank_raise",
                    "--run", f"refit cross-predicted={INFIT}:blank_raise_cross", "--out", str(rep)], check=True, stdout=subprocess.DEVNULL)
    months = json.loads(rep.read_text(encoding="utf-8"))
    c = {lab: {band: months[lab]["table"][f"product.{band}"] for band in BANDS} for lab in months}
    card = json.loads((INFIT / "scorecard.json").read_text(encoding="utf-8"))
    pull = {k: v for k, v in card.get("metrics", {}).items() if k.startswith("blank_raise_cross.product.obs_pull")}
    OUT.write_text(json.dumps({"moved rows": a, "stated error against observations added": b, "months": c,
                               "level pull of the 61 cross-predicted": pull}, indent=1), encoding="utf-8")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]; plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(15, 9.5))
    g = fig.add_gridspec(2, 5, width_ratios=[2.2, 0.25, 1, 1, 1], hspace=0.38, wspace=0.35)
    ax = fig.add_subplot(g[:, 0])
    y = range(len(a))[::-1]
    for yi, r in zip(y, a):
        col = {"worse": "#c44e52", "better": "#55a868"}.get(r["listed"], "#999999")
        ax.barh(yi, r["z"], color=col, height=0.6)
        if r["z_0054"] is not None:
            ax.plot(r["z_0054"], yi, "k|", ms=11, mew=2)
    ax.set_yticks(list(y), [r["row"] + ("  ●" if r["predicted"] else "") for r in a], fontsize=7.5)
    ax.axvline(0, color="k", lw=0.8); ax.set_xlim(-6, 8)
    ax.set_xlabel("候选 − 基线，以成对误差为单位（正 = 变差；超出 8 的截断）")
    ax.set_title("(a) 拟合期内动了的受保护量\n红: 闸门算变差  绿: 变好  灰: 预言了但未达门槛  竖线: 0054 的移动  ●: 事先预言的", fontsize=9.5)
    for yi, r in zip(y, a):
        if r["z"] > 8:
            ax.text(7.9, yi, f"{r['z']:.0f}", ha="right", va="center", fontsize=7, color="w")
    ax1 = fig.add_subplot(g[0, 2:4]); ax2 = ax1.twinx()
    ax1.plot(b["n_added"], b["error"], "o-", color="#c44e52"); ax1.set_ylabel("给出的 1σ 流量误差 (mCrab)", color="#c44e52")
    ax2.plot(b["n_added"], b["pull"], "s--", color="#4c72b0"); ax2.axhspan(0.85, 1.15, color="#4c72b0", alpha=0.08); ax2.set_ylim(0.8, 1.2)
    ax2.set_ylabel("实际/给出之比（带内为真）", color="#4c72b0"); ax1.set_xlabel("放进拟合的抬轨后观测数"); ax1.set_xticks(b["n_added"])
    ax1.set_title("(b) 0 mCrab 源：给出的误差随放进的观测变大", fontsize=9.5)
    axl = fig.add_subplot(g[0, 4]); axl.axis("off")
    crossed = "blank_new 谱形误差比 ×2（新达到）\nblank 最差一次水平（新达到）\nblank 带标记观测的水平误差比（新未达到）"
    axl.text(0, 0.95, "跨过标准线的四项\n（都在各自误差之内，不算结果）：\n\n" + crossed + "\n\n61 次交叉预言的水平误差比：\n" +
             "\n".join(f"{k.split('.')[-1]}: {v['value'] if isinstance(v, dict) else v:.2f}" for k, v in pull.items()), va="top", fontsize=8.5)
    mo = [m for m in c["v1.0 forward"]["26-100"] if m != "all"]
    for j, band in enumerate(BANDS):
        axc = fig.add_subplot(g[1, 2 + j]) if j < 3 else None
        if axc is None:
            break
    axes = [fig.add_subplot(g[1, 2]), fig.add_subplot(g[1, 3]), fig.add_subplot(g[1, 4])]
    fig.delaxes(fig.axes[-4]); fig.delaxes(fig.axes[-4]); fig.delaxes(fig.axes[-4])
    for axc, band in zip(axes, BANDS[1:]):
        for lab, col, dx in (("v1.0 forward", "#dd8452", -0.08), ("refit cross-predicted", "#4c72b0", 0.08)):
            t = c[lab][band]
            axc.errorbar([i + dx for i in range(len(mo))], [t[m]["mean"] for m in mo], [t[m]["se"] or 0 for m in mo], fmt="o-", color=col, ms=4,
                         label={"v1.0 forward": "v1.0（前向）", "refit cross-predicted": "重拟合（交叉预言）"}[lab] + f"：{t['all']['mean']:+.2f}%")
        axc.axhspan(-0.5, 0.5, color="k", alpha=0.07); axc.axhline(0, color="k", lw=0.6)
        axc.set_xticks(range(len(mo)), [m[5:] for m in mo]); axc.set_title(f"{band} keV", fontsize=9.5); axc.legend(fontsize=7.5, loc="lower right")
        axc.set_ylim(-2.6, 1.2); axc.set_xlabel("2025 年的月份")
    axes[0].set_ylabel("观测/预言 − 1 (%)，负 = 模型给高")
    fig.text(0.72, 0.475, "(c) 放进拟合的月份自身：拟合期内的交叉预言，不是前向的收益", ha="center", fontsize=9.5)
    FIG.parent.mkdir(parents=True, exist_ok=True); fig.savefig(FIG, dpi=130, bbox_inches="tight")
    print("written", OUT, FIG)
    for lab in c:
        print(lab, {band: (round(c[lab][band]["all"]["mean"], 2), round(c[lab][band]["all"]["se"], 2)) for band in BANDS})
    print("pull", pull)


if __name__ == "__main__":
    main()
