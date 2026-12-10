"""One page of a scorecard, next to the baseline when one is given.

    python -I scripts/harness/page.py <run directory> [<baseline run directory>] [--rules harness/rules.json] [--out <file.png>]

Writes <run directory>/scorecard.png (or the file given). Panels: (a) blank sky, error per observation beyond counting noise by
energy band; (b) whether the written errors are true (quantities that should be 1); (c) a source added to blank sky
and fitted back; (d, e) the Crab observation by observation; (f) the standards of the rules, met or not.
Filled symbols: this scorecard; open symbols: the baseline.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "report"))
from figures import GREY, OURS, date  # noqa: E402

LIGHT, RED, GREEN = "#8fb3dc", "#b8312f", "#3b8a4a"
BANDS = ["27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258"]
CASES = (("trees", GREY, "只用树，官方好时间"), ("product", OURS, "默认产品（可用时间＋遮挡＋联动）"), ("product_level", LIGHT, "联动定水平（150 keV 以上无源）"))


def val(card, key):
    m = card["metrics"].get(key) if card else None
    return (np.nan, 0.0) if m is None else (m["value"], m["se"] or 0.0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("baseline", type=Path, nargs="?")
    ap.add_argument("--rules", type=Path, default=Path("harness/rules.json"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    card = json.loads((args.run / "scorecard.json").read_text(encoding="utf-8"))
    base = json.loads((args.baseline / "scorecard.json").read_text(encoding="utf-8")) if args.baseline else None
    rules = json.loads(args.rules.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(8.2, 9.8))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 1.0, 1.0], hspace=0.5, wspace=0.42, left=0.13, right=0.97, top=0.915, bottom=0.03)

    # (a) blank sky: error per observation by band
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(BANDS) + 1)
    for k, (case, color, name) in enumerate(CASES):
        keys = [f"blank.{case}.sigma_26-100"] + [f"blank.{case}.sigma_{b}" for b in BANDS]
        v = np.array([val(card, q) for q in keys])
        ax.errorbar(x + 0.18 * (k - 1), v[:, 0], yerr=v[:, 1], fmt="o", ms=4.5, lw=0.9, color=color, label=name)
        if base:
            ax.plot(x + 0.18 * (k - 1) + 0.06, [val(base, q)[0] for q in keys], "o", ms=4.5, mfc="none", mec=color, mew=0.9)
    ax.axvline(0.5, color="0.8", lw=0.8)
    ax.set_xticks(x, ["26–100\n（整段）"] + [b.replace("-", "–") for b in BANDS])
    ax.set_ylabel("逐观测误差（%）")
    ax.set_ylim(0, 1.3 * ax.get_ylim()[1])
    ax.set_xlabel("能段（keV）")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    n = card["metrics"].get("blank.product.sigma_26-100", {}).get("n", 0)
    ax.set_title(f"(a) 空天区 {n} 次观测：本底预言扣掉计数涨落后的逐观测误差（水平与谱形）", fontsize=9, loc="left")

    # (b) quantities that should be 1
    ax = fig.add_subplot(gs[1, 0])
    rows = [("能谱 χ²/道", "blank.{}.chi2_dof"), ("光变：好时间", "blank.{}.lc_z_good"), ("光变：新增时间", "blank.{}.lc_z_added"), ("光变：出SAA后", "blank.{}.lc_z_after")]
    y = np.arange(len(rows) + 3)[::-1]
    ax.axvspan(0.85, 1.15, color="0.92", lw=0)
    ax.axvline(1, color="0.6", lw=0.7)
    for k, (case, color, _) in enumerate(CASES):
        v = np.array([val(card, q.format(case)) for _, q in rows])
        ax.errorbar(v[:, 0], y[:len(rows)] + 0.2 * (1 - k), xerr=v[:, 1], fmt="o", ms=4, lw=0.9, color=color)
        if base:
            ax.plot([val(base, q.format(case))[0] for _, q in rows], y[:len(rows)] + 0.2 * (1 - k) - 0.09, "o", ms=4, mfc="none", mec=color, mew=0.9)
    inj = [(f"注入 {f} mCrab", f"blank.product.inject_{f}.pull") for f in (0, 10, 100)]
    v = np.array([val(card, q) for _, q in inj])
    ax.errorbar(v[:, 0], y[len(rows):], xerr=v[:, 1], fmt="s", ms=4, lw=0.9, color=OURS)
    if base:
        ax.plot([val(base, q)[0] for _, q in inj], y[len(rows):] - 0.09, "s", ms=4, mfc="none", mec=OURS, mew=0.9)
    ax.set_yticks(y, [r[0] for r in rows] + [r[0] for r in inj], fontsize=7.5)
    ax.set_xlim(0.4, 1.6)
    ax.set_xlabel("实际弥散 / 给出的误差（1 = 误差是真实的）")
    ax.set_title("(b) 给出的误差是否真实（灰带 0.85–1.15）", fontsize=9, loc="left")

    # (c) injection: stated error and bias
    ax = fig.add_subplot(gs[1, 1])
    f = np.array([0, 10, 100])
    e = np.array([val(card, f"blank.product.inject_{q}.error") for q in f])
    b = np.array([val(card, f"blank.product.inject_{q}.bias") for q in f])
    ax.errorbar(np.arange(3) - 0.1, e[:, 0], yerr=e[:, 1], fmt="s", ms=4.5, lw=0.9, color=OURS, label="流量的 1σ 误差（mCrab）")
    ax.errorbar(np.arange(3) + 0.1, b[:, 0] * e[:, 0], yerr=b[:, 1] * e[:, 0], fmt="o", ms=4.5, lw=0.9, color=RED, label="拟合流量 − 真值（mCrab）")
    if base:
        ax.plot(np.arange(3) - 0.04, [val(base, f"blank.product.inject_{q}.error")[0] for q in f], "s", ms=4.5, mfc="none", mec=OURS, mew=0.9)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xticks(np.arange(3), [f"{q} mCrab" for q in f])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("mCrab")
    ax.legend(frameon=False, fontsize=7.2, loc="center right")
    ax.set_title("(c) 往空天区谱里加一个源再拟合回来", fontsize=9, loc="left")

    # (d, e) the Crab observation by observation
    obs = {}
    for suite in ("crab_tested", "crab_after"):
        for case in ("trees", "product"):
            for c, store in ((card, "new"), (base, "old")):
                rows_ = ((c or {}).get("suites", {}).get(suite, {}).get("cases", {}).get(case, {}) or {}).get("observations", [])
                for r in rows_:
                    obs[store, case, r["obsid"]] = r
    until = json.load(open(Path(card["config"]["model_root"]) / "models_live" / "reference.json"))["train_until"]
    for panel, (field, ylabel, title) in enumerate((("chi2", "幂律拟合 χ² / 自由度", "(d) Crab 逐次观测：能谱拟合"), ("index", "光子指数", "(e) Crab 逐次观测：光子指数"))):
        ax = fig.add_subplot(gs[2, panel])
        for case, color in (("trees", GREY), ("product", OURS)):
            for store, style in (("old", dict(mfc="none", mew=0.9)), ("new", dict())):
                r = sorted((v for (s, c, _), v in obs.items() if s == store and c == case), key=lambda q: q["start"])
                if not r:
                    continue
                t = date([q["start"] for q in r])
                v = [q["chi2"] / q["dof"] for q in r] if field == "chi2" else [q["index"] for q in r]
                ax.plot(t, v, "o", ms=3.8, color=color, mec=color, **style)
        ax.axvline(date(until), color=RED, lw=0.8, ls="--")
        if field == "chi2":
            ax.set_yscale("log")
            ax.axhline(1, color="0.6", lw=0.7)
            ax.annotate("训练期结束", (date(until), 0.96), xycoords=("data", "axes fraction"), fontsize=7, color=RED, ha="right", va="top", xytext=(-3, 0), textcoords="offset points")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(title, fontsize=9, loc="left")

    # (f) the standards
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")
    std = [(k, lo, hi, card["metrics"].get(k)) for k, (lo, hi) in rules.get("absolute", {}).items()]
    met = sum(1 for k, lo, hi, m in std if m is not None and (lo is None or m["value"] >= lo) and (hi is None or m["value"] <= hi))
    ax.text(0.0, 1.0, f"(f) 验收标准：{met} / {len(std)} 项达标", fontsize=9, va="top", transform=ax.transAxes)
    for i, (k, lo, hi, m) in enumerate(std):
        col, row = divmod(i, (len(std) + 1) // 2)
        ok = m is not None and (lo is None or m["value"] >= lo) and (hi is None or m["value"] <= hi)
        bound = f"≤ {hi:g}" if lo is None else (f"≥ {lo:g}" if hi is None else f"{lo:g} – {hi:g}")
        value = "缺" if m is None else f"{m['value']:.3g}{m['unit'] if m['unit'] == '%' else (' 倍' if m['unit'] == 'x' else '')}"
        yy = 0.84 - 0.1 * row
        ax.text(0.0 + 0.5 * col, yy, "●", color=GREEN if ok else RED, fontsize=8, va="center", transform=ax.transAxes)
        ax.text(0.025 + 0.5 * col, yy, k, fontsize=6.8, va="center", transform=ax.transAxes, family="Consolas")
        ax.text(0.37 + 0.5 * col, yy, value, fontsize=7.5, va="center", ha="right", transform=ax.transAxes, color="0.1" if ok else RED)
        ax.text(0.38 + 0.5 * col, yy, f"要求 {bound}", fontsize=7, va="center", transform=ax.transAxes, color="0.45")
    t = card["suites"].get("tests", {})
    p = card["provenance"]
    foot = (f"单元测试 {t.get('passed', '?')} 通过、{t.get('failed', '?')} 失败；可用时间 / 官方好时间：空天区 {val(card, 'blank.product.time_ratio')[0]:.2f} 倍，"
            f"Crab {val(card, 'crab_tested.product.time_ratio')[0]:.2f} 倍；代码 {p['code'][:8]}，模型 {p['models'][:8]}，提交 {p['commit']}＋{p['uncommitted_files']} 个未提交文件")
    ax.text(0.0, 0.0, foot, fontsize=7, va="bottom", transform=ax.transAxes, color="0.35")
    title = f"评分卡：{card['name']}（{card['created'][:10]}）"
    if base:
        title += chr(10) + f"空心：{base['name']}"
    fig.suptitle(title, fontsize=9.5 if base else 10, x=0.13, y=0.985, ha="left")
    out = args.out or args.run / "scorecard.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
