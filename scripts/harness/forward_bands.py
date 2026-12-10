"""The forward residual of the blank sky per band, period by period: where a model drifts after its fit (H18 a).

    python -I scripts/harness/forward_bands.py [--out out/harness/forward-bands.json] [--figure out/harness/forward-bands.png]

Reads the mean residual of every band (``<suite>.<layer>.bias_<band>``, in per cent, with its bootstrap error) from
development scorecards of forward tests and, for the half year after the fit of the delivered models, from the summary
rows that ``sealed_read.py card`` printed (``out/harness/sealed-0003/card_U0_vs_T.txt``: unified model first, trees
second). No sealed scorecard is opened and nothing is fitted. The periods:

    cut 2022, near   the first nine months after a fit that ends with 2022 (blank_near of 0046 / 0008)
    cut 2022, far    the rest up to 2025-02 (blank_far)
    cut 2023, near   the first six months after a fit that ends with 2023 (blank_near of 0053)
    cut 2023, far    the rest up to 2025-02
    after the raise  2025-03 to 2025-08, after a fit that ends with 2025-02; the orbit was raised in 2025-03

The table says whether a residual is a property of "the half year after a fit" or of one period.
"""
import argparse
import json
import re
import sys
from pathlib import Path

BANDS = ("26-100", "27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258")
LAYERS = ("trees", "product", "product_level")
RUNS = "D:/NeuBacH/runs"
# (model, period) -> (run, suite); the sealed half year comes from the card text
DEVELOPMENT = {("unified", "cut 2022, near"): ("0046-forward-unified-b", "blank_near"),
               ("unified", "cut 2022, far"): ("0046-forward-unified-b", "blank_far"),
               ("unified", "cut 2023, near"): ("0053-cut2023-reference", "blank_near"),
               ("unified", "cut 2023, far"): ("0053-cut2023-reference", "blank_far"),
               ("unified", "inside the fit, 2020-10 to 2025-02"): ("0052-unified-against-trees", "blank_new"),
               ("trees", "cut 2022, near"): ("0008-forward-reference", "blank_near"),
               ("trees", "cut 2022, far"): ("0008-forward-reference", "blank_far"),
               ("trees", "inside the fit, 2020-10 to 2025-02"): ("ref-0007-without-six", "blank_new")}
CARD = Path("out/harness/sealed-0003/card_U0_vs_T.txt")
ROW = re.compile(r"(\S+)\s+(-?[\d.e+-]+) \+/- ([\d.e+-]+) \(n (\d+)\)\s+(-?[\d.e+-]+) \+/- ([\d.e+-]+) \(n (\d+)\)")


def development(run, suite):
    metrics = json.loads(Path(RUNS, run, "scorecard.json").read_text(encoding="utf-8"))["metrics"]
    out = {}
    for layer in LAYERS:
        for band in BANDS:
            m = metrics.get(f"{suite}.{layer}.bias_{band}")
            if m is not None:
                out[f"{layer}.{band}"] = {"value": m["value"], "se": m["se"], "n": m["n"]}
    return out


def sealed(card, suite="sealed_forward"):
    out = {"unified": {}, "trees": {}}
    for line in card.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if not m or not m.group(1).startswith(suite + "."):
            continue
        _, layer, metric = m.group(1).split(".", 2)
        if layer in LAYERS and metric.startswith("bias_") and metric[5:] in BANDS:
            out["unified"][f"{layer}.{metric[5:]}"] = {"value": float(m.group(2)), "se": float(m.group(3)), "n": int(m.group(4))}
            out["trees"][f"{layer}.{metric[5:]}"] = {"value": float(m.group(5)), "se": float(m.group(6)), "n": int(m.group(7))}
    return out


def figure(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid = "#1f2430", "#6b7280", "#e5e7eb"
    bands = BANDS[1:]
    series = (("cut 2022, near", "拟合到 2022 年底，之后 9 个月", "#9ca3af", "o"), ("cut 2023, near", "拟合到 2023 年底，之后 6 个月", "#4b5563", "D"),
              ("after the raise", "拟合到 2025-02，之后 6 个月（抬轨之后）", "#2563eb", "s"))
    panels = (("unified", "trees", "统一模型：直接输出"), ("unified", "product", "统一模型：默认产品"), ("unified", "product_level", "统一模型：按水平系住的产品"),
              ("trees", "product", "树：默认产品"))
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.9), sharey=True)
    x = np.arange(len(bands))
    for a, (model, layer, title) in zip(axes, panels):
        k = 0
        for period, label, colour, marker in series:
            rows = table.get(model, {}).get(period)
            if rows is None or f"{layer}.{bands[0]}" not in rows:
                continue
            v = np.array([[rows[f"{layer}.{b}"]["value"], rows[f"{layer}.{b}"]["se"]] for b in bands])
            a.errorbar(x + 0.16 * (k - 1), v[:, 0], v[:, 1], fmt=marker, color=colour, ms=6.5, lw=1.5, capsize=3, label=label)
            k += 1
        a.axhline(0, color=ink, lw=0.9)
        a.axvspan(3.5, 6.5, color="#2563eb", alpha=0.05, lw=0)
        a.set_title(title, loc="left", fontsize=12.5, color=ink)
        a.set_xticks(x, bands)
        a.set_xlabel("能段（keV）", color=muted)
        a.grid(axis="y", color=grid, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(colors=muted)
    axes[0].set_ylabel("空天区的平均残差（%）", color=muted)
    axes[0].legend(frameon=False, fontsize=10, loc="lower left")
    fig.suptitle("拟合结束之后各能段的残差（观测/预言 − 1）：73 keV 以上的负残差（模型高估）只出现在抬轨之后的半年，两个开发截止上没有", x=0.01, ha="left", fontsize=14, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("out/harness/forward-bands.json"))
    ap.add_argument("--figure", type=Path, default=Path("out/harness/forward-bands.png"))
    args = ap.parse_args()
    table = {"unified": {}, "trees": {}}
    for (model, period), (run, suite) in DEVELOPMENT.items():
        table[model][period] = development(run, suite)
    for model, rows in sealed(CARD).items():
        table[model]["after the raise"] = rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"sources": {f"{m} | {p}": f"{RUNS}/{r} {s}" for (m, p), (r, s) in DEVELOPMENT.items()} | {"after the raise": str(CARD)},
                                    "unit": "per cent", "table": table}, indent=1), encoding="utf-8")
    for model in table:
        for layer in LAYERS:
            print(f"\n{model}, {layer}: mean residual in per cent")
            print(f"{'period':38s}" + "".join(f"{b:>15s}" for b in BANDS) + "     n")
            for period, rows in table[model].items():
                if f"{layer}.{BANDS[0]}" not in rows:
                    continue
                print(f"{period:38s}" + "".join(f"{rows[f'{layer}.{b}']['value']:+8.2f} {rows[f'{layer}.{b}']['se']:5.2f} " for b in BANDS)
                      + f"{rows[f'{layer}.{BANDS[0]}']['n']:6d}")
    figure(table, args.figure)
    print("\nwritten", args.out, args.figure)


if __name__ == "__main__":
    main()
