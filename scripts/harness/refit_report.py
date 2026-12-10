"""The report-only readings of a refit (experiment 0054): the residual above and below 73 keV month by month.

    python -I scripts/harness/refit_report.py --run <label>=<run dir>:<suite> [--run ...] [--out out/harness/0054/report.json]
                                              [--figure out/harness/0054-months.png]

Reads the per-observation rows of scorecards (``suites.<suite>.cases.<layer>.observations``: start and the residual of
every band, observed / predicted - 1) and averages them by the calendar month of the start, with the standard error of
the mean over observations. A negative residual says the model predicts too much. Nothing is fitted and no prediction
is opened; a suite of a run that is not there is an error. Judged by nothing: the gate reads the scorecard, this is the
table the card of 0054 promises ("06 to 08 month by month", "the cross-predicted residual of 03 to 05 per band").
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ("26-100", "27-35", "35-50", "50-64", "64-73", "73-102", "102-154", "154-258")
LAYERS = ("trees", "product", "product_level")
EPOCH = pd.Timestamp("2012-01-01")


def rows(run, suite):
    card = json.loads((Path(run) / "scorecard.json").read_text(encoding="utf-8"))
    out = []
    for layer in LAYERS:
        for r in card["suites"][suite]["cases"].get(layer, {}).get("observations", []):
            month = (EPOCH + pd.to_timedelta(r["start"], unit="s")).strftime("%Y-%m")
            for band in BANDS:
                v = (r.get("residual") or {}).get(band)
                if v is not None and np.isfinite(v):
                    out.append((layer, month, band, r["obsid"], float(v) * 100))      # the rows hold fractions; the table is in per cent
    return pd.DataFrame(out, columns=["layer", "month", "band", "obsid", "residual"])


def table(df):
    out = {}
    for (layer, band), g in df.groupby(["layer", "band"]):
        cell = {}
        for month, h in list(g.groupby("month")) + [("all", g)]:
            v = h.residual.to_numpy()
            cell[month] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": int(len(v))}
        out[f"{layer}.{band}"] = cell
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=RUN:SUITE")
    ap.add_argument("--out", type=Path, default=Path("out/harness/0054/report.json"))
    ap.add_argument("--figure", type=Path)
    a = ap.parse_args()
    result = {}                                            # in per cent, like the metrics of a scorecard (rows() converts)
    for spec in a.run:
        label, rest = spec.split("=", 1)
        run, suite = rest.rsplit(":", 1)
        df = rows(run, suite)
        if df.empty:
            sys.exit(f"{run}: no rows in the suite {suite}")
        result[label] = {"run": str(run), "suite": suite, "table": table(df)}
        print(f"{label}: {run} {suite}, {df.obsid.nunique()} observations")
        for layer in ("trees", "product"):
            for band in ("64-73", "73-102", "102-154", "154-258"):
                cell = result[label]["table"].get(f"{layer}.{band}", {})
                print(f"  {layer:8s} {band:8s} " + "  ".join(f"{m} {c['mean']:+.2f}" + (f" +- {c['se']:.2f}" if c["se"] is not None else "") + f" (n {c['n']})" for m, c in cell.items()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    if a.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
        plt.rcParams["axes.unicode_minus"] = False
        bands, colours = ("73-102", "102-154", "154-258"), ("#4c72b0", "#dd8452", "#55a868", "#8172b3")
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey="row")
        for i, layer in enumerate(("trees", "product")):
            for j, band in enumerate(bands):
                ax = axes[i, j]
                months = sorted({m for r in result.values() for m in r["table"].get(f"{layer}.{band}", {}) if m != "all"})
                for k, (label, r) in enumerate(result.items()):
                    cell = r["table"].get(f"{layer}.{band}", {})
                    xs = [months.index(m) + (k - (len(result) - 1) / 2) * 0.12 for m in months if m in cell]
                    ax.errorbar(xs, [cell[m]["mean"] for m in months if m in cell], [cell[m]["se"] or 0 for m in months if m in cell],
                                fmt="o-", ms=5, lw=1.5, capsize=2, color=colours[k % 4], label=label)
                ax.axhline(0, color="0.4", lw=0.8)
                ax.axhspan(-0.5, 0.5, color="0.9", zorder=0)
                ax.set_xticks(range(len(months)), months, rotation=30)
                ax.set_title(f"{'直接输出' if layer == 'trees' else '默认产品'}，{band} keV", fontsize=10)
                ax.grid(alpha=0.25)
                if j == 0:
                    ax.set_ylabel("残差 观测/预测 − 1 (%)\n负 = 模型高估")
        axes[0, 0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        a.figure.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.figure, dpi=130)
        print(f"written {a.figure}")


if __name__ == "__main__":
    main()
