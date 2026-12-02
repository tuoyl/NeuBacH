"""chi2 per degree of freedom of the power-law fit of every Crab observation against its date, from scorecards.

    python -I scripts/harness/crab_by_date.py <out.png> <label>=<run directory>:<suite> [...] [--case product]

Every argument after the output names a set of observations: the suite of a scorecard (scorecard.json of a run
directory). An observation that is in two sets is drawn in the first. The numbers are those of the scorecards.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
EPOCH = np.datetime64("2012-01-01")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    case = sys.argv[sys.argv.index("--case") + 1] if "--case" in sys.argv else "product"
    args = [a for a in args if a != case or "=" in a]
    out, sets = Path(args[0]), args[1:]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    seen, train_until = set(), None
    for k, item in enumerate(sets):
        label, rest = item.split("=", 1)
        run, suite = rest.rsplit(":", 1)
        card = json.load(open(Path(run) / "scorecard.json", encoding="utf-8"))
        obs = [o for o in card["suites"][suite]["cases"][case]["observations"] if o["obsid"] not in seen]
        seen |= {o["obsid"] for o in obs}
        t = EPOCH + np.array([o["start"] for o in obs]).astype("timedelta64[s]")
        y = np.array([o["chi2"] / o["dof"] for o in obs])
        ax.scatter(t.astype("datetime64[D]").astype(object), y, s=46, color=f"C{k}", marker="os^D"[k % 4], label=f"{label}（{len(obs)} 次）", zorder=3)
    ax.axhline(1.5, color="0.4", ls="--", lw=1)
    ax.text(0.995, 1.5, "要求 ≤ 1.5 ", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color="0.3")
    ax.set_yscale("log")
    ax.set_ylabel("Crab 幂律拟合的 χ² / 自由度")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", frameon=False)
    for a in sys.argv:
        if a.startswith("--train-until="):
            train_until = EPOCH + np.timedelta64(int(float(a.split("=")[1])), "s")
            ax.axvline(train_until.astype("datetime64[D]").astype(object), color="0.3", lw=1)
            ax.text(train_until.astype("datetime64[D]").astype(object), ax.get_ylim()[1], " 训练数据到此为止", va="top", fontsize=9, color="0.3")
        if a.startswith("--title="):
            ax.set_title(a.split("=", 1)[1], loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
