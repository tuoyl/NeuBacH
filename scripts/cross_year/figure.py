"""Figure of the cross-year test: two years of background level, dose and I-125 lines per
observation, and bias and systematic error per bin of the second year for three models.

    python scripts/cross_year/figure.py <output.png>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, THIRD  # noqa: E402


t = pd.read_csv(ROOT / "physics_obs.csv", index_col=0)
kev = D.pi_to_kev(D.SPEC_EDGES)
mid = 0.5 * (kev[:-1] + kev[1:])
year2 = t.day[t.part == "test"].min()

fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
a = ax[0, 0]
a.plot(t.day, 100 * t.sci_cont, ".", color="C0", ms=4, label="continuum 26-100 keV, science detectors")
a.plot(t.day, 100 * (t.g30 - 1), "-", color="C3", lw=1.5, label="particle-monitor dose inside the SAA (30 d mean)")
a.axvline(year2, color="k", ls=":", lw=1)
a.set_xlabel("days since launch"); a.set_ylabel("relative to the training period (%)")
a.set_title("Background level and dose in the SAA"); a.legend(fontsize=8, loc="upper left"); a.set_ylim(-12, 22)

a = ax[0, 1]
line = 100 * (t.sci_K - t.sci_cont)
a.plot(t.day, line, ".", color="C2", ms=4, label="64-73 keV minus continuum, per observation")
NT = 24 if THIRD else 16
edges = np.linspace(t.day.min(), t.day.max() + 1e-6, NT + 1)
tb = np.digitize(t.day, edges)
a.plot([t.day[tb == i].mean() for i in range(1, NT + 1)], [line[tb == i].mean() for i in range(1, NT + 1)], "o-", color="k", ms=4, label=f"mean of {NT} intervals")
a.axvline(year2, color="k", ls=":", lw=1)
a.set_xlabel("days since launch"); a.set_ylabel("% of the band")
a.set_title("I-125 K line: excess of its band over the continuum"); a.legend(fontsize=8, loc="lower right"); a.set_ylim(-8, 10)

runs = [("cross_blind", "slow level from the blind detector (8.5)", "C1"), ("cross_live", "trees on the count rate", "C0"),
        ("cross_live_add", "count rate + I-125 as additive component", "C2")]
for name, label, color in runs:
    pred = pd.read_parquet(ROOT / name / "test_predictions.parquet")
    info, obs, prd = SP.observation_counts(pred)
    sy, bi = SP.model_error(obs, prd)
    ax[1, 0].plot(mid, 100 * bi, "o-", ms=3, color=color, label=label)
    ax[1, 1].plot(mid, 100 * sy, "o-", ms=3, color=color, label=label)
for a, title, yl in ((ax[1, 0], ("Third year, trained on the first two" if THIRD else "Second year, trained on the first") + ": bias per bin", "bias (%)"),
                     (ax[1, 1], f"Systematic error per bin ({len(info)} observations)", "systematic error per observation (%)")):
    a.set_xscale("log"); a.set_xlabel("energy (keV)"); a.set_ylabel(yl); a.set_title(title); a.grid(alpha=0.3)
    a.set_xticks([30, 40, 50, 70, 100, 150, 200, 250]); a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1, 0].axhline(0, color="k", lw=0.8); ax[1, 0].legend(fontsize=8); ax[1, 1].set_ylim(0, 3.6)
fig.tight_layout()
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=130)
print(out)
