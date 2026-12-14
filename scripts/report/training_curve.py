"""python -I scripts/report/training_curve.py <model root> <out dir> : the validation loss of the fits of a model root by epoch.

The loss is the Poisson negative log-likelihood per second (39 bins summed) on the validation observations of each
fit (scripts/m2/fit.py writes it to log.json). Shown relative to the lowest value of each fit, for the four seeds of
the fit on all blank sky; the fits keep the state of the last epoch (--last), not of the lowest.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.family": ["Segoe UI", "Microsoft YaHei"], "font.size": 11, "axes.unicode_minus": False})
fig, ax = plt.subplots(figsize=(5.6, 3.5))
numbers = {"root": str(root), "fits": {}}
for k, name in enumerate(("all", "all_s1", "all_s2", "all_s3")):
    d = json.loads((root / "fits" / name / "log.json").read_text(encoding="utf-8"))
    v = np.asarray(d["validation"], float)
    ax.plot(np.arange(1, len(v) + 1), v - v.min(), lw=1.6, color=("#0F5AA8", "#5B9BD5", "#ED7D31", "#7A8699")[k], label=f"种子 {k}")
    numbers["fits"][name] = {"epochs": len(v), "first": float(v[0]), "lowest": float(v.min()), "lowest_epoch": int(v.argmin()) + 1, "last": float(v[-1]),
                             "last_minus_lowest": float(v[-1] - v.min()), "first_minus_lowest": float(v[0] - v.min())}
ax.set_xlabel("训练轮数 (epoch)")
ax.set_ylabel("验证集损失 − 该次拟合的最低值")
ax.set_title("验证集上的泊松损失（每秒，39 道之和）", fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=9.5, ncol=2)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "training.png", dpi=170, bbox_inches="tight")
(out / "training.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
print(json.dumps(numbers["fits"], indent=None)[:900])
