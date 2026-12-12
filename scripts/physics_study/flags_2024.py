"""c1 on the gain-outlier flags of 2024 (gain table only). Registered in docs/readings/2026-12-12-flags-2024.json.

    python -I scripts/physics_study/flags_2024.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

g = pd.read_parquet("D:/NeuBacH/y17_25r/csi_gain.parquet")
g = g[(pd.Timestamp("2012-01-01") + pd.to_timedelta(g.time, unit="s")).dt.year == 2024].copy()
g["dev"] = np.log(g.gain_meas / g.gain_trend)
g["day"] = g.time / 86400.0
fl = g.outlier.astype(bool)
ok = g[~fl & np.isfinite(g.dev)]
jitter = float(1.4826 * np.median(np.abs(ok.dev - np.median(ok.dev))))
out = {"flagged_pairs": int(fl.sum()), "jitter_percent": 100 * jitter, "detectors": {}}
for det, f in g[fl].groupby("det"):
    p = ok[ok.det == det]
    p = p[np.abs(p.day.to_numpy()[:, None] - f.day.to_numpy()[None, :]).min(1) <= 30]
    e = np.hypot(p.gain_meas_err.to_numpy(float), jitter); w = 1 / e ** 2
    m, s = float(100 * (w * p.dev).sum() / w.sum()), float(100 / np.sqrt(w.sum()))
    sign = np.sign(np.nanmean(f.dev))
    out["detectors"][int(det)] = {"flags": int(len(f)), "flagged_deviation_percent": [round(float(100 * (np.exp(v) - 1)), 1) for v in f.dev],
                                  "unflagged_within_30_days": {"n": int(len(p)), "mean_percent": m, "error_percent": s},
                                  "verdict": "persistent" if np.sign(m) == sign and abs(m) >= 2 * s else "isolated"}
out["verdict"] = "all isolated" if all(d["verdict"] == "isolated" for d in out["detectors"].values()) else "persistent detector"
print(json.dumps(out, indent=1))
Path("docs/readings/2026-12-12-flags-2024.result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
