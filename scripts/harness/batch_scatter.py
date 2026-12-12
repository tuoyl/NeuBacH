"""Scatter of the batch means of the per-observation level after the raise, for the power line of the L11 card.

    python -I scripts/harness/batch_scatter.py

Reads docs/delivery/forward_official.json (52 observations of 2025-03 to 08, v1.0's default product inside the official
good time; per cent, observed / predicted - 1) and the start times of harness/split_v3.csv. A batch is a chain of
observations that follow each other within one day (the rule of the forward comparison). Prints the scatter of the
batch means in 26-100 keV and above 100 keV and the error of an epoch mean for n batches.
"""
import json

import numpy as np
import pandas as pd

d = json.load(open("docs/delivery/forward_official.json", encoding="utf-8"))["per_observation"]
s = pd.read_csv("harness/split_v3.csv", dtype=str).set_index("obs_id")
t = pd.to_datetime([s.start_utc[o] for o in d])
order = np.argsort(t.values)
ids, t = [list(d)[i] for i in order], t[order]
batch = np.concatenate([[0], np.cumsum(np.diff(t.values).astype("timedelta64[s]").astype(float) > 86400)])
out = {"observations": len(ids), "batches": int(batch.max() + 1)}
for name, key in (("26-100 keV", "ours_low"), ("above 100 keV", "ours_high")):
    v = np.array([d[o][key] for o in ids])
    m = np.array([v[batch == b].mean() for b in range(batch.max() + 1)])
    sd = float(m.std(ddof=1))
    out[name] = {"sd of batch means": round(sd, 3), "error of an epoch mean": {n: round(sd / np.sqrt(n), 3) for n in (6, 12, 20)}}
print(json.dumps(out, indent=1))
