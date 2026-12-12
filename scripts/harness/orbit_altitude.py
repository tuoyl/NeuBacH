"""Was there a change of orbit in a period? The altitude by half month from the daily housekeeping tables.

    python -I scripts/harness/orbit_altitude.py 2025

Reads D:/NeuBacH/hk_server/<day>.parquet (orbit and particle monitor every 10 s; no detector counts, so nothing of an
observation, sealed or not). Prints the median, the 5th and the 95th percentile of the altitude per half month and
the largest step of the median from one half month to the next. The raise of 2025-03 is the scale: it shows as a step.
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

year = sys.argv[1]
out, last = {}, None
for month in range(1, 13):
    for half, days in (("a", range(1, 16)), ("b", range(16, 32))):
        f = [p for d in days for p in glob.glob(f"D:/NeuBacH/hk_server/{year}{month:02d}{d:02d}.parquet")]
        if not f:
            continue
        alt = np.concatenate([pd.read_parquet(p, columns=["alt"]).alt.to_numpy(float) for p in f])
        alt = alt[np.isfinite(alt) & (alt > 0)]
        if not len(alt):
            continue
        med = float(np.median(alt))
        out[f"{year}-{month:02d}{half}"] = {"days": len(f), "median": round(med, 2), "p5": round(float(np.percentile(alt, 5)), 2), "p95": round(float(np.percentile(alt, 95)), 2),
                                           "step": None if last is None else round(med - last, 2)}
        last = med
print(json.dumps(out, indent=1))
