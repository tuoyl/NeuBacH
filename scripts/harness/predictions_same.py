"""Per-second predictions of the same observations from two runs of the pipeline: are they the same within tolerances?

    python -I scripts/harness/predictions_same.py <predictions.parquet, new> <predictions.parquet, reference> <out.json>

Observations of the new file are looked up in the reference. Per observation, summed over usable seconds (mask_wide):
26-100 keV and 64-73 keV within 0.10 %, each of the 39 channels within 0.20 %; per second: 99 % of the usable seconds
within 1 % at 26-100 keV; the same usable seconds (the tolerances of docs/experiments/sealed-0003-dry-run.md).
"""
import json
import sys

import numpy as np
import pandas as pd

P = [f"p_{i:02d}" for i in range(39)]
new, ref = (pd.read_parquet(f, columns=["time", "obsid", "mask_wide"] + P) for f in sys.argv[1:3])
ref = ref[ref.obsid.isin(new.obsid.unique())]
rows, ok = [], True
for o, a in new.groupby("obsid"):
    b = ref[ref.obsid == o]
    a, b = a[a.mask_wide.astype(bool)].set_index("time"), b[b.mask_wide.astype(bool)].set_index("time")
    same = len(a) == len(b) and a.index.equals(b.index)
    r = {"obsid": o, "usable_new": int(len(a)), "usable_reference": int(len(b)), "same_seconds": bool(same)}
    if same and len(a):
        x, y = a[P].to_numpy(float), b[P].to_numpy(float)
        sx, sy = np.nansum(x, 0), np.nansum(y, 0)
        r |= {"band_26-100_percent": float(100 * (sx[:21].sum() / sy[:21].sum() - 1)), "band_64-73_percent": float(100 * (sx[13:16].sum() / sy[13:16].sum() - 1)),
              "worst_channel_percent": float(100 * np.abs(sx / sy - 1).max()),
              "seconds_within_1_percent": float(np.mean(np.abs(np.nansum(x[:, :21], 1) / np.nansum(y[:, :21], 1) - 1) <= 0.01))}
        r["pass"] = bool(abs(r["band_26-100_percent"]) <= 0.10 and abs(r["band_64-73_percent"]) <= 0.10 and r["worst_channel_percent"] <= 0.20 and r["seconds_within_1_percent"] >= 0.99)
    else:
        r["pass"] = False
    ok &= r["pass"]; rows.append(r)
out = {"observations": len(rows), "missing_in_reference": int(sum(r["usable_reference"] == 0 for r in rows)), "all_pass": bool(ok and len(rows) > 0),
       "largest_26-100_percent": max((abs(r.get("band_26-100_percent", np.inf)) for r in rows), default=None),
       "largest_64-73_percent": max((abs(r.get("band_64-73_percent", np.inf)) for r in rows), default=None),
       "largest_channel_percent": max((r.get("worst_channel_percent", np.inf) for r in rows), default=None), "rows": rows}
json.dump(out, open(sys.argv[3], "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
