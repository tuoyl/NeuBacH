"""A cache of cache.py with the columns of a per-second file appended as inputs, without making the table again.

    python -I scripts/m2/add_columns.py <cache> <new cache> <rows.parquet> [<column prefix>]

For the rows of blind_csi.py (experiment 0047): every column of the file (or those that start with the prefix) that is
not time, exp_id or a flag (bool) becomes a new input at the end of x.npy and of the features of names.json, matched by
time and exposure; seconds the file does not hold get NaN. x.npy is written anew, the other arrays are linked; the old
cache stays as it is. fit.py and predict.py take a monitor by its name, so the new columns can be given to --monitors.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

old, new = Path(sys.argv[1]), Path(sys.argv[2])
rows = pd.read_parquet(sys.argv[3]).drop_duplicates(["time", "exp_id"])
prefix = sys.argv[4] if len(sys.argv) > 4 else ""
cols = [c for c in rows.columns if c not in ("time", "exp_id") and rows[c].dtype != bool and c.startswith(prefix)]
new.mkdir(parents=True)
names = json.load(open(old / "names.json"))
if set(cols) & set(names["features"]):
    raise SystemExit(f"the cache already has {sorted(set(cols) & set(names['features']))}")
meta = pd.read_parquet(old / "meta.parquet", columns=["time", "exp_id"])
add = meta.merge(rows[["time", "exp_id"] + cols], on=["time", "exp_id"], how="left")[cols].to_numpy(np.float32)
x = np.load(old / "x.npy", mmap_mode="r")
out = np.lib.format.open_memmap(new / "x.npy", mode="w+", dtype=x.dtype, shape=(x.shape[0], x.shape[1] + len(cols)))
for a in range(0, len(x), 1 << 20):
    out[a:a + (1 << 20), :x.shape[1]] = x[a:a + (1 << 20)]
    out[a:a + (1 << 20), x.shape[1]:] = add[a:a + (1 << 20)]
out.flush()
del out
names["features"] = names["features"] + cols
json.dump(names, open(new / "names.json", "w"))
for f in old.iterdir():
    if f.name not in ("names.json", "x.npy"):
        try:
            os.link(f, new / f.name)
        except OSError:
            shutil.copy2(f, new / f.name)
print(f"{new}: {x.shape[1]} -> {x.shape[1] + len(cols)} inputs ({cols}); seconds without them: {int(np.isnan(add).any(axis=1).sum())} of {len(add)}")
