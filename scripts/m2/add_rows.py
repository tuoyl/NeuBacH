"""A cache of cache.py in which the seconds of a rows file carry its inputs, without making the input table again.

    python -I scripts/m2/add_rows.py <cache> <new cache> <rows.parquet>

For the rows of saa_rows.py (exposures whose SAA flag missed a passage, experiment 0042): the inputs t_saa and tn_saa
of x.npy and the column mask_good of the meta table take the values of the file on its seconds (matched by time and
exposure). x.npy is copied, the other arrays are linked; the old cache stays as it is. A fit on the new cache sees the
repaired timers (0043); predict.py still needs --rows for the columns of the template.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

old, new = Path(sys.argv[1]), Path(sys.argv[2])
rows = pd.read_parquet(sys.argv[3]).drop_duplicates(["time", "exp_id"]).set_index(["time", "exp_id"])
new.mkdir(parents=True)
feats = json.load(open(old / "names.json"))["features"]
meta = pd.read_parquet(old / "meta.parquet")
at = rows.index.get_indexer(pd.MultiIndex.from_frame(meta[["time", "exp_id"]]))
hit = np.flatnonzero(at >= 0)
shutil.copy2(old / "x.npy", new / "x.npy")
x = np.load(new / "x.npy", mmap_mode="r+")
cols = [c for c in rows.columns if c in feats]
for c in cols:
    x[hit, feats.index(c)] = rows[c].to_numpy()[at[hit]].astype(x.dtype)
x.flush()
del x
good = meta.mask_good.to_numpy().copy()
if "mask_good" in rows:
    good[hit] = rows.mask_good.to_numpy()[at[hit]]
print(f"{len(hit)} s of {meta.obsid.to_numpy()[hit].size and meta.obsid[hit].nunique()} observations take {cols} of the file; good time of these seconds {int(meta.mask_good.to_numpy()[hit].sum())} -> {int(good[hit].sum())} s")
meta["mask_good"] = good
meta.to_parquet(new / "meta.parquet", index=False)
for f in old.iterdir():
    if f.name not in ("meta.parquet", "x.npy"):
        try:
            os.link(f, new / f.name)
        except OSError:
            shutil.copy2(f, new / f.name)
