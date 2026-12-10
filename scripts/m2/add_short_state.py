"""A cache of cache.py with the flag short_state in its meta table, without making the input table again.

    python scripts/m2/add_short_state.py <cache> <new cache> <scan.parquet> [<scan.parquet> ...]

The scan files hold, per second of every exposure, the short-pulse rate of the blind detector (columns exp, time,
short_blind; made from the reduced files). The flag is neubach.products.exposure.short_pulse_state per exposure. The
arrays of the cache are linked, not copied; the old cache stays as it is. A table made by input_table.py from now on
has the column itself.
"""
import os, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from neubach.products import exposure as X

old, new = Path(sys.argv[1]), Path(sys.argv[2])
new.mkdir(parents=True)
scan = pd.concat([pd.read_parquet(f, columns=["exp", "time", "short_blind"]) for f in sys.argv[3:]], ignore_index=True)
on = []
for _, d in scan.groupby("exp", sort=False):
    s = X.short_pulse_state(d.time.to_numpy(), d.short_blind.to_numpy())
    on.append(d.time.to_numpy()[s])
on = np.unique(np.concatenate(on)) if on else np.zeros(0)
meta = pd.read_parquet(old / "meta.parquet")
meta["short_state"] = np.isin(meta.time.to_numpy(), on)
meta.to_parquet(new / "meta.parquet", index=False)
for f in old.iterdir():
    if f.name != "meta.parquet":
        try:
            os.link(f, new / f.name)
        except OSError:
            shutil.copy2(f, new / f.name)
m = meta.short_state.to_numpy()
print(f"{int(m.sum())} s of the cache in the short-pulse state ({int((m & meta.mask_wide.to_numpy(bool)).sum())} usable, {int((m & meta.mask_good.to_numpy(bool)).sum())} good) in "
      f"{meta.obsid[m].nunique()} observations: {sorted(meta.obsid[m].unique())}")
