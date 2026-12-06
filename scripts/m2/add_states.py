"""A copy of a cache with more activation states: the same dose history through further time constants.

    python -I scripts/m2/add_states.py <states.npz> <cache in> <cache out> <tau in hours>[,<tau>...] <name>[,<name>...]

A time constant written a>b is a chain of two steps (parent a, daughter b): the dose through both filters in a row.

The new states are the dose of states.npz (60 s grid from launch) through the same first-order filter as the others
(dose_states.py), read at the time of every row by interpolation as cache.py does. The other files are linked.
states.npy and names.json ("states", "tau_h") get the new columns at the end.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter


def main(argv):
    z, src, out = np.load(argv[0]), Path(argv[1]), Path(argv[2])
    taus, new = [[float(v) for v in x.split(">")] for x in argv[3].split(",")], argv[4].split(",")
    assert len(taus) == len(new)
    grid, dose = z["time"], z["dose"].astype(float)
    names = json.load(open(src / "names.json"))
    assert list(names["states"]) == [str(n) for n in z["names"]] and not set(new) & set(names["states"])
    t = pd.read_parquet(src / "meta.parquet", columns=["time"]).time.to_numpy(float)
    old = np.load(src / "states.npy", mmap_mode="r")
    # the filter here must be the one that made the states of the cache: checked on the slowest of them
    a = np.exp(-60.0 / (float(z["tau_h"][-1]) * 3600.0))
    again = np.interp(t[::997], grid, lfilter([1 - a], [1, -a], dose))
    same = float(np.nanmax(np.abs(again / np.maximum(np.asarray(old[::997, -1], float), 1e-6) - 1)))
    assert same < 2e-3, f"the states of the cache are not those of {argv[0]}: {same}"
    out.mkdir(parents=True, exist_ok=False)
    res = np.lib.format.open_memmap(out / "states.npy", "w+", np.float32, (old.shape[0], old.shape[1] + len(taus)))
    res[:, :old.shape[1]] = old
    for k, th in enumerate(taus):
        x = dose
        for step in th:
            a = np.exp(-60.0 / (step * 3600.0))
            x = lfilter([1 - a], [1, -a], x)
        res[:, old.shape[1] + k] = np.interp(t, grid, x)
    res.flush()
    names["states"] = list(names["states"]) + new
    names["tau_h"] = [float(x) for x in names["tau_h"]] + [th[-1] if len(th) == 1 else th for th in taus]
    json.dump(names, open(out / "names.json", "w"), indent=1)
    for f in ("x.npy", "y.npy", "meta.parquet"):
        try:
            os.link(src / f, out / f)
        except OSError:
            shutil.copyfile(src / f, out / f)
    json.dump({"source": str(src), "states": str(argv[0]), "added": dict(zip(new, taus))}, open(out / "add_states.json", "w"), indent=1)
    print("written", out, "; states", names["states"], "; mean of the new ones", np.asarray(res[::997, old.shape[1]:]).mean(0).round(2), "; check of the filter", f"{same:.1e}")


if __name__ == "__main__":
    main(sys.argv[1:])
