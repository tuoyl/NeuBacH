"""Counts of the two wide-field detectors in the bins of the spectra, second by second.

    python -I scripts/cross_year/wide_band.py <output .parquet> <reduced directory> [more directories] [-p processes] [--blind]

Detectors 2 and 9 look at 5.7 x 5.7 degrees of sky, the other 15 science detectors at 5.7 x 1.1. A point
source on the axis gives all of them the same rate; whatever comes down the collimators from all
directions (electrons in the drift loss cone, the diffuse sky) gives the wide ones about five times as
much. Written per second of every exposure: w_## the NaI counts of the two wide detectors in the 39
bins of the spectra (the selection of s_##, which is the sum over all 17), and live_wide, their mean
live time. With --blind the same for the blind detector (16): sb_## and live_blind, for the line monitor
(neubach.products.line).
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neubach.data import dataset as D

WIDE = [2, 9]


def one(job) -> pd.DataFrame:
    path, dets, prefix, live_name = job
    with h5py.File(path) as f:
        time = f["time"][:]
        cube = f["counts/nai"]
        out = np.zeros((len(time), D.N_SPEC), np.uint16)
        for a in range(0, len(time), 4096):
            c = cube[a:a + 4096][:, dets, :].sum(axis=1, dtype=np.int64)
            cum = np.concatenate([np.zeros((len(c), 1), np.int64), np.cumsum(c, axis=1)], axis=1)
            out[a:a + 4096] = np.diff(cum[:, D.SPEC_EDGES], axis=1)
        df = pd.DataFrame(out, columns=[f"{prefix}_{i:02d}" for i in range(D.N_SPEC)])
        df.insert(0, live_name, f["live"][:][:, dets].mean(axis=1).astype(np.float32))
        df.insert(0, "exp_id", f.attrs["exp_id"])
        df.insert(0, "time", time)
    return df


def main():
    args = sys.argv[1:]
    processes = 6
    if "-p" in args:
        k = args.index("-p")
        processes = int(args[k + 1])
        del args[k:k + 2]
    what = (WIDE, "w", "live_wide")
    if "--blind" in args:
        args.remove("--blind")
        what = ([16], "sb", "live_blind")
    out = Path(args[0])
    files = sorted(p for d in args[1:] for p in Path(d).glob("*/*_he.h5"))
    print(f"{len(files)} exposures", flush=True)
    with Pool(processes) as pool:
        parts = pool.map(one, [(f, *what) for f in files], chunksize=4)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
