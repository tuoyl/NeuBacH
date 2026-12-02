"""Counts of the science detectors above the energy range of the spectra, second by second.

    python -I scripts/cross_year/high_band.py <reduced directory> <output .parquet> [processes]

The spectra end at 258 keV (PI 168). Above it the NaI detectors still count, up to 385 keV (PI 255),
and almost nothing of a celestial source arrives there: the official model fixes its level on raw
channels 220 and above, about 300 to 350 keV. Written per second of every exposure: NaI events of the
17 science detectors (the selection of the spectra) in PI 170-196 (261-300 keV) and 197-255 (300-385 keV),
and the same for the events with a veto tag.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neubach.data import dataset as D

SCI = list(D.SCIENCE_DET)
CUTS = {"a": (170, 197), "b": (197, 256)}


def one(path: Path) -> pd.DataFrame:
    with h5py.File(path) as f:
        time = f["time"][:]
        out = {"time": time, "exp_id": f.attrs["exp_id"]}
        for kind, name in (("nai", "hi3"), ("nai_acd", "hi3_tag")):
            cube = f[f"counts/{kind}"]
            acc = {k: np.zeros(len(time), np.int32) for k in CUTS}
            for a in range(0, len(time), 2048):
                c = cube[a:a + 2048, :, 170:256][:, SCI, :]
                for k, (lo, hi) in CUTS.items():
                    acc[k][a:a + 2048] = c[:, :, lo - 170:hi - 170].sum(axis=(1, 2))
            for k in CUTS:
                out[f"{name}{k}"] = acc[k]
    return pd.DataFrame(out)


def main():
    reduced, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(reduced.glob("*/*_he.h5"))
    print(f"{len(files)} exposures", flush=True)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 6) as pool:
        parts = pool.map(one, files, chunksize=4)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
