"""Observations of the first year held out for the comparison with the official background.

The raw event files (needed for spectra in raw channels, which hebkgmap works in) are on
disk for the first year only. Its observations, in order of time, are cut into blocks of
five; every third block is held out. Blocks, not single observations, because residuals of
observations less than a day apart are correlated (docs/plan.md 8.9).
"""

import numpy as np
import pandas as pd

YEAR2 = 215_740_800.0  # 2018-11-02 in seconds since 2012-01-01
BLOCK = 5


def holdout_split(df: pd.DataFrame) -> pd.Series:
    start = df.groupby("obsid")["time"].min().sort_values()
    block = np.arange(len(start)) // BLOCK
    label = {}
    for obsid, b, t in zip(start.index, block, start.to_numpy()):
        label[obsid] = "test" if (t < YEAR2 and b % 3 == 1) else "valid" if b % 9 == 5 else "train"
    return df["obsid"].map(label)
