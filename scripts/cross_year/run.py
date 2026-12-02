"""Train on the first year, test on the second: full spectra of the current model.

    python scripts/cross_year/run.py <split> <offset> [bins]

split:  cross   train = first year without its last 12 observations, valid = those 12, test = second year
                (with NEUBACH_CROSS=3 in the environment: first two years, their last 12, third year)
        random  observations of both years shuffled, 70/10/20
offset: live    trees on the count rate
        blind   trees on the ratio to the expected rate of the blind detector (reference + slow level)
Output under D:/NeuBacH/y12/<split>_<offset>/, the same products as neubach.models.spectrum.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import slow as SL
from neubach.models import spectrum as SP

YEAR2 = 215_740_800.0          # 2018-11-02 in seconds since 2012-01-01
YEAR3 = YEAR2 + 365 * 86400.0  # 2019-11-02
# NEUBACH_CROSS=3 trains on the first two years and tests on the third (table under y123)
THIRD = os.environ.get("NEUBACH_CROSS", "2") == "3"
ROOT = Path("D:/NeuBacH/y123" if THIRD else "D:/NeuBacH/y12")
TEST_START = YEAR3 if THIRD else YEAR2
N_VALID = 12


def make_split(df: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "random":
        return D.split_obsids(df, "random")
    start = df.groupby("obsid")["time"].min().sort_values()
    first = start.index[start < TEST_START].to_numpy()
    label = {o: "test" for o in start.index[start >= TEST_START]}
    label |= {o: "train" for o in first[:-N_VALID]}
    label |= {o: "valid" for o in first[-N_VALID:]}
    return df["obsid"].map(label)


def blind_reference(df, split, mode, log):
    path = ROOT / f"{mode}_ref.npy"
    if path.exists():
        return np.load(path).astype(float)
    rate = SL.reference(df, split, log=log)
    np.save(path, rate.astype(np.float32))
    return rate


def main():
    mode, offset = sys.argv[1], sys.argv[2]
    log = lambda s: print(s, flush=True)  # noqa: E731
    out = ROOT / f"{mode}_{offset}"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "table.parquet")
    split = make_split(df, mode)
    log(f"{mode}: " + ", ".join(f"{s} {df.obsid[split == s].nunique()}" for s in ("train", "valid", "test")))
    blind_rate = None
    if offset == "blind":
        blind_rate, levels = SL.expected_blind(df, blind_reference(df, split, mode, log))
        levels.to_csv(out / "slow_levels.csv")
    pred = SP.predict_test(df, split, SP.features(df), log, blind_rate=blind_rate)
    pred.to_parquet(out / "test_predictions.parquet", index=False)
    metrics = SP.write_products(pred, out, f"{mode} split, offset {offset}", log)
    below = metrics[metrics.e_hi <= 100.5]
    log(f"per-observation systematic error of a bin: median {100 * metrics.obs_sys.median():.2f}% "
        f"(below 100 keV {100 * below.obs_sys.median():.2f}%), |bias| median {100 * metrics.obs_bias.abs().median():.2f}%")


if __name__ == "__main__":
    main()
