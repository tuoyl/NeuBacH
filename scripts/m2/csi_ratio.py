"""The ratio blind / science of the CsI bands between 125 keV and the top band, as a slow monitor.

    python -I scripts/m2/csi_ratio.py <cache with the bcsi columns> <rows.parquet of blind_csi.py> <out rows.parquet>

The bands b5, b6 and b7 of the common energy scale are summed (no share of the Crab is measured in them, and their
ratio stays within 1 % over the mission; b8 is left out: its ratio rose by 13 % from 2017 to 2025).

    rexp_m   ratio of the sums over the valid seconds of the exposure: one value per exposure
    rwin_m   ratio of the sums over +-1024 s inside the exposure (stretches without a gap of more than 300 s)

Seconds completed by blind_csi.py (bcsi_filled) do not enter the sums. A window with fewer than 300 valid seconds takes
the ratio of the exposure; an exposure with fewer than 300 takes that of the exposure nearest in time.
The output goes into a cache with scripts/m2/add_columns.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = (5, 6, 7)
HALF = 1024
LEAST = 300


def main():
    cache, rows, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    feats = json.load(open(cache / "names.json"))["features"]
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "exp_id"])
    x = np.load(cache / "x.npy", mmap_mode="r")

    def col(n):
        return np.asarray(x[:, feats.index(n)], np.float64)

    r = pd.read_parquet(rows, columns=["time", "exp_id", "bcsi_filled"])
    filled = meta.merge(r, on=["time", "exp_id"], how="left").bcsi_filled.fillna(True).to_numpy(bool)
    d = pd.DataFrame({"time": meta.time.to_numpy(float), "exp": meta.exp_id.to_numpy(), "row": np.arange(len(meta))})
    d = d.sort_values(["exp", "time"], kind="stable").reset_index(drop=True)
    seg = ((d.exp != d.exp.shift()) | (d.time.diff() > 300)).cumsum()
    order = d.row.to_numpy()
    start = d.groupby("exp").time.min()

    ok = ~filled[order]
    sci, blind = np.zeros(len(d)), np.zeros(len(d))
    for k in (*BANDS, 8):          # a second is valid when all four high bands are, as in the trial of the card
        s, b = col(f"csi_b{k}_s256")[order], col(f"bcsi_b{k}_s256")[order]
        ok &= np.isfinite(s) & np.isfinite(b) & (s > 0) & (b > 0)
        if k in BANDS:
            sci, blind = sci + s, blind + b
    s, b = pd.Series(np.where(ok, sci, np.nan)), pd.Series(np.where(ok, blind, np.nan))

    g = pd.DataFrame({"s": s, "b": b, "exp": d.exp}).groupby("exp").agg(s=("s", "sum"), b=("b", "sum"), n=("s", "count"))
    per_exp = (g.b / g.s).where(g.n >= LEAST)
    good = per_exp.index[per_exp.notna()]
    for e in per_exp.index[per_exp.isna()]:
        per_exp.loc[e] = per_exp.loc[good[np.argmin(np.abs(start[good].to_numpy() - start[e]))]]
    rexp = per_exp.reindex(d.exp).to_numpy()

    roll = lambda v, how: getattr(v.groupby(seg).rolling(2 * HALF + 1, center=True, min_periods=1), how)().to_numpy()   # noqa: E731
    ms, mb, n = roll(s, "sum"), roll(b, "sum"), roll(s, "count")
    with np.errstate(invalid="ignore", divide="ignore"):
        rwin = np.where((n >= LEAST) & (ms > 0), mb / ms, rexp)

    res = meta[["time", "exp_id"]].copy()
    for name, v in (("rexp_m", rexp), ("rwin_m", rwin)):
        o = np.full(len(d), np.nan)
        o[order] = v
        res[name] = o.astype(np.float32)
    print("ratio of the exposure: median and 1-99 %:", [round(float(v), 4) for v in np.nanpercentile(res.rexp_m, [50, 1, 99])],
          "; exposures taking a neighbour's ratio:", int((g.n < LEAST).sum()), "of", len(g),
          "; seconds without a value:", int(res.rexp_m.isna().sum() + res.rwin_m.isna().sum()))
    res.to_parquet(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main()
