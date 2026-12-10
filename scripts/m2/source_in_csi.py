"""The CsI monitors of a source observation with the source's own counts taken out.

    python -I scripts/m2/source_in_csi.py <cache> <out rows.parquet> --strength <Crab units>
    python -I scripts/m2/source_in_csi.py <cache> <out rows.parquet> --strength-from <predictions.parquet of a first pass>
  option --table <json>: another table of counts (default scripts/m2/crab_in_csi.json, the table of experiment 0049;
         crab_in_csi_v2.json is measured by scripts/m2/limb/limb_table.py with the background's own step regressed out).

The CsI monitors of the model (self_csi_s256, csi_b0_s256 .. csi_b8_s256) are sums over the 17 science detectors.
A hard source shines through the NaI into their CsI; the model reads that as particles and predicts a background that
is too high while the source is in view (on the Crab 0.3 % of the background at 26-100 keV and 0.6 % above 100 keV,
i.e. 5-6 % of the Crab's own rate at 154-258 keV with the fits of 0045).

What the Crab puts into each band was measured at the Earth's limb (2026-12-10, docs/decisions.md): per-second counts
of the reduced files, 300 s on each side of the passage of the target through the limb, quadratic trend plus a step,
30 s around the limb left out; Crab (308 passages, 2019-2025) minus blank sky (1300). The table is
scripts/m2/crab_in_csi.json: counts per live second over the 17 science detectors, and in the same way the step of
the Crab in the NaI at 102-154 keV (the unit of the strength of a source).

Written, for every second of the cache in whose smoothing window the target is in view: time, exp_id, obsid and the
ten monitors with  counts[band] x strength x V  subtracted, V being the share of the 256 s window (the seconds the
science detectors are on, as for the monitors themselves) in which the target is above the limb (ELV > 1 deg: the
step sits 15-20 s after ELV = 0). predict.py --rows puts them in place of those of the cache.

--strength-from: the strength of every observation is its net rate at 102-154 keV in a first pass (observed minus
predicted counts of the science detectors over the good time with the target more than 5 deg above the limb, per
live second) over the Crab's. The first pass holds the bias this script removes, which lowers the strength by about
1 %; that is left as it is.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LIMB = 1.0
WIDTH = 256
BAND = (21, 30)            # spectral bins of 102 - 154 keV


def in_view_share(time: np.ndarray, view: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Share of the centred window of WIDTH seconds, over the seconds that are on, in which the target is in view;
    as neubach.data.dataset._running_mean, on the full grid of seconds of the exposure."""
    grid = np.arange(time.min(), time.max() + 1)
    at = time - grid[0]
    w, v = np.zeros(len(grid)), np.zeros(len(grid))
    w[at], v[at] = on.astype(float), (view & on).astype(float)
    num = pd.Series(v).rolling(WIDTH, center=True, min_periods=1).sum().to_numpy()
    den = pd.Series(w).rolling(WIDTH, center=True, min_periods=1).sum().to_numpy()
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)[at]


def strengths(path: str, unit: float) -> pd.Series:
    """Net rate at 102-154 keV of every observation of a first pass, in units of the Crab's."""
    cols = ["obsid", "live", "mask_good", "elv"] + [f"{c}_{i:02d}" for c in "sp" for i in range(*BAND)]
    d = pq.read_table(path, columns=cols).to_pandas()
    d = d[d.mask_good.to_numpy(bool) & (d.elv.to_numpy(float) > 5)]
    net = d[[f"s_{i:02d}" for i in range(*BAND)]].to_numpy(float).sum(axis=1) - d[[f"p_{i:02d}" for i in range(*BAND)]].to_numpy(float).sum(axis=1)
    ok = np.isfinite(net)
    g = pd.DataFrame({"obsid": d.obsid.to_numpy()[ok], "net": net[ok], "live": d.live.to_numpy(float)[ok]}).groupby("obsid").sum()
    return g.net / g.live / unit


def main():
    cache, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"{out} exists")
    table = json.load(open(sys.argv[sys.argv.index("--table") + 1] if "--table" in sys.argv else Path(__file__).with_name("crab_in_csi.json")))
    counts = table["counts"]
    feats = json.load(open(cache / "names.json"))["features"]
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "exp_id", "obsid", "all_on"])
    x = np.load(cache / "x.npy", mmap_mode="r")
    elv = np.asarray(x[:, feats.index("elv")], float)
    if "--strength" in sys.argv:
        s = pd.Series(float(sys.argv[sys.argv.index("--strength") + 1]), index=meta.obsid.unique())
    else:
        s = strengths(sys.argv[sys.argv.index("--strength-from") + 1], table["unit_102-154"])
    print("strength per observation, Crab units: " + ", ".join(f"{o} {v:.3f}" for o, v in s.items()))
    strength = meta.obsid.map(s).to_numpy(float)
    share = np.full(len(meta), np.nan)
    time, on, exp = meta.time.to_numpy(), meta.all_on.to_numpy(bool), meta.exp_id.to_numpy()
    order = np.argsort(exp, kind="stable")
    cut = np.flatnonzero(exp[order][1:] != exp[order][:-1]) + 1
    for part in np.split(order, cut):
        share[part] = in_view_share(time[part], elv[part] > LIMB, on[part])
    take = np.isfinite(share) & (share > 0) & np.isfinite(strength)
    rows = meta.loc[take, ["time", "exp_id", "obsid"]].reset_index(drop=True)
    kept = 0
    for name, c in counts.items():
        old = np.asarray(x[:, feats.index(name)], float)[take]
        new = old - c * strength[take] * share[take]
        bad = ~(new > 0)                                          # never below zero: such a second keeps the measured value
        kept += int((bad & np.isfinite(old)).sum())
        rows[name] = np.where(bad, old, new).astype(np.float32)
        print(f"{name}: {c:.2f} counts / s per Crab; median change in view {100 * np.nanmedian((new / old - 1)[share[take] > 0.99]):+.2f} %")
    rows.to_parquet(out, index=False)
    print(f"{out}: {len(rows)} of {len(meta)} s, {rows.obsid.nunique()} observations; {kept} values left as measured (would not stay positive)")


if __name__ == "__main__":
    main()
