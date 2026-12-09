"""The CsI bands of the blind detector alone, per second: monitors of the particle environment that no source reaches.

    python -I scripts/m2/blind_csi.py <out rows.parquet> <model root> <cache> [<csi_peaks.parquet of a source> ...] -- <reduced dir> [<reduced dir> ...]

The CsI monitors of the model (self_csi, csi_b0 .. csi_b8) are sums over the 17 science detectors. A hard source
shines through the NaI into their CsI: on the Crab the bands below 125 keV of the common scale hold 0.4-1.7 % of
source (csi_b0 +1.66 +- 0.39 %, falling with energy; docs/experiments/0047), and the model answers with a background
that is too high by 3.5-4 % of the Crab's own flux at 154-258 keV. The collimator of the blind detector is covered:
its CsI sees the same particles and no source (in view minus occulted, Crab minus blank sky: -0.44 +- 0.35 %).

Written, for every second of every exposure of the cache found in the reduced directories: time, exp_id,
bcsi_s256 (all CsI events of the blind detector per live second) and bcsi_b0_s256 .. bcsi_b8_s256 (its events in the
bands of the common energy scale, neubach.data.csi_gain.band_counts), as centred running means of 256 s over the
seconds the blind detector is on, like the monitors of the science detectors.

Seconds in which the value cannot be taken from the blind detector are completed from the science detectors, so that
no second is lost: the monitor of the science detectors (column of the cache: self_csi_s256, csi_b#_s256) times the
ratio blind / science of the exposure (median over its valid seconds; of the exposure nearest in time if it has
fewer than 300). These are the seconds within 128 s of one in which a box delivers no CsI events or delivers events
twice (flags csi_silent, box_doubled of the cache, where it has them), those in which the nine bands hold less than
45 % of the total (the high voltage is moving), those in which blind / science is off the ratio of the exposure by
more than a factor 1.5, and those without a value. Column bcsi_filled marks them; in them a source is read as before.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neubach.data import csi_gain as G
from neubach.data import dataset as D
from neubach.data import hxmt_he as H

B = H.BLIND_DET
NEW = ["bcsi_s256"] + [f"bcsi_b{k}_s256" for k in range(D.N_CSI)]
OLD = ["self_csi_s256"] + [f"csi_b{k}_s256" for k in range(D.N_CSI)]


def one(arg):
    path, gain = arg
    hk = pd.read_parquet(str(path).replace("_he.h5", "_hk.parquet"))
    with h5py.File(path) as f:
        time = f["time"][:]
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        live = f["live"][:].astype(float)
        name = "csi_all" if "csi_all" in f["rates"] else "csi"
        total = f[f"rates/{name}"][:, B].astype(float)
        cube = f["counts/csi"][:, B:B + 1, :]
        exp_id = f.attrs["exp_id"]
    g = D._gain_per_second(path, hk, gain, on)
    if g is None:
        return None
    bands = G.band_counts(cube, g[:, B:B + 1], D.CSI_EDGES)[:, 0, :]
    bon = on[:, B] & np.isfinite(live[:, B])
    lv = np.where(bon, live[:, B], 1.0)
    out = {"time": time, "exp_id": exp_id, NEW[0]: D._running_mean(total / lv, bon, 256)}
    for k in range(D.N_CSI):
        out[NEW[1 + k]] = D._running_mean(bands[:, k] / lv, bon, 256)
    return pd.DataFrame(out)


def complete(df: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """The rows of the cache with the columns NEW, completed from the science detectors where the blind detector gives
    no valid value (module docstring); column bcsi_filled."""
    feats = json.load(open(cache / "names.json"))["features"]
    meta = pd.read_parquet(cache / "meta.parquet")
    x = np.load(cache / "x.npy", mmap_mode="r")
    sci = np.column_stack([np.asarray(x[:, feats.index(c)], np.float64) for c in OLD])
    m = meta[["time", "exp_id"]].merge(df.drop_duplicates(["time", "exp_id"]), on=["time", "exp_id"], how="left")
    new = m[NEW].to_numpy(np.float64)
    exp = meta.exp_id.to_numpy()
    flag = np.zeros(len(meta), bool)
    for c in ("csi_silent", "box_doubled"):
        if c in meta:
            flag |= meta[c].to_numpy().astype(float) > 0
    near = pd.Series(flag.astype(float)).groupby(exp).transform(lambda s: s.rolling(257, center=True, min_periods=1).max()).to_numpy() > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        share = new[:, 1:].sum(axis=1) / new[:, 0]
        ratio = new / sci
    valid = np.isfinite(new).all(axis=1) & np.isfinite(sci).all(axis=1) & (sci > 0).all(axis=1) & ~near & (share >= 0.45)
    per = pd.DataFrame(np.where(valid[:, None], ratio, np.nan), columns=NEW).groupby(exp).median()
    count = pd.Series(valid).groupby(exp).sum()
    start = meta.groupby("exp_id").time.min()
    good = count.index[count >= 300]
    for e in count.index[count < 300]:                               # the ratio of the exposure nearest in time
        per.loc[e] = per.loc[good[np.argmin(np.abs(start[good].to_numpy() - start[e]))]].to_numpy()
    r = per.loc[exp].to_numpy()
    with np.errstate(invalid="ignore"):
        valid &= (ratio[:, 0] < 1.5 * r[:, 0]) & (ratio[:, 0] > r[:, 0] / 1.5)
    filled = np.where(valid[:, None], new, sci * r)
    out = meta[["time", "exp_id"]].copy()
    out[NEW] = filled
    out["bcsi_filled"] = ~valid & np.isfinite(filled).all(axis=1)
    use = meta.mask_wide.to_numpy(bool)
    print(f"{len(out)} s of the cache; from the blind detector {int(valid.sum())}; completed from the science detectors {int(out.bcsi_filled.sum())} "
          f"(in the usable time {int((out.bcsi_filled.to_numpy() & use).sum())} of {int(use.sum())}); without a value {int((~np.isfinite(filled).all(axis=1)).sum())} "
          f"(usable {int((~np.isfinite(filled).all(axis=1) & use).sum())})")
    print("ratio blind / science per exposure, median and 1-99 %:", {c: [round(float(v), 4) for v in np.nanpercentile(per[c], [50, 1, 99])] for c in NEW[:3]})
    top = meta.obsid[out.bcsi_filled.to_numpy() & use].value_counts().head(8)
    print("observations with the most completed usable seconds:", top.to_dict())
    return out


def main():
    a = sys.argv[1:]
    cut = a.index("--")
    out, root, cache, extra, dirs = Path(a[0]), Path(a[1]), Path(a[2]), a[3:cut], a[cut + 1:]
    if out.exists():
        raise SystemExit(f"{out} exists")
    want = set(pd.read_parquet(cache / "meta.parquet", columns=["exp_id"]).exp_id.unique())
    peaks = pd.concat([pd.read_parquet(root / "csi_peaks.parquet")] + [pd.read_parquet(p) for p in extra], ignore_index=True)
    gain = G.gain_table(peaks)
    gain["hv_coefficient"] = float(pd.read_parquet(root / "csi_gain.parquet").hv_coefficient.iloc[0])
    files = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*/*_he.h5")):
            e = p.name.split("_he.h5")[0]
            if e in want and (p.parent / "DONE").exists():
                files.setdefault(e, []).append(p)
    print(f"{len(want)} exposures in the cache, {len(files)} found, {sum(len(v) > 1 for v in files.values())} in more than one directory (all are read; "
          "for a second held by several the first valid value in the order of the directories is taken)", flush=True)
    jobs = [(p, gain[gain.exp_id == e]) for e, v in sorted(files.items()) for p in v]    # two reductions of an exposure can hold different seconds
    with Pool(6) as pool:
        parts = [p for p in pool.imap(one, jobs, chunksize=2) if p is not None]
    both = pd.concat(parts, ignore_index=True)
    both = both[np.isfinite(both[NEW].to_numpy()).all(axis=1)]
    rows = complete(both, cache)
    rows.to_parquet(out, index=False)
    print("written", out)


if __name__ == "__main__":
    main()
