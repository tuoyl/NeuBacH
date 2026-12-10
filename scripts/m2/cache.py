"""The seconds a structured model is fitted and scored on, as arrays (float32 / int16) that load in seconds.

    python -I scripts/m2/cache.py <table.parquet> <states.npz> <out dir> [first mission second (236649600 = 2019-07-01)] [--all]

Rows: usable time (mask_wide) with live time, from the first second on (the states of dose_states.py start in 2019
and need half a year to forget their start). With --all every row of the table from the first second on: what
predict.py needs, which writes predictions in the layout of the pipeline (the fit still uses the usable time only). Written: x.npy (the 69 inputs of the trees, in the order of names.json),
y.npy (counts of the 39 bins), states.npy (activation states at the second), meta.parquet (time, observation,
live time, masks, share of the short states that rests on measured dose), names.json.
meta.parquet also holds "frozen" (the shield rate of the telemetry is a repeated value: neubach.products.exposure.frozen,
over the whole table) and, from a table that has them (input_table.py), the flags box_fault, box_doubled, csi_silent,
csi_filled: fit.py leaves frozen, faulty and doubled seconds out.
The table is read a row group at a time.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.products import exposure as X

FEATS = json.load(open("D:/NeuBacH/y17_25r_e/models_live/features.json"))["science"]
S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
META = ["time", "exp_id", "obsid", "live", "live_blind", "mask_good", "mask_wide", "all_on", "blind_on", "ang_dist"]
FLAGS = ["box_fault", "box_doubled", "csi_silent", "csi_filled", "short_state"]          # of a table made by input_table.py


def main():
    table, st, out = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3])
    args = [a for a in sys.argv[4:] if not a.startswith("--")]
    first = float(args[0]) if args else 236649600.0
    every = "--all" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in st["names"]]
    f = pq.ParquetFile(table)
    # first pass: which rows; second: the arrays, written in place (the inputs of all rows do not fit the memory twice)
    keep, shield = [], []
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["time", "live", "mask_wide", "veto"]).to_pandas()
        keep.append((((t.mask_wide.to_numpy(bool) & (t.live.to_numpy(float) > 0)) | every) & (t.time.to_numpy(float) >= first)))
        shield.append(t[["time", "veto"]])
    shield = pd.concat(shield, ignore_index=True)
    stuck = np.split(X.frozen(shield.time.to_numpy(float), shield.veto.to_numpy(float)), np.cumsum([len(k) for k in keep])[:-1])
    del shield
    flags = [c for c in FLAGS if c in f.schema_arrow.names]
    n = int(sum(k.sum() for k in keep))
    x = np.lib.format.open_memmap(out / "x.npy", "w+", np.float32, (n, len(FEATS)))
    y = np.lib.format.open_memmap(out / "y.npy", "w+", np.int16, (n, len(S)))
    s = np.lib.format.open_memmap(out / "states.npy", "w+", np.float32, (n, len(names)))
    ms, a, largest, bad_x, bad_s = [], 0, 0, 0, 0
    for g in range(f.metadata.num_row_groups):
        if not keep[g].any():
            continue
        t = f.read_row_group(g, columns=list(dict.fromkeys(META + flags + FEATS + S))).to_pandas()[keep[g]]
        time, b = t.time.to_numpy(float), a + int(keep[g].sum())
        x[a:b] = t[FEATS].to_numpy(np.float32)
        counts = t[S].to_numpy()
        largest = max(largest, int(counts.max()))
        if largest > np.iinfo(np.int16).max:
            raise OverflowError("counts above the range of int16")
        y[a:b] = counts
        s[a:b] = np.column_stack([np.interp(time, st["time"], st["s_" + n_], left=np.nan, right=np.nan) for n_ in names])
        bad_x += int((~np.isfinite(x[a:b]).all(1)).sum())
        bad_s += int((~np.isfinite(s[a:b]).all(1)).sum())
        m = t[META + flags].copy()
        m["frozen"] = stuck[g][keep[g]]
        m["obsid"], m["exp_id"] = m.obsid.astype(str), m.exp_id.astype(str)
        m["known"] = np.min([np.interp(time, st["time"], st["k_" + n_]) for n_ in names if n_ in ("0.6h", "3h", "19h", "6d")], axis=0).astype(np.float32)
        ms.append(m)
        a = b
    x.flush(); y.flush(); s.flush()
    m = pd.concat(ms, ignore_index=True)
    m.to_parquet(out / "meta.parquet", index=False)
    json.dump({"features": FEATS, "states": names, "tau_h": [float(v) for v in st["tau_h"]], "table": str(table), "first": first, "rows": "all" if every else "usable time"}, open(out / "names.json", "w"), indent=1)
    print(f"{len(m)} seconds of {m.obsid.nunique()} observations, days {m.time.min() / 86400:.0f} to {m.time.max() / 86400:.0f}; good time {int(m.mask_good.sum())} s; "
          f"largest count {largest}; seconds without finite inputs {bad_x}, without states {bad_s}; usable seconds with a frozen shield rate "
          f"{int((m.frozen & m.mask_wide).sum())}" + "".join(f", {c} {int((m[c].astype(bool) & m.mask_wide).sum())}" for c in flags))


if __name__ == "__main__":
    main()
