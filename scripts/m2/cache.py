"""The seconds a structured model is fitted and scored on, as arrays (float32 / int16) that load in seconds.

    python -I scripts/m2/cache.py <table.parquet> <states.npz> <out dir> [first mission second (236649600 = 2019-07-01)] [--all]

Rows: usable time (mask_wide) with live time, from the first second on (the states of dose_states.py start in 2019
and need half a year to forget their start). With --all every row of the table from the first second on: what
predict.py needs, which writes predictions in the layout of the pipeline (the fit still uses the usable time only). Written: x.npy (the 69 inputs of the trees, in the order of names.json),
y.npy (counts of the 39 bins), states.npy (activation states at the second), meta.parquet (time, observation,
live time, masks, share of the short states that rests on measured dose), names.json.
The table is read a row group at a time.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from neubach.data import dataset as D

FEATS = json.load(open("D:/NeuBacH/y17_25r_e/models_live/features.json"))["science"]
S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
META = ["time", "exp_id", "obsid", "live", "live_blind", "mask_good", "mask_wide", "all_on", "blind_on", "ang_dist"]


def main():
    table, st, out = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3])
    args = [a for a in sys.argv[4:] if not a.startswith("--")]
    first = float(args[0]) if args else 236649600.0
    every = "--all" in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in st["names"]]
    f = pq.ParquetFile(table)
    xs, ys, ss, ms = [], [], [], []
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=list(dict.fromkeys(META + FEATS + S))).to_pandas()
        t = t[((t.mask_wide.to_numpy(bool) & (t.live.to_numpy(float) > 0)) | every) & (t.time.to_numpy(float) >= first)]
        if not len(t):
            continue
        time = t.time.to_numpy(float)
        xs.append(t[FEATS].to_numpy(np.float32))
        ys.append(t[S].to_numpy(np.int16))
        ss.append(np.column_stack([np.interp(time, st["time"], st["s_" + n], left=np.nan, right=np.nan) for n in names]).astype(np.float32))
        m = t[META].copy()
        m["obsid"], m["exp_id"] = m.obsid.astype(str), m.exp_id.astype(str)
        m["known"] = np.min([np.interp(time, st["time"], st["k_" + n]) for n in names if n in ("0.6h", "3h", "19h", "6d")], axis=0).astype(np.float32)
        ms.append(m)
    x, y, s, m = np.concatenate(xs), np.concatenate(ys), np.concatenate(ss), pd.concat(ms, ignore_index=True)
    np.save(out / "x.npy", x)
    np.save(out / "y.npy", y)
    np.save(out / "states.npy", s)
    m.to_parquet(out / "meta.parquet", index=False)
    json.dump({"features": FEATS, "states": names, "tau_h": [float(v) for v in st["tau_h"]], "table": str(table), "first": first, "rows": "all" if every else "usable time"}, open(out / "names.json", "w"), indent=1)
    print(f"{len(m)} seconds of {m.obsid.nunique()} observations, days {m.time.min() / 86400:.0f} to {m.time.max() / 86400:.0f}; good time {int(m.mask_good.sum())} s; "
          f"largest count {int(y.max())}; seconds without finite inputs {int((~np.isfinite(x).all(1)).sum())}, without states {int((~np.isfinite(s).all(1)).sum())}")


if __name__ == "__main__":
    main()
