"""The inputs of a refit that takes new observations into the fit: a cache with their seconds appended, their folds.

    python -I scripts/m2/recipes/refit_inputs.py <cache of the fit> <work dir of new_observations.sh> <before: mission second>
                                                 <fold source: predictions parquet with obsid, fold> <out dir>

The observations of the work directory (its cache/ and trees.parquet) that start before <before> are the new
observations; those that start later are not touched, so no second of them can reach a fit. Written to <out dir>,
nothing existing overwritten:

  cache/             the arrays of the cache of the fit (x.npy, y.npy, states.npy, meta.parquet, names.json) with the
                     seconds of the new observations appended; inputs and states must have the same names in both
  folds.parquet      obsid, fold: the folds of the fold source (the cross-predictions of the trees: blocks of five
                     observations in time, fold = block mod 3) and, for the new observations by the same rule on their
                     own: in order of their start, blocks of five, fold = block mod 3. For fit.py --exclude
  new_template.parquet  the rows of trees.parquet of the new observations with the column fold, the template of
                     their cross-predictions (predict.py --folds)
  new_observations.txt  their numbers
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    base, work, before, source, out = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
    if out.exists():
        raise SystemExit(f"{out} exists")
    new = work / "cache"
    nb, nn = json.load(open(base / "names.json")), json.load(open(new / "names.json"))
    if nb["features"] != nn["features"] or nb["states"] != nn["states"] or nb["tau_h"] != nn["tau_h"]:
        raise SystemExit("the two caches do not hold the same inputs and states")
    mb, mn = pd.read_parquet(base / "meta.parquet"), pd.read_parquet(new / "meta.parquet")
    if set(mb.columns) != set(mn.columns):
        raise SystemExit(f"columns of meta differ: {sorted(set(mb.columns) ^ set(mn.columns))}")
    start = mn.groupby("obsid").time.min().sort_values()
    ids = [str(i) for i in start.index[start < before]]
    if set(ids) & set(mb.obsid.astype(str).unique()):
        raise SystemExit("an observation is in both caches")
    rows = np.flatnonzero(mn.obsid.astype(str).isin(ids).to_numpy())
    print(f"{len(start)} observations in {new}, {len(ids)} start before {before:.0f}: {len(rows)} s appended to {len(mb)} s")
    (out / "cache").mkdir(parents=True)
    for name in ("x.npy", "y.npy", "states.npy"):
        a, b = np.load(base / name, mmap_mode="r"), np.load(new / name, mmap_mode="r")
        if a.shape[1:] != b.shape[1:] or a.dtype != b.dtype:
            raise SystemExit(f"{name}: {a.shape} {a.dtype} next to {b.shape} {b.dtype}")
        o = np.lib.format.open_memmap(out / "cache" / name, mode="w+", dtype=a.dtype, shape=(len(a) + len(rows),) + a.shape[1:])
        for k in range(0, len(a), 1 << 20):
            e = min(k + (1 << 20), len(a))
            o[k:e] = a[k:e]
        o[len(a):] = b[rows]
        o.flush()
        del o
    meta = pd.concat([mb, mn.iloc[rows][list(mb.columns)].astype(mb.dtypes.to_dict())], ignore_index=True)
    meta.to_parquet(out / "cache" / "meta.parquet", index=False)
    json.dump(nb | {"appended": {"from": str(new), "before": before, "observations": len(ids), "seconds": int(len(rows))}}, open(out / "cache" / "names.json", "w"))

    f = pq.read_table(source, columns=["obsid", "fold"]).group_by(["obsid", "fold"]).aggregate([]).to_pandas()
    f["obsid"] = f.obsid.astype(str)
    if f.obsid.duplicated().any() or set(ids) & set(f.obsid):
        raise SystemExit("fold source: an observation in two folds, or a new observation already in it")
    fold = {i: (k // 5) % 3 for k, i in enumerate(ids)}                       # ids are in order of their start
    folds = pd.concat([f[["obsid", "fold"]].astype({"fold": "int64"}), pd.DataFrame({"obsid": ids, "fold": [fold[i] for i in ids]})], ignore_index=True)
    folds.to_parquet(out / "folds.parquet", index=False)
    t = pq.read_table(work / "trees.parquet")
    keep = pa.compute.is_in(pa.compute.cast(t["obsid"], pa.string()), value_set=pa.array(ids))
    t = t.filter(keep)
    if "fold" in t.column_names:
        t = t.drop(["fold"])
    t = t.append_column("fold", pa.array([fold[str(i)] for i in t["obsid"].to_pylist()], pa.int64()))
    pq.write_table(t, out / "new_template.parquet")
    (out / "new_observations.txt").write_bytes(("\n".join(ids) + "\n").encode("ascii"))
    print(f"folds of the new observations: " + ", ".join(f"fold {k}: {sum(v == k for v in fold.values())}" for k in range(3)) + f"; template {t.num_rows} rows")


if __name__ == "__main__":
    main()
