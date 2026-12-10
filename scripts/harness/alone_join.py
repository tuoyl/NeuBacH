"""Put the work directories of scripts/harness/alone.sh together: one set of tables for a suite of the scorecard.

    python -I scripts/harness/alone_join.py <out dir of alone.sh> <joined dir>

Written to <joined dir> (must not exist): predictions.parquet, table.parquet, wide_band.parquet (the rows of the
observations one after another, in order of time) and csi_gain.parquet (the adopted gains, to look at). The predictions
of an observation are those of its second pass (predictions_source.parquet) when there is one. The table of
an observation is the one its predictions were made from (inputs/table.parquet when the recipe repaired a box).
"""

import sys
from pathlib import Path

import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    sys.exit(f"{out} exists")
dirs = sorted(p.parent for p in src.glob("*/predictions.parquet"))
if not dirs:
    sys.exit("no finished observation")
parts = {"predictions": [], "table": [], "wide_band": [], "csi_gain": []}
for d in dirs:
    second = d / "predictions_source.parquet"        # scripts/deliver/source_pass.sh: the source taken out of the CsI monitors
    parts["predictions"].append(pd.read_parquet(second if second.exists() else d / "predictions.parquet"))
    parts["table"].append(pd.read_parquet(d / "inputs" / "table.parquet" if (d / "inputs" / "table.parquet").exists() else d / "root" / "table.parquet"))
    parts["wide_band"].append(pd.read_parquet(d / "wide_band.parquet"))
    parts["csi_gain"].append(pd.read_parquet(d / "root" / "csi_gain.parquet"))
out.mkdir(parents=True)
for name, frames in parts.items():
    f = pd.concat(frames, ignore_index=True)
    if name == "wide_band":                      # every work directory holds the wide band of all it read: one row per second
        f = f.drop_duplicates("time")
    if "time" in f and name != "csi_gain":
        f = f.sort_values("time", kind="stable").reset_index(drop=True)
    f.to_parquet(out / f"{name}.parquet", index=False)
    print(name, len(f), "rows")
print(len(dirs), "observations:", " ".join(d.name for d in dirs))
