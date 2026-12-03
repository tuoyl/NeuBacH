"""The model root of a structured model, next to the tree root it shares its training table with.

    python -I scripts/m2/root.py <tree root> <new root> [first mission second (236649600 = 2019-07-01)]

Written to <new root>, nothing existing overwritten:
  table.parquet                 the rows of the table of the tree root from the first second on (the structured model
                                has no dose states before; the calibrations read the table next to the predictions)
  wide_band.parquet, csi_*.parquet   copied
  models_live/features.json     that of the tree root (inputs and bands of the blind detector, end of the training)
                                with the key "structured"; models_live/blind_*.txt copied (the blind detector keeps
                                the trees). The models of the science bins are <new root>/fits/all/model.pt.
"""
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def main():
    src, new = Path(sys.argv[1]), Path(sys.argv[2])
    first = float(sys.argv[3]) if len(sys.argv) > 3 else 236649600.0
    (new / "models_live").mkdir(parents=True, exist_ok=True)
    out = new / "table.parquet"
    if not out.exists():
        file = pq.ParquetFile(src / "table.parquet")
        tmp = new / "table.parquet.part"
        with pq.ParquetWriter(tmp, file.schema_arrow) as writer:
            for g in range(file.metadata.num_row_groups):
                t = file.read_row_group(g)
                t = t.filter(pc.greater_equal(t.column("time"), pa.scalar(first, t.schema.field("time").type)))
                if len(t):
                    writer.write_table(t)
        tmp.rename(out)
        print(f"{out}: {pq.ParquetFile(out).metadata.num_rows} of {file.metadata.num_rows} rows", flush=True)
    for name in ("wide_band.parquet", "csi_peaks.parquet", "csi_gain.parquet"):
        if (src / name).exists() and not (new / name).exists():
            shutil.copy2(src / name, new / name)
    meta = json.load(open(src / "models_live" / "features.json"))
    meta["structured"] = {"model": "fits/all/model.pt", "first": first, "blind_detector_from": str(src)}
    if not (new / "models_live" / "features.json").exists():
        json.dump(meta, open(new / "models_live" / "features.json", "w"), indent=1)
    for band in meta["bands"]:
        if not (new / "models_live" / f"blind_{band}.txt").exists():
            shutil.copy2(src / "models_live" / f"blind_{band}.txt", new / "models_live" / f"blind_{band}.txt")


if __name__ == "__main__":
    main()
