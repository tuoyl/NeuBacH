"""The model root of a structured model, next to the tree root it shares its training table with.

    python -I scripts/m2/root.py <tree root> <new root> [first mission second (236649600 = 2019-07-01)] [--table-only] [--rows <parquet>]

--rows: the seconds of that file (time, exp_id; saa_rows.py: exposures whose SAA flag missed a passage, experiment 0042)
take its columns among those of the table (t_saa, tn_saa, mask_good). The calibrations choose the usable seconds from
this table, so it has to hold the same timers as the predictions (predict.py --rows with the same file).

Written to <new root>, nothing existing overwritten:
  table.parquet                 the rows of the table of the tree root from the first second on (the structured model
                                has no dose states before), and only the columns the calibrations read (KEEP): the
                                whole table is 4 to 10 GB a copy, and twenty such copies filled the disk (2026-12-04)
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


KEEP = ["time", "exp_id", "obsid", "cor", "t_saa", "tn_saa", "veto", "elv", "ang_dist", "hv_det", "live", "mask_good", "mask_wide"]


def main():
    src, new = Path(sys.argv[1]), Path(sys.argv[2])
    rows = None
    if "--rows" in sys.argv:
        import pandas as pd
        rows = pd.read_parquet(sys.argv.pop(sys.argv.index("--rows") + 1)).drop_duplicates(["time", "exp_id"]).set_index(["time", "exp_id"])
    args = [a for a in sys.argv[3:] if not a.startswith("--")]
    first = float(args[0]) if args else 236649600.0
    (new / "models_live").mkdir(parents=True, exist_ok=True)
    out = new / "table.parquet"
    if not out.exists():
        file = pq.ParquetFile(src / "table.parquet")
        tmp = new / "table.parquet.part"
        cols = [c for c in KEEP if c in file.schema_arrow.names]
        changed = 0
        with pq.ParquetWriter(tmp, pa.schema([file.schema_arrow.field(c) for c in cols])) as writer:
            for g in range(file.metadata.num_row_groups):
                t = file.read_row_group(g, columns=cols)
                t = t.filter(pc.greater_equal(t.column("time"), pa.scalar(first, t.schema.field("time").type)))
                if len(t) and rows is not None:
                    d = t.select(["time", "exp_id"]).to_pandas()
                    at = rows.index.get_indexer(pd.MultiIndex.from_frame(d))
                    if (at >= 0).any():
                        for c in [c for c in rows.columns if c in cols]:
                            j = t.schema.get_field_index(c)
                            v = t.column(j).to_numpy(zero_copy_only=False).copy()
                            v[at >= 0] = rows[c].to_numpy()[at[at >= 0]].astype(v.dtype)
                            t = t.set_column(j, t.schema.field(j), pa.array(v).cast(t.schema.field(j).type))
                        changed += int((at >= 0).sum())
                if len(t):
                    writer.write_table(t)
        tmp.rename(out)
        print(f"{out}: {pq.ParquetFile(out).metadata.num_rows} of {file.metadata.num_rows} rows" + (f"; {changed} s take the columns of --rows" if rows is not None else ""), flush=True)
    if "--table-only" in sys.argv:
        return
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
