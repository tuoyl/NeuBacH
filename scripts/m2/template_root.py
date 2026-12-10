"""A template root for a forward test of the structured model at a cut for which no trees were trained.

    python -I scripts/m2/template_root.py <tree root trained on everything> <new root> <cut, mission seconds>

forward_all.sh takes from a tree root the folds, the rows and columns of the prediction files and the blind detector.
Trees exist for one cut only (the end of 2022). For another cut this script splits the cross-predictions of the trees
trained on everything at the cut: <new root>/predictions_any_elevation.parquet (observations that start before it, with
their folds) and <new root>/forward/test_predictions.parquet (the others), and copies features.json and the blind
trees. The p_## in these files are those of trees that saw data after the cut: they are placeholders that predict.py
replaces, and must not be scored. The blind-detector prediction in them is from the same trees (cross-predicted); the
products use it only for a flag. The table of the new root is cut by scripts/cross_year/forward.py cut.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    src, new, cut = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    (new / "forward").mkdir(parents=True, exist_ok=True)
    (new / "models_live").mkdir(exist_ok=True)
    f = pq.ParquetFile(src / "predictions_any_elevation.parquet")
    keys = f.read(columns=["obsid", "time"]).to_pandas()
    late = (keys.groupby("obsid").time.transform("min") >= cut).to_numpy()
    out = {False: new / "predictions_any_elevation.parquet", True: new / "forward" / "test_predictions.parquet"}
    if any(p.exists() for p in out.values()):
        raise SystemExit("the new root holds prediction files already")
    writers, a = {}, 0
    for batch in f.iter_batches(batch_size=1 << 19):
        t = pa.Table.from_batches([batch])
        m = late[a:a + len(t)]
        a += len(t)
        for side in (False, True):
            part = t.filter(pa.array(m == side))
            if len(part):
                if side not in writers:                  # one writer per file: a second one would start the file again
                    writers[side] = pq.ParquetWriter(out[side], t.schema)
                writers[side].write_table(part)
    for w in writers.values():
        w.close()
    meta = src / "models_live"
    for name in ["features.json"] + [p.name for p in meta.glob("blind_*.txt")]:
        shutil.copy2(meta / name, new / "models_live" / name)
    for name in ("wide_band.parquet", "csi_peaks.parquet", "csi_gain.parquet"):
        if (src / name).exists() and not (new / name).exists():
            shutil.copy2(src / name, new / name)
    print(f"{new}: {int((~late).sum())} s of {keys.obsid[~late].nunique()} observations before the cut, {int(late.sum())} s of {keys.obsid[late].nunique()} after", flush=True)


if __name__ == "__main__":
    main()
