"""A forward test: train on the blank sky before a date, predict the blank sky after it.

    python -I scripts/cross_year/forward.py cut     <root with table.parquet> <new root> <cut, mission seconds>
    python -I scripts/cross_year/forward.py predict <root with table.parquet> <model root> <cut> <out.parquet>

cut      writes <new root>/table.parquet with the observations of the table that start before the cut (the table
         retrain.py then trains on), and copies the tables that do not depend on the trees.
predict  predicts the observations that start at or after the cut with the saved models of the model root
         (neubach.products.background.predict) and writes them as the cross-predictions are written, so that the
         scorecard reads them as a blank-sky suite. These observations took no part in the training of that root.

Both read the table in pieces: it does not fit the memory whole. An observation belongs to the side its first second
is on, as in the scorecard ("starts") and in the calibrations by era.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neubach.products import background as PB

BATCH = 1 << 19
log = lambda s="": print(s, flush=True)  # noqa: E731


def late_rows(table: Path, cut: float) -> np.ndarray:
    """True for the rows of the observations that start at or after the cut."""
    keys = pq.read_table(table, columns=["time", "obsid"]).to_pandas()
    start = keys.groupby("obsid").time.transform("min").to_numpy(float)
    late = start >= cut
    log(f"{keys.obsid.nunique()} observations, {keys.obsid[late].nunique()} of them start at or after {cut:.0f}; {int(late.sum())} of {len(late)} rows")
    return late


def cut(root: Path, new: Path, when: float) -> None:
    new.mkdir(parents=True, exist_ok=True)
    out = new / "table.parquet"
    if out.exists():
        raise SystemExit(f"{out} exists")
    late = late_rows(root / "table.parquet", when)
    file = pq.ParquetFile(root / "table.parquet")
    writer, a = pq.ParquetWriter(out, file.schema_arrow), 0
    for batch in file.iter_batches(batch_size=BATCH):
        writer.write_batch(batch.filter(pa.array(~late[a:a + len(batch)])))
        a += len(batch)
    writer.close()
    for name in ("wide_band.parquet", "csi_peaks.parquet", "csi_gain.parquet"):
        if (root / name).exists() and not (new / name).exists():
            shutil.copy2(root / name, new / name)
    log(f"{out}: {pq.ParquetFile(out).metadata.num_rows} rows")


def predict(root: Path, model_root: Path, when: float, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists")
    late = late_rows(root / "table.parquet", when)
    file = pq.ParquetFile(root / "table.parquet")
    parts, a = [], 0
    for batch in file.iter_batches(batch_size=BATCH):
        m = late[a:a + len(batch)]
        a += len(batch)
        if m.any():
            parts.append(PB.predict(batch.filter(pa.array(m)).to_pandas(), model_root))
            log(f"  {a} rows read, {sum(len(p) for p in parts)} predicted")
    pred = pd.concat(parts, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out, index=False)
    log(f"{out}: {len(pred)} seconds of {pred.obsid.nunique()} observations")


if __name__ == "__main__":
    mode, a, b, when = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
    cut(a, b, when) if mode == "cut" else predict(a, b, when, Path(sys.argv[5]))
