"""Per-second tables that do not fit in the memory twice.

The cross-predictions of all blank sky are several gigabytes as a frame. ``pd.read_parquet`` holds the Arrow table and
the frame at once, and ``drop_duplicates``, ``merge`` and ``sort_values`` each make one more copy. The functions here
give the same frames as those calls (tests/test_frames.py) and copy only what has to change.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BATCH = 1 << 20


def columns(path: Path | str) -> list[str]:
    """Names of the columns of a parquet file."""
    return list(pq.ParquetFile(path).schema_arrow.names)


def read(path: Path | str, columns: list[str] | None = None, rows: np.ndarray | None = None) -> pd.DataFrame:
    """``pd.read_parquet(path, columns=columns)``, and with ``rows`` (a boolean per row of the file) only those rows,
    numbered from zero. The Arrow buffers are released column by column while the frame is made, and with ``rows``
    the other rows never enter the memory."""
    file = pq.ParquetFile(path)
    if rows is None:
        table = file.read(columns=columns)
    else:
        rows = np.asarray(rows, bool)
        if len(rows) != file.metadata.num_rows:
            raise ValueError(f"{len(rows)} flags for the {file.metadata.num_rows} rows of {path}")
        parts, a = [], 0
        for batch in file.iter_batches(batch_size=BATCH, columns=columns):
            parts.append(batch.filter(pa.array(rows[a:a + len(batch)])))
            a += len(batch)
        table = pa.Table.from_batches(parts, schema=parts[0].schema if parts else file.schema_arrow)
        del parts
    return table.to_pandas(split_blocks=True, self_destruct=True)


def unique(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """``df.drop_duplicates(keys)``; a frame without duplicates is returned as it is."""
    twice = df.duplicated(keys)
    return df[~twice] if twice.any() else df


def in_order(df: pd.DataFrame, key: str = "time") -> pd.DataFrame:
    """``df.sort_values(key).reset_index(drop=True)``; a frame already in order, numbered from zero, is returned as
    it is. (Rows with the same key keep their order here; ``sort_values`` does not promise that.)"""
    if df[key].is_monotonic_increasing:
        return df if isinstance(df.index, pd.RangeIndex) and df.index.start == 0 and df.index.step == 1 else df.reset_index(drop=True)
    return df.sort_values(key, kind="stable").reset_index(drop=True)


def attach(df: pd.DataFrame, other: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """``df.drop(columns=<columns of other that df has too>).merge(other, on=keys, how="left")`` without a copy of
    ``df`` when every row of ``df`` finds exactly one row of ``other`` (the usual case: the predictions are rows of
    the table). Otherwise the merge itself is returned, with its missing values and repeated rows."""
    new = [c for c in other.columns if c not in keys]
    left = df.drop(columns=[c for c in new if c in df.columns])
    if not other.duplicated(keys).any():
        index = other[keys].copy()
        index["_row"] = np.arange(len(other))
        row = left[keys].merge(index, on=keys, how="left")["_row"].to_numpy()
        if len(row) == len(left) and not np.isnan(row).any():
            row = row.astype(np.int64)
            for c in new:
                left[c] = other[c].array.take(row)
            return left
    return left.merge(other, on=keys, how="left")
