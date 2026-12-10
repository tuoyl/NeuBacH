"""The 64 - 73 keV lines after the last observation of a fit: an additive term on the prediction of every second
(experiment 0051; ``neubach.models.structured.line_state``).

    python -I scripts/m2/line_state.py <cut, mission seconds> <new directory>
        --inside <predictions of the blank sky of the training period> [--veto <table.parquet>]
        --blank <forward predictions of the blank sky>
        [--source <name>=<predictions.parquet> ...] [--delay <days>]

What the fit does not carry of the lines is measured as counts per second of live time in the usable seconds
(``neubach.products.exposure.usable``) of the blank sky after ``cut``, campaign by campaign, and added to the three line
bins in every second of an observation: good time, the time the products add and the seconds with the Earth in front.
An observation takes what the campaigns that ended five days before its start say (``--delay``: another number of days,
to read what blank sky that arrives later costs). Inside the training the term is 0.

Written to the new directory (never into an existing one):
    sums.parquet                         usable seconds per blank-sky observation: start, live, counts, prediction
    line_state.parquet                   the term per observation [counts / s in bins 13, 14, 15]
    forward/test_predictions.parquet     the forward predictions with the term
    <name>/predictions.parquet           the same for every source
``--veto``: the shield rate by second, for a file of predictions without the column (the cross-predictions).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neubach.models import structured as M2
from neubach.products import exposure as X

S = [f"s_{i:02d}" for i in range(M2.N)]
P = [f"p_{i:02d}" for i in range(M2.N)]
LINE = [P[i] for i in M2.LINE_BINS]
NEED = ["time", "obsid", "live", "mask_good", "mask_wide", "cor", "t_saa", "tn_saa", "veto", "short_state"]
MIN_LIVE = 300.0                  # s of usable time for an observation to measure
BATCH = 400000


def usable_sums(file: Path, veto: pd.Series | None) -> pd.DataFrame:
    """Counts, prediction and live time of the usable seconds per observation, read in pieces."""
    f = pq.ParquetFile(file)
    names = f.schema_arrow.names
    parts = []
    for batch in f.iter_batches(batch_size=BATCH, columns=[c for c in NEED if c in names] + S + P):
        x = batch.to_pandas()
        if "veto" not in x:
            if veto is None:
                raise SystemExit(f"{file} has no shield rate: give --veto")
            x["veto"] = veto.reindex(x.time.to_numpy(np.int64)).to_numpy()
        ok = np.isfinite(x[P].to_numpy(np.float32)).all(1) & (x.live.to_numpy(float) > 0) & np.asarray(X.usable(x), bool)
        g = x[ok].groupby("obsid", sort=False)
        parts.append(g[S + P + ["live"]].sum().assign(start=g.time.min()).reset_index())
    g = pd.concat(parts, ignore_index=True).groupby("obsid", sort=False)
    return g[S + P + ["live"]].sum().assign(start=g.start.min()).reset_index()


def starts(file: Path) -> pd.Series:
    t = pq.read_table(file, columns=["time", "obsid"]).to_pandas()
    return t.groupby("obsid").time.min().astype(float)


def with_term(file: Path, out: Path, term: pd.DataFrame) -> None:
    """A copy of the predictions with the term times the live time added to the line bins of every second."""
    f = pq.ParquetFile(file)
    schema = f.schema_arrow
    out.parent.mkdir(parents=True)
    with pq.ParquetWriter(out, schema) as writer:
        for batch in f.iter_batches(batch_size=BATCH):
            x = batch.to_pandas()
            add = term.reindex(x.obsid.to_numpy()).to_numpy(float) * x.live.to_numpy(float)[:, None]
            for k, c in enumerate(LINE):
                x[c] = x[c].to_numpy(float) + np.nan_to_num(add[:, k])          # no live time, no term; a missing prediction stays missing
            writer.write_table(pa.Table.from_pandas(x, schema=schema, preserve_index=False))
    print(f"{out}: {f.metadata.num_rows} s")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cut", type=float)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inside", type=Path, required=True)
    ap.add_argument("--veto", type=Path)
    ap.add_argument("--blank", type=Path, required=True)
    ap.add_argument("--source", action="append", default=[])
    ap.add_argument("--delay", type=float, default=5.0)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"{a.out} exists: an experiment writes a new directory")
    veto = None
    if a.veto:
        t = pq.read_table(a.veto, columns=["time", "veto"]).to_pandas().drop_duplicates("time")
        veto = pd.Series(t.veto.to_numpy(np.float32), index=t.time.to_numpy(np.int64))
    sums = pd.concat([usable_sums(a.inside, veto), usable_sums(a.blank, veto)], ignore_index=True).drop_duplicates("obsid", keep="last")
    sums = sums.sort_values("start").reset_index(drop=True)
    m = sums[sums.live > MIN_LIVE]
    print(f"blank sky: {int((m.start < a.cut).sum())} observations inside the training, {int((m.start >= a.cut).sum())} after it measure the term")
    files = {"forward": (a.blank, a.out / "forward" / "test_predictions.parquet")}
    for s in a.source:
        name, file = s.split("=", 1)
        files[name] = (Path(file), a.out / name / "predictions.parquet")
    a.out.mkdir(parents=True)
    sums.to_parquet(a.out / "sums.parquet")
    rows = []
    for name, (file, new) in files.items():
        t = starts(file)
        term = pd.DataFrame(M2.line_state(m.start, m[S].to_numpy(float), m[P].to_numpy(float), m.live, a.cut, t.to_numpy(float), delay=a.delay), index=t.index,
                            columns=[f"term_{i}" for i in M2.LINE_BINS])
        rows.append(term.assign(start=t, set=name).reset_index())
        after = term[(t >= a.cut).to_numpy()]
        print(f"{name}: {len(term)} observations, {len(after)} after the cut; term summed over the line bins {after.sum(1).mean():+.3f} counts/s on average, "
              f"{after.sum(1).min():+.3f} to {after.sum(1).max():+.3f}")
        with_term(file, new, term)
    pd.concat(rows, ignore_index=True).to_parquet(a.out / "line_state.parquet")


if __name__ == "__main__":
    main()
