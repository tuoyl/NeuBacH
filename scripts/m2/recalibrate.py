"""Rolling recalibration of any per-second predictions by blank-sky observations near in time (experiments 0018, 0019).

    python -I scripts/m2/recalibrate.py <predictions.parquet> <out.parquet> --blank <blank predictions.parquet> [...]
                                        [--sums <per_observation.parquet>] [--days 30] [--nearest 5] [--before] [--shape] [--robust]

Every observation of the first file is multiplied, bin by bin, by neubach.models.structured.neighbour_factors of the
blank-sky observations in the --blank files (the same model's predictions; their good time summed per observation,
at least 1000 s). The structured model does this inside predict.py; this script does the same for predictions that
exist already, e.g. those of the trees, so that the two can be compared with the same correction.
--sums: further blank-sky observations as sums that exist already (per_observation.parquet of scripts/m2/fit.py), e.g.
the observations a structured model was fitted on, when the file to correct holds later ones (the sealed run).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.models import structured as M2

S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
P = [f"p_{i:02d}" for i in range(D.N_SPEC)]
BATCH = 1 << 19


def sums(path: Path) -> pd.DataFrame:
    """Good time of every observation of a file of blank-sky predictions: counts, predictions, live time, start."""
    f, parts = pq.ParquetFile(path), []
    extra = ["all_on"] if "all_on" in f.schema_arrow.names else []
    for b in f.iter_batches(batch_size=1 << 20, columns=["obsid", "time", "mask_good", "live"] + extra + S + P):
        d = b.to_pandas()
        d = d[d.mask_good & np.isfinite(d[P[0]]) & (d.all_on if extra else True)]
        d["obsid"] = d.obsid.astype(str)
        g = d.groupby("obsid")
        parts.append(pd.concat([g[S + P + ["live"]].sum(), g.time.min().rename("start")], axis=1))
    return pd.concat(parts).groupby(level=0).agg({**{c: "sum" for c in S + P + ["live"]}, "start": "min"})


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"{out} exists")
    opt = lambda name, default: float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default  # noqa: E731
    k = sys.argv.index("--blank")
    files = []
    for a in sys.argv[k + 1:]:
        if a.startswith("--"):
            break
        files.append(Path(a))
    blank = pd.concat([sums(a) for a in files])
    if "--sums" in sys.argv:
        more = pd.read_parquet(sys.argv[sys.argv.index("--sums") + 1])
        blank = pd.concat([blank, more[S + P + ["live", "start"]]])
    blank = blank[~blank.index.duplicated()]
    blank = blank[blank.live > 1000].sort_values("start")
    file = pq.ParquetFile(src)
    info = file.read(columns=["obsid", "time"]).to_pandas()
    info["obsid"] = info.obsid.astype(str)
    code, names = pd.factorize(info.obsid)
    start = info.groupby("obsid").time.min().reindex(names).to_numpy(float)
    fac = M2.neighbour_factors(blank.start.to_numpy(float), blank[S].to_numpy(float), blank[P].to_numpy(float), np.ones(len(blank), bool), start,
                               days=opt("--days", 30.0), nearest=opt("--nearest", 0.5), before="--before" in sys.argv, shape_only="--shape" in sys.argv,
                               robust="--robust" in sys.argv)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, a = None, 0
    for batch in file.iter_batches(batch_size=BATCH):
        b = pa.Table.from_batches([batch])
        f = fac[code[a:a + len(b)]]
        for i, c in enumerate(P):
            j = b.schema.get_field_index(c)
            b = b.set_column(j, b.schema.field(j), pa.array(b.column(c).to_numpy(zero_copy_only=False) * f[:, i]).cast(b.schema.field(j).type))
        writer = writer or pq.ParquetWriter(out, b.schema)
        writer.write_table(b)
        a += len(batch)
    writer.close()
    lev = fac[:, :21].mean(1)
    print(f"{out}: {len(names)} observations, {int((fac != 1).any(1).sum())} corrected from {len(blank)} blank-sky observations; factor at 26-100 keV {lev.min():.3f} to {lev.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
