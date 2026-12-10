"""Hybrid predictions in the layout of the pipeline: the total of the trees, the spectral shape of the structured model.

    python -I scripts/m2/hybrid.py <tree predictions.parquet> <structured predictions.parquet> <out.parquet> [--narrow <degree>] [--window <first bin> <last bin>] [--where good|cor5]

--narrow: only the narrow structure of the structured model (neubach.models.structured.narrow) instead of its whole
shape. --window: only these bins, relative to their neighbours (neubach.models.structured.line_window; 13 15 is the 67 keV
line, experiment 0016). --where good: only in the seconds of the good time and in the occulted seconds under the conditions of the
occultation monitor (rigidity above 8 GV, more than 300 s from the SAA on both sides, elevation below -3 degrees);
elsewhere the trees (experiment 0015). --where cor5: every second with a rigidity of at least 5 GV (0017).

Both files hold the same seconds (the second is made from the first by predict.py); rows of the first that the second
does not have keep the trees. The p_## of the first are replaced by neubach.models.structured.hybrid; every other
column (counts, masks, the blind detector and its prediction) is that of the trees.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.models import structured as M2

P = [f"p_{i:02d}" for i in range(D.N_SPEC)]
BATCH = 1 << 19


def main():
    trees, shape, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        raise SystemExit(f"{out} exists")
    s = pq.read_table(shape, columns=["time"] + P)
    row = pd.Index(s.column("time").to_numpy()).get_indexer(pq.read_table(trees, columns=["time"]).column("time").to_numpy())
    sp = np.column_stack([s.column(c).to_numpy() for c in P]).astype(np.float32)
    del s
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, a, changed, n, used = None, 0, 0, 0, 0
    for batch in pq.ParquetFile(trees).iter_batches(batch_size=BATCH):
        b = pa.Table.from_batches([batch])
        r = row[a:a + len(b)]
        t = np.column_stack([b.column(c).to_numpy(zero_copy_only=False) for c in P]).astype(float)
        m = np.where(r[:, None] >= 0, sp[np.clip(r, 0, None)], np.nan)
        use = None
        if "--where" in sys.argv:
            g = lambda c: b.column(c).to_numpy(zero_copy_only=False)          # noqa: E731
            use = g("mask_good").astype(bool) | ((g("cor") > 8) & (g("t_saa") > 300) & (g("tn_saa") > 300) & (g("elv") < -3.0))
            if sys.argv[sys.argv.index("--where") + 1] == "cor5":               # wherever the rigidity is at least 5 GV (experiment 0017)
                use = g("cor") >= 5.0
        if "--window" in sys.argv:
            k = sys.argv.index("--window")
            h = M2.line_window(t, m, int(sys.argv[k + 1]), int(sys.argv[k + 2]), use=use)
        elif "--narrow" in sys.argv:
            h = M2.narrow(t, m, int(sys.argv[sys.argv.index("--narrow") + 1]), use)
        else:
            h = M2.hybrid(t, m) if use is None else np.where(use[:, None], M2.hybrid(t, m), t)
        used += int((h != t).any(1).sum())
        changed += int((np.isfinite(m[:, 0]) & np.isfinite(t[:, 0])).sum())
        n += len(b)
        for i, c in enumerate(P):
            j = b.schema.get_field_index(c)
            b = b.set_column(j, b.schema.field(j), pa.array(h[:, i]).cast(b.schema.field(j).type))
        writer = writer or pq.ParquetWriter(out, b.schema)
        writer.write_table(b)
        a += len(batch)
    writer.close()
    print(f"{out}: {n} s, {changed} with a prediction of the structured model, {used} changed", flush=True)


if __name__ == "__main__":
    main()
