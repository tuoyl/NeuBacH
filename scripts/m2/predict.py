"""Predictions of the structured model in the layout of the pipeline (calibrations, products, scorecard).

    python -I scripts/m2/predict.py <template predictions.parquet> <cache dir, made with --all> <out.parquet> --model <model.pt>
    python -I scripts/m2/predict.py <template predictions.parquet> <cache dir, made with --all> <out.parquet> --folds <fits dir> <tag prefix>
  option --edge: seconds below the elevations of the fit are predicted at their edge (neubach.models.structured.Saved.rate)

The template is a file of per-second predictions of the trees for the same seconds (cross-predictions of retrain.py,
forward predictions of forward.py, predictions of source observations of apply_source.py). Its rows and all its
columns are kept, and the predicted counts of the science detectors (p_##) are replaced by those of the structured
model: rate of neubach.models.structured times the live time. The blind detector keeps the prediction of the trees
(the structured model does not describe it; the products use it only for the flag "blind detector off its prediction").
Rows before the first second of the cache are dropped (no dose states before 2019-07): the output then holds fewer
observations than the template. Seconds with a missing input or state get NaN, as the ratio trees of 0008 gave
where the monitor was missing.

--folds: cross-predictions. A row of the template with fold k is predicted by <fits dir>/<tag prefix><k>/model.pt,
the fit that left the observations of that fold out (fit.py --exclude <template> k).
"""
import json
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
    template, cache, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        raise SystemExit(f"{out} exists")
    names = json.load(open(cache / "names.json"))
    if names.get("rows") != "all":
        raise SystemExit(f"{cache} holds the usable time only: make it with cache.py --all")
    feats = names["features"]
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "live"])
    x, states = np.load(cache / "x.npy", mmap_mode="r"), np.load(cache / "states.npy", mmap_mode="r")
    file = pq.ParquetFile(template)
    keys = file.read(columns=["time"] + (["fold"] if "--folds" in sys.argv else [])).to_pandas()
    row = pd.Index(meta.time.to_numpy()).get_indexer(keys.time.to_numpy())          # row of the cache, -1: not there
    found = row >= 0
    if "--folds" in sys.argv:
        fits, prefix = Path(sys.argv[sys.argv.index("--folds") + 1]), sys.argv[sys.argv.index("--folds") + 2]
        models = {int(k): fits / f"{prefix}{int(k)}" / "model.pt" for k in np.unique(keys.fold[found])}
        which = keys.fold.to_numpy()
    else:
        models = {0: Path(sys.argv[sys.argv.index("--model") + 1])}
        which = np.zeros(len(keys), int)
    pred = np.full((int(found.sum()), D.N_SPEC), np.nan, np.float32)                   # in the order of the kept rows of the template
    place = np.cumsum(found) - 1
    live = meta.live.to_numpy(np.float32)
    for k, path in models.items():
        t = np.flatnonzero(found & (which == k))
        r = row[t]
        order = np.argsort(r)                                                         # the cache is read in its own order
        rate = M2.Saved(path).rate(x[r[order]], feats, states[r[order]], edge="--edge" in sys.argv)
        pred[place[t[order]]] = rate * live[r[order], None]
        print(f"{path}: {len(t)} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, a = None, 0
    for batch in file.iter_batches(batch_size=BATCH):
        m = found[a:a + len(batch)]
        b = pa.Table.from_batches([batch]).filter(pa.array(m))
        q = pred[place[a:a + len(batch)][m]]
        for i, c in enumerate(P):
            j = b.schema.get_field_index(c)
            b = b.set_column(j, b.schema.field(j), pa.array(q[:, i]).cast(b.schema.field(j).type))
        writer = writer or pq.ParquetWriter(out, b.schema)
        writer.write_table(b)
        a += len(batch)
    writer.close()
    obs = file.read(columns=["obsid"]).column(0).to_pandas().astype(str)
    print(f"{out}: {int(found.sum())} of {len(keys)} s, {obs[found].nunique()} of {obs.nunique()} observations; "
          f"{int((~np.isfinite(pred[:, 0])).sum())} s without a prediction", flush=True)


if __name__ == "__main__":
    main()
