"""Background of source observations from the saved model.

    python -I scripts/cross_year/apply_source.py <out root> <reduced directory> <model root> [<per-second table, made if absent>]

Builds the per-second table of every finished observation in the reduced directory and
writes <out root>/predictions.parquet with observed (s_##) and predicted (p_##) counts of
the science detectors, and the blind detector observed and predicted in two bands
(neubach.products.background.table and .predict).
"""

import sys
from pathlib import Path

import pandas as pd

from neubach.products import background as PB


def main():
    out, reduced, model_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    if cache is not None and cache.exists():
        df = pd.read_parquet(cache)                     # the inputs do not depend on the trees: kept for the next retraining
    else:
        files = PB.exposure_files(sorted(reduced.iterdir()))
        print(f"{len(files)} exposures", flush=True)
        df = PB.table(files, model_root, out / "csi_peaks.parquet")
        if cache is not None:
            df.to_parquet(cache, index=False)
    print(f"table: {len(df)} s, {df.obsid.nunique()} ObsIDs, good {int(df.mask_good.sum())} s", flush=True)
    keep = PB.predict(df, model_root)
    keep.to_parquet(out / "predictions.parquet", index=False)
    g = keep[keep.mask_good].groupby("obsid")
    print(pd.DataFrame({"start": pd.to_datetime(g.time.min(), unit="s", origin="2012-01-01"), "good_s": g.live.sum().round(0),
                        "offset_deg": g.ang_dist.mean().round(3)}).to_string(), flush=True)


if __name__ == "__main__":
    main()
