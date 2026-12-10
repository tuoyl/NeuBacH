"""The seconds of the exposures whose SAA timers in a table differ from those of a template, for predict.py --rows.

    python -I scripts/m2/template_rows.py <table.parquet> <template predictions.parquet> <out.parquet>

A template of predictions (tree predictions of the same seconds) made before ``neubach.data.ehk.repair_saa`` holds the
timers as the level-1 flag gave them; a table built since (build.py, load_exposure) holds them counted again where the
flag missed a passage (experiment 0042). The file holds every second of the exposures in which saa_flag, t_saa, tn_saa
or mask_good (those of them the template holds) differ anywhere, with these columns as the table has them: predict.py --rows puts them in place of those
of the template, and the cache made from the table holds the inputs already. For a table that was itself made before
the repair, saa_rows.py reads the exposures again instead.

Exits with "no exposure differs from the template" and writes nothing when the two agree.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SWAP = ["saa_flag", "t_saa", "tn_saa", "mask_good"]
COLUMNS = ["time", "exp_id", "obsid"] + SWAP


def main():
    table, template, out = (Path(a) for a in sys.argv[1:4])
    if out.exists():
        raise SystemExit(f"{out} exists")
    swap = [c for c in SWAP if c in pq.ParquetFile(template).schema_arrow.names]
    new = pq.read_table(table, columns=["time", "exp_id", "obsid"] + swap).to_pandas().drop_duplicates("time")
    old = pq.read_table(template, columns=["time"] + swap).to_pandas().drop_duplicates("time").set_index("time").reindex(new.time.to_numpy())
    here = old.mask_good.notna().to_numpy()
    differ = np.zeros(len(new), bool)
    for c in swap:
        a, b = new[c].to_numpy(float), old[c].to_numpy(float)
        differ |= here & ~np.isclose(a, b, equal_nan=True)
    per = pd.Series(differ).groupby(new.exp_id.to_numpy()).sum()
    take = per.index[per > 0]
    print(f"{int(here.sum())} s of the table are in the template ({int((~here).sum())} are not); {len(take)} of {per.size} exposures differ, in {int(differ.sum())} s; "
          f"good time of these exposures {int(old.mask_good.to_numpy(float)[here & new.exp_id.isin(take).to_numpy()].sum())} -> {int(new.mask_good.to_numpy()[here & new.exp_id.isin(take).to_numpy()].sum())} s", flush=True)
    if not len(take):
        raise SystemExit("no exposure differs from the template")
    rows = new[new.exp_id.isin(take)]
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out, index=False)
    print(f"{out}: {len(rows)} s of {len(take)} exposures")


main()
