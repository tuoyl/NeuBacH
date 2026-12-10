"""The development observations of the dry run of new_observations.sh, chosen by a rule written before any comparison.

    python -I scripts/m2/recipes/dry_run_list.py <cache of the development blank sky> <rows.parquet of the input table> <saa rows.parquet> <reduced dir> <out ids.txt>

The sealed observations the recipe is meant for are sparse in time (31 between 2020-06 and 2025-02) and dense at the
end (61 in six months). The list imitates the sparse part, where the CsI gain of an exposure has few neighbours:
  1. blocks of 20 days from 2020-06-01 (mission second 265507200); of every third block the first observation that
     starts in it, to 2025-03-01 (415411200);
  2. the last three observations before 2025-03-01;
  3. the first observation from 2020-06 on of each kind the repairs act on: a box of detectors without CsI events,
     a box that delivers every event twice, an SAA passage the flag missed.
Only observations whose reduced directory is complete (DONE) are taken. Nothing but start times and the lists of the
repaired exposures is read.
"""
import sys
from pathlib import Path

import pandas as pd

FIRST, LAST, BLOCK = 265507200.0, 415411200.0, 20 * 86400.0


def main():
    cache, rows, saa, reduced, out = (Path(a) for a in sys.argv[1:6])
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "obsid"])
    start = meta.groupby(meta.obsid.astype(str)).time.min().sort_values()
    start = start[[(reduced / o / "DONE").exists() for o in start.index]]
    span = start[(start >= FIRST) & (start < LAST)]
    block = ((span - FIRST) // BLOCK).astype(int)
    chosen = {o: "block" for o in span[block % 3 == 0].groupby(block[block % 3 == 0]).head(1).index}
    for o in span.index[-3:]:
        chosen.setdefault(o, "last")
    r = pd.read_parquet(rows, columns=["time", "obsid", "csi_silent", "box_doubled"])
    r["obsid"] = r.obsid.astype(str)
    r = r[r.obsid.isin(span.index)]
    for kind, sel in (("silent", r.csi_silent > 0), ("doubled", r.box_doubled > 0)):
        chosen.setdefault(r[sel].sort_values("time").obsid.iloc[0], kind)
    s = pd.read_parquet(saa, columns=["time", "exp_id"])
    s["obsid"] = s.exp_id.str[:11]
    s = s[s.obsid.isin(span.index)].sort_values("time")
    chosen.setdefault(s.obsid.iloc[0], "saa")
    ids = sorted(chosen, key=lambda o: start[o])
    out.write_bytes(("\n".join(ids) + "\n").encode())
    kinds = pd.Series(chosen)
    years = (1970 + (start[ids] + 1325376000.0) / 31557600.0).astype(int)      # mission second 0 = 2012-01-01
    print(f"{len(ids)} observations: " + ", ".join(f"{k} {n}" for k, n in kinds.value_counts().items()) + "; per year " + ", ".join(f"{y}: {n}" for y, n in years.value_counts().sort_index().items()))


main()
