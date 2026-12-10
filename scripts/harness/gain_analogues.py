"""Where the CsI gain table goes wrong for exposures without neighbours in time: analogues on the development peaks.

    python -I scripts/harness/gain_analogues.py <csi_peaks.parquet of the development root> <out.json> [--list <ids.txt>]

The gain of an exposure is its own measurement weighed against the trend through the other exposures of the detector,
and a measurement far from the trend is replaced by it (neubach.data.csi_gain.gain_table). Three questions, each
answered against the gain table of all development exposures:
  list      (--list) a list of observations built alone: the dry-run list of docs/experiments/sealed-0003-dry-run.md;
            its jitter and number of outliers must be those of the dry run's build.log (0.226 %, 82).
  sealed    lists of the shape of the sealed set built alone, as the sealed table of runs 1 and 2 was: one exposure per
            55 days from 2020-06 (the sparse part, for eleven offsets of the blocks) plus every exposure of the last 183
            days before 2025-03 (the dense part); and the sparse part without the dense one.
  single    one exposure processed with the peaks that end 5 / 30 / 90 / 180 days before it: what a user of the model
            has after the last blank sky the model root holds (neubach.products.background.table).
Counted per exposure: a detector flagged as an outlier, the gain of a detector off by more than 1 % and 2 %.
First run by the mentor (sixth review, 2026-12-10) as a scratch computation; H16. Development data only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import csi_gain as CG

FIRST, LAST = 265507200.0, 415411200.0           # 2020-06-01, 2025-03-01 (mission seconds)


def main():
    peaks, out = pd.read_parquet(sys.argv[1]), Path(sys.argv[2])
    full = CG.gain_table(peaks)
    fg = full.set_index(["exp_id", "det"]).gain
    exps = peaks.drop_duplicates("exp_id")[["exp_id", "time"]].sort_values("time").reset_index(drop=True)
    res = {"all": {"exposures": int(exps.exp_id.nunique()), "jitter": float(full.attrs["jitter"]), "outliers": int(full.outlier.sum())}}

    def run(listed, groups=None, other=None):
        sub = peaks[peaks.exp_id.isin(listed)]
        if other is not None:
            sub = pd.concat([sub, other], ignore_index=True)
        g = CG.gain_table(sub)
        jitter = float(g.attrs["jitter"])
        g = g[g.exp_id.isin(listed)]
        d = (g.set_index(["exp_id", "det"]).gain / fg.reindex(pd.MultiIndex.from_frame(g[["exp_id", "det"]])).to_numpy() - 1).abs()
        per, flagged = d.groupby(level=0).max(), g.groupby("exp_id").outlier.sum()
        r = {"jitter": jitter, "outliers": int(g.outlier.sum())}
        for name, ids in (groups or {"all": listed}).items():
            ids = list(ids)
            r[name] = {"n": len(ids), "with_outlier": int((flagged.reindex(ids) > 0).sum()), "off_1pct": int((per.reindex(ids) > 0.01).sum()),
                       "off_2pct": int((per.reindex(ids) > 0.02).sum()), "worst": float(per.reindex(ids).max())}
        return r

    if "--list" in sys.argv:
        ids = Path(sys.argv[sys.argv.index("--list") + 1]).read_text().split()
        res["list"] = run(exps[exps.exp_id.str[:11].isin(ids)].exp_id.tolist())
        print("list alone:", res["list"])

    span = exps[(exps.time >= FIRST) & (exps.time < LAST)]
    dense = span[span.time >= LAST - 183 * 86400].exp_id.tolist()
    early = span[span.time < LAST - 183 * 86400]
    rows = []
    for off in range(0, 55, 5):
        block = ((early.time - FIRST - off * 86400) // (55 * 86400)).astype(int)
        sparse = early[block >= 0].groupby(block[block >= 0]).head(1).exp_id.tolist()
        both, alone = run(sparse + dense, {"sparse": sparse, "dense": dense}), run(sparse)
        rows.append({"offset_days": off, "sparse_with_dense": both["sparse"], "dense": both["dense"], "sparse_alone": alone["all"]})
    res["sealed"] = {"draws": rows}
    for k in ("sparse_with_dense", "dense", "sparse_alone"):
        res["sealed"][k] = {x: int(sum(r[k][x] for r in rows)) for x in ("n", "with_outlier", "off_1pct", "off_2pct")} | {"worst": float(max(r[k]["worst"] for r in rows))}
        print(f"sealed-shaped lists, {k}:", res["sealed"][k])

    late = span[span.time >= LAST - 365 * 86400].exp_id.tolist()[::4]
    res["single"] = {}
    for lag in (5, 30, 90, 180):
        worst, flagged, off = [], 0, 0
        for e in late:
            t = float(exps.time[exps.exp_id == e].iloc[0])
            r = run([e], other=peaks[peaks.time < t - lag * 86400])["all"]
            worst.append(r["worst"])
            flagged += r["with_outlier"]
            off += r["off_1pct"]
        res["single"][str(lag)] = {"n": len(late), "with_outlier": flagged, "off_1pct": off, "median_worst": float(np.median(worst)), "worst": float(max(worst))}
        print(f"single exposure, peaks end {lag} d before it:", res["single"][str(lag)])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


main()
