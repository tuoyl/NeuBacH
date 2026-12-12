"""What may be read of a work directory of scripts/m2/recipes/new_observations.sh on sealed observations: counts.

    python -I scripts/harness/sealed_counts.py <work dir> [--split <mission second>] [--old-gain <csi_gain.parquet>] [--out <json>]
                                               [--pair <config.json> <config.json> <out dir>]

The logs of the recipe hold lines per exposure (input_table.py names every repaired exposure and what changed), so
they are never printed whole: only the lines that match the fixed patterns below are read, and of each only the
numbers. From the files of the directory nothing but counts is taken, per suite (before / from --split, the start of
the forward suite; default 415411200 = 2025-03-01):
  gain       exposures, exposures with a detector flagged as an outlier and with five or more
  repairs    exposures with a second repaired by input_table.py
  pairing    observations and seconds of the trees' file and of the unified model's, seconds without a prediction
  --old-gain exposures in which the gain of a detector differs by more than 1 % and 2 % from an earlier gain table
             of the same exposures (the sealed table of runs 1 and 2: how many observations its sparse trend moved)
  --pair     the two configurations of a paired comparison (trees, unified model) written again into <out dir> with
             the same "without" in every suite: the observations that hold a second repaired by input_table.py. The
             unified model predicts their repaired seconds, the trees' file (made on the table before the repairs)
             flags them as faulty, so the two scorecards would hold other observations and the gate could not judge
             (found by the dry run of the scorecard stage). Printed: their number per suite, not their names.
  floor      (always; --also <predictions.parquet> adds another arm's file) the observations with a prediction for at
             least 99 % of their usable seconds, and the batches among them (starts chained within one day, the
             scorecard's rule): the floor of docs/harness.md section 5 (20 observations, 6 batches) is applied to these
             two numbers before the first sealed scorecard (mentor review 25).
A log that ends in an error gives its last line. Mentor's sixth review, 2026-12-10 (H17).
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PATTERNS = {
    "build.log": {
        "listed": r"(\d+) observations listed, (\d+) exposures",
        "trend_with": r"gain trend with (\d+) exposures",
        "gain": r"gain: exposures (\d+)\s+jitter ([\d.]+) %\s+hv (-?[\d.]+) %/V\s+outliers (\d+)",
        "without_csi": r"exposures without CsI bands: (\d+)",
        "table": r"table: (\d+) s, (\d+) ObsIDs, wide (\d+) s, good (\d+) s",
    },
    "trees.log": {"trees": r"trees\.parquet: (\d+) seconds of (\d+) observations"},
    "input_table.log": {
        "searched": r"(\d+) exposures of the table searched \((\d+) of the table not found in the directories\); (\d+) with a silent box or events delivered twice",
        "nothing": r"(nothing to repair)",
        "rows": r"rows\.parquet: (\d+) s of (\d+) exposures \((\d+) observations\); (\d+) with events twice, (\d+) with the CsI completed",
        "replaced": r"table\.parquet: (\d+) s, (\d+) of them replaced",
        "checks": r"check \S+: \d+ s, \d+ columns, (\d+) s differ; flags as searched: (\w+)",
    },
    "cache.log": {"cache": r"(\d+) seconds of (\d+) observations, days (\d+) to (\d+); good time (\d+) s; largest count (\d+); seconds without finite inputs (\d+), without states (\d+)"},
    "add_states.log": {"states": r"check of the filter ([\d.e+-]+)"},
    "template_rows.log": {
        "template": r"(\d+) s of the table are in the template \((\d+) are not\); (\d+) of (\d+) exposures differ, in (\d+) s",
        "nothing": r"(no exposure differs from the template)",
    },
    "predict.log": {
        "rows": r"rows \S+: (\d+) inputs of (\d+) s replaced \((\d+) observations\)",
        "fits": r"model\.pt: (\d+) s, mean of (\d+) fit\(s\)",
        "predictions": r"predictions\.parquet: (\d+) of (\d+) s, (\d+) of (\d+) observations; (\d+) s without a prediction",
    },
}


def logs(work: Path) -> dict:
    res = {}
    for name, patterns in PATTERNS.items():
        f = work / "logs" / name
        if not f.exists():
            res[name] = "no such log"
            continue
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        got = {}
        for key, pattern in patterns.items():
            hits = [m.groups() for line in lines for m in [re.search(pattern, line)] if m]
            if hits:
                got[key] = [list(h) for h in hits] if len(hits) > 1 else list(hits[0])
        last = lines[-1].strip() if lines else ""
        if re.search(r"Error|Traceback|exists|failed|SystemExit", last) and "nothing" not in got:
            got["last_line"] = last[:300]
        res[name] = got
    for name in ("commit.txt",):
        f = work / "logs" / name
        res[name] = f.read_text().split() if f.exists() else None
    return res


def per_suite(time: pd.Series, flag: pd.Series, split: float) -> dict:
    late = time >= split
    return {"before": {"n": int((~late).sum()), "flagged": int(flag[~late].sum())}, "from": {"n": int(late.sum()), "flagged": int(flag[late].sum())}}


def files(work: Path, split: float, old_gain: Path | None) -> dict:
    res = {}
    g = pd.read_parquet(work / "root" / "csi_gain.parquet")
    per = g.groupby("exp_id").agg(time=("time", "first"), outliers=("outlier", "sum"))
    res["gain"] = {"with_an_outlier": per_suite(per.time, per.outliers > 0, split), "with_five_or_more": per_suite(per.time, per.outliers >= 5, split)}
    rows = work / "inputs" / "rows.parquet"
    if rows.exists():
        r = pd.read_parquet(rows, columns=["time", "exp_id"]).groupby("exp_id").time.min()
        res["repairs"] = {"exposures": {"before": int((r < split).sum()), "from": int((r >= split).sum())}}
    else:
        res["repairs"] = {"exposures": {"before": 0, "from": 0}}
    pair = {}
    for name in ("trees.parquet", "predictions.parquet"):
        f = work / name
        if f.exists():
            t = pq.read_table(f, columns=["time", "obsid", "mask_wide", "p_00"]).to_pandas()
            start = t.groupby(t.obsid.astype(str)).time.min()
            pair[name] = {"seconds": len(t), "observations": {"before": int((start < split).sum()), "from": int((start >= split).sum())},
                          "usable_seconds": int(t.mask_wide.sum()), "usable_without_prediction": int((t.mask_wide.astype(bool) & t.p_00.isna()).sum())}
    res["pairing"] = pair
    if old_gain is not None:
        o = pd.read_parquet(old_gain)
        m = g.merge(o, on=["exp_id", "det"], suffixes=("", "_old"))
        m["d"] = (m.gain / m.gain_old - 1).abs()
        d = m.groupby("exp_id").agg(time=("time", "first"), d=("d", "max"), old_outliers=("outlier_old", "sum"))
        res["against_old_gain"] = {"exposures_in_both": int(len(d)), "only_new": int((~per.index.isin(d.index)).sum()), "only_old": int((~o.exp_id.drop_duplicates().isin(per.index)).sum()),
                                   "moved_1pct": per_suite(d.time, d.d > 0.01, split), "moved_2pct": per_suite(d.time, d.d > 0.02, split),
                                   "old_with_an_outlier": per_suite(d.time, d.old_outliers > 0, split)}
    return res


def floor(work: Path, also) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from neubach.eval.scorecard import batches

    res = {}
    for f in [work / "predictions.parquet"] + [Path(x) for x in also]:
        t = pq.read_table(f, columns=["time", "obsid", "mask_wide", "p_00"]).to_pandas()
        t = t[t.mask_wide.astype(bool)]
        per = t.groupby(t.obsid.astype(str)).agg(start=("time", "min"), share=("p_00", lambda x: x.notna().mean()))
        ok = per[per.share >= 0.99]
        res[str(f)] = {"observations_with_usable_time": int(len(per)), "predicted_for_99_percent": int(len(ok)),
                       "batches": int(batches(ok.start.to_numpy(float)).max() + 1) if len(ok) else 0}
    return res


def pair(work: Path, split: float, configs, out: Path) -> dict:
    rows = work / "inputs" / "rows.parquet"
    ids = sorted(pd.read_parquet(rows, columns=["exp_id"]).exp_id.astype(str).str[:11].unique()) if rows.exists() else []
    start = pq.read_table(work / "predictions.parquet", columns=["time", "obsid"]).to_pandas()
    start = start.groupby(start.obsid.astype(str)).time.min().reindex(ids)
    out.mkdir(parents=True, exist_ok=True)
    for c in configs:
        cfg = json.loads(Path(c).read_text(encoding="utf-8"))
        for suite in cfg["suites"].values():
            suite["without"] = ids
        (out / Path(c).name).write_bytes((json.dumps(cfg, indent=1) + "\n").encode("utf-8"))
    return {"left_out": {"before": int((start < split).sum()), "from": int((start >= split).sum())}, "configurations": [str(out / Path(c).name) for c in configs]}


def main():
    args = sys.argv[1:]
    opt = {}
    if "--pair" in args:
        i = args.index("--pair")
        opt["--pair"] = args[i + 1:i + 4]
        del args[i:i + 4]
    also = []
    while "--also" in args:
        i = args.index("--also")
        also.append(args[i + 1])
        del args[i:i + 2]
    for k in ("--split", "--old-gain", "--out"):
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i:i + 2]
    work, split = Path(args[0]), float(opt.get("--split", 415411200.0))
    res = {"logs": logs(work), "split": split} | files(work, split, Path(opt["--old-gain"]) if "--old-gain" in opt else None)
    res["floor"] = floor(work, also)
    if "--pair" in opt:
        res["pair"] = pair(work, split, opt["--pair"][:2], Path(opt["--pair"][2]))
    print(json.dumps(res, indent=1))
    if "--out" in opt:
        Path(opt["--out"]).write_text(json.dumps(res, indent=1))


main()
