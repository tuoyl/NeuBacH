"""The comparisons of the dry run of new_observations.sh (docs/experiments/sealed-0003-dry-run.md).

    python -I scripts/m2/recipes/dry_run_compare.py template <predictions.parquet> <ids.txt> <out.parquet> [--from <mission second>]
    python -I scripts/m2/recipes/dry_run_compare.py inputs <work dir of the recipe> <development cache> <development wide_band.parquet> <out.json>
    python -I scripts/m2/recipes/dry_run_compare.py predictions <new predictions.parquet> <stored predictions.parquet> <out.json>
    python -I scripts/m2/recipes/dry_run_compare.py with-blind <template.parquet> <tree predictions.parquet> <out.parquet>
    python -I scripts/m2/recipes/dry_run_compare.py restrict <predictions.parquet> <other predictions.parquet> <out.parquet>
    python -I scripts/m2/recipes/dry_run_compare.py cards <run dir> <reference run dir> <out.json>

template: the rows of the listed observations of a file of predictions (from a start time on), as the template of a
dry run. inputs: seconds, counts, flags, inputs, states and wide-field counts of the recipe's cache against the cache
the fits were made on. predictions: a file of predictions against a stored one, per observation (sums over the usable
time) and per second, and every other column. Each prints its numbers and writes them; the tolerances are in the document
and are applied here (key "pass").
with-blind: a template with its blind_lo_pred and blind_hi_pred taken from a file of tree predictions of the same
seconds (the reference of the scorecard stage, when the tree file itself cannot be the template). restrict: the rows
of a file whose seconds another file holds. cards: two scorecards metric by metric; every metric with a value has to
agree within max(0.005 in its unit, 0.5 % of the value), with the same number of cases and the same observations
(third addendum of docs/experiments/sealed-0003-plan.md). Prints numbers of the metrics only, never the suites.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

N = 39
P = [f"p_{i:02d}" for i in range(N)]
B26_100, B64_73 = slice(0, 21), slice(13, 16)        # bins of 26-100 keV and of the 64-73 keV lines (structured.LINE_BINS)
CSI = ("self_csi", "csi_b", "csia_b")
FLAGS = ["mask_wide", "mask_good", "box_fault", "box_doubled", "csi_silent", "csi_filled", "short_state"]


def template(source, ids, out, first=None):
    ids = set(Path(ids).read_text().split())
    file, writer, n = pq.ParquetFile(source), None, 0
    for g in range(file.metadata.num_row_groups):
        t = file.read_row_group(g)
        keep = np.isin(t.column("obsid").to_pandas().astype(str).to_numpy(), list(ids))
        if first is not None:
            keep &= t.column("time").to_numpy() >= first
        if keep.any():
            t = t.filter(pa.array(keep))
            writer = writer or pq.ParquetWriter(out, t.schema)
            writer.write_table(t)
            n += len(t)
    writer.close()
    obs = pq.read_table(out, columns=["obsid"]).column(0).to_pandas().astype(str)
    print(f"{out}: {n} s of {obs.nunique()} observations")


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
    d[both_nan] = 0.0
    d[(a == b)] = 0.0
    return np.where(np.isnan(d), np.inf, d)


def inputs(work, dev, dev_wide, out):
    work, dev = Path(work), Path(dev)
    res = {}
    nm, dm = pd.read_parquet(work / "cache" / "meta.parquet"), pd.read_parquet(dev / "meta.parquet")
    nn, dn = json.load(open(work / "cache" / "names.json")), json.load(open(dev / "names.json"))
    res["names"] = {"features_same": nn["features"] == dn["features"], "states_same": nn["states"] == dn["states"], "tau_same": nn["tau_h"] == dn["tau_h"]}
    obs = sorted(nm.obsid.astype(str).unique())
    rows_dev = np.flatnonzero(dm.obsid.astype(str).isin(obs).to_numpy())
    dsub = dm.iloc[rows_dev].reset_index(drop=True)
    at = pd.Index(nm.time.to_numpy()).get_indexer(dsub.time.to_numpy())
    res["seconds"] = {"observations": len(obs), "new": len(nm), "development": len(dsub), "development_not_in_new": int((at < 0).sum()),
                      "new_not_in_development": int(len(nm) - len(np.unique(at[at >= 0]))), "new_times_unique": bool(nm.time.is_unique)}
    ok = at >= 0
    a, r = at[ok], rows_dev[ok]
    nsub, dsub = nm.iloc[a].reset_index(drop=True), dsub[ok].reset_index(drop=True)
    res["meta"] = {}
    for c in FLAGS + ["live", "obsid"]:
        if c in nsub and c in dsub:
            x, y = nsub[c].to_numpy(), dsub[c].to_numpy()
            diff = (x.astype(str) != y.astype(str)) if c == "obsid" else ~((x == y) | (pd.isna(x) & pd.isna(y)))
            res["meta"][c] = {"differ": int(diff.sum()), "true_new": int(np.sum(x.astype(bool))) if c in FLAGS else None,
                              "true_development": int(np.sum(y.astype(bool))) if c in FLAGS else None,
                              "observations": sorted(set(dsub.obsid.astype(str)[diff]))[:8]}
        else:
            res["meta"][c] = {"missing_in": "new" if c not in nsub else "development"}
    usable = dsub.mask_wide.to_numpy(bool)
    order = np.argsort(r)
    back = np.argsort(order)
    for name, dtype in (("y", None), ("x", None), ("states", None)):
        new = np.load(work / "cache" / f"{name}.npy", mmap_mode="r")[np.sort(a)]
        new = new[np.argsort(np.argsort(a))]
        old = np.load(dev / f"{name}.npy", mmap_mode="r")[r[order]][back]
        if name == "y":
            diff = (new != old).any(axis=1)
            res["counts"] = {"seconds_differ": int(diff.sum()), "usable_seconds_differ": int((diff & usable).sum()), "observations": sorted(set(dsub.obsid.astype(str)[diff]))[:8]}
        elif name == "states":
            d = rel(new, old)
            res["states"] = {s: {"max": float(d[:, i].max()), "max_usable": float(d[usable, i].max())} for i, s in enumerate(dn["states"])}
        else:
            d = rel(new, old)
            per = {}
            for i, f in enumerate(dn["features"]):
                u = d[usable, i]
                per[f] = {"max_usable": float(u.max()), "p99_usable": float(np.quantile(u[np.isfinite(u)], 0.99)) if np.isfinite(u).any() else None,
                          "median_usable": float(np.median(u)), "usable_differ": int((u > 1e-6).sum()), "max_all": float(d[:, i].max()), "all_differ": int((d[:, i] > 1e-6).sum())}
            res["inputs"] = per
            res["inputs_usable_seconds"] = int(usable.sum())
    w = pd.read_parquet(work / "inputs" / "wide_band.parquet" if (work / "inputs" / "wide_band.parquet").exists() else work / "root" / "wide_band.parquet").drop_duplicates("time").set_index("time")
    cols = [c for c in w.columns if c.startswith("w_")] + ["live_wide"]
    wd = pd.read_parquet(dev_wide, filters=[("exp_id", "in", list(w.exp_id.unique()))]).drop_duplicates("time").set_index("time")
    shared = w.index.intersection(wd.index)
    diff = (w.loc[shared, cols].to_numpy() != wd.loc[shared, cols].to_numpy()).any(axis=1)
    res["wide_band"] = {"new": len(w), "development": len(wd), "shared": len(shared), "seconds_differ": int(diff.sum())}

    plain = {f: v for f, v in res["inputs"].items() if not f.startswith(CSI)}
    res["pass"] = {
        "seconds": res["seconds"]["development_not_in_new"] == 0 and res["seconds"]["new_not_in_development"] == 0,
        "counts": res["counts"]["seconds_differ"] == 0,
        "flags": all(v.get("differ", 1) == 0 for c, v in res["meta"].items() if c in FLAGS),
        "inputs_without_csi_gain": all(v["max_usable"] <= 1e-6 for v in plain.values()),
        "states": all(v["max_usable"] <= 2e-3 for v in res["states"].values()),
        "wide_band": res["wide_band"]["seconds_differ"] == 0 and res["wide_band"]["shared"] == res["wide_band"]["new"],
    }
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("names", "seconds", "meta", "counts", "states", "wide_band", "pass")}, indent=1))
    worst = sorted(((v["max_usable"], f) for f, v in plain.items()), reverse=True)[:6]
    print("inputs without CsI gain, largest relative difference on usable seconds:", worst)
    csi = {f: v for f, v in res["inputs"].items() if f.startswith(CSI)}
    print("inputs with CsI gain: median of the per-input medians", float(np.median([v["median_usable"] for v in csi.values()])),
          "largest p99", max((v["p99_usable"], f) for f, v in csi.items()), "largest", max((v["max_usable"], f) for f, v in csi.items()))


def predictions(new, stored, out):
    n = pd.read_parquet(new).drop_duplicates("time").set_index("time")
    obs = list(n.obsid.astype(str).unique())
    s = pd.read_parquet(stored, filters=[("obsid", "in", obs)]).drop_duplicates("time").set_index("time")
    res = {"new": len(n), "stored": len(s), "stored_not_in_new": int((~s.index.isin(n.index)).sum()), "new_not_in_stored": int((~n.index.isin(s.index)).sum()),
           "columns_same": list(n.columns) == list(s.columns), "dtypes_same": bool((n.dtypes.astype(str).reindex(s.columns) == s.dtypes.astype(str)).all()) if set(n.columns) == set(s.columns) else False,
           "columns_only_new": sorted(set(n.columns) - set(s.columns)), "columns_only_stored": sorted(set(s.columns) - set(n.columns))}
    t = n.index.intersection(s.index)
    n, s = n.loc[t], s.loc[t]
    other = [c for c in s.columns if c not in P and c in n.columns]
    res["other_columns_differ"] = {}
    for c in other:
        x, y = n[c].to_numpy(), s[c].to_numpy()
        diff = (x.astype(str) != y.astype(str)) if x.dtype == object else ~((x == y) | (pd.isna(x) & pd.isna(y)))
        if diff.any():
            res["other_columns_differ"][c] = int(diff.sum())
    a, b = n[P].to_numpy(float), s[P].to_numpy(float)
    res["without_prediction"] = {"new": int((~np.isfinite(a[:, 0])).sum()), "stored": int((~np.isfinite(b[:, 0])).sum())}
    usable = s.mask_wide.to_numpy(bool) & np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    if "box_fault" in s:
        usable &= ~s.box_fault.to_numpy(bool)
    code, names = pd.factorize(s.obsid.astype(str))
    per = []
    for k, o in enumerate(names):
        m = usable & (code == k)
        if not m.any():
            continue
        sa, sb = a[m].sum(axis=0), b[m].sum(axis=0)
        per.append({"obsid": o, "seconds": int(m.sum()), "start": float(t[m].min()), "d26_100": float(sa[B26_100].sum() / sb[B26_100].sum() - 1), "d64_73": float(sa[B64_73].sum() / sb[B64_73].sum() - 1),
                    "largest_bin": float(np.abs(sa / sb - 1).max())})
    per = pd.DataFrame(per)
    sec = np.abs(a[usable][:, B26_100].sum(axis=1) / b[usable][:, B26_100].sum(axis=1) - 1)
    res["per_observation"] = per.to_dict("records")
    res["summary"] = {"observations": len(per), "usable_seconds": int(usable.sum()),
                      "max_abs_26_100": float(per.d26_100.abs().max()), "max_abs_64_73": float(per.d64_73.abs().max()), "max_bin": float(per.largest_bin.max()),
                      "mean_26_100": float(per.d26_100.mean()), "mean_64_73": float(per.d64_73.mean()),
                      "per_second_26_100": {"p50": float(np.quantile(sec, 0.5)), "p99": float(np.quantile(sec, 0.99)), "max": float(sec.max())}}
    x = res["summary"]
    res["pass"] = {"rows": res["stored_not_in_new"] == 0 and res["new_not_in_stored"] == 0, "columns": res["columns_same"] and res["dtypes_same"], "other_columns": not res["other_columns_differ"],
                   "per_observation_26_100": x["max_abs_26_100"] <= 1e-3, "per_observation_64_73": x["max_abs_64_73"] <= 1e-3, "per_observation_bins": x["max_bin"] <= 2e-3,
                   "per_second": x["per_second_26_100"]["p99"] <= 1e-2}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_observation"}, indent=1))
    print(per.assign(d26_100=(1e4 * per.d26_100).round(2), d64_73=(1e4 * per.d64_73).round(2), largest_bin=(1e4 * per.largest_bin).round(2)).drop(columns="start").to_string(index=False), "\n(differences in units of 1e-4)")


def with_blind(template_file, trees, out):
    t = pq.read_table(template_file).to_pandas()
    b = pd.read_parquet(trees, columns=["time", "blind_lo_pred", "blind_hi_pred"]).drop_duplicates("time").set_index("time")
    for c in ("blind_lo_pred", "blind_hi_pred"):
        new = b[c].reindex(t.time.to_numpy()).to_numpy()
        print(f"{c}: {int(np.isfinite(new).sum())} of {len(t)} s from the trees, {int((new != t[c].to_numpy()).sum())} values change")
        t[c] = new.astype(t[c].dtype)
    t.to_parquet(out, index=False)


def restrict(file, other, out):
    t = pq.read_table(file)
    keep = np.isin(t.column("time").to_numpy(), pq.read_table(other, columns=["time"]).column("time").to_numpy())
    pq.write_table(t.filter(pa.array(keep)), out)
    print(f"{out}: {int(keep.sum())} of {len(keep)} s")


def cards(run, reference, out):
    a, c = (json.loads((Path(d) / "scorecard.json").read_text())["metrics"] for d in (run, reference))
    rows, missed = {}, []
    for k in sorted(set(a) | set(c)):
        x, y = a.get(k, {}), c.get(k, {})
        va, vc = x.get("value"), y.get("value")
        r = {"run": va, "reference": vc, "se_run": x.get("se"), "se_reference": y.get("se"), "n": [x.get("n"), y.get("n")], "same_observations": x.get("observations") == y.get("observations")}
        if va is None and vc is None:
            r["ok"] = True
        elif va is None or vc is None or not (np.isfinite(va) and np.isfinite(vc)):
            r["ok"] = va is not None and vc is not None and not np.isfinite(va) and not np.isfinite(vc)
        else:
            r["difference"], r["tolerance"] = va - vc, max(0.005, 0.005 * abs(vc))
            r["ok"] = abs(r["difference"]) <= r["tolerance"]
        r["ok"] = bool(r["ok"] and r["n"][0] == r["n"][1])
        rows[k] = r
        if not r["ok"]:
            missed.append(k)
    res = {"metrics": len(rows), "with_a_value": sum(r["run"] is not None for r in rows.values()), "missed": missed, "other_observations": [k for k, r in rows.items() if not r["same_observations"]],
           "largest_difference_over_tolerance": max((abs(r["difference"]) / r["tolerance"] for r in rows.values() if "difference" in r), default=None), "pass": not missed, "rows": rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    for k in missed:
        r = rows[k]
        print(f"  {k:50s} {r['run']} against {r['reference']} (tolerance {r.get('tolerance')}, n {r['n']})")


def main():
    what, args = sys.argv[1], sys.argv[2:]
    if what == "template":
        first = float(args[args.index("--from") + 1]) if "--from" in args else None
        template(args[0], args[1], args[2], first)
    elif what == "inputs":
        inputs(*args[:4])
    elif what == "predictions":
        predictions(*args[:3])
    elif what == "with-blind":
        with_blind(*args[:3])
    elif what == "restrict":
        restrict(*args[:3])
    elif what == "cards":
        cards(*args[:3])
    else:
        raise SystemExit(__doc__)


main()
