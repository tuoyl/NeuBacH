"""The input table of the unified model: a table of seconds with the two repairs of the detector boxes built in.

    python -I scripts/m2/input_table.py <csi_gain.parquet> <box_shares.parquet> <table.parquet> <models_live with the trees of the blind detector>
                                       <out dir> <reduced dir> [<reduced dir> ...] [--wide <wide_band.parquet>] [--check 12] [--no-table]

The table of a tree root was built by load_exposure as it was (docs/backlog.md, items 3 and 6). Two states of the
boxes of six detectors make its counts or monitors wrong, and load_exposure now repairs both:
  - a box delivers its NaI events but no CsI events (seven exposures, 2022-11 to 2024-08): the CsI monitors are
    completed from the boxes that work, by the shares of the exposures before (<box_shares.parquet>, box_shares.py);
  - a box delivers every event twice (four exposures, 2024-07-25 to 2024-08-13): the second copies are removed from
    everything that is counted from events.
Here every exposure of the reduced directories is searched for such seconds (from its event rates alone); the ones
that have them are read again with both repairs (load_exposure(shares, single=True)) and their rows replace those of
the table. Every row gets the flags csi_silent, csi_filled, box_doubled, box_dead, box_odd and box_fault (seconds to
leave out of fits and products: neubach.data.dataset.load_exposure). The result is what build_table(shares, single)
gives, but for the rounding of running sums (1e-12 relative) in the seconds of a repaired exposure that no repair
reaches, which keep the values of the table; that is checked, not assumed: the exposures read again must equal the table in every second and column that a
repair does not touch, and --check exposures without any such second are read again and must equal it throughout.

Written to <out dir> (must not exist):
  table.parquet      the table with the repaired rows and the flags (not with --no-table)
  rows.parquet       per second that changes: time, exp_id, obsid, the flags and every column that differs anywhere,
                     with blind_lo, blind_hi and blind_lo_pred, blind_hi_pred (the trees of the blind detector on the
                     repaired inputs, times its live time). predict.py --rows puts the observed counts of these
                     seconds into a file of predictions made before the repairs (the template of a tree root).
  flags.parquet      time, exp_id and the flags of every second of every exposure searched
  wide_band.parquet  with --wide: that file with the w_## of the doubled seconds counted once
Printed: every exposure with such seconds and what changed, the checks, the flags summed over the table.
"""
import json
import sys
from pathlib import Path

import h5py
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.data import frames as FR

WIDE = list(D.WIDE_DET)
KEYS = ["time", "exp_id", "obsid"]
FLAGS = ["csi_silent", "csi_filled", "box_doubled", "box_dead", "box_odd", "box_fault"]


def scan(path: Path) -> dict:
    """The flags of an exposure from its event rates alone (as load_exposure sets them where nothing is repaired)."""
    with h5py.File(path) as f:
        time = f["time"][:]
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        events = f["rates/all"][:]
        csi = f["rates/csi_all" if "csi_all" in f["rates"] else "rates/csi"][:]
        kinds = [f[f"rates/{k}"][:] for k in ("event_type1",) if k in f["rates"]]
        exp_id = f.attrs["exp_id"]
    doubled = D.doubled_boxes([events, csi] + kinds, on)
    silent = D.csi_silent_boxes(csi, events.astype(float) - csi, on)
    dead, odd = D.box_dead(events, on), D.box_odd(events, on)
    flags = pd.DataFrame({"time": time, "csi_silent": silent.any(axis=1), "csi_filled": False, "box_doubled": doubled.sum(axis=1),
                          "box_dead": dead, "box_odd": odd, "box_fault": dead | odd})
    return {"exp_id": str(exp_id), "path": path, "repair": bool(doubled.any() or silent.any()), "doubled": doubled, "flags": flags}


ROUNDING = 1e-12        # relative: a running sum carries the rounding of a changed second through the rest of the exposure (4e-16 seen)


def same(a: pd.DataFrame, b: pd.DataFrame, columns, rounding: float = 0.0) -> np.ndarray:
    """[row, column]: equal (with ``rounding``: but for that relative difference), or both not a number."""
    x, y = a[columns].to_numpy(float), b[columns].to_numpy(float)
    with np.errstate(invalid="ignore"):
        return (x == y) | (np.isnan(x) & np.isnan(y)) | (np.abs(x - y) <= rounding * np.maximum(np.abs(x), np.abs(y)))


def wide_counts(path: Path, doubled: np.ndarray) -> np.ndarray:
    """w_## of wide_band.py, the copies removed."""
    with h5py.File(path) as f:
        nai = D.halve_doubled(f["counts/nai"][:], doubled)
    c = nai[:, WIDE, :].sum(axis=1, dtype=np.int64)
    cum = np.concatenate([np.zeros((len(c), 1), np.int64), np.cumsum(c, axis=1)], axis=1)
    return np.diff(cum[:, D.SPEC_EDGES], axis=1)


def table_rows(table: Path, keys: pd.DataFrame, exp_id: str, columns) -> pd.DataFrame:
    """The rows the table holds of an exposure, by time (the table keeps one row per second: where two exposures
    overlap, the earlier one)."""
    return FR.read(table, ["time"] + [c for c in columns if c != "time"], rows=(keys.exp_id == exp_id).to_numpy()).set_index("time")


def main():
    args = sys.argv[1:]
    wide, check, write_table = None, 12, "--no-table" not in args
    if "--wide" in args:
        wide = Path(args[args.index("--wide") + 1])
        del args[args.index("--wide"):args.index("--wide") + 2]
    if "--check" in args:
        check = int(args[args.index("--check") + 1])
        del args[args.index("--check"):args.index("--check") + 2]
    args = [a for a in args if a != "--no-table"]
    gain, shares, table, models, out = pd.read_parquet(args[0]), pd.read_parquet(args[1]), Path(args[2]), Path(args[3]), Path(args[4])
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = json.load(open(models / "features.json"))
    trees = {band: lgb.Booster(model_file=str(models / f"blind_{band}.txt")) for band in ("lo", "hi")}
    file = pq.ParquetFile(table)
    in_table = [c for c in file.schema_arrow.names]
    keys = FR.read(table, ["time", "exp_id"])
    keys["exp_id"] = keys.exp_id.astype(str)
    have = set(keys.exp_id.unique())

    scans = [scan(p) for root in map(Path, args[5:]) for p in sorted(root.glob("*/*_he.h5"))]
    scans = [s for s in scans if s["exp_id"] in have]
    print(f"{len(scans)} exposures of the table searched ({len(have) - len(scans)} of the table not found in the directories); "
          f"{sum(s['repair'] for s in scans)} with a silent box or events delivered twice", flush=True)
    if len(scans) != len(have):
        raise SystemExit("exposures of the table are missing in the reduced directories")

    # the exposures to repair: read as they were and with both repairs
    parts, wides, union, numeric = [], [], {}, None
    for s in (s for s in scans if s["repair"]):
        p = s["path"]
        plain, fixed = D.load_exposure(p, gain), D.load_exposure(p, gain, shares, single=True)
        numeric = [c for c in plain.columns if c not in KEYS and c not in FLAGS]
        differ = ~same(plain, fixed, numeric, ROUNDING)        # the rows kept as they are stay those of the table, to the last bit
        columns = [c for c, d in zip(numeric, differ.any(axis=0)) if d]
        changed = differ.any(axis=1)
        union |= dict.fromkeys(columns)
        s["flags"] = fixed[["time"] + FLAGS].copy()
        # as it was, the exposure must be what the table holds: then the repaired rows are the only difference
        shared = [c for c in numeric if c in in_table]
        old = table_rows(table, keys, s["exp_id"], shared)
        mine = plain.set_index("time").reindex(old.index)
        bad = ~same(mine, old, shared)
        if bad.any():
            raise SystemExit(f"{s['exp_id']}: read as it was it differs from the table in {int(bad.any(axis=1).sum())} s, columns {[c for c, b in zip(shared, bad.any(axis=0)) if b][:8]}")
        part = fixed.loc[changed].reset_index(drop=True)
        # the blind detector: its sums over the bands, and its trees on the inputs of the table with the changed ones replaced
        rows = table_rows(table, keys, s["exp_id"], meta["blind"] + ["live_blind"]).reindex(part.time.to_numpy())
        for c in meta["blind"]:
            rows[c] = part[c].to_numpy()
        for band, bins in meta["bands"].items():
            part[f"blind_{band}"] = fixed.loc[changed, [f"sb_{i:02d}" for i in bins]].to_numpy(np.int64).sum(axis=1)
            part[f"blind_{band}_pred"] = np.exp(trees[band].predict(rows[meta["blind"]], raw_score=True) + np.log(rows.live_blind.to_numpy(float)))
        parts.append(part)
        n, filled = fixed.box_doubled.to_numpy(), fixed.csi_filled.to_numpy()
        all_on, good, usable = fixed.all_on.to_numpy(), fixed.mask_good.to_numpy(), fixed.mask_wide.to_numpy()
        what = []
        if filled.any():
            ratio = np.nanmedian(fixed.self_csi_s32.to_numpy()[filled & all_on] / plain.self_csi_s32.to_numpy()[filled & all_on])
            what.append(f"CsI completed in {int(filled.sum())} s ({int((filled & usable).sum())} usable, {int((filled & good).sum())} good), total CsI rate x {ratio:.3f}")
        if (n > 0).any():
            ratio = fixed.loc[n > 0, "s_00":"s_38"].to_numpy().sum() / plain.loc[n > 0, "s_00":"s_38"].to_numpy().sum()
            what.append(f"events twice in {int((n > 0).sum())} s ({int(((n > 0) & usable).sum())} usable, {int(((n > 0) & good).sum())} good; one box {int((n == 1).sum())}, "
                        f"two {int((n == 2).sum())}, three {int((n == 3).sum())} s), science counts of these seconds x {ratio:.3f}")
        print(f"   {s['exp_id']}: " + "; ".join(what) + f"; {int(changed.sum())} rows and {len(columns)} columns change; left out as faulty {int(fixed.box_fault.sum())} s "
              f"({int((fixed.box_fault & usable).sum())} usable); equal to the table in the {len(old)} s it holds, as it was", flush=True)
        if wide is not None and (n > 0).any():
            w = pd.DataFrame(wide_counts(p, s["doubled"])[n > 0], columns=[f"w_{i:02d}" for i in range(D.N_SPEC)])
            w.insert(0, "exp_id", s["exp_id"])
            w.insert(0, "time", fixed.time.to_numpy()[n > 0])
            wides.append(w)
    if not parts:
        raise SystemExit("nothing to repair")

    # exposures without such seconds: read again, they must be the table
    rest = [s for s in scans if not s["repair"]]
    for s in [rest[i] for i in np.unique(np.linspace(0, len(rest) - 1, min(check, len(rest))).astype(int))] if check else []:
        again = D.load_exposure(s["path"], gain, shares, single=True)
        shared = [c for c in numeric if c in in_table]
        old = table_rows(table, keys, s["exp_id"], shared)
        bad = ~same(again.set_index("time").reindex(old.index), old, shared)
        flags_same = (again[["time"] + FLAGS].reset_index(drop=True) == s["flags"].reset_index(drop=True)).all().all()
        print(f"   check {s['exp_id']}: {len(old)} s, {len(shared)} columns, {int(bad.any(axis=1).sum())} s differ; flags as searched: {bool(flags_same)}", flush=True)
        if bad.any() or not flags_same:
            raise SystemExit(f"{s['exp_id']} has no second to repair and is not what the table holds")

    out.mkdir(parents=True)
    blind = [f"blind_{band}{end}" for band in meta["bands"] for end in ("", "_pred")]
    t = pd.concat(parts, ignore_index=True)[KEYS + FLAGS + [c for c in numeric if c in union and c not in blind] + blind]
    t.to_parquet(out / "rows.parquet", index=False)
    print(f"{out / 'rows.parquet'}: {len(t)} s of {t.exp_id.nunique()} exposures ({t.obsid.nunique()} observations); {int((t.box_doubled > 0).sum())} with events twice, "
          f"{int(t.csi_filled.sum())} with the CsI completed; {len(union)} columns", flush=True)
    flags = pd.concat([s["flags"].assign(exp_id=s["exp_id"]) for s in scans], ignore_index=True)[["time", "exp_id"] + FLAGS]
    flags.to_parquet(out / "flags.parquet", index=False)

    if write_table:
        by_exp = {s["exp_id"]: s["flags"].set_index("time") for s in scans}
        fixed_rows = {e: d.set_index("time") for e, d in t.groupby("exp_id")}
        replace = [c for c in union if c in in_table]
        # a count that a repair leaves fractional (the completed CsI total) makes its column a float one
        to_float = [c for c in replace if pa.types.is_integer(file.schema_arrow.field(c).type) and not np.allclose(t[c].to_numpy(float), np.rint(t[c].to_numpy(float)))]
        writer, done, totals, schema = None, 0, pd.Series(0, index=FLAGS), None
        for g in range(file.metadata.num_row_groups):
            df = file.read_row_group(g).to_pandas()
            for c in to_float:
                df[c] = df[c].astype(float)
            new = {c: np.zeros(len(df), int if c == "box_doubled" else bool) for c in FLAGS}
            time = df.time.to_numpy()
            for exp_id, idx in df.groupby(df.exp_id.astype(str)).indices.items():
                f_ = by_exp[exp_id].reindex(time[idx])
                if f_.box_dead.isna().any():
                    raise SystemExit(f"{exp_id}: seconds of the table that the exposure does not hold")
                for c in FLAGS:
                    new[c][idx] = f_[c].to_numpy(new[c].dtype)
                if exp_id in fixed_rows:
                    r = fixed_rows[exp_id]
                    at = r.index.get_indexer(time[idx])
                    for c in replace:
                        v = df[c].to_numpy().copy()
                        v[idx[at >= 0]] = r[c].to_numpy()[at[at >= 0]].astype(v.dtype)
                        df[c] = v
                    done += int((at >= 0).sum())
            df = pd.concat([df.drop(columns=[c for c in FLAGS if c in df]), pd.DataFrame(new, index=df.index)], axis=1)
            for c in FLAGS:
                totals[c] += int(np.asarray(new[c]).astype(bool).sum())
            b = pa.Table.from_pandas(df, preserve_index=False) if schema is None else pa.Table.from_pandas(df, schema=schema, preserve_index=False)
            schema = schema or b.schema
            writer = writer or pq.ParquetWriter(out / "table.parquet", schema)
            writer.write_table(b)
        writer.close()
        print(f"{out / 'table.parquet'}: {file.metadata.num_rows} s, {done} of them replaced ({len(replace)} columns; made float: {to_float}); "
              + "; ".join(f"{c} {int(v)} s" for c, v in totals.items()), flush=True)

    if wide is not None:
        w = pd.concat(wides, ignore_index=True).set_index(["time", "exp_id"])
        wf, writer, done = pq.ParquetFile(wide), None, 0
        for g in range(wf.metadata.num_row_groups):
            df = wf.read_row_group(g).to_pandas()
            at = w.index.get_indexer(pd.MultiIndex.from_frame(df[["time", "exp_id"]]))
            if (at >= 0).any():
                for c in w.columns:
                    v = df[c].to_numpy().copy()
                    v[at >= 0] = w[c].to_numpy()[at[at >= 0]].astype(v.dtype)
                    df[c] = v
                done += int((at >= 0).sum())
            b = pa.Table.from_pandas(df, schema=wf.schema_arrow, preserve_index=False)
            writer = writer or pq.ParquetWriter(out / "wide_band.parquet", b.schema)
            writer.write_table(b)
        writer.close()
        print(f"{out / 'wide_band.parquet'}: {done} of {len(w)} doubled seconds replaced")


if __name__ == "__main__":
    main()
