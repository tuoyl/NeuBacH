"""The seconds of the exposures in which a box of detectors delivered every event twice, with the second copies removed.

    python -I scripts/m2/single_rows.py <csi_gain.parquet> <table.parquet> <models_live with the trees of the blind detector>
                                        <out dir> <reduced dir> [<reduced dir> ...] [--wide <wide_band.parquet>]

Between 2024-07-25 and 2024-08-13 four exposures hold stretches in which every event of one, two or all three boxes
of six detectors appears twice (docs/backlog.md, item 3: every count of every detector is even, the CsI spectra hold
no odd entry, the live time is as usual). The observed counts are then up to twice the true ones and the monitors the
model reads (CsI, veto-tagged, short pulses, the blind detector) with them. Here the exposures are searched for such
seconds (doubled_boxes of neubach.data.dataset, by parity alone) and each one that has them is read twice
(load_exposure as it is, and with single=True): the rows that differ are written as they are without the copies.

Written to <out dir> (must not exist):
  rows.parquet        per second that changes: time, exp_id, obsid, box_doubled and every column of load_exposure that
                      differs anywhere (observed counts s_##, sb_##, monitors and their running means), with
                      blind_lo, blind_hi (sums of sb_## over the bands of features.json) and blind_lo_pred,
                      blind_hi_pred (the trees of the blind detector on the inputs of the table with the changed ones
                      replaced, times its live time). predict.py --rows puts them in place.
  wide_band.parquet   with --wide: that file with the w_## of these seconds counted without the copies
                      (scripts/cross_year/wide_band.py).
Printed: every exposure with doubled seconds, how many (with all detectors on, in the good time, by number of boxes).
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

WIDE = [2, 9]
KEYS = ["time", "exp_id", "obsid"]


def doubled_of(path: Path) -> np.ndarray:
    with h5py.File(path) as f:
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        counters = [f["rates/all"][:], f["rates/csi_all" if "csi_all" in f["rates"] else "rates/csi"][:]]
        counters += [f[f"rates/{k}"][:] for k in ("event_type1",) if k in f["rates"]]
    return D.doubled_boxes(counters, on)


def wide_counts(path: Path, doubled: np.ndarray) -> np.ndarray:
    """w_## of wide_band.py, the copies removed."""
    with h5py.File(path) as f:
        nai = D.halve_doubled(f["counts/nai"][:], doubled)
    c = nai[:, WIDE, :].sum(axis=1, dtype=np.int64)
    cum = np.concatenate([np.zeros((len(c), 1), np.int64), np.cumsum(c, axis=1)], axis=1)
    return np.diff(cum[:, D.SPEC_EDGES], axis=1)


def main():
    args = sys.argv[1:]
    wide = None
    if "--wide" in args:
        wide = Path(args[args.index("--wide") + 1])
        del args[args.index("--wide"):args.index("--wide") + 2]
    gain, table, models, out = pd.read_parquet(args[0]), Path(args[1]), Path(args[2]), Path(args[3])
    if out.exists():
        raise SystemExit(f"{out} exists")
    meta = json.load(open(models / "features.json"))
    trees = {band: lgb.Booster(model_file=str(models / f"blind_{band}.txt")) for band in ("lo", "hi")}
    keys = FR.read(table, ["time", "exp_id"])
    parts, wides, union = [], [], {}
    for root in map(Path, args[4:]):
        files = sorted(root.glob("*/*_he.h5"))
        hit = 0
        for p in files:
            doubled = doubled_of(p)
            if not doubled.any():
                continue
            hit += 1
            plain, fixed = D.load_exposure(p, gain), D.load_exposure(p, gain, single=True)
            assert (fixed.box_doubled.to_numpy() == doubled.sum(axis=1)).all()
            numeric = [c for c in plain.columns if c not in KEYS]
            a, b = plain[numeric].to_numpy(float), fixed[numeric].to_numpy(float)
            differ = ~((a == b) | (np.isnan(a) & np.isnan(b)))
            columns = [c for c, d in zip(numeric, differ.any(axis=0)) if d]
            changed = differ.any(axis=1)
            union |= dict.fromkeys(columns)                 # one set of columns for every exposure: a box more may be doubled in the next
            part = fixed.loc[changed].reset_index(drop=True)
            # the blind detector: its sums over the bands, and its trees on the inputs of the table with the changed ones replaced
            rows = FR.read(table, ["time"] + meta["blind"] + ["live_blind"], rows=(keys.exp_id == part.exp_id.iloc[0]).to_numpy())
            rows = rows.drop_duplicates("time").set_index("time").reindex(part.time.to_numpy())
            if rows[meta["blind"][0]].isna().all():
                raise SystemExit(f"{part.exp_id.iloc[0]}: not in {table}")
            for c in meta["blind"]:
                if c in part:
                    rows[c] = part[c].to_numpy()
            for band, bins in meta["bands"].items():
                sb = fixed.loc[changed, [f"sb_{i:02d}" for i in bins]].to_numpy(np.int64).sum(axis=1)
                part[f"blind_{band}"] = sb
                part[f"blind_{band}_pred"] = np.exp(trees[band].predict(rows[meta["blind"]], raw_score=True) + np.log(rows.live_blind.to_numpy(float)))
            parts.append(part)
            all_on, good = fixed.all_on.to_numpy(), fixed.mask_good.to_numpy()
            n = doubled.sum(axis=1)
            print(f"   {part.exp_id.iloc[0]}: doubled in {int((n > 0).sum())} s ({int(((n > 0) & all_on).sum())} with all detectors on, {int(((n > 0) & good).sum())} in the good time; "
                  f"one box {int((n == 1).sum())}, two {int((n == 2).sum())}, three {int((n == 3).sum())} s); {int(changed.sum())} rows and {len(columns)} columns change; "
                  f"science counts of the doubled seconds x {fixed.loc[n > 0, 's_00':'s_38'].to_numpy().sum() / plain.loc[n > 0, 's_00':'s_38'].to_numpy().sum():.3f}", flush=True)
            if wide is not None:
                w = pd.DataFrame(wide_counts(p, doubled)[n > 0], columns=[f"w_{i:02d}" for i in range(D.N_SPEC)])
                w.insert(0, "exp_id", part.exp_id.iloc[0])
                w.insert(0, "time", fixed.time.to_numpy()[n > 0])
                wides.append(w)
        print(f"{root}: {len(files)} exposures, {hit} with a box that delivers every event twice", flush=True)
    if not parts:
        raise SystemExit("nothing to rewrite")
    out.mkdir(parents=True)
    blind = [f"blind_{band}{end}" for band in meta["bands"] for end in ("", "_pred")]
    t = pd.concat(parts, ignore_index=True)[KEYS + ["box_doubled"] + [c for c in parts[0].columns if c in union and c not in blind] + blind]
    t.to_parquet(out / "rows.parquet", index=False)
    print(f"{out / 'rows.parquet'}: {len(t)} s of {t.exp_id.nunique()} exposures ({t.obsid.nunique()} observations), {int((t.box_doubled > 0).sum())} of them doubled")
    if wide is not None:
        w = pd.concat(wides, ignore_index=True).set_index(["time", "exp_id"])
        file, writer, done = pq.ParquetFile(wide), None, 0
        for g in range(file.metadata.num_row_groups):
            df = file.read_row_group(g).to_pandas()
            at = w.index.get_indexer(pd.MultiIndex.from_frame(df[["time", "exp_id"]]))
            if (at >= 0).any():
                for c in w.columns:
                    v = df[c].to_numpy().copy()
                    v[at >= 0] = w[c].to_numpy()[at[at >= 0]].astype(v.dtype)
                    df[c] = v
                done += int((at >= 0).sum())
            b = pa.Table.from_pandas(df, schema=file.schema_arrow, preserve_index=False)
            writer = writer or pq.ParquetWriter(out / "wide_band.parquet", b.schema)
            writer.write_table(b)
        writer.close()
        print(f"{out / 'wide_band.parquet'}: {done} of {len(w)} doubled seconds replaced")


if __name__ == "__main__":
    main()
