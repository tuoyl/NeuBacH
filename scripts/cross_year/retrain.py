"""Retraining with everything on disk: the models for new observations, and what their calibration needs.

    python scripts/cross_year/retrain.py <root with table.parquet> <new root> [folds (3)]

The saved models of <root>/models_live stop at a date; later data are predicted by extrapolation, which is
where the model is weakest (docs/plan.md 8.15, 8.20, 8.24). This script trains on all blank sky of the table:

  <new root>/models_live/     one model per spectral bin and two for the blind detector, as train_save.py,
                              trained on all observations (one block in nine only stops the training)
  <new root>/folds/fold_k.parquet
                              every observation predicted by models that have not seen it: the observations,
                              in order of time, are cut into blocks of five; block b belongs to fold b mod K
                              and is predicted by a fit on the other folds. Blocks, because observations less
                              than a day apart have correlated residuals (8.9)
  <new root>/cross_live/test_predictions.parquet, <new root>/predictions_any_elevation.parquet
                              the folds together (pointed seconds at any elevation): what tie_fit.py,
                              occult_fit.py, aperture_fit.py and product_reference.py calibrate on

A fold that is on disk is not fitted again. The calibration then runs on <new root> as on the old one:
product_reference.py, tie_fit.py, occult_fit.py, aperture_fit.py; apply_source.py predicts source observations.
"""

import json
import shutil
import sys
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import baseline as B
from neubach.models import spectrum as SP

BLOCK = 5
META = ["time", "exp_id", "obsid", "live", "live_blind", "blind_on", "mask_good", "mask_wide", "ang_dist", "elv", "cor", "t_saa", "tn_saa", "saa_flag"]
S, P, SB = ([f"{k}_{i:02d}" for i in range(D.N_SPEC)] for k in ("s", "p", "sb"))
log = lambda s="": print(s, flush=True)  # noqa: E731


PREDICT_ROWS = 2_000_000                 # rows per call of the prediction


def lean_table(path: Path, first: int | None = None, scratch: Path | None = None):
    """The table as the retraining needs it, in a fraction of the memory of reading it whole: the frame of the rows
    (META, the counts of the science detectors and of the blind one as int16, names as categories), the inputs
    [row, feature] as one float32 array, and their names. Every column is read on its own (the counts are 64-bit
    integers in the file). ``first``: only the first observations in time. ``scratch``: a file to hold the inputs
    (a memory map: they then take disk cache instead of memory; the values are the same)."""
    import warnings

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    feats = SP.features(pd.DataFrame(columns=pf.schema_arrow.names))
    df = pf.read(columns=META).to_pandas()
    rows = None
    if first:
        start = df.groupby("obsid")["time"].min().sort_values()
        rows = df["obsid"].isin(set(start.index[:first])).to_numpy()
        df = df[rows].reset_index(drop=True)
    for c in df.columns:
        if c in ("obsid", "exp_id"):
            df[c] = df[c].astype("category")
        elif df[c].dtype == np.float64 and c != "time":
            df[c] = df[c].astype(np.float32)
    column = lambda c: pf.read(columns=[c]).column(0).to_numpy() if rows is None else pf.read(columns=[c]).column(0).to_numpy()[rows]  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)          # 78 columns put in one by one
        for c in S + SB:
            col = column(c)
            if col.max() > np.iinfo(np.int16).max:
                raise OverflowError(c)
            df[c] = col.astype(np.int16)
    shape = (len(df), len(feats))
    x = np.empty(shape, np.float32) if scratch is None else np.lib.format.open_memmap(scratch, "w+", np.float32, shape)
    for j, f in enumerate(feats):
        x[:, j] = column(f)
    return df, x, feats


def blocks(df: pd.DataFrame) -> pd.Series:
    """Number of the block of ``BLOCK`` observations (in order of their start) every row belongs to."""
    start = df.groupby("obsid", observed=True)["time"].min().sort_values()
    return df["obsid"].map(dict(zip(start.index, np.arange(len(start)) // BLOCK))).astype(np.int64)


def fold_split(block: pd.Series, k: int, folds: int) -> pd.Series:
    """Fold ``k`` is the test set; of the other blocks, in order, every sixth stops the training."""
    b = block.to_numpy()
    rest = np.unique(b[b % folds != k])
    valid = set(rest[5::6].tolist())
    return pd.Series(np.where(b % folds == k, "test", np.where(np.isin(b, list(valid)), "valid", "train")), index=block.index)


def final_split(block: pd.Series) -> pd.Series:
    return pd.Series(np.where(block.to_numpy() % 9 == 5, "valid", "train"), index=block.index)


def fit_family(x, cols, names, use, split, expected, targets, rounds: int = 2000):
    """The fits of ``neubach.models.baseline.fit_band`` for targets that share rows, inputs and offset. The binned
    inputs of the training and of the validation rows are built once and every target is put on them as a label,
    instead of copying and binning the inputs for each of the 39 bins; the fits themselves are the same.
    ``cols``: columns of ``x`` (None: all), ``names`` their names, ``use`` the rows that may be fitted,
    ``expected`` the exposure whose logarithm is the offset, ``targets`` pairs of a name and the counts per row.
    Yields (name, booster, predicted counts of every row)."""
    import lightgbm as lgb

    sp = np.asarray(split)
    tr, va = np.flatnonzero(use & (sp == "train")), np.flatnonzero(use & (sp == "valid"))
    offset = np.log(np.clip(np.asarray(expected, float), 1e-6, None))
    part = (lambda r: np.asarray(x[r])) if cols is None else (lambda r: np.asarray(x[np.ix_(r, cols)]))
    train = lgb.Dataset(part(tr), init_score=offset[tr], feature_name=list(names), free_raw_data=True)
    valid = lgb.Dataset(part(va), init_score=offset[va], reference=train, free_raw_data=True)
    par = {**B.LGB_PARAMS, "seed": 0}
    for name, y in targets:
        y = np.asarray(y, float)
        train.set_label(y[tr])
        valid.set_label(y[va])
        booster = lgb.train(par, train, rounds, valid_sets=[valid], callbacks=[lgb.early_stopping(50, verbose=False)])
        raw = np.concatenate([booster.predict(np.asarray(x[a:a + PREDICT_ROWS]) if cols is None else np.asarray(x[a:a + PREDICT_ROWS][:, cols]), raw_score=True,
                                              num_iteration=booster.best_iteration) for a in range(0, len(x), PREDICT_ROWS)])
        yield name, booster, np.exp(raw + offset)


def fit_all(df, x, split, feats, no_blind, bands, save: Path | None, name: str, bins=None):
    """Science bins and the blind detector; returns predicted counts [row, bin] and the two blind predictions.
    ``bins``: only these science bins (for a check)."""
    pred = np.zeros((len(df), D.N_SPEC), np.float32)
    blind = {}
    wide = df.mask_wide.to_numpy()
    on = df.blind_on.to_numpy()
    live_b = np.where(on, df.live_blind.to_numpy(float), 0.0)
    cols = [feats.index(f) for f in no_blind]
    sums = [(band, df[[SB[i] for i in b]].to_numpy(np.int64).sum(axis=1)) for band, b in bands.items()]
    for band, booster, q in fit_family(x, cols, no_blind, wide & on, split, live_b, sums):
        blind[band] = q.astype(np.float32)
        if save is not None:
            booster.save_model(str(save / f"blind_{band}.txt"), num_iteration=booster.best_iteration)
    trees = []
    todo = range(D.N_SPEC) if bins is None else bins
    for i, booster, q in fit_family(x, None, feats, wide, split, df["live"].to_numpy(float), ((i, df[S[i]].to_numpy()) for i in todo)):
        pred[:, i] = q
        trees.append(int(booster.best_iteration))
        if save is not None:
            booster.save_model(str(save / f"s_{i:02d}.txt"), num_iteration=booster.best_iteration)
    sp = np.asarray(split)
    log(f"{name}: train {df.obsid[sp == 'train'].nunique()}, valid {df.obsid[sp == 'valid'].nunique()}, test {df.obsid[sp == 'test'].nunique()} observations; "
        f"trees per bin {min(trees)}-{max(trees)} (median {int(np.median(trees))})")
    return pred, blind


def check(root: Path, first: int, bins=(0, 20, 38)) -> None:
    """The fits of ``fit_family`` against those of ``fit_band`` on a frame, on the first observations of the table."""
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else None
    df, x, feats = lean_table(root / "table.parquet", first, scratch)
    no_blind = [f for f in feats if not f.startswith("blind_")]
    kev = D.pi_to_kev(D.SPEC_EDGES)
    bands = {"lo": np.flatnonzero(kev[1:] <= 102.5), "hi": np.flatnonzero(kev[:-1] >= 102.5)}
    split = fold_split(blocks(df), 0, 3)
    pred, blind = fit_all(df, x, split, feats, no_blind, bands, None, "one array", bins)
    frame = pd.concat([df, pd.DataFrame(x, columns=feats).drop(columns=[c for c in feats if c in df])], axis=1)
    on = frame.blind_on.to_numpy()
    live_b = np.where(on, frame.live_blind.to_numpy(float), 0.0)
    for band, b in bands.items():
        frame["t_blind"] = frame[[SB[i] for i in b]].to_numpy(np.int64).sum(axis=1)
        _, q = B.fit_band(frame, split, None, no_blind, target="t_blind", expected=live_b, rows=on)
        log(f"blind {band}: largest relative difference of the predictions {np.abs(blind[band] / q - 1).max():.2e}")
    for i in bins:
        booster, q = B.fit_band(frame, split, None, feats, target=S[i])
        log(f"bin {i}: {booster.best_iteration} trees; largest relative difference of the predictions {np.abs(pred[:, i] / q - 1).max():.2e}")


def main():
    if "--check" in sys.argv:                 # python retrain.py <root> --check <observations>
        return check(Path(sys.argv[1]), int(sys.argv[sys.argv.index("--check") + 1]))
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    folds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    (out / "folds").mkdir(parents=True, exist_ok=True)
    (out / "models_live").mkdir(exist_ok=True)
    (out / "cross_live").mkdir(exist_ok=True)
    t0 = clock.time()
    scratch = out / "inputs_float32.npy"                # the inputs as a memory map, removed at the end
    df, x, feats = lean_table(root / "table.parquet", scratch=scratch)
    no_blind = [f for f in feats if not f.startswith("blind_")]
    kev = D.pi_to_kev(D.SPEC_EDGES)
    bands = {"lo": np.flatnonzero(kev[1:] <= 102.5), "hi": np.flatnonzero(kev[:-1] >= 102.5)}
    block = blocks(df)
    log(f"{len(df)} s, {df.obsid.nunique()} observations in {int(block.max()) + 1} blocks, days {(df.time.min() - 172108800) / 86400:.0f} to {(df.time.max() - 172108800) / 86400:.0f} "
        f"since launch; read in {clock.time() - t0:.0f} s")
    pointed = ((df.ang_dist <= 0.04) & (df.live > 0)).to_numpy()
    for k in range(folds):
        path = out / "folds" / f"fold_{k}.parquet"
        if path.exists():
            log(f"fold {k}: on disk")
            continue
        split = fold_split(block, k, folds)
        pred, blind = fit_all(df, x, split, feats, no_blind, bands, None, f"fold {k}")
        rows = (split == "test").to_numpy() & pointed
        keep = df.loc[rows, META].copy()
        keep["obsid"], keep["exp_id"] = keep["obsid"].astype(str), keep["exp_id"].astype(str)
        parts = {"fold": np.full(int(rows.sum()), k)}
        for i in range(D.N_SPEC):
            parts[S[i]], parts[P[i]] = df.loc[rows, S[i]].to_numpy(np.int32), pred[rows, i]
        for band, bins in bands.items():
            parts[f"blind_{band}"], parts[f"blind_{band}_pred"] = df.loc[rows, [SB[i] for i in bins]].to_numpy(np.int64).sum(axis=1), blind[band][rows]
        for c in SB:
            parts[c] = df.loc[rows, c].to_numpy(np.int32)
        keep = pd.concat([keep.reset_index(drop=True), pd.DataFrame(parts)], axis=1)
        keep.to_parquet(path, index=False)
        log(f"fold {k}: {int(rows.sum())} pointed seconds written, {clock.time() - t0:.0f} s since the start")
    if not (out / "models_live" / f"s_{D.N_SPEC - 1:02d}.txt").exists():
        split = final_split(block)
        fit_all(df, x, split, feats, no_blind, bands, out / "models_live", "all observations")
        json.dump({"science": feats, "blind": no_blind, "bands": {k: [int(i) for i in v] for k, v in bands.items()}, "train_until": float(df.time.max()),
                   "trained_on": str(root / "table.parquet"), "folds": folds, "block": BLOCK}, open(out / "models_live" / "features.json", "w"), indent=1)
        log(f"models written, {clock.time() - t0:.0f} s since the start")
    del df, x
    scratch.unlink(missing_ok=True)
    # the folds together, in order of time, written a million rows at a time
    import pyarrow as pa
    import pyarrow.parquet as pq

    both = pa.concat_tables([pq.read_table(out / "folds" / f"fold_{k}.parquet") for k in range(folds)])
    order = np.argsort(both.column("time").to_numpy(), kind="stable")
    with pq.ParquetWriter(out / "predictions_any_elevation.parquet", both.schema) as writer:
        for a in range(0, len(order), 1_000_000):
            writer.write_table(both.take(order[a:a + 1_000_000]))
    del both, order
    shutil.copyfile(out / "predictions_any_elevation.parquet", out / "cross_live" / "test_predictions.parquet")
    lo = slice(0, 21)
    gd = pd.read_parquet(out / "predictions_any_elevation.parquet", columns=["obsid", "live", "mask_good"] + S[lo] + P[lo])
    gd = gd[gd.mask_good]
    per = pd.DataFrame({"o": gd[S[lo]].sum(axis=1), "p": gd[P[lo]].sum(axis=1), "obsid": gd.obsid, "live": gd.live}).groupby("obsid").sum()
    per = per[per.live >= 500]
    from neubach.eval.systematics import intrinsic_dispersion
    r = intrinsic_dispersion((per.o / per.p - 1).to_numpy(), (np.sqrt(per.o) / per.p).to_numpy())
    log(f"cross-predicted, good time, 26-100 keV, {len(per)} observations: bias {100 * r.bias:+.2f}%, error beyond counting noise {100 * r.sigma_sys:.2f}%")


if __name__ == "__main__":
    main()
