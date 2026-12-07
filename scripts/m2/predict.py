"""Predictions of the structured model in the layout of the pipeline (calibrations, products, scorecard).

    python -I scripts/m2/predict.py <template predictions.parquet> <cache dir, made with --all> <out.parquet> --model <model.pt>
    python -I scripts/m2/predict.py <template predictions.parquet> <cache dir, made with --all> <out.parquet> --folds <fits dir> <tag prefix>
  option --neighbours <days>: every observation is multiplied, bin by bin, by observed / predicted of the blank-sky
         observations near in time (neighbour_factors of neubach.models.structured; the sums per observation are the
         per_observation.parquet next to the model.pt used, and for cross-predictions the observations of the fold
         of the target are not used). --neighbours-before: only earlier observations.
         --neighbours-nearest <days>: none nearer than this (default 0.5); --neighbours-shape: the factor leaves the
         level unchanged; --neighbours-robust: median over the neighbours (neighbour_factors, experiment 0019).
  option --state <cut, mission seconds>: with --model, every observation that starts after the cut of the fit is multiplied
         bin by bin by the residual state (state_factors of neubach.models.structured, experiment 0026): what the blank
         sky taken after the cut and at least 5 days before the observation says the fit gets wrong. Observations before
         the cut are left as they are. --state-shape: the level component is not applied; --state-delay <days>.
         --state-sums <parquet of state_sums.py>: one state for the good time and one for the seconds the default
         product adds to it, each measured on the sums of its own seconds and applied to the seconds of its kind (a
         row of the template with mask_good takes the first); without it the sums are the per_observation.parquet
         of the fit (good time only) and one state is applied to every second (experiment 0026).
  option --csi-step <npz of csi_step.py>: an observation whose nine CsI bands are all off their expectation in the same
         direction by more than the threshold (the CsI in another instrumental state: the campaign of 2024-08-29) is
         predicted with every CsI rate divided by one scale, that of the total rate (csi_step_scale of
         neubach.models.structured, experiment 0027). For fits made without --csi-scale; the observations it acts on
         are printed.
  option --csi-fill <parquet of csi_fill.py>: the seconds in which a box of detectors delivered no CsI events take the CsI
         inputs of that file (the silent box completed from the others, experiment 0029) in place of those of the
         cache; every other second is predicted as without it. Not together with --csi-step.
  option --rows <parquet of single_rows.py>: the seconds of that file (exposures in which a box delivered every event
         twice, with the second copies removed) take from it every input of the model it holds, in place of those of
         the cache, and every column of the template it holds (observed counts, monitors, the prediction of the
         blind detector); every other second is as without it. Not together with --csi-fill or --csi-step.
         --rows may be given several times, for files that hold different seconds (0042: the seconds of saa_rows.py,
         whose SAA timers were counted again, next to those of single_rows.py); they are applied in the order given.
  option --edge: seconds below the elevations of the fit are predicted at their edge (neubach.models.structured.Saved.rate)

The template is a file of per-second predictions of the trees for the same seconds (cross-predictions of retrain.py,
forward predictions of forward.py, predictions of source observations of apply_source.py). Its rows and all its
columns are kept, and the predicted counts of the science detectors (p_##) are replaced by those of the structured
model: rate of neubach.models.structured times the live time. The blind detector keeps the prediction of the trees
(the structured model does not describe it; the products use it only for the flag "blind detector off its prediction").
Rows before the first second of the cache are dropped (no dose states before 2019-07): the output then holds fewer
observations than the template. Seconds with a missing input or state get NaN, as the ratio trees of 0008 gave
where the monitor was missing.

Seeds: next to a fit <fits>/<tag>/model.pt, fits of the same data with other seeds in <fits>/<tag>_s<seed>/ are found by
themselves, and the prediction is the mean of the rates of all of them (the fit of one seed has a randomness of its own:
docs/experiments/0023-csi-step.md).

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
    meta = pd.read_parquet(cache / "meta.parquet")
    flags = [c for c in ("box_fault", "box_doubled", "csi_filled", "short_state") if c in meta]          # a cache of the input table (input_table.py)
    meta = meta[["time", "live", "obsid", "mask_wide"] + flags]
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
    days = float(sys.argv[sys.argv.index("--neighbours") + 1]) if "--neighbours" in sys.argv else None
    state_cut = float(sys.argv[sys.argv.index("--state") + 1]) if "--state" in sys.argv and "--folds" not in sys.argv else None
    if days or state_cut:
        info = file.read(columns=["obsid"]).to_pandas()
        info["obsid"], info["time"], info["fold"] = info.obsid.astype(str), keys.time.to_numpy(), which
        obs_fold = info.groupby("obsid").fold.first()
        obs_code, obs_names = pd.factorize(info.obsid)
        obs_start = info.groupby("obsid").time.min().reindex(obs_names).to_numpy(float)
    step = None
    if "--csi-step" in sys.argv:
        z = np.load(sys.argv[sys.argv.index("--csi-step") + 1])
        step, fired = M2.csi_step_scale(x, feats, meta.obsid.to_numpy(), z["coef"], meta.mask_wide.to_numpy(bool), float(z["threshold"]))
        here = set(meta.obsid.astype(str).to_numpy()[np.unique(row[found])])
        acts = {o: s for o, s in fired.items() if o in here}
        print(f"   CsI step (threshold {float(z['threshold'])}): acts on {len(acts)} of {len(here)} observations"
              + "".join(f"; {o} scale {np.exp(s):.3f}" for o, s in acts.items()), flush=True)
    fills, swaps = [], []
    given = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a in ("--rows", "--csi-fill")]
    if given and (step is not None or ("--csi-fill" in sys.argv and "--rows" in sys.argv)):
        raise SystemExit("--csi-fill, --rows and --csi-step replace inputs of the same kind: give one of them")
    for one in given:
        fill, swap = None, None
        table = pd.read_parquet(one).drop_duplicates("time").reset_index(drop=True)
        columns = [c for c in table.columns if c in feats]
        if "--rows" in sys.argv:                           # the columns of the template these seconds bring with them
            swap = (pd.Index(table.time.to_numpy()), table, [c for c in table.columns if c in file.schema_arrow.names and c not in ("time", "exp_id", "obsid", *P)])
        at = pd.Index(meta.time.to_numpy()).get_indexer(table.time.to_numpy())
        where = np.full(len(meta), -1)
        where[at[at >= 0]] = np.flatnonzero(at >= 0)
        fill = (where, [feats.index(c) for c in columns], table[columns].to_numpy(np.float32))
        mine = where[np.unique(row[found])] >= 0
        if swap:                                           # a cache made from the repaired table holds these inputs already
            held, put = np.asarray(x[np.flatnonzero(where >= 0)][:, fill[1]]), fill[2][where[where >= 0]]
            alike = ((held == put) | (np.isnan(held) & np.isnan(put))).all(axis=1)
            print(f"   rows: the cache holds the inputs of the file in {int(alike.sum())} of {len(alike)} s", flush=True)
        print(f"   {'rows' if swap else 'CsI fill'} {one}: {len(columns)} inputs of {int(mine.sum())} s replaced ({table.obsid[where[np.unique(row[found])][mine]].nunique()} observations)"
              + (f"; {len(swap[2])} columns of the template with them" if swap else ""), flush=True)
        fills.append(fill)
        if swap:
            swaps.append(swap)
    for k, path in models.items():
        t = np.flatnonzero(found & (which == k))
        r = row[t]
        order = np.argsort(r)                                                         # the cache is read in its own order
        paths = [Path(path)] + sorted(Path(path).parent.parent.glob(Path(path).parent.name + "_s*/model.pt"))      # the same fit with other seeds
        xr = x[r[order]]
        for fill in fills:
            hit = fill[0][r[order]]
            if (hit >= 0).any():
                xr = np.array(xr)
                xr[np.ix_(np.flatnonzero(hit >= 0), fill[1])] = fill[2][hit[hit >= 0]]
        rate = 0.0
        for one in paths:
            saved = M2.Saved(one)
            log_s = None if step is None else step[r[order]]
            if saved.csi_coef is not None and step is not None:
                raise SystemExit(f"{one} was fitted with --csi-scale: --csi-step is for fits that saw the CsI rates as they are")
            if saved.csi_coef is not None:           # the CsI scale of every observation, from its own usable seconds (0022)
                log_s = M2.csi_log_scale(x, feats, meta.obsid.to_numpy(), saved.csi_coef, meta.mask_wide.to_numpy(bool), saved.csi_threshold)[r[order]]
            rate = rate + saved.rate(xr, feats, states[r[order]], edge="--edge" in sys.argv, log_scale=log_s) / len(paths)
        pred[place[t[order]]] = rate * live[r[order], None]
        if days or state_cut:
            per = pd.read_parquet(Path(path).parent / "per_observation.parquet")
            S_ = [c.replace("p_", "s_") for c in P]
            for one in paths[1:]:                          # the neighbours as the mean of the seeds predicts them
                per[P] = per[P] + pd.read_parquet(one.parent / "per_observation.parquet")[P].reindex(per.index)
            per[P] = per[P] / len(paths)
            per = per[per.live > 1000]
        if state_cut:
            mine = np.unique(obs_code[t])
            after = obs_start[mine] >= state_cut
            kw = dict(delay=float(sys.argv[sys.argv.index("--state-delay") + 1]) if "--state-delay" in sys.argv else 5.0, level="--state-shape" not in sys.argv)
            if "--state-sums" in sys.argv:                 # one state per kind of second
                sums = pd.read_parquet(sys.argv[sys.argv.index("--state-sums") + 1])
                sums = sums[sums.live > 1000]
                good_row = file.read(columns=["mask_good"]).column(0).to_numpy(zero_copy_only=False).astype(bool)[t]
                for name, m in (("good", good_row), ("added", ~good_row)):
                    e = sums[sums.set == name]
                    fac = np.ones((len(obs_names), D.N_SPEC))
                    fac[mine] = M2.state_factors(e.start.to_numpy(float), e[S_].to_numpy(float), e[P].to_numpy(float), state_cut, obs_start[mine], **kw)
                    pred[place[t[m]]] *= fac[obs_code[t[m]]].astype(np.float32)
                    print(f"   residual state from {state_cut:.0f}, {name} time ({len(e)} observations measure it): {int((fac[mine] != 1).any(1).sum())} of {int(after.sum())} observations after "
                          f"the cut corrected; factor at 26-100 keV {fac[mine][:, :21].mean(1).min():.3f} to {fac[mine][:, :21].mean(1).max():.3f}", flush=True)
            else:
                fac = np.ones((len(obs_names), D.N_SPEC))
                fac[mine] = M2.state_factors(per.start.to_numpy(float), per[S_].to_numpy(float), per[P].to_numpy(float), state_cut, obs_start[mine], **kw)
                pred[place[t]] *= fac[obs_code[t]].astype(np.float32)
                print(f"   residual state from {state_cut:.0f}: {int((fac[mine] != 1).any(1).sum())} of {int(after.sum())} observations after the cut corrected; factor at 26-100 keV "
                      f"{fac[mine][:, :21].mean(1).min():.3f} to {fac[mine][:, :21].mean(1).max():.3f}", flush=True)
        if days:
            usable = ~per.index.isin(obs_fold.index[obs_fold == k]) if "--folds" in sys.argv else np.ones(len(per), bool)
            mine = np.unique(obs_code[t])
            fac = np.ones((len(obs_names), D.N_SPEC))
            fac[mine] = M2.neighbour_factors(per.start.to_numpy(float), per[S_].to_numpy(float), per[P].to_numpy(float), np.asarray(usable), obs_start[mine],
                                             days=days, before="--neighbours-before" in sys.argv, shape_only="--neighbours-shape" in sys.argv,
                                             robust="--neighbours-robust" in sys.argv,
                                             nearest=float(sys.argv[sys.argv.index("--neighbours-nearest") + 1]) if "--neighbours-nearest" in sys.argv else 0.5)
            pred[place[t]] *= fac[obs_code[t]].astype(np.float32)
            print(f"   neighbours within {days:.0f} d: {int((fac[mine] != 1).any(1).sum())} of {len(mine)} observations corrected; factor at 26-100 keV "
                  f"{fac[mine][:, :21].mean(1).min():.3f} to {fac[mine][:, :21].mean(1).max():.3f}", flush=True)
        print(f"{path}: {len(t)} s, mean of {len(paths)} fit(s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, a = None, 0
    for batch in file.iter_batches(batch_size=BATCH):
        m = found[a:a + len(batch)]
        b = pa.Table.from_batches([batch]).filter(pa.array(m))
        q = pred[place[a:a + len(batch)][m]]
        for i, c in enumerate(P):
            j = b.schema.get_field_index(c)
            b = b.set_column(j, b.schema.field(j), pa.array(q[:, i]).cast(b.schema.field(j).type))
        for swap in swaps:
            at = swap[0].get_indexer(b.column("time").to_numpy())
            if (at >= 0).any():
                for c in swap[2]:
                    j = b.schema.get_field_index(c)
                    v = b.column(j).to_numpy(zero_copy_only=False).copy()
                    new = swap[1][c].to_numpy()[at[at >= 0]]
                    v[at >= 0] = (np.rint(new) if v.dtype.kind in "iu" else new).astype(v.dtype)
                    b = b.set_column(j, b.schema.field(j), pa.array(v).cast(b.schema.field(j).type))
        for c in flags:                                    # per second, for the products: what to leave out and what was repaired
            v = meta[c].to_numpy()[row[a:a + len(batch)][m]]
            b = b.set_column(b.schema.get_field_index(c), c, pa.array(v)) if c in b.schema.names else b.append_column(c, pa.array(v))
        writer = writer or pq.ParquetWriter(out, b.schema)
        writer.write_table(b)
        a += len(batch)
    writer.close()
    obs = file.read(columns=["obsid"]).column(0).to_pandas().astype(str)
    print(f"{out}: {int(found.sum())} of {len(keys)} s, {obs[found].nunique()} of {obs.nunique()} observations; "
          f"{int((~np.isfinite(pred[:, 0])).sum())} s without a prediction", flush=True)


if __name__ == "__main__":
    main()
