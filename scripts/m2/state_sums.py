"""Counts and predictions of every blank-sky observation summed over two sets of seconds, for the residual state.

    python -I scripts/m2/state_sums.py <fits dir>/all/model.pt <cache dir of the blank sky, made with --all> <table.parquet> <out.parquet> [--edge] [--csi-step <npz>]

The residual state (state_factors of neubach.models.structured; predict.py --state) is what the blank sky taken after
the cut says the fit gets wrong. What it gets wrong is not the same everywhere (docs/experiments/0026-residual-state.md,
docs/backlog.md): in the official good time the far quarters are 1% over-predicted, in the time the default product
adds to it (orbits through the SAA, low rigidity) 0.2%, and the distribution over the bins differs as well. A state
measured in the good time and applied to all seconds over-corrects the added time. So the sums are kept apart:

    set "good":  the good time of the fit (mask_good, usable for the fit), as per_observation.parquet of fit.py
    set "added": the seconds neubach.products.exposure.usable adds to the good time

and predict.py --state-sums measures one state in each and applies it to the seconds of that kind.
The predictions are those predict.py makes with the same options: the mean of the seeds of the fit (<tag>_s*), --edge,
--csi-step (an observation in the other CsI state enters the state as it is predicted, not 15% off).
The table gives what exposure.usable needs and the cache does not hold (shield rate, rigidity, times from and to the
SAA): the training table of the tree root that covers the cache (e.g. D:/NeuBacH/y17_25r/table.parquet).
Written: one row per observation and set with start (first usable second of the observation), live, s_##, p_##.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import structured as M2
from neubach.products import exposure as X

S = [f"s_{i:02d}" for i in range(D.N_SPEC)]
P = [f"p_{i:02d}" for i in range(D.N_SPEC)]


def main():
    model, cache, table, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    if out.exists():
        raise SystemExit(f"{out} exists")
    names = json.load(open(cache / "names.json"))
    if names.get("rows") != "all":
        raise SystemExit(f"{cache} holds the usable time only: make it with cache.py --all")
    feats = names["features"]
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "live", "obsid", "mask_good", "mask_wide"])
    x, states, y = (np.load(cache / f, mmap_mode="r") for f in ("x.npy", "states.npy", "y.npy"))
    extra = pd.read_parquet(table, columns=["time", "veto", "cor", "t_saa", "tn_saa"]).drop_duplicates("time").set_index("time")
    frame = meta.join(extra.reindex(meta.time.to_numpy()).reset_index(drop=True))
    known = frame.veto.notna().to_numpy()
    usable = np.zeros(len(frame), bool)
    usable[known] = X.usable(frame[known])
    live = meta.live.to_numpy(np.float64)
    good = meta.mask_good.to_numpy(bool) & meta.mask_wide.to_numpy(bool) & (live > 0)          # the good time as fit.py sums it
    added = usable & ~meta.mask_good.to_numpy(bool) & (live > 0)
    rows = np.flatnonzero(good | added)
    step = None
    if "--csi-step" in sys.argv:
        z = np.load(sys.argv[sys.argv.index("--csi-step") + 1])
        step, fired = M2.csi_step_scale(x, feats, meta.obsid.to_numpy(), z["coef"], meta.mask_wide.to_numpy(bool), float(z["threshold"]))
        print(f"CsI step: acts on {len(fired)} observations" + "".join(f"; {o} scale {np.exp(s):.3f}" for o, s in fired.items()), flush=True)
    paths = [model] + sorted(model.parent.parent.glob(model.parent.name + "_s*/model.pt"))
    saved = [M2.Saved(one) for one in paths]
    obsid, time = meta.obsid.astype(str).to_numpy(), meta.time.to_numpy(np.float64)
    agg = {c: "sum" for c in S + P + ["live"]}
    agg["start"] = "min"
    pieces = []
    for a in range(0, len(rows), 1 << 19):                   # in pieces: the cache is a memory map and the machine is small
        r = rows[a:a + (1 << 19)]
        xr, sr = np.asarray(x[r]), np.asarray(states[r])
        rate = sum(s.rate(xr, feats, sr, edge="--edge" in sys.argv, log_scale=None if step is None else step[r]) for s in saved) / len(saved)
        pred = rate.astype(np.float64) * live[r, None]
        ok = np.isfinite(pred).all(1)
        f = pd.DataFrame(np.column_stack([np.asarray(y[r], np.float64), pred])[ok], columns=S + P)
        f["obsid"], f["set"] = obsid[r][ok], np.where(good[r][ok], "good", "added")
        f["live"], f["start"] = live[r][ok], time[r][ok]
        pieces.append(f.groupby(["obsid", "set"], sort=False).agg(agg).reset_index())
    per = pd.concat(pieces, ignore_index=True).groupby(["obsid", "set"], sort=False).agg(agg).reset_index()
    per["start"] = per.groupby("obsid").start.transform("min")
    out.parent.mkdir(parents=True, exist_ok=True)
    per.sort_values(["start", "set"]).reset_index(drop=True).to_parquet(out, index=False)
    for name in ("good", "added"):
        e = per[per.set == name]
        c, p = e[S[:21]].to_numpy().sum(), e[P[:21]].to_numpy().sum()
        print(f"{name}: {len(e)} observations, {e.live.sum():.0f} s, {int((e.live > 1000).sum())} with more than 1000 s; observed / predicted at 26-100 keV {c / p:.4f}")
    print(f"{out}: mean of {len(paths)} fit(s); {int((~known[rows]).sum())} s of the cache are not in the table and count as not added")


if __name__ == "__main__":
    main()
