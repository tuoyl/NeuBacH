"""Emulation before a card: trees fitted on top of the structured model (its rate in the offset of the Poisson
fit), on every fourth second before the cut, scored per observation after it like fit.py.

    python -I scripts/m2/emulate_trees_on_model.py <cache dir, --all> <model.pt> <out.json> [--plain] [--step 4] [--geo]

The trees see all 69 inputs and correct what the structured model misses inside the range of the training; outside
it they stay at the last correction they learned and the prediction follows the structured model. --geo: the trees see only position and pointing
(inputs that stay in their range when the orbit decays; the altitude is left out). --plain: the
same trees without the model in the offset (the reference on the same rows). Blocks of five observations: block
% 9 == 5 stops the training, block % 9 == 2 before the cut is held out and scored as "held out".
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import baseline as B
from neubach.models import structured as M2

CUT, QUARTER = 347155200.0, 7889400.0
N = D.N_SPEC
kev = D.pi_to_kev(D.SPEC_EDGES)
centre = 0.5 * (kev[:-1] + kev[1:])


def score(counts, pred, rows):
    res = counts[rows].sum(0) / pred[rows].sum(0) - 1
    f = counts[rows].sum(1) / pred[rows].sum(1)
    chi = ((counts[rows] - pred[rows]) ** 2 / np.clip(pred[rows], 1, None)).sum(1)
    chi_f = ((counts[rows] - pred[rows] * f[:, None]) ** 2 / np.clip(pred[rows] * f[:, None], 1, None)).sum(1)
    return {"n": int(rows.sum()), "level": float(res[centre < 100].mean()), "rms": float(np.std(res)), "chi2": float(np.median(chi)),
            "chi2_level_free": float(np.median(chi_f)), "level_scatter": float(np.std(f)), "residual": res.tolist()}


def main():
    cache, path, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    plain = "--plain" in sys.argv
    step = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 4
    feats = json.load(open(cache / "names.json"))["features"]
    meta = pd.read_parquet(cache / "meta.parquet")
    x, st, y = np.load(cache / "x.npy", mmap_mode="r"), np.load(cache / "states.npy", mmap_mode="r"), np.load(cache / "y.npy", mmap_mode="r")
    use = np.flatnonzero(meta.mask_wide.to_numpy(bool) & (meta.live.to_numpy() > 0))
    meta = meta.iloc[use].reset_index(drop=True)
    x, y, live = np.asarray(x[use]), np.asarray(y[use]), meta.live.to_numpy(float)
    rate = M2.Saved(path).rate(x, feats, np.asarray(st[use])).astype(np.float64)
    ok = np.isfinite(rate).all(1)
    first = meta.groupby("obsid").time.min().sort_values()
    blk = meta.obsid.map(pd.Series(np.arange(len(first)) // 5, index=first.index)).to_numpy()
    start = meta.obsid.map(first).to_numpy()
    before = (start < CUT) & ok
    valid, held = before & (blk % 9 == 5), before & (blk % 9 == 2)
    train = before & ~valid & ~held & (np.arange(len(meta)) % step == 0)
    tr, va = np.flatnonzero(train), np.flatnonzero(valid & (np.arange(len(meta)) % step == 0))
    print(f"train {len(tr)} s, validation {len(va)} s, held out {int(held.sum())} s, after the cut {int((start >= CUT).sum())} s", flush=True)
    cols = [feats.index(n) for n in M2.GEO] if "--geo" in sys.argv else list(range(len(feats)))
    xt = x[:, cols]
    ds = lgb.Dataset(xt[tr], feature_name=[feats[j] for j in cols], free_raw_data=False)
    dv = lgb.Dataset(xt[va], reference=ds, free_raw_data=False)
    pred, trees = np.zeros((len(meta), N)), []
    for i in range(N):
        off = np.log(np.clip(live, 1e-6, None)) + (0.0 if plain else np.log(np.clip(rate[:, i], 1e-9, None)))
        if plain:
            off = off + np.log(y[tr, i].sum() / live[tr].sum())
        ds.set_label(y[tr, i].astype(float)); ds.set_init_score(off[tr])
        dv.set_label(y[va, i].astype(float)); dv.set_init_score(off[va])
        b = lgb.train({**B.LGB_PARAMS, "seed": 0, "num_threads": 16}, ds, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
        pred[:, i] = np.exp(b.predict(xt, raw_score=True, num_iteration=b.best_iteration) + off)
        trees.append(int(b.best_iteration))
        print(f"  bin {i}: {trees[-1]} trees", flush=True)
    good = meta.mask_good.to_numpy(bool) & ok
    result = {"trees": trees, "scores": {}}
    for name, p in (("trees" if plain else "trees on the model", pred), ("model alone", rate * live[:, None])):
        frame = pd.DataFrame(np.column_stack([y[good], p[good]]))
        frame["obsid"], frame["live"] = meta.obsid.to_numpy()[good], live[good]
        per = frame.groupby("obsid", sort=False).sum()
        per = per[per.live > 1000]
        s0 = first.reindex(per.index).to_numpy()
        c, q = per[list(range(N))].to_numpy(float), per[list(range(N, 2 * N))].to_numpy(float)
        groups = {"held out": np.isin(per.index, meta.obsid[held].unique()), "near": (s0 >= CUT) & (s0 < CUT + 3 * QUARTER), "far": s0 >= CUT + 3 * QUARTER,
                  "last": s0 >= CUT + 7 * QUARTER}
        for g, rows in groups.items():
            v = result["scores"].setdefault(g, {})[name] = score(c, q, rows)
            print(f"{g:9s} {name:20s} n {v['n']:3d}  level {100 * v['level']:+6.2f}%, profile rms {100 * v['rms']:5.2f}%; chi2 median {v['chi2']:7.0f}, level free {v['chi2_level_free']:7.0f}; "
                  f"scatter of the level {100 * v['level_scatter']:.2f}%", flush=True)
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
