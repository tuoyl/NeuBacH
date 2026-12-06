"""The dose history before the measured housekeeping (launch to 2018-12) corrected month by month from the activation it
left in the blank sky (experiment 0037).

Before 2019 the dose is the map on the modelled orbit (dose_states.py --before), not a measurement; against the measured
housekeeping of 2019-2020 that map is off by about 8% over 10 days. The states are linear in the dose, so a relative
error delta_j of the dose of month j changes the predicted rate of bin i at time t by

    delta_j * sum_k w_ki a_k^(j)(t),      a_k^(j): state k of the dose of month j alone, w: the activation weights of a fit

and the delta_j follow from the residual of fits made with the uncorrected history by weighted least squares (Poisson
variance plus 0.5% of the prediction, Gaussian prior on delta). A dose error belongs to the time, not to the observation:
the delta of fold K use only observations of the other folds (their cross-predicted residuals and the weights of the fits
that left K out), so the states of an observation never rest on its own counts; "all" uses every observation.

    python -I scripts/m2/dose_scale.py infer <states.npz> <blank cache> <fits dir> <fold table> <out.json> [--prior 0.08] [--seeds "1 2 3"]
    python -I scripts/m2/dose_scale.py apply <out.json> <states.npz> <cache in> <cache out> all
    python -I scripts/m2/dose_scale.py apply <out.json> <states.npz> <cache in> <cache out> cv <fold table>

apply writes a copy of a cache (other files linked) whose states hold the corrected history: with "all" the delta of all
observations, with "cv" for every observation the delta of its own fold (observations in no fold: those of all).
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import lfilter

EPOCH = 1325376000.0          # mission second 0 as unix time (2012-01-01)
LAST_MONTH = 23               # months count from 2017-01; 23 is 2018-12, the last month without the housekeeping
OLD = 266262359.0             # 2020-06: observations after it see nothing of the dose before 2019
BANDS = {"26-100": slice(0, 21), "35-50": slice(3, 8), "64-73": slice(13, 16), "73-102": slice(16, 21), "102-154": slice(21, 30)}


def months(grid):
    date = pd.to_datetime(grid + EPOCH, unit="s")
    return np.asarray((date.year - 2017) * 12 + date.month - 1)


def folds(path):
    f = pq.read_table(path, columns=["obsid", "fold"]).to_pandas().drop_duplicates()
    return pd.Series(f.fold.to_numpy(), index=f.obsid.astype(str))


def state_of(dose, tau_h):
    a = np.exp(-60.0 / (tau_h * 3600.0))
    return lfilter([1 - a], [1, -a], dose)


def infer(argv):
    import torch
    z, cache, fits, table, out = np.load(argv[0]), Path(argv[1]), Path(argv[2]), argv[3], Path(argv[4])
    prior = float(argv[argv.index("--prior") + 1]) if "--prior" in argv else 0.08
    seeds = argv[argv.index("--seeds") + 1].split() if "--seeds" in argv else []
    tags = [""] + [f"_s{s}" for s in seeds]
    grid, dose, known, tau_h = z["time"], z["dose"].astype(float), z["known"], z["tau_h"]
    month = months(grid)
    wins = [int(m) for m in np.unique(month[~known]) if m <= LAST_MONTH]
    fold = folds(table)

    def weights(name):                                                   # [state, bin], counts per second per unit of state
        w = []
        for t in tags:
            s = torch.load(fits / f"{name}{t}" / "model.pt", weights_only=False)
            w.append(torch.nn.functional.softplus(s["state"]["w"]).cpu().numpy() / np.asarray(s["state_mu"], float)[:, None])
        return np.mean(w, axis=0)

    parts = []
    for k in range(3):                                                   # cross-predicted counts, mean over the seeds
        per = [pd.read_parquet(fits / f"fold_{k}{t}" / "per_observation.parquet") for t in tags]
        p = per[0].copy()
        pc = [c for c in p.columns if not c.startswith("s_") and c not in ("live", "start")]
        p[pc] = np.mean([q[pc].to_numpy(float) for q in per], axis=0)
        parts.append(p[fold.reindex(p.index).to_numpy() == k])
    p = pd.concat(parts)
    p = p[(p.live > 1000) & (p.start < OLD)]
    sc = [c for c in p.columns if c.startswith("s_")]
    pc = [c for c in p.columns if c not in sc and c not in ("live", "start")]
    assert len(sc) == len(pc) == 39
    cnt, prd, live = p[sc].to_numpy(float), p[pc].to_numpy(float), p.live.to_numpy()[:, None]
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "obsid", "mask_good"])
    t = meta[meta.mask_good].groupby("obsid").time.mean().reindex(p.index).to_numpy()
    it = np.clip(np.searchsorted(grid, t), 0, len(grid) - 1)
    part = np.zeros((len(p), len(tau_h), len(wins)))                     # state k of the dose of month j at the observation
    for j, m in enumerate(wins):
        dj = np.where((month == m) & ~known, dose, 0.0)
        for k, th in enumerate(tau_h):
            part[:, k, j] = state_of(dj, th)[it]
    r, var = (cnt - prd) / live, cnt / live ** 2 + (0.005 * prd / live) ** 2
    fo = fold.reindex(p.index).to_numpy()

    def solve(rows, w):
        x = np.einsum("nkj,ki->nij", part[rows], w)
        a = (x / np.sqrt(var[rows])[:, :, None]).reshape(-1, len(wins))
        b = (r[rows] / np.sqrt(var[rows])).reshape(-1)
        h = a.T @ a + np.eye(len(wins)) / prior ** 2
        return np.linalg.solve(h, a.T @ b), np.sqrt(np.diag(np.linalg.inv(h)))

    delta, held = {}, prd.copy()
    for k in range(3):
        w = weights(f"fold_{k}")
        delta[str(k)], _ = solve(fo != k, w)
        held[fo == k] = prd[fo == k] + np.einsum("nkj,ki,j->ni", part[fo == k], w, delta[str(k)]) * live[fo == k]
    w = weights("all")
    delta["all"], err = solve(np.ones(len(p), bool), w)
    fitted = prd + np.einsum("nkj,ki,j->ni", part, w, delta["all"]) * live
    early = p.start.to_numpy() < (pd.Timestamp("2019-01-01").timestamp() - EPOCH)
    check = {}
    for name, b in BANDS.items():
        res = [100 * (cnt[:, b].sum(1) / q[:, b].sum(1) - 1) for q in (prd, held, fitted)]
        check[name] = {"before_2019": [float(np.std(x[early])) for x in res], "to_2020-06": [float(np.std(x)) for x in res]}
    label = ["%d-%02d" % (2017 + m // 12, m % 12 + 1) for m in wins]
    json.dump({"months": wins, "label": label, "prior": prior, "seeds": seeds, "states": str(argv[0]), "fits": str(fits),
               "delta": {k: [float(x) for x in v] for k, v in delta.items()}, "error_all": [float(x) for x in err],
               "observations": int(len(p)), "scatter_percent_uncorrected_heldout_fitted": check}, open(out, "w"), indent=1)
    print(f"{len(p)} observations before 2020-06, {len(wins)} months, prior sd {prior}")
    print("month      all     +-    fold 0  fold 1  fold 2")
    for j, m in enumerate(label):
        print(f"  {m}  {delta['all'][j]:+.3f}  {err[j]:.3f}   " + "  ".join("%+.3f" % delta[str(k)][j] for k in range(3)))
    print("scatter of the residual per observation (%): uncorrected -> delta of the other folds (held out) -> delta of all (fitted)")
    for name, c in check.items():
        print(f"  {name:8s} before 2019: %.3f -> %.3f -> %.3f     to 2020-06: %.3f -> %.3f -> %.3f" % (*c["before_2019"], *c["to_2020-06"]))


def apply(argv):
    d, z, src, out, which = json.load(open(argv[0])), np.load(argv[1]), Path(argv[2]), Path(argv[3]), argv[4]
    grid, dose, known, tau_h = z["time"], z["dose"].astype(float), z["known"], z["tau_h"]
    month = months(grid)
    names = json.load(open(src / "names.json"))
    assert list(names["states"]) == [str(n) for n in z["names"]], (names["states"], z["names"])
    meta = pd.read_parquet(src / "meta.parquet", columns=["time", "obsid"])
    i = np.clip(np.searchsorted(grid, meta.time.to_numpy(float)), 0, len(grid) - 1)
    old = np.load(src / "states.npy", mmap_mode="r")
    same = float(np.nanmax(np.abs(z["s_" + names["states"][-1]][i] - old[:, -1]) / np.maximum(old[:, -1], 1e-6)))
    # the cache attaches the states by interpolation, the check is at the nearest grid step
    assert same < 2e-3, f"the states of the cache are not those of {argv[1]}: {same}"

    def extra(key):                                                      # what the corrected dose adds to every state, on the grid
        scale = np.zeros(len(grid))
        for m, v in zip(d["months"], d["delta"][key]):
            scale[(month == m) & ~known] = v
        return np.stack([state_of(dose * scale, th) for th in tau_h], axis=1).astype(np.float32)

    out.mkdir(parents=True, exist_ok=False)
    new = np.lib.format.open_memmap(out / "states.npy", "w+", np.float32, old.shape)
    new[:] = old
    if which == "all":
        new[:] += extra("all")[i]
    else:
        fold = folds(argv[5]).reindex(meta.obsid.astype(str)).to_numpy()
        for key, rows in [("all", np.isnan(fold))] + [(str(k), fold == k) for k in range(3)]:
            rows = np.flatnonzero(rows)
            new[rows] = np.asarray(old[rows]) + extra(key)[i[rows]]
            print(f"  delta of {key}: {len(rows)} rows")
    new.flush()
    for f in ("x.npy", "y.npy", "meta.parquet", "names.json"):
        try:
            os.link(src / f, out / f)
        except OSError:
            shutil.copyfile(src / f, out / f)
    json.dump({"dose_scale": str(argv[0]), "which": which, "source": str(src)}, open(out / "dose_scale.json", "w"), indent=1)
    change = np.abs(np.asarray(new[::997]) / np.maximum(np.asarray(old[::997]), 1e-6) - 1)
    print("written", out, "; largest relative change of a state (every 997th row):", " ".join("%s %.3f" % (n, c) for n, c in zip(names["states"], np.nanmax(change, axis=0))))


if __name__ == "__main__":
    {"infer": infer, "apply": apply}[sys.argv[1]](sys.argv[2:])
