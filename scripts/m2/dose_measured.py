"""The dose history before the continuous housekeeping (launch to 2018-12) from the particle monitor of the per-exposure
level-1 files (scripts/server/pm_exposures.py, D:/NeuBacH/hk_1l): measured where an exposure covers the step, and the dose
map elsewhere with its strength re-measured in windows of time from the steps both have. No detector counts and no
residual of a model enter: this is a measurement, unlike the inference of dose_scale.py (0037).

    python -I scripts/m2/dose_measured.py check <states.npz> <dose_grid.npz> <hk_1l dir> [--days 10]
    python -I scripts/m2/dose_measured.py build <states.npz> <dose_grid.npz> <hk_1l dir> <out.npz> [--days 10]
    python -I scripts/m2/dose_measured.py apply <out.npz> <states.npz> <cache in> <cache out>

check: on 2019-01 to 2019-06, where the continuous housekeeping is the truth, the dose of windows of 10 days built the
same way (exposures + corrected map) against the truth, next to the map alone.
build: the 60 s grid of states.npz with ``dose_new`` for the steps before the housekeeping, and the strength per window.
apply: a copy of a cache (other files linked) whose states are those of the new dose: old + filter(new - old), the states
being linear in the dose.

Strength of a window: sum of the measured rate over sum of the map on the 10 s steps both have inside the box of the SAA,
if the map has at least MIN_HOT steps above HOT there; otherwise the value of the nearest window that has. Before the
first such window (the modelled orbit is out of phase before 2017-10-13: the exposures of those months cannot be compared
step by step) the map keeps the strength of the first FIRST windows that have one.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

HOT, MIN_HOT, FIRST = 300.0, 500, 8
ORBIT_OK = 182_390_400.0          # 2017-10-13: from here the modelled orbit agrees with the recorded positions
HK_FIRST = 220_924_800.0          # 2019-01-01


def load(states, grid_file, hk_dir, first=None, last=None):
    z, g = np.load(states), np.load(grid_file)
    t0, step = float(g["t0"]), float(g["step"])
    d = pd.concat([pd.read_parquet(f, columns=["t", "pm0", "pm1", "pm2", "pm_n"]) for f in sorted(Path(hk_dir).glob("2*.parquet"))])
    d = d[d.pm_n == 10]
    i = np.round((d.t.to_numpy() - t0) / step).astype(np.int64)
    ok = (i >= 0) & (i < len(g["model"]))
    return z, t0, step, g["model"].astype(float), i[ok], (d.pm0 + d.pm1 + d.pm2).to_numpy(float)[ok] / 10.0


def scale_of(z, t0, step, model):
    """Counts of the housekeeping per unit of the map: the factor dose_states.py --before put on the history."""
    grid, dose, known = z["time"], z["dose"].astype(float), z["known"]
    n = min(len(model) // 6, int((grid[-1] - t0) / 60.0))
    m60 = model[:n * 6].reshape(n, 6).mean(1)
    j = np.round((t0 + 60.0 * np.arange(n) - grid[0]) / 60.0).astype(int)
    ok = (j >= 0) & (j < len(grid))
    early = ok & ~known[np.clip(j, 0, len(grid) - 1)] & (t0 + 60.0 * np.arange(n) < HK_FIRST - 30 * 86400) & (m60 > 1.0)
    return float(np.median(dose[j[early]] / m60[early]))


def strength(t, meas, mod, days, lo, hi):
    """Per window of ``days`` from lo to hi: (centre, ratio, hot steps), ratio NaN where the map has too few hot steps."""
    w = ((t - lo) // (days * 86400.0)).astype(int)
    n = int(np.ceil((hi - lo) / (days * 86400.0)))
    hot = mod > HOT
    num, den, cnt = (np.bincount(w[hot], weights=x, minlength=n)[:n] for x in (meas[hot], mod[hot], np.ones(hot.sum())))
    ratio = np.where(cnt >= MIN_HOT, num / np.maximum(den, 1.0), np.nan)
    return lo + (np.arange(n) + 0.5) * days * 86400.0, ratio, cnt


def fill(centre, ratio):
    ok = np.isfinite(ratio)
    return np.interp(centre, centre[ok], ratio[ok])        # nearest value held at the ends, linear in between


def check(argv):
    days = float(argv[argv.index("--days") + 1]) if "--days" in argv else 10.0
    z, t0, step, model, i, meas = load(*argv[:3])
    k = scale_of(z, t0, step, model)
    grid, truth = z["time"], z["dose"].astype(float)
    t = t0 + step * i
    sel = (t >= HK_FIRST) & (t < HK_FIRST + 181 * 86400.0)
    centre, ratio, cnt = strength(t[sel], meas[sel], k * model[i[sel]], days, HK_FIRST, HK_FIRST + 181 * 86400.0)
    r = fill(centre, ratio)
    n = len(centre)
    # the 60 s grid of the half year: truth, map alone, map with the strength, and measured where covered
    j0 = int(round((HK_FIRST - grid[0]) / 60.0))
    m = int(n * days * 1440)
    gi = np.round((grid[j0:j0 + m] - t0) / step).astype(int)
    map60 = k * np.stack([model[gi + s] for s in range(6)]).mean(0)
    cov = np.zeros(len(model), bool)
    val = np.zeros(len(model))
    cov[i], val[i] = True, meas
    c60 = np.stack([cov[gi + s] for s in range(6)]).sum(0)
    v60 = np.stack([val[gi + s] for s in range(6)]).sum(0) / np.maximum(c60, 1)
    win = (np.arange(m) // int(days * 1440)).astype(int)
    new = np.where(c60 >= 3, v60, map60 * r[win])
    known = z["known"][j0:j0 + m]
    rows = []
    for w in range(n):
        a = (win == w) & known
        if a.sum() < 0.8 * days * 1440:
            continue
        rows.append((truth[j0:j0 + m][a].mean(), map60[a].mean(), (map60 * r[win])[a].mean(), new[a].mean(), ratio[w], cnt[w], (c60[a] >= 3).mean()))
    q = np.array(rows)
    print(f"scale of the map {k:.3f}; windows of {days:g} days with the housekeeping: {len(q)}; share of steps the exposures cover {q[:, 6].mean():.2f}")
    for name, col in (("map alone", 1), ("map x strength", 2), ("exposures + map x strength", 3)):
        e = q[:, col] / q[:, 0] - 1
        print(f"  {name:28s} dose of a window against the truth: mean {100 * e.mean():+.2f}%, sd {100 * e.std():.2f}%, largest {100 * np.abs(e).max():.1f}%")
    print("  strength per window: " + " ".join("%.2f" % x if np.isfinite(x) else "  - " for x in ratio))


def build(argv):
    days = float(argv[argv.index("--days") + 1]) if "--days" in argv else 10.0
    z, t0, step, model, i, meas = load(*argv[:3])
    out = argv[3]
    k = scale_of(z, t0, step, model)
    grid, dose, known = z["time"], z["dose"].astype(float), z["known"]
    t = t0 + step * i
    sel = (t >= ORBIT_OK) & (t < HK_FIRST)
    centre, ratio, cnt = strength(t[sel], meas[sel], k * model[i[sel]], days, ORBIT_OK, HK_FIRST)
    have = np.flatnonzero(np.isfinite(ratio))
    first = float(np.mean(ratio[have[:FIRST]]))
    r = fill(centre, ratio)
    early = (grid < HK_FIRST) & ~known
    gi = np.round((grid - t0) / step).astype(int)
    inside = early & (gi >= 0) & (gi + 5 < len(model))
    cov, val = np.zeros(len(model), bool), np.zeros(len(model))
    cov[i], val[i] = True, meas
    g = gi[inside]
    c60 = np.stack([cov[g + s] for s in range(6)]).sum(0)
    v60 = np.stack([val[g + s] for s in range(6)]).sum(0) / np.maximum(c60, 1)
    rr = np.where(grid[inside] < ORBIT_OK, first, np.interp(grid[inside], centre, r))
    new = dose.copy()
    # before ORBIT_OK a measured quiet step does not say where the passage really was: the map alone
    c60 = np.where(grid[inside] < ORBIT_OK, 0, c60)
    new[inside] = np.where(c60 >= 3, v60, dose[inside] * rr)
    np.savez(out, time=grid, dose_new=new.astype(np.float32), changed=inside, measured=np.isin(np.arange(len(grid)), np.flatnonzero(inside)[c60 >= 3]),
             window_centre=centre, window_strength=ratio, window_hot=cnt, first_strength=first, scale=k, days=days)
    mth = pd.to_datetime(grid[inside] + 1325376000.0, unit="s").to_period("M")
    tab = pd.DataFrame({"m": mth, "old": dose[inside], "new": new[inside], "meas": c60 >= 3}).groupby("m").agg(old=("old", "mean"), new=("new", "mean"), measured=("meas", "mean"))
    tab["change"] = tab.new / tab.old - 1
    print(f"scale of the map {k:.3f}; strength before 2017-10-13 held at {first:.3f} (mean of the first {FIRST} windows that have one)")
    print("strength per window of %g days from 2017-10-13: " % days + " ".join("%.2f" % x if np.isfinite(x) else "-" for x in ratio))
    print(tab.round(3).to_string())


def apply(argv):
    d, z, src, out = np.load(argv[0]), np.load(argv[1]), Path(argv[2]), Path(argv[3])
    grid, tau_h = z["time"], z["tau_h"]
    assert np.array_equal(grid, d["time"])
    diff = d["dose_new"].astype(float) - z["dose"].astype(float)
    names = json.load(open(src / "names.json"))
    assert list(names["states"]) == [str(n) for n in z["names"]]
    meta = pd.read_parquet(src / "meta.parquet", columns=["time"])
    i = np.clip(np.searchsorted(grid, meta.time.to_numpy(float)), 0, len(grid) - 1)
    old = np.load(src / "states.npy", mmap_mode="r")
    same = float(np.nanmax(np.abs(z["s_" + names["states"][-1]][i] - old[:, -1]) / np.maximum(old[:, -1], 1e-6)))
    assert same < 2e-3, f"the states of the cache are not those of {argv[1]}: {same}"
    extra = []
    for th in tau_h:
        a = np.exp(-60.0 / (th * 3600.0))
        extra.append(lfilter([1 - a], [1, -a], diff))
    extra = np.stack(extra, axis=1).astype(np.float32)
    out.mkdir(parents=True, exist_ok=False)
    new = np.lib.format.open_memmap(out / "states.npy", "w+", np.float32, old.shape)
    new[:] = np.asarray(old) + extra[i]
    new.flush()
    for f in ("x.npy", "y.npy", "meta.parquet", "names.json"):
        try:
            os.link(src / f, out / f)
        except OSError:
            shutil.copyfile(src / f, out / f)
    json.dump({"dose_measured": str(argv[0]), "source": str(src)}, open(out / "dose_measured.json", "w"), indent=1)
    change = np.abs(np.asarray(new[::997]) / np.maximum(np.asarray(old[::997]), 1e-6) - 1)
    print("written", out, "; largest relative change of a state (every 997th row):", " ".join("%s %.3f" % (n, c) for n, c in zip(names["states"], np.nanmax(change, axis=0))))


if __name__ == "__main__":
    {"check": check, "build": build, "apply": apply}[sys.argv[1]](sys.argv[2:])
