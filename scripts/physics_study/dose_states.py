"""Activation states from the measured dose: the particle monitor of the continuous housekeeping (10 s steps, all
day, 2019 on; scripts/server/housekeeping_day.py) folded with exponential decays.

    python -I scripts/physics_study/dose_states.py <dir of daily parquet files> <last mission second> <out.npz>

The dose rate is the summed rate of the three counters (counts per second). It is put on a grid of 60 s; a grid
step without data (a missing day, a gap) gets the mean rate of the days around, so that the long states stay right,
and the share of each state that rests on measured steps is kept (``known``): a short state right after a gap is
not to be used. A state is the dose rate averaged with the weight exp(-age / tau), in counts per second, so every
state of a constant dose rate equals that rate. They start at the mean of the first 30 days.
Nothing but the particle monitor and the clock is read: no detector counts, no observation.
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import lfilter

STEP = 60.0
# mean lives in hours: I-128, I-121, I-123, I-124, I-126 (half-life 12.9 d), I-125 (59.4 d), and one of a year
TAU_H = {"0.6h": 0.601, "3h": 3.06, "19h": 19.07, "6d": 144.6, "19d": 12.93 * 24 / np.log(2), "86d": 59.4 * 24 / np.log(2), "1y": 365.25 * 24}


def main():
    src, last, out = Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3])
    t, pm, n = [], [], []
    for p in sorted(src.glob("*.parquet")):
        d = pq.read_table(p, columns=["t", "pm0", "pm1", "pm2", "pm_n"]).to_pandas()
        if d.t.iloc[0] > last:
            break
        t.append(d.t.to_numpy(float))
        pm.append((d.pm0 + d.pm1 + d.pm2).to_numpy(float))
        n.append(d.pm_n.to_numpy(float))
    t, pm, n = np.concatenate(t), np.concatenate(pm), np.concatenate(n)
    ok = np.isfinite(pm) & (n > 0) & (t <= last)
    t, pm, n = t[ok], pm[ok], n[ok]
    t0 = np.floor(t.min() / STEP) * STEP
    i = ((t - t0) // STEP).astype(int)
    size = i.max() + 1
    counts, seconds = np.bincount(i, pm, size), np.bincount(i, n, size)
    known = seconds > 0
    rate = np.where(known, counts / np.clip(seconds, 1, None), np.nan)
    # steps without data: the mean of the measured steps within three days on either side
    day = int(86400 / STEP)
    c = np.concatenate([[0.0], np.cumsum(np.where(known, rate, 0.0))])
    k = np.concatenate([[0.0], np.cumsum(known.astype(float))])
    lo, hi = np.clip(np.arange(size) - 3 * day, 0, size), np.clip(np.arange(size) + 3 * day, 0, size)
    around = (c[hi] - c[lo]) / np.clip(k[hi] - k[lo], 1, None)
    far = (k[hi] - k[lo]) == 0
    if far.any():                                            # a gap longer than six days: the mean of all
        around[far] = np.nanmean(rate)
    dose = np.where(known, rate, around)
    grid = t0 + STEP * (np.arange(size) + 1)                 # the end of every step
    states, share = {}, {}
    start = dose[:30 * day].mean()
    for name, hours in TAU_H.items():
        a = np.exp(-STEP / (hours * 3600.0))
        zi = np.array([a * start])
        states[name] = lfilter([1 - a], [1, -a], dose, zi=zi)[0]
        share[name] = lfilter([1 - a], [1, -a], known.astype(float), zi=np.array([a]))[0]
    daily = np.array([dose[j:j + day].mean() for j in range(0, size - day + 1, day)])
    print(f"{known.sum()} of {size} steps of {STEP:.0f} s measured ({100 * known.mean():.1f}%), days {t0 / 86400:.0f} to {grid[-1] / 86400:.0f} of the mission")
    print("mean dose rate (counts/s, three counters) by year from the first step:", " ".join("%.1f" % daily[j:j + 365].mean() for j in range(0, len(daily), 365)))
    np.savez(out, time=grid, dose=dose.astype(np.float32), known=known, names=np.array(list(TAU_H)), tau_h=np.array(list(TAU_H.values())),
             **{"s_" + k: v.astype(np.float32) for k, v in states.items()}, **{"k_" + k: v.astype(np.float32) for k, v in share.items()})
    print("written", out)


if __name__ == "__main__":
    main()
