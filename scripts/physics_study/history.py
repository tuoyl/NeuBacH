"""Irradiation history of the days before every observation, reconstructed from the orbit and
a dose map, and the activation states with nuclear time constants."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

np.set_printoptions(linewidth=220, suppress=True, precision=3)
MU, RE, J2, WE = 398600.4418, 6378.137, 1.08263e-3, 7.2921159e-5
F = 1 / 298.257
HIST_DAYS, STEP = 8.0, 20.0
TAUS_H = {"0.6h": 0.6, "3h": 3.06, "20h": 19.0, "6d": 144.0}       # mean lives: I-128, I-121, I-123/Na-24, I-124


def unit(lat_geodetic, lon):
    lat = np.arctan((1 - F) ** 2 * np.tan(np.radians(lat_geodetic)))
    lon = np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def model(p, t):
    """Unit vector in the Earth-fixed frame of a circular orbit; p = (inclination, node longitude, argument of latitude, mean motion) at t = 0."""
    inc, om0, u0, n = p
    a = (MU / n ** 2) ** (1 / 3)
    omdot = -1.5 * J2 * (RE / a) ** 2 * n * np.cos(inc) - WE
    u, om = u0 + n * t, om0 + omdot * t
    return np.stack([np.cos(om) * np.cos(u) - np.sin(om) * np.sin(u) * np.cos(inc),
                     np.sin(om) * np.cos(u) + np.cos(om) * np.sin(u) * np.cos(inc),
                     np.sin(u) * np.sin(inc)], axis=-1)


def to_latlon(v):
    latc = np.arcsin(np.clip(v[..., 2], -1, 1))
    lat = np.degrees(np.arctan(np.tan(latc) / (1 - F) ** 2))
    return lat, np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def fit_orbit(t, lat, lon):
    r = unit(lat, lon)
    best = None
    inc0 = np.radians(min(max(np.abs(lat).max(), 42.0), 44.0))
    for sign in (1, -1):
        su = np.clip(r[0, 2] / np.sin(inc0), -1, 1)
        u0 = np.arcsin(su) if sign > 0 else np.pi - np.arcsin(su)
        om0 = np.arctan2(r[0, 1], r[0, 0]) - np.arctan2(np.sin(u0) * np.cos(inc0), np.cos(u0))
        for per in (5700.0, 5740.0, 5780.0):
            res = least_squares(lambda p: (model(p, t) - r).ravel(), [inc0, om0, u0, 2 * np.pi / per], x_scale=[1e-3, 1e-3, 1e-3, 1e-8])
            if best is None or res.cost < best.cost:
                best = res
    err = np.degrees(np.sqrt(((model(best.x, t) - r) ** 2).sum(1)))
    return best.x, err


if __name__ == "__main__":
    import lightgbm as lgb

    df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "obsid", "lat", "lon", "alt", "pm", "mask_wide"])
    df["lon"] = (df.lon + 180) % 360 - 180
    df = df[np.isfinite(df.lat) & np.isfinite(df.lon) & np.isfinite(df.pm)].sort_values("time").reset_index(drop=True)
    # dose map
    y = np.log1p(df.pm.to_numpy(float))
    booster = lgb.train(dict(objective="regression", learning_rate=0.1, num_leaves=255, min_data_in_leaf=40, verbose=-1), lgb.Dataset(df[["lat", "lon"]], y), 300)
    dose_map = lambda la, lo: np.expm1(booster.predict(np.stack([la, lo], axis=1)))
    pred = dose_map(df.lat.to_numpy(), df.lon.to_numpy())
    hot = df.pm.to_numpy() > 100
    print(f"dose map: {len(df)} s; in the SAA (pm > 100, {hot.sum()} s): map/measured sum {pred[hot].sum() / df.pm.to_numpy()[hot].sum():.3f}, rms of log ratio {np.std(np.log(pred[hot] / df.pm.to_numpy()[hot])):.2f}; total dose {df.pm.sum():.3e}, share in the SAA {df.pm[hot].sum() / df.pm.sum():.3f}", flush=True)
    tt, pm_all = df.time.to_numpy(float), df.pm.to_numpy(float)
    groups = {o: g for o, g in df.groupby("obsid", sort=False)}
    order = sorted(groups, key=lambda o: groups[o].time.iloc[0])
    orbits, out, checks = {}, [], []
    for o in order:
        g = groups[o].iloc[::20]
        t0 = float(groups[o].time.iloc[0])
        p, err = fit_orbit(g.time.to_numpy(float) - t0, g.lat.to_numpy(float), g.lon.to_numpy(float))
        orbits[o] = (t0, p, np.median(err), err.max())
    print("orbit fit: median error (deg) quantiles over observations", np.quantile([v[2] for v in orbits.values()], [0.1, 0.5, 0.9, 1.0]).round(3),
          " max error quantiles", np.quantile([v[3] for v in orbits.values()], [0.5, 0.9, 1.0]).round(2), flush=True)
    print("  inclination (deg)", np.degrees(np.quantile([v[1][0] for v in orbits.values()], [0, 0.5, 1])).round(3), " period (s)", (2 * np.pi / np.quantile([v[1][3] for v in orbits.values()], [0, 0.5, 1])).round(2))
    # cross-check: propagate each observation's orbit back to the previous observations
    for a, b in zip(order[1:], order[:-1]):
        t0, p = orbits[a][:2]
        g = groups[b].iloc[::200]
        dt = g.time.to_numpy(float) - t0
        if dt.min() < -HIST_DAYS * 86400:
            continue
        err = np.degrees(np.sqrt(((model(p, dt) - unit(g.lat.to_numpy(float), g.lon.to_numpy(float))) ** 2).sum(1)))
        checks.append((-dt.mean() / 86400, np.median(err)))
    checks = np.array(checks)
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 5), (5, 8)):
        m = (checks[:, 0] >= lo) & (checks[:, 0] < hi)
        if m.any():
            print(f"  propagated back {lo}-{hi} d ({m.sum()} pairs): position error median {np.median(checks[m, 1]):.2f} deg, max {checks[m, 1].max():.2f} deg")
    # history and states
    for o in order:
        t0, p = orbits[o][:2]
        g = groups[o]
        grid = np.arange(t0 - HIST_DAYS * 86400, float(g.time.iloc[-1]) + STEP, STEP)
        la, lo_ = to_latlon(model(p, grid - t0))
        dose = dose_map(la, lo_)
        # measured wherever any observation recorded the particle monitor
        j = np.searchsorted(tt, grid)
        j = np.clip(j, 1, len(tt) - 1)
        near = np.where(np.abs(tt[j] - grid) < np.abs(tt[j - 1] - grid), j, j - 1)
        have = np.abs(tt[near] - grid) <= STEP / 2
        measured = pm_all[near]
        dose_mix = np.where(have, measured, dose)
        rows = {"time": g.time.to_numpy(float)}
        for tag, d in (("m", dose_mix), ("o", dose)):          # measured where possible / orbit and map only
            for name, tau_h in TAUS_H.items():
                k = np.exp(-STEP / (tau_h * 3600))
                a = np.empty(len(grid)); a[0] = d.mean()
                for q in range(1, len(grid)):
                    a[q] = a[q - 1] * k + d[q - 1] * (1 - k)
                rows[f"hist{tag}_{name}"] = np.interp(rows["time"], grid, a)
        rows["dose_day"] = np.full(len(g), dose[grid >= grid[-1] - 86400].mean())
        rows["dose_8d"] = np.full(len(g), dose.mean())
        out.append(pd.DataFrame(rows))
    res = pd.concat(out, ignore_index=True)
    res.to_parquet("D:/NeuBacH/m2/history.parquet", index=False)
    print(res.describe().T[["mean", "std", "min", "max"]].round(2).to_string())
