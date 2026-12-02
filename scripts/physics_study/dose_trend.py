"""Trend of the particle-monitor rate inside the SAA at a given place and altitude."""
import numpy as np
import pandas as pd
import lightgbm as lgb

np.set_printoptions(linewidth=220, suppress=True, precision=3)
LAUNCH = 172_108_800.0
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "obsid", "lat", "lon", "alt", "pm"])
df["lon"] = (df.lon + 180) % 360 - 180
df = df[np.isfinite(df.pm) & np.isfinite(df.lat)]
df["day"] = (df.time - LAUNCH) / 86400
booster = lgb.train(dict(objective="regression", learning_rate=0.1, num_leaves=255, min_data_in_leaf=40, verbose=-1), lgb.Dataset(df[["lat", "lon"]], np.log1p(df.pm)), 300)
df["map"] = np.expm1(booster.predict(df[["lat", "lon"]]))
for thr in (100, 300, 1000):
    s = df[df["map"] > thr]
    g = s.groupby("obsid")
    t = pd.DataFrame({"day": g.day.mean(), "alt": g.alt.mean() / 1000, "pm": g.pm.sum(), "map": g["map"].sum(), "n": g.size()})
    t = t[t.n >= 100]
    y = np.log(t.pm / t["map"]).to_numpy()
    A = np.stack([np.ones(len(t)), t.alt - 550, (t.day - 318) / 365], axis=1)
    w = np.sqrt(t.n.to_numpy())
    co, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    res = y - A @ co
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None])) * (res ** 2 * w ** 2).sum() / (len(t) - 3)
    print(f"map > {thr}/s: {len(t)} observations, {int(t.n.sum())} s; altitude {100 * co[1]:+.2f} +- {100 * np.sqrt(cov[1, 1]):.2f} % per km; "
          f"time {100 * co[2]:+.1f} +- {100 * np.sqrt(cov[2, 2]):.1f} % per year; scatter per observation {100 * res.std():.1f}%")
    A2 = A[:, [0, 2]]
    c2, *_ = np.linalg.lstsq(A2 * w[:, None], y * w, rcond=None)
    print(f"      without the altitude term: time {100 * c2[1]:+.1f} % per year; correlation of altitude with time {np.corrcoef(t.alt, t.day)[0, 1]:.2f}")
